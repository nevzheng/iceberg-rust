// Licensed to the Apache Software Foundation (ASF) under one
// or more contributor license agreements.  See the NOTICE file
// distributed with this work for additional information
// regarding copyright ownership.  The ASF licenses this file
// to you under the Apache License, Version 2.0 (the
// "License"); you may not use this file except in compliance
// with the License.  You may obtain a copy of the License at
//
//   http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing,
// software distributed under the License is distributed on an
// "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY
// KIND, either express or implied.  See the License for the
// specific language governing permissions and limitations
// under the License.

//! One set of data files, each read through projection, the scan filter and equality deletes.
//! Every path must agree on the value a field reads as.

use std::collections::HashMap;
use std::fs::File;
use std::sync::Arc;

use arrow_array::builder::{Int32Builder, MapBuilder, MapFieldNames};
use arrow_array::types::Int32Type;
use arrow_array::{Array, ArrayRef, Int32Array, ListArray, RecordBatch, StructArray};
use arrow_cast::display::array_value_to_string;
use arrow_schema::{DataType, Field, FieldRef, Fields, Schema as ArrowSchema};
use futures::TryStreamExt;
use parquet::arrow::{ArrowWriter, PARQUET_FIELD_ID_META_KEY};
use parquet::data_type::Int32Type as ParquetInt32Type;
use parquet::file::properties::WriterProperties;
use parquet::file::writer::SerializedFileWriter;
use parquet::schema::parser::parse_message_type;
use rstest::rstest;
use tempfile::TempDir;

use super::{ArrowReaderBuilder, ArrowReaderOptions};
use crate::Runtime;
use crate::expr::{Bind, Predicate, Reference};
use crate::io::FileIO;
use crate::metadata_columns::RESERVED_FIELD_ID_POS;
use crate::scan::{FileScanTask, FileScanTaskDeleteFile};
use crate::spec::{
    DataContentType, DataFileFormat, Datum, ListType, Literal, MapType, MappedField, NameMapping,
    NestedField, PartitionSpec, PrimitiveType, Schema, SchemaRef, Struct, StructType, Transform,
    Type,
};

const A: i32 = 1;
const B: i32 = 2;
const S: i32 = 3;
const L: i32 = 4;
const M: i32 = 5;
const P: i32 = 6;
const D: i32 = 7;
const S_X: i32 = 8;
const L_ELEMENT: i32 = 9;
const M_KEY: i32 = 10;
const M_VALUE: i32 = 11;

const PARTITION_VALUE: i32 = 7;

/// Which columns of the file have a field ID. The files with some IDs have an extra column `junk`
/// without one.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) enum FileIds {
    None,
    All,
    AllButFirst,
    AllButLast,
}

struct DataFile {
    batch: RecordBatch,
    schema: SchemaRef,
    name_mapping: Option<NameMapping>,
    /// The identity partition value of field `p`.
    partition: Option<i32>,
}

/// How each path reads one field: the projected values, then the positions of the rows that
/// stay after a filter for, or an equality delete of, each distinct value. Only primitive fields
/// can be filtered or deleted by.
#[derive(Debug, PartialEq)]
struct FieldReads {
    projected: Vec<String>,
    projected_with_all: Vec<String>,
    filtered: Vec<(String, Vec<String>)>,
    not_deleted: Vec<(String, Vec<String>)>,
}

impl FieldReads {
    /// What every path returns when the field reads as `values`, where an empty string is null.
    fn all_agree_on(values: &[&str], is_primitive: bool) -> Self {
        let mut distinct = values.to_vec();
        distinct.dedup();
        let positions = |keep: &dyn Fn(&str) -> bool| -> Vec<String> {
            (0..values.len())
                .filter(|&row| keep(values[row]))
                .map(|row| row.to_string())
                .collect()
        };
        let per_value = |keep: &dyn Fn(&str, &str) -> bool| {
            distinct
                .iter()
                .filter(|_| is_primitive)
                .map(|value| (value.to_string(), positions(&|row| keep(row, value))))
                .collect()
        };
        let projected: Vec<String> = values.iter().map(|v| v.to_string()).collect();
        Self {
            projected_with_all: projected.clone(),
            projected,
            filtered: per_value(&|row, value| row == value),
            not_deleted: per_value(&|row, value| row != value),
        }
    }
}

pub(super) fn table_schema() -> SchemaRef {
    let int = || Type::Primitive(PrimitiveType::Int);
    let fields = vec![
        NestedField::optional(A, "a", int()),
        NestedField::optional(B, "b", int()),
        NestedField::optional(
            S,
            "s",
            Type::Struct(StructType::new(vec![
                NestedField::optional(S_X, "x", int()).into(),
            ])),
        ),
        NestedField::optional(
            L,
            "l",
            Type::List(ListType::new(
                NestedField::list_element(L_ELEMENT, int(), false).into(),
            )),
        ),
        NestedField::optional(
            M,
            "m",
            Type::Map(MapType::new(
                NestedField::map_key_element(M_KEY, int()).into(),
                NestedField::map_value_element(M_VALUE, int(), false).into(),
            )),
        ),
        NestedField::optional(P, "p", int()),
        NestedField::optional(D, "d", int()).with_initial_default(Literal::int(42)),
    ];
    Arc::new(
        Schema::builder()
            .with_fields(fields.into_iter().map(Arc::new))
            .build()
            .unwrap(),
    )
}

/// Swaps `a` and `b`, so its result differs from both embedded IDs and positions, and maps
/// `junk` to a field the files don't store.
pub(super) fn table_name_mapping() -> NameMapping {
    NameMapping::new(vec![
        mapped(D, "junk", vec![]),
        mapped(B, "a", vec![]),
        mapped(A, "b", vec![]),
        mapped(S, "s", vec![mapped(S_X, "x", vec![])]),
        mapped(L, "l", vec![mapped(L_ELEMENT, "element", vec![])]),
        mapped(M, "m", vec![
            mapped(M_KEY, "key", vec![]),
            mapped(M_VALUE, "value", vec![]),
        ]),
        mapped(P, "p", vec![]),
    ])
}

fn mapped(id: i32, name: &str, fields: Vec<MappedField>) -> MappedField {
    MappedField::new(Some(id), vec![name.to_string()], fields)
}

fn field(name: &str, data_type: DataType, nullable: bool, id: Option<i32>) -> FieldRef {
    let metadata = id.map(|id| (PARQUET_FIELD_ID_META_KEY.to_string(), id.to_string()));
    Arc::new(Field::new(name, data_type, nullable).with_metadata(HashMap::from_iter(metadata)))
}

fn int_column(name: &str, id: Option<i32>, values: [i32; 2]) -> (FieldRef, ArrayRef) {
    (
        field(name, DataType::Int32, true, id),
        Arc::new(Int32Array::from(values.to_vec())),
    )
}

pub(super) fn file_batch(ids: FileIds, stores_partition_column: bool) -> RecordBatch {
    let id = |id: i32| (ids != FileIds::None).then_some(id);

    let x = field("x", DataType::Int32, true, id(S_X));
    let s = StructArray::from(vec![(
        x,
        Arc::new(Int32Array::from(vec![5, 6])) as ArrayRef,
    )]);
    let (_, offsets, values, nulls) =
        ListArray::from_iter_primitive::<Int32Type, _, _>([Some([Some(7)]), Some([Some(8)])])
            .into_parts();
    let element = field("element", DataType::Int32, true, id(L_ELEMENT));
    let l = ListArray::new(element, offsets, values, nulls);
    let names = MapFieldNames {
        entry: "key_value".to_string(),
        key: "key".to_string(),
        value: "value".to_string(),
    };
    let mut m = MapBuilder::new(Some(names), Int32Builder::new(), Int32Builder::new())
        .with_keys_field(field("key", DataType::Int32, false, id(M_KEY)))
        .with_values_field(field("value", DataType::Int32, true, id(M_VALUE)));
    for (key, value) in [(9, 10), (11, 12)] {
        m.keys().append_value(key);
        m.values().append_value(value);
        m.append(true).unwrap();
    }
    let m = m.finish();

    let mut columns = vec![
        int_column("a", id(A), [1, 2]),
        int_column("b", id(B), [3, 4]),
        (
            field("s", s.data_type().clone(), true, id(S)),
            Arc::new(s) as ArrayRef,
        ),
        (
            field("l", l.data_type().clone(), true, id(L)),
            Arc::new(l) as ArrayRef,
        ),
        (
            field("m", m.data_type().clone(), true, id(M)),
            Arc::new(m) as ArrayRef,
        ),
    ];
    if stores_partition_column {
        columns.push(int_column("p", id(P), [10, 20]));
    }
    let junk = int_column("junk", None, [100, 200]);
    match ids {
        FileIds::AllButFirst => columns.insert(0, junk),
        FileIds::AllButLast => columns.push(junk),
        FileIds::None | FileIds::All => {}
    }
    batch(columns)
}

fn batch(columns: Vec<(FieldRef, ArrayRef)>) -> RecordBatch {
    let (fields, arrays): (Vec<_>, Vec<_>) = columns.into_iter().unzip();
    RecordBatch::try_new(Arc::new(ArrowSchema::new(Fields::from(fields))), arrays).unwrap()
}

fn data_file(ids: FileIds, with_name_mapping: bool, stores_partition_column: bool) -> DataFile {
    DataFile {
        batch: file_batch(ids, stores_partition_column),
        schema: table_schema(),
        name_mapping: with_name_mapping.then(table_name_mapping),
        partition: Some(PARTITION_VALUE),
    }
}

fn write_parquet(dir: &TempDir, name: &str, batch: &RecordBatch) -> (String, u64) {
    let path = dir.path().join(name);
    let props = WriterProperties::builder()
        .set_bloom_filter_enabled(true)
        .build();
    let mut writer =
        ArrowWriter::try_new(File::create(&path).unwrap(), batch.schema(), Some(props)).unwrap();
    writer.write(batch).unwrap();
    writer.close().unwrap();
    let size = std::fs::metadata(&path).unwrap().len();
    (path.to_str().unwrap().to_string(), size)
}

impl DataFile {
    /// Reads `project` and returns its values as strings, one vector per column.
    async fn read(
        &self,
        project: &[i32],
        filter: Option<Predicate>,
        deleted_key: Option<(i32, Option<i32>)>,
        prune: bool,
    ) -> Vec<Vec<String>> {
        let dir = TempDir::new().unwrap();
        let (path, size) = write_parquet(&dir, "data.parquet", &self.batch);
        let deletes = deleted_key
            .map(|(id, value)| {
                let column = (
                    field("key", DataType::Int32, true, Some(id)),
                    Arc::new(Int32Array::from(vec![value])) as ArrayRef,
                );
                let (path, size) = write_parquet(&dir, "delete.parquet", &batch(vec![column]));
                FileScanTaskDeleteFile::builder()
                    .with_file_path(path)
                    .with_file_size_in_bytes(size)
                    .with_file_type(DataContentType::EqualityDeletes)
                    .with_file_format(DataFileFormat::Parquet)
                    .with_equality_ids(Some(vec![id]))
                    .with_partition_spec_id(0)
                    .build()
                    .unwrap()
            })
            .into_iter()
            .collect();
        let spec = self.partition.map(|_| {
            let spec = PartitionSpec::builder(Arc::clone(&self.schema))
                .add_partition_field("p", "p", Transform::Identity)
                .unwrap();
            Arc::new(spec.build().unwrap())
        });
        let task = FileScanTask::builder()
            .with_file_size_in_bytes(size)
            .with_start(0)
            .with_length(0)
            .with_data_file_path(path)
            .with_data_file_format(DataFileFormat::Parquet)
            .with_schema(Arc::clone(&self.schema))
            .with_project_field_ids(project.to_vec())
            .with_predicate(filter.map(|f| f.bind(Arc::clone(&self.schema), true).unwrap()))
            .with_deletes(deletes)
            .with_partition_spec(spec)
            .with_partition(
                self.partition
                    .map(|value| Struct::from_iter([Some(Literal::int(value))])),
            )
            .with_name_mapping(self.name_mapping.clone().map(Arc::new))
            .with_case_sensitive(true)
            .build()
            .unwrap();

        let options = ArrowReaderOptions::builder()
            .with_row_group_filtering_enabled(prune)
            .with_row_selection_enabled(prune)
            .with_bloom_filter_enabled(prune)
            .build();
        let batches: Vec<RecordBatch> =
            ArrowReaderBuilder::new(FileIO::new_with_fs(), Runtime::current())
                .with_options(options)
                .build()
                .read(Box::pin(futures::stream::iter([Ok(task)])))
                .unwrap()
                .stream()
                .try_collect()
                .await
                .unwrap();
        (0..project.len())
            .map(|column| {
                batches
                    .iter()
                    .flat_map(|batch| {
                        let array = batch.column(column);
                        (0..array.len()).map(|row| array_value_to_string(array, row).unwrap())
                    })
                    .collect()
            })
            .collect()
    }

    async fn positions(
        &self,
        filter: Option<Predicate>,
        deleted_key: Option<(i32, Option<i32>)>,
        prune: bool,
    ) -> Vec<String> {
        self.read(&[RESERVED_FIELD_ID_POS], filter, deleted_key, prune)
            .await
            .remove(0)
    }

    async fn assert_field_reads_as(&self, id: i32, expected: [&str; 2]) {
        let fields = self.schema.as_struct().fields();
        let all: Vec<i32> = fields.iter().map(|f| f.id).collect();
        let index = all.iter().position(|i| *i == id).unwrap();
        let is_primitive = fields[index].field_type.is_primitive();

        let mut reads = FieldReads {
            projected: self.read(&[id], None, None, true).await.remove(0),
            projected_with_all: self.read(&all, None, None, true).await.remove(index),
            filtered: vec![],
            not_deleted: vec![],
        };
        let mut distinct = expected.to_vec();
        distinct.dedup();
        for value in distinct.into_iter().filter(|_| is_primitive) {
            let key: Option<i32> = value.parse().ok();
            let reference = Reference::new(&fields[index].name);
            let filter = match key {
                Some(key) => reference.equal_to(Datum::int(key)),
                None => reference.is_null(),
            };
            let kept = self.positions(Some(filter.clone()), None, true).await;
            let kept_without_pruning = self.positions(Some(filter), None, false).await;
            assert_eq!(
                kept, kept_without_pruning,
                "pruning changed the filter result"
            );
            reads.filtered.push((value.to_string(), kept));

            let kept = self.positions(None, Some((id, key)), true).await;
            reads.not_deleted.push((value.to_string(), kept));
        }

        assert_eq!(
            reads,
            FieldReads::all_agree_on(&expected, is_primitive),
            "field {id}"
        );
    }
}

#[rstest]
#[tokio::test]
async fn test_fields_read_the_same_through_every_path(
    #[values(FileIds::None, FileIds::All, FileIds::AllButFirst, FileIds::AllButLast)] ids: FileIds,
    #[values(false, true)] with_name_mapping: bool,
    #[values(false, true)] stores_partition_column: bool,
) {
    let file = data_file(ids, with_name_mapping, stores_partition_column);

    let (a, b) = match (ids, with_name_mapping) {
        (FileIds::None, true) => (["3", "4"], ["1", "2"]),
        _ => (["1", "2"], ["3", "4"]),
    };
    file.assert_field_reads_as(A, a).await;
    file.assert_field_reads_as(B, b).await;
    file.assert_field_reads_as(L, ["[7]", "[8]"]).await;
    file.assert_field_reads_as(M, ["{9: 10}", "{11: 12}"]).await;
    file.assert_field_reads_as(D, ["42", "42"]).await;

    // Positions only give IDs to top-level columns, so a struct's children match nothing.
    let s = match (ids, with_name_mapping) {
        (FileIds::None, false) => ["{x: }", "{x: }"],
        _ => ["{x: 5}", "{x: 6}"],
    };
    file.assert_field_reads_as(S, s).await;
}

#[rstest]
#[tokio::test]
async fn test_partition_column_the_file_does_not_store_reads_as_the_partition_value(
    #[values(FileIds::None, FileIds::All, FileIds::AllButFirst, FileIds::AllButLast)] ids: FileIds,
    #[values(false, true)] with_name_mapping: bool,
) {
    // In `AllButLast`, `junk` is at the position of `p`.
    data_file(ids, with_name_mapping, false)
        .assert_field_reads_as(P, ["7", "7"])
        .await;
}

#[rstest]
#[tokio::test]
async fn test_partition_column_stored_in_a_file_with_ids_reads_from_the_file(
    #[values(FileIds::All, FileIds::AllButFirst, FileIds::AllButLast)] ids: FileIds,
    #[values(false, true)] with_name_mapping: bool,
) {
    data_file(ids, with_name_mapping, true)
        .assert_field_reads_as(P, ["10", "20"])
        .await;
}

/// First case of <https://github.com/apache/iceberg-rust/issues/4076>.
#[rstest]
#[tokio::test]
#[ignore = "https://github.com/apache/iceberg-rust/issues/4075"]
async fn test_partition_column_stored_in_a_file_without_ids_reads_as_the_partition_value(
    #[values(false, true)] with_name_mapping: bool,
) {
    data_file(FileIds::None, with_name_mapping, true)
        .assert_field_reads_as(P, ["7", "7"])
        .await;
}

fn int_schema(names: [&str; 2]) -> SchemaRef {
    let fields = names.iter().zip(1..).map(|(name, id)| {
        Arc::new(NestedField::optional(
            id,
            *name,
            Type::Primitive(PrimitiveType::Int),
        ))
    });
    Arc::new(Schema::builder().with_fields(fields).build().unwrap())
}

/// Second case of <https://github.com/apache/iceberg-rust/issues/4076>.
#[tokio::test]
async fn test_name_mapping_is_ignored_when_a_later_column_has_an_id() {
    let file = DataFile {
        batch: batch(vec![
            int_column("x", None, [100, 200]),
            int_column("b", Some(1), [7, 8]),
        ]),
        schema: int_schema(["a", "b"]),
        name_mapping: Some(NameMapping::new(vec![
            mapped(1, "a", vec![]),
            mapped(2, "b", vec![]),
        ])),
        partition: None,
    };
    file.assert_field_reads_as(1, ["7", "8"]).await;
    file.assert_field_reads_as(2, ["", ""]).await;
}

/// Third case of <https://github.com/apache/iceberg-rust/issues/4076>.
#[tokio::test]
async fn test_list_whose_element_has_no_id_reads_as_null() {
    let batch = file_batch(FileIds::None, false);
    let l = Arc::clone(batch.column_by_name("l").unwrap());
    let file = DataFile {
        batch: self::batch(vec![
            int_column("a", Some(A), [1, 2]),
            (field("l", l.data_type().clone(), true, Some(L)), l),
        ]),
        schema: table_schema(),
        name_mapping: None,
        partition: None,
    };
    file.assert_field_reads_as(A, ["1", "2"]).await;
    file.assert_field_reads_as(L, ["", ""]).await;
}

/// parquet-rs drops the element's ID from the Arrow schema of a two-level list
/// (<https://github.com/apache/arrow-rs/issues/12832>), so only the Parquet schema has it.
#[tokio::test]
async fn test_read_two_level_list_with_embedded_ids() {
    let message = "message schema {
        optional group l (LIST) = 4 { repeated int32 array = 9; }
        optional int32 a = 1;
    }";
    let dir = TempDir::new().unwrap();
    let path = dir.path().join("two_level.parquet");
    let mut writer = SerializedFileWriter::new(
        File::create(&path).unwrap(),
        Arc::new(parse_message_type(message).unwrap()),
        Arc::new(WriterProperties::builder().build()),
    )
    .unwrap();
    let mut row_group = writer.next_row_group().unwrap();
    for (values, def_level, rep_levels) in [([7, 8], 2, Some([0, 0])), ([1, 2], 1, None)] {
        let mut column = row_group.next_column().unwrap().unwrap();
        column
            .typed::<ParquetInt32Type>()
            .write_batch(
                &values,
                Some(&[def_level; 2]),
                rep_levels.as_ref().map(|levels| &levels[..]),
            )
            .unwrap();
        column.close().unwrap();
    }
    row_group.close().unwrap();
    writer.close().unwrap();

    let task = FileScanTask::builder()
        .with_file_size_in_bytes(std::fs::metadata(&path).unwrap().len())
        .with_start(0)
        .with_length(0)
        .with_data_file_path(path.to_str().unwrap().to_string())
        .with_data_file_format(DataFileFormat::Parquet)
        .with_schema(table_schema())
        .with_project_field_ids(vec![L, A])
        .with_case_sensitive(true)
        .build()
        .unwrap();
    let batches: Vec<RecordBatch> =
        ArrowReaderBuilder::new(FileIO::new_with_fs(), Runtime::current())
            .build()
            .read(Box::pin(futures::stream::iter([Ok(task)])))
            .unwrap()
            .stream()
            .try_collect()
            .await
            .unwrap();

    let columns: Vec<Vec<String>> = batches[0]
        .columns()
        .iter()
        .map(|column| {
            (0..column.len())
                .map(|row| array_value_to_string(column, row).unwrap())
                .collect()
        })
        .collect();
    assert_eq!(columns, [["[7]", "[8]"], ["1", "2"]]);
}
