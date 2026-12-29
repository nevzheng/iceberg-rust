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

//! Resolves the field IDs of a data file once, when it is opened.

use std::collections::HashMap;
use std::ops::Range;
use std::sync::Arc;

use arrow_schema::{
    DataType, Field, FieldRef, Fields, Schema as ArrowSchema, SchemaRef as ArrowSchemaRef,
};
use parquet::arrow::PARQUET_FIELD_ID_META_KEY;
use parquet::basic::Repetition;
use parquet::schema::types::{SchemaDescriptor, Type as ParquetType, TypePtr};

use super::projection::{
    coerce_list_layouts, drop_two_level_list_element_ids, is_two_level_list, parquet_field_id,
};
use crate::arrow::int96::coerce_int96_timestamps;
use crate::error::{Result, invalid_data};
use crate::spec::{
    Datum, LIST_FIELD_NAME, Literal, MAP_KEY_FIELD_NAME, MAP_VALUE_FIELD_NAME, MappedField,
    NameMapping, Schema, Type,
};

/// Where the field IDs of a data file come from. One source applies to the whole file.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum FieldIdSource {
    /// At least one field, at any depth, has an ID. A field without one is not in the table.
    Embedded,
    /// The file has no IDs, and the table has a name mapping.
    NameMapping,
    /// The file has no IDs and there is no name mapping. The Nth top-level column has ID N, as in
    /// Java's `ParquetSchemaUtil.addFallbackIds`. Nested fields have none.
    Position,
}

impl FieldIdSource {
    fn new(file_has_ids: bool, name_mapping: Option<&NameMapping>) -> Self {
        match name_mapping {
            _ if file_has_ids => Self::Embedded,
            Some(_) => Self::NameMapping,
            None => Self::Position,
        }
    }
}

/// Where the values of one field come from in one data file.
#[derive(Debug, PartialEq)]
pub(crate) enum FieldValue<'a, C> {
    /// Every row has the file's identity partition value.
    Partition(&'a Datum),
    /// The values are read from this column of the file.
    File(C),
    /// Every row has the field's `initial-default`.
    InitialDefault(&'a Literal),
    /// Every row is null.
    Null,
}

/// Decides where a field's values come from, following the spec's
/// [column projection rules](https://iceberg.apache.org/spec/#column-projection).
///
/// In a file without IDs, the partition value replaces a column that the file stores, because the
/// name mapping and positions only come after it in those rules. In a file with IDs, a stored
/// column is read. `stored` is the file's column with the field's resolved ID, in whatever form the
/// caller finds columns.
pub(crate) fn field_value<'a, C>(
    id_source: FieldIdSource,
    stored: Option<C>,
    partition_value: Option<&'a Datum>,
    initial_default: Option<&'a Literal>,
) -> FieldValue<'a, C> {
    match (stored, partition_value, initial_default) {
        (Some(column), None, _) => FieldValue::File(column),
        (Some(column), Some(_), _) if id_source == FieldIdSource::Embedded => {
            FieldValue::File(column)
        }
        (_, Some(value), _) => FieldValue::Partition(value),
        (None, None, Some(default)) => FieldValue::InitialDefault(default),
        (None, None, None) => FieldValue::Null,
    }
}

/// The schema of a data file with every field ID the reader may use.
#[derive(Debug, PartialEq)]
pub(crate) struct ResolvedFileSchema {
    pub(crate) id_source: FieldIdSource,
    /// The file's Arrow schema, whose `PARQUET:field_id` metadata holds the resolved IDs. List
    /// views and fixed-size lists are lists.
    pub(crate) schema: ArrowSchemaRef,
}

impl ResolvedFileSchema {
    /// Resolves the IDs of a file from its Arrow schema alone, for callers without the Parquet
    /// schema. parquet-rs drops the embedded ID of a two-level list's element from the Arrow
    /// schema (<https://github.com/apache/arrow-rs/issues/12832>), so that ID is missing here.
    #[cfg_attr(
        not(test),
        expect(dead_code, reason = "for engines that plan their own scans")
    )]
    pub(crate) fn from_arrow_schema(
        arrow_schema: &ArrowSchemaRef,
        name_mapping: Option<&NameMapping>,
    ) -> Result<Self> {
        let schema = coerce_list_layouts(arrow_schema).unwrap_or_else(|| Arc::clone(arrow_schema));
        let id_source = FieldIdSource::new(fields_have_field_ids(schema.fields()), name_mapping);
        let fields =
            IdResolver::default().resolve(schema.fields(), None, id_source, name_mapping)?;
        Ok(Self {
            id_source,
            schema: with_fields(&schema, fields),
        })
    }
}

/// Where `ArrowReader` finds the fields of a [`ResolvedFileSchema`] in the Parquet file.
#[derive(Debug, PartialEq)]
pub(crate) struct ResolvedParquetColumns {
    /// Leaf column of each primitive field.
    pub(crate) leaves: HashMap<i32, usize>,
    /// Leaf columns of each field that is only read as a whole: a variant, whose storage fields
    /// have no IDs of their own, and a nested column whose ID comes from its position.
    pub(crate) groups: HashMap<i32, Range<usize>>,
    /// The schema to give parquet-rs. It differs from the resolved one only by the IDs of
    /// two-level list elements, which parquet-rs rejects.
    pub(crate) reader_schema: ArrowSchemaRef,
}

impl ResolvedParquetColumns {
    /// The leaf columns to read for a primitive field or a field that is read as a whole. Empty
    /// if the file doesn't store it.
    pub(super) fn leaves_under(&self, field_id: i32) -> Range<usize> {
        match self.leaves.get(&field_id) {
            Some(&leaf) => leaf..leaf + 1,
            None => self.groups.get(&field_id).cloned().unwrap_or_default(),
        }
    }
}

/// Resolves the field IDs of a Parquet file from its Parquet schema, and copies them to
/// `arrow_schema`, the Arrow schema parquet-rs built from it.
///
/// `table_schema` says which fields are variants, and which type to read INT96 timestamps as.
pub(crate) fn resolve_parquet_file(
    arrow_schema: &ArrowSchemaRef,
    parquet_schema: &SchemaDescriptor,
    table_schema: &Schema,
    name_mapping: Option<&NameMapping>,
) -> Result<(ResolvedFileSchema, ResolvedParquetColumns)> {
    let schema = coerce_list_layouts(arrow_schema).unwrap_or_else(|| Arc::clone(arrow_schema));
    let id_source = FieldIdSource::new(has_field_ids(parquet_schema), name_mapping);

    let mut resolver = IdResolver {
        table_schema: Some(table_schema),
        ..Default::default()
    };
    let fields = resolver.resolve(
        schema.fields(),
        Some(parquet_schema.root_schema().get_fields()),
        id_source,
        name_mapping,
    )?;
    let schema = with_fields(&schema, fields);
    // parquet-rs reads INT96 as nanoseconds, which overflow, unless the schema says otherwise.
    // The table's type is found by field ID, so this follows the ID resolution.
    let schema = coerce_int96_timestamps(&schema, table_schema, parquet_schema)?.unwrap_or(schema);
    let reader_schema = resolver
        .two_level_element_has_id
        .then(|| drop_two_level_list_element_ids(&schema, parquet_schema))
        .flatten()
        .unwrap_or_else(|| Arc::clone(&schema));

    Ok((
        ResolvedFileSchema { id_source, schema },
        ResolvedParquetColumns {
            leaves: resolver.leaves,
            groups: resolver.groups,
            reader_schema,
        },
    ))
}

/// How one field gets its ID, and its children theirs.
#[derive(Clone, Copy)]
enum FieldIdRule<'a> {
    Embedded,
    Mapped(Option<&'a MappedField>),
    Position(Option<i32>),
}

impl<'a> FieldIdRule<'a> {
    /// The rule for the child that the name mapping lists as `name`.
    fn child(self, name: &str) -> Self {
        match self {
            Self::Embedded => Self::Embedded,
            Self::Mapped(mapped) => Self::Mapped(mapped.and_then(|mapped| {
                find_mapped_field(mapped.fields().iter().map(Arc::as_ref), name)
            })),
            Self::Position(_) => Self::Position(None),
        }
    }
}

/// The Parquet field an Arrow field was read from.
#[derive(Clone, Copy)]
struct ParquetField<'a> {
    ty: &'a ParquetType,
    id: Option<i32>,
    /// `ty` is a repeated field, and this is one of its elements rather than the list.
    is_repeated_element: bool,
}

impl<'a> ParquetField<'a> {
    fn new(ty: &'a ParquetType) -> Self {
        let info = ty.get_basic_info();
        Self {
            ty,
            id: info.has_id().then(|| info.id()),
            is_repeated_element: false,
        }
    }

    /// The element of this field, which parquet-rs reads as a list. `None` if it has no list
    /// layout. Covers a key-only map, which parquet-rs reads as a list of its keys.
    fn list_element(self) -> Option<Self> {
        if is_repeated(self.ty) && !self.is_repeated_element {
            // parquet-rs gives the ID of a repeated field outside a LIST group to the list.
            return Some(Self {
                id: None,
                is_repeated_element: true,
                ..self
            });
        }
        let [repeated] = group_fields(self.ty) else {
            return None;
        };
        if is_two_level_list(self.ty, repeated) {
            Some(Self {
                is_repeated_element: true,
                ..Self::new(repeated)
            })
        } else {
            group_fields(repeated).first().map(|item| Self::new(item))
        }
    }

    /// The key and value of this field, which parquet-rs reads as a map.
    fn map_entries(self) -> Option<(Self, Self)> {
        let entries = if is_repeated(self.ty) {
            self.ty
        } else {
            group_fields(self.ty).first()?
        };
        match group_fields(entries) {
            [key, value] => Some((Self::new(key), Self::new(value))),
            _ => None,
        }
    }
}

fn is_repeated(ty: &ParquetType) -> bool {
    let info = ty.get_basic_info();
    info.has_repetition() && info.repetition() == Repetition::REPEATED
}

fn group_fields(ty: &ParquetType) -> &[TypePtr] {
    match ty {
        ParquetType::GroupType { fields, .. } => fields,
        ParquetType::PrimitiveType { .. } => &[],
    }
}

/// Walks an Arrow schema, together with the Parquet schema it was built from if there is one, and
/// gives each field its ID. Unchanged fields are shared with the input.
#[derive(Default)]
pub(super) struct IdResolver<'a> {
    table_schema: Option<&'a Schema>,
    next_leaf: usize,
    leaves: HashMap<i32, usize>,
    groups: HashMap<i32, Range<usize>>,
    two_level_element_has_id: bool,
}

impl IdResolver<'_> {
    pub(super) fn resolve(
        &mut self,
        fields: &Fields,
        parquet_fields: Option<&[TypePtr]>,
        id_source: FieldIdSource,
        name_mapping: Option<&NameMapping>,
    ) -> Result<Option<Fields>> {
        match id_source {
            FieldIdSource::Embedded if parquet_fields.is_none() => Ok(None),
            FieldIdSource::Embedded => {
                self.fields(fields, parquet_fields, |_, _| FieldIdRule::Embedded)
            }
            FieldIdSource::NameMapping => {
                let mapped = name_mapping.map(NameMapping::fields).unwrap_or_default();
                let mut mapped_by_name = HashMap::with_capacity(mapped.len());
                for field in mapped {
                    for name in field.names() {
                        // The first entry wins when several list the same name.
                        mapped_by_name.entry(name.as_str()).or_insert(field);
                    }
                }
                self.fields(fields, parquet_fields, |_, name| {
                    FieldIdRule::Mapped(mapped_by_name.get(name).copied())
                })
            }
            FieldIdSource::Position => self.fields(fields, parquet_fields, |position, _| {
                FieldIdRule::Position(Some(position as i32 + 1))
            }),
        }
    }

    /// Returns `None` if no field changes. `rule` takes a field's position and name.
    fn fields<'m>(
        &mut self,
        fields: &Fields,
        parquet_fields: Option<&[TypePtr]>,
        rule: impl Fn(usize, &str) -> FieldIdRule<'m>,
    ) -> Result<Option<Fields>> {
        let mut resolved = Vec::with_capacity(fields.len());
        match parquet_fields {
            None => {
                for (position, field) in fields.iter().enumerate() {
                    resolved.push(self.field(field, None, rule(position, field.name()))?);
                }
            }
            Some(parquet_fields) => {
                let mut fields = fields.iter().peekable();
                for (position, ty) in parquet_fields.iter().enumerate() {
                    // parquet-rs leaves out a group without leaf columns.
                    let Some(field) = fields.next_if(|field| field.name() == ty.name()) else {
                        self.next_leaf += leaf_count(ty);
                        continue;
                    };
                    let rule = rule(position, field.name());
                    resolved.push(self.field(field, Some(ParquetField::new(ty)), rule)?);
                }
                if let Some(field) = fields.next() {
                    return Err(invalid_data!(
                        "Arrow field `{}` is not in the Parquet schema",
                        field.name()
                    ));
                }
            }
        }
        let changed = fields
            .iter()
            .zip(&resolved)
            .any(|(a, b)| !Arc::ptr_eq(a, b));
        Ok(changed.then(|| Fields::from(resolved)))
    }

    fn field(
        &mut self,
        field: &FieldRef,
        parquet: Option<ParquetField>,
        rule: FieldIdRule,
    ) -> Result<FieldRef> {
        let id = match rule {
            FieldIdRule::Embedded => parquet.and_then(|parquet| parquet.id),
            FieldIdRule::Mapped(mapped) => mapped.and_then(MappedField::field_id),
            FieldIdRule::Position(id) => id,
        };
        let is_variant = || {
            id.and_then(|id| self.table_schema?.field_by_id(id))
                .is_some_and(|field| matches!(*field.field_type, Type::Variant(_)))
        };
        // Without an ID from the name mapping, nothing below the field has one either.
        let read_as_a_whole = match rule {
            FieldIdRule::Embedded => is_variant(),
            FieldIdRule::Mapped(_) => id.is_none() || is_variant(),
            FieldIdRule::Position(_) => true,
        };

        let first_leaf = self.next_leaf;
        let data_type = if read_as_a_whole {
            self.next_leaf += parquet.map_or(0, |parquet| leaf_count(parquet.ty));
            None
        } else {
            self.children(field, parquet, rule)?
        };
        if let Some(id) = id
            && parquet.is_some()
        {
            if !field.data_type().is_nested() {
                self.leaves.insert(id, first_leaf);
            } else if read_as_a_whole {
                self.groups.insert(id, first_leaf..self.next_leaf);
            }
        }
        Ok(with_id(field, data_type, id))
    }

    /// Returns the type of `field` with the IDs of its children, or `None` if none changes.
    fn children(
        &mut self,
        field: &FieldRef,
        parquet: Option<ParquetField>,
        rule: FieldIdRule,
    ) -> Result<Option<DataType>> {
        Ok(match field.data_type() {
            DataType::Struct(fields) => self
                .fields(
                    fields,
                    parquet.map(|parquet| group_fields(parquet.ty)),
                    |_, name| rule.child(name),
                )?
                .map(DataType::Struct),
            DataType::List(element) => self
                .element(field, element, parquet, rule)?
                .map(DataType::List),
            DataType::FixedSizeList(element, size) => self
                .element(field, element, parquet, rule)?
                .map(|element| DataType::FixedSizeList(element, *size)),
            DataType::LargeList(element) => self
                .element(field, element, parquet, rule)?
                .map(DataType::LargeList),
            DataType::Map(entries, sorted) => {
                let DataType::Struct(entry_fields) = entries.data_type() else {
                    return Err(invalid_data!(
                        "Map field `{}` must have struct type",
                        field.name()
                    ));
                };
                let [key, value] = &entry_fields[..] else {
                    return Err(invalid_data!(
                        "Map field `{}` must have exactly 2 fields, found {}",
                        field.name(),
                        entry_fields.len()
                    ));
                };
                let (parquet_key, parquet_value) = match parquet {
                    Some(parquet) => parquet
                        .map_entries()
                        .map(|(key, value)| (Some(key), Some(value)))
                        .ok_or_else(|| layout_mismatch(field))?,
                    None => (None, None),
                };
                let new_key = self.field(key, parquet_key, rule.child(MAP_KEY_FIELD_NAME))?;
                let new_value =
                    self.field(value, parquet_value, rule.child(MAP_VALUE_FIELD_NAME))?;
                (!Arc::ptr_eq(key, &new_key) || !Arc::ptr_eq(value, &new_value)).then(|| {
                    let entry_fields = DataType::Struct(Fields::from([new_key, new_value]));
                    let entries = entries.as_ref().clone().with_data_type(entry_fields);
                    DataType::Map(Arc::new(entries), *sorted)
                })
            }
            // `coerce_list_layouts` rewrites list views.
            other if other.is_nested() => return Err(layout_mismatch(field)),
            _ => {
                self.next_leaf += parquet.map_or(0, |parquet| leaf_count(parquet.ty));
                None
            }
        })
    }

    fn element(
        &mut self,
        list: &FieldRef,
        element: &FieldRef,
        parquet: Option<ParquetField>,
        rule: FieldIdRule,
    ) -> Result<Option<FieldRef>> {
        let parquet = parquet
            .map(|parquet| parquet.list_element().ok_or_else(|| layout_mismatch(list)))
            .transpose()?;
        let resolved = self.field(element, parquet, rule.child(LIST_FIELD_NAME))?;
        if parquet.is_some_and(|parquet| parquet.is_repeated_element) {
            self.two_level_element_has_id |= parquet_field_id(&resolved).is_some();
        }
        Ok((!Arc::ptr_eq(element, &resolved)).then_some(resolved))
    }
}

/// Returns whether any Parquet field carries an embedded field ID.
fn has_field_ids(parquet_schema: &SchemaDescriptor) -> bool {
    fn has_id(field: &ParquetType) -> bool {
        field.get_basic_info().has_id()
            || (!field.is_primitive() && field.get_fields().iter().any(|child| has_id(child)))
    }
    has_id(parquet_schema.root_schema())
}

/// Returns true if any field, at any depth, carries a Parquet field id.
pub(super) fn fields_have_field_ids(fields: &Fields) -> bool {
    fields.iter().any(|field| field_has_field_id(field))
}

fn field_has_field_id(field: &Field) -> bool {
    if field.metadata().contains_key(PARQUET_FIELD_ID_META_KEY) {
        return true;
    }
    match field.data_type() {
        DataType::Struct(children) => fields_have_field_ids(children),
        DataType::List(child)
        | DataType::LargeList(child)
        | DataType::FixedSizeList(child, _)
        | DataType::ListView(child)
        | DataType::LargeListView(child)
        | DataType::Map(child, _) => field_has_field_id(child),
        _ => false,
    }
}

/// Returns the number of primitive (leaf) columns in a Parquet type, recursing into groups.
fn leaf_count(ty: &parquet::schema::types::Type) -> usize {
    if ty.is_primitive() {
        1
    } else {
        ty.get_fields().iter().map(|f| leaf_count(f)).sum()
    }
}

/// Returns the first entry in `mapped_fields` that lists `name`.
fn find_mapped_field<'a>(
    mapped_fields: impl IntoIterator<Item = &'a MappedField>,
    name: &str,
) -> Option<&'a MappedField> {
    mapped_fields
        .into_iter()
        .find(|mapped_field| mapped_field.names().iter().any(|n| n == name))
}

fn layout_mismatch(field: &Field) -> crate::Error {
    invalid_data!(
        "Arrow type {} of field `{}` does not match its Parquet layout",
        field.data_type(),
        field.name()
    )
}

/// Returns `field` with exactly `id` as its ID, and `data_type` if it is set.
fn with_id(field: &FieldRef, data_type: Option<DataType>, id: Option<i32>) -> FieldRef {
    if data_type.is_none() && parquet_field_id(field) == id {
        return Arc::clone(field);
    }
    let mut field = field.as_ref().clone();
    if let Some(data_type) = data_type {
        field.set_data_type(data_type);
    }
    match id {
        Some(id) => field
            .metadata_mut()
            .insert(PARQUET_FIELD_ID_META_KEY.to_string(), id.to_string()),
        None => field.metadata_mut().remove(PARQUET_FIELD_ID_META_KEY),
    };
    Arc::new(field)
}

pub(super) fn with_fields(schema: &ArrowSchemaRef, fields: Option<Fields>) -> ArrowSchemaRef {
    match fields {
        Some(fields) => Arc::new(ArrowSchema::new_with_metadata(
            fields,
            schema.metadata().clone(),
        )),
        None => Arc::clone(schema),
    }
}

#[cfg(test)]
mod tests {
    use parquet::arrow::{ArrowSchemaConverter, parquet_to_arrow_schema};
    use parquet::schema::parser::parse_message_type;
    use rstest::rstest;

    use super::super::field_id_tests::{FileIds, file_batch, table_name_mapping, table_schema};
    use super::*;

    /// The name and ID of every field, depth first.
    fn ids(fields: &Fields) -> Vec<(String, Option<i32>)> {
        let mut found = Vec::new();
        for field in fields {
            found.push((field.name().clone(), parquet_field_id(field)));
            match field.data_type() {
                DataType::Struct(children) => found.extend(ids(children)),
                DataType::List(child) | DataType::LargeList(child) | DataType::Map(child, _) => {
                    found.extend(ids(&Fields::from([Arc::clone(child)])))
                }
                _ => {}
            }
        }
        found
    }

    fn parquet_schema(message: &str) -> SchemaDescriptor {
        SchemaDescriptor::new(Arc::new(parse_message_type(message).unwrap()))
    }

    fn mapped(id: i32, name: &str, fields: Vec<MappedField>) -> MappedField {
        MappedField::new(Some(id), vec![name.to_string()], fields)
    }

    #[rstest]
    fn test_parquet_and_arrow_schemas_resolve_the_same(
        #[values(
            FileIds::None,
            FileIds::All,
            FileIds::AllButFirst,
            FileIds::AllButLast
        )]
        file_ids: FileIds,
        #[values(false, true)] with_name_mapping: bool,
    ) {
        let arrow_schema = file_batch(file_ids, true).schema();
        let parquet_schema = ArrowSchemaConverter::new().convert(&arrow_schema).unwrap();
        let name_mapping = with_name_mapping.then(table_name_mapping);

        let (from_parquet, columns) = resolve_parquet_file(
            &arrow_schema,
            &parquet_schema,
            &table_schema(),
            name_mapping.as_ref(),
        )
        .unwrap();
        let from_arrow =
            ResolvedFileSchema::from_arrow_schema(&arrow_schema, name_mapping.as_ref()).unwrap();

        assert_eq!(from_parquet, from_arrow);
        assert_eq!(columns.reader_schema, from_parquet.schema);
    }

    #[test]
    fn test_resolve_ids_by_position() {
        let arrow_schema = file_batch(FileIds::None, true).schema();
        let parquet_schema = ArrowSchemaConverter::new().convert(&arrow_schema).unwrap();

        let (file_schema, columns) =
            resolve_parquet_file(&arrow_schema, &parquet_schema, &table_schema(), None).unwrap();

        assert_eq!(file_schema.id_source, FieldIdSource::Position);
        assert_eq!(
            ids(file_schema.schema.fields()),
            [
                ("a", Some(1)),
                ("b", Some(2)),
                ("s", Some(3)),
                ("x", None),
                ("l", Some(4)),
                ("element", None),
                ("m", Some(5)),
                ("key_value", None),
                ("key", None),
                ("value", None),
                ("p", Some(6)),
            ]
            .map(|(name, id)| (name.to_string(), id))
        );
        assert_eq!(columns.leaves, HashMap::from([(1, 0), (2, 1), (6, 6)]));
        assert_eq!(
            columns.groups,
            HashMap::from([(3, 2..3), (4, 3..4), (5, 4..6)])
        );
    }

    #[test]
    fn test_resolve_ids_by_name_mapping() {
        let arrow_schema = file_batch(FileIds::None, true).schema();
        let parquet_schema = ArrowSchemaConverter::new().convert(&arrow_schema).unwrap();

        let (file_schema, columns) = resolve_parquet_file(
            &arrow_schema,
            &parquet_schema,
            &table_schema(),
            Some(&table_name_mapping()),
        )
        .unwrap();

        assert_eq!(file_schema.id_source, FieldIdSource::NameMapping);
        assert_eq!(
            columns.leaves,
            HashMap::from([(2, 0), (1, 1), (8, 2), (9, 3), (10, 4), (11, 5), (6, 6)])
        );
        assert_eq!(columns.groups, HashMap::new());
    }

    #[rstest]
    #[case::list("optional group l (LIST) = 1 { repeated int32 array = 2; }")]
    #[case::struct_list(
        "optional group l (LIST) = 1 { repeated group array = 2 { optional int32 x = 3; } }"
    )]
    #[case::nested_in_map(
        "optional group m (MAP) = 5 { repeated group key_value {
            required int32 key = 6;
            optional group l (LIST) = 1 { repeated int32 array = 2; }
        } }"
    )]
    fn test_two_level_list_element_id_is_only_in_the_resolved_schema(#[case] column: &str) {
        let parquet_schema = parquet_schema(&format!("message schema {{ {column} }}"));
        let arrow_schema = Arc::new(parquet_to_arrow_schema(&parquet_schema, None).unwrap());

        let (file_schema, columns) =
            resolve_parquet_file(&arrow_schema, &parquet_schema, &table_schema(), None).unwrap();

        let element_ids = |schema: &ArrowSchemaRef| -> Vec<Option<i32>> {
            ids(schema.fields())
                .into_iter()
                .filter(|(name, _)| name == "array")
                .map(|(_, id)| id)
                .collect()
        };
        assert_eq!(element_ids(&file_schema.schema), [Some(2)]);
        assert_eq!(element_ids(&columns.reader_schema), [None]);
        assert_eq!(columns.reader_schema, arrow_schema);
    }

    #[test]
    fn test_name_mapping_of_repeated_field_outside_a_list() {
        let parquet_schema =
            parquet_schema("message schema { repeated int32 r; optional int32 after; }");
        let arrow_schema = Arc::new(parquet_to_arrow_schema(&parquet_schema, None).unwrap());
        let name_mapping = NameMapping::new(vec![
            mapped(1, "r", vec![mapped(2, "element", vec![])]),
            mapped(3, "after", vec![]),
        ]);

        let (_, columns) = resolve_parquet_file(
            &arrow_schema,
            &parquet_schema,
            &table_schema(),
            Some(&name_mapping),
        )
        .unwrap();

        assert_eq!(columns.leaves, HashMap::from([(2, 0), (3, 1)]));
    }

    #[rstest]
    #[case::partition_over_all(
        FieldIdSource::Embedded, None, Some(7), Some(42), FieldValue::Partition(&Datum::int(7))
    )]
    #[case::stored_in_a_file_with_ids(
        FieldIdSource::Embedded,
        Some(0),
        Some(7),
        Some(42),
        FieldValue::File(0)
    )]
    #[case::stored_in_a_name_mapped_file(
        FieldIdSource::NameMapping, Some(0), Some(7), Some(42), FieldValue::Partition(&Datum::int(7))
    )]
    #[case::stored_in_a_file_read_by_position(
        FieldIdSource::Position, Some(0), Some(7), Some(42), FieldValue::Partition(&Datum::int(7))
    )]
    #[case::stored_without_partition_value(
        FieldIdSource::NameMapping,
        Some(0),
        None,
        Some(42),
        FieldValue::File(0)
    )]
    #[case::initial_default(
        FieldIdSource::NameMapping, None, None, Some(42),
        FieldValue::InitialDefault(&Literal::int(42))
    )]
    #[case::null(FieldIdSource::Embedded, None, None, None, FieldValue::Null)]
    fn test_field_value(
        #[case] id_source: FieldIdSource,
        #[case] stored: Option<usize>,
        #[case] partition_value: Option<i32>,
        #[case] initial_default: Option<i32>,
        #[case] expected: FieldValue<'_, usize>,
    ) {
        let partition_value = partition_value.map(Datum::int);
        let initial_default = initial_default.map(Literal::int);
        assert_eq!(
            field_value(
                id_source,
                stored,
                partition_value.as_ref(),
                initial_default.as_ref()
            ),
            expected
        );
    }
}
