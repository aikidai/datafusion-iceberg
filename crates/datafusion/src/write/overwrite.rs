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

//! Which rows an overwrite replaces, and which data files hold only those.

use std::collections::HashMap;
use std::fmt::{Display, Formatter};

use datafusion::arrow::datatypes::DataType;
use datafusion::common::{ScalarValue, plan_err};
use datafusion::error::Result;
use iceberg::arrow::arrow_primitive_to_literal;
use iceberg::spec::{
    DataFile, Datum, Literal, NestedFieldRef, PrimitiveLiteral, PrimitiveType,
    TableMetadata, Transform,
};
use iceberg::table::Table;

use crate::to_datafusion_error;

/// Which rows an overwrite replaces.
#[derive(Clone, Debug)]
pub enum Overwrite {
    /// The rows with these values, or every row if there are none.
    Static(PartitionValues),
    /// The partitions that receive rows. An overwrite without rows changes nothing.
    Dynamic,
}

impl Display for Overwrite {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Static(values) => write!(f, "overwrite=static, replaces=[{values}]"),
            Self::Dynamic => {
                write!(
                    f,
                    "overwrite=dynamic, replaces=[partitions that receive rows]"
                )
            }
        }
    }
}

/// Values of columns that a table is partitioned by as they are, as in
/// `PARTITION (region = 'fi')`.
#[derive(Clone, Debug, Default)]
pub struct PartitionValues(Vec<PartitionValue>);

#[derive(Clone, Debug)]
struct PartitionValue {
    column: NestedFieldRef,
    value: ScalarValue,
    literal: Option<PrimitiveLiteral>,
}

/// How many rows of a data file match.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum MatchingRows {
    All,
    None,
    /// Perhaps only some.
    Unknown,
}

impl PartitionValues {
    /// Fails unless `table` is partitioned by every column in `values` as it is, and the
    /// value has the column's Arrow type.
    pub fn try_new(table: &Table, values: &[(String, ScalarValue)]) -> Result<Self> {
        let mut checked: Vec<PartitionValue> = vec![];
        for (name, value) in values {
            let column = partition_column(table, name)?;
            if checked.iter().any(|other| other.column.id == column.id) {
                return plan_err!("PARTITION has {name} twice. Write it once");
            }
            if value.is_null() && column.required {
                return plan_err!(
                    "{name} is never NULL in this table, so PARTITION can't have \
                     {name} = NULL"
                );
            }
            checked.push(PartitionValue {
                column: column.clone(),
                value: value.clone(),
                literal: to_literal(value, column)?,
            });
        }
        Ok(Self(checked))
    }

    /// Whether these are no values, which every row matches.
    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    pub(crate) fn matching_rows(
        &self,
        file: &DataFile,
        metadata: &TableMetadata,
    ) -> MatchingRows {
        let mut rows = MatchingRows::All;
        for value in &self.0 {
            match value.matching_rows(file, metadata) {
                MatchingRows::All => {}
                MatchingRows::None => return MatchingRows::None,
                MatchingRows::Unknown => rows = MatchingRows::Unknown,
            }
        }
        rows
    }
}

impl Display for PartitionValues {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        if self.is_empty() {
            return f.write_str("all rows");
        }
        for (index, PartitionValue { column, value, .. }) in self.0.iter().enumerate() {
            if index > 0 {
                f.write_str(" AND ")?;
            }
            let text = value.cast_to(&DataType::Utf8);
            let text = text.map_err(|_| std::fmt::Error)?;
            let name = &column.name;
            match text.try_as_str().flatten() {
                None => write!(f, "{name} IS NULL")?,
                Some(text)
                    if value.data_type().is_numeric()
                        || value.data_type() == DataType::Boolean =>
                {
                    write!(f, "{name} = {text}")?;
                }
                Some(text) => write!(f, "{name} = '{}'", text.replace('\'', "''"))?,
            }
        }
        Ok(())
    }
}

impl PartitionValue {
    fn matching_rows(&self, file: &DataFile, metadata: &TableMetadata) -> MatchingRows {
        let index = metadata
            .partition_spec_by_id(file.partition_spec_id())
            .and_then(|spec| {
                spec.fields().iter().position(|field| {
                    field.source_id == self.column.id
                        && field.transform == Transform::Identity
                })
            });
        let Some(value) = index.and_then(|index| file.partition().fields().get(index))
        else {
            return self.matching_rows_by_statistics(file);
        };
        match (value, &self.literal) {
            (None, None) => MatchingRows::All,
            (None, Some(_)) | (Some(_), None) => MatchingRows::None,
            (Some(Literal::Primitive(value)), Some(wanted)) => {
                match self.promote(value) {
                    Some(value) if value == *wanted => MatchingRows::All,
                    Some(_) => MatchingRows::None,
                    None => MatchingRows::Unknown,
                }
            }
            (Some(_), Some(_)) => MatchingRows::Unknown,
        }
    }

    fn matching_rows_by_statistics(&self, file: &DataFile) -> MatchingRows {
        let id = self.column.id;
        let nulls = file.null_value_counts().get(&id).copied();
        let has_only_nulls = nulls == Some(file.record_count());
        let has_no_nulls = nulls == Some(0);
        let Some(wanted) = &self.literal else {
            return match (has_only_nulls, has_no_nulls) {
                (true, _) => MatchingRows::All,
                (_, true) => MatchingRows::None,
                _ => MatchingRows::Unknown,
            };
        };
        let bound = |bounds: &HashMap<i32, Datum>| {
            bounds
                .get(&id)
                .and_then(|bound| self.promote(bound.literal()))
        };
        let lower = bound(file.lower_bounds());
        let upper = bound(file.upper_bounds());
        if has_only_nulls
            || lower.as_ref().is_some_and(|lower| wanted < lower)
            || upper.as_ref().is_some_and(|upper| wanted > upper)
        {
            MatchingRows::None
        } else if has_no_nulls
            && lower.as_ref() == Some(wanted)
            && upper.as_ref() == Some(wanted)
        {
            MatchingRows::All
        } else {
            MatchingRows::Unknown
        }
    }

    fn promote(&self, value: &PrimitiveLiteral) -> Option<PrimitiveLiteral> {
        promote(value, self.column.field_type.as_primitive_type()?)
    }
}

/// `value`, from metadata that may be older than a column's `current` type, in that type.
/// `None` if it can't be compared with values of that type.
pub(crate) fn promote(
    value: &PrimitiveLiteral,
    current: &PrimitiveType,
) -> Option<PrimitiveLiteral> {
    match (value, current) {
        (PrimitiveLiteral::Int(value), PrimitiveType::Long) => {
            Some(PrimitiveLiteral::Long(i64::from(*value)))
        }
        (PrimitiveLiteral::Float(value), PrimitiveType::Double) => {
            Some(PrimitiveLiteral::Double(f64::from(value.0).into()))
        }
        (value, current) if current.compatible(value) => Some(value.clone()),
        _ => None,
    }
}

fn to_literal(
    value: &ScalarValue,
    column: &NestedFieldRef,
) -> Result<Option<PrimitiveLiteral>> {
    let literals = arrow_primitive_to_literal(&value.to_array()?, &column.field_type)
        .map_err(to_datafusion_error)?;
    match literals.as_slice() {
        [None] if value.is_null() => Ok(None),
        [Some(Literal::Primitive(literal))] if !value.is_null() => {
            Ok(Some(literal.clone()))
        }
        _ => plan_err!("{value} isn't a value of {}", column.name),
    }
}

/// The column `name` of `table`. Fails, and says what to write instead, unless `table` is
/// partitioned by it as it is.
pub(crate) fn partition_column<'a>(
    table: &'a Table,
    name: &str,
) -> Result<&'a NestedFieldRef> {
    let metadata = table.metadata();
    let columns = metadata.current_schema().as_struct().fields();
    let partition_fields = metadata.default_partition_spec().fields();
    let accepted: Vec<&str> = partition_fields
        .iter()
        .filter(|field| field.transform == Transform::Identity)
        .filter_map(|field| {
            let column = columns.iter().find(|column| column.id == field.source_id);
            column.map(|column| column.name.as_str())
        })
        .collect();
    let accepted = if accepted.is_empty() {
        "This table has no column that PARTITION can take. Use DELETE and INSERT INTO to \
         replace some of its rows"
            .to_string()
    } else {
        format!("PARTITION can take {}", accepted.join(", "))
    };
    let table = table.identifier();
    let Some(column) = columns.iter().find(|column| column.name == name) else {
        return plan_err!("Table {table} has no column {name}. {accepted}");
    };
    let mut transforms = partition_fields
        .iter()
        .filter(|field| field.source_id == column.id)
        .map(|field| field.transform)
        .filter(|transform| *transform != Transform::Void)
        .peekable();
    let Some(first) = transforms.peek().copied() else {
        return plan_err!("Table {table} isn't partitioned by {name}. {accepted}");
    };
    if transforms.any(|transform| transform == Transform::Identity) {
        return Ok(column);
    }
    plan_err!(
        "Table {table} is partitioned by {first}({name}), not by {name} as it is, so \
         PARTITION can't take {name}. Leave it out. To replace only the partitions that \
         receive rows, use the dynamic overwrite mode"
    )
}
