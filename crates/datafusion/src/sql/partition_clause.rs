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

//! The `PARTITION` clause of `INSERT OVERWRITE`, which DataFusion refuses. The values it gives
//! become columns of the new rows, and the write replaces the rows that have them.

use std::sync::Arc;

use async_trait::async_trait;
use datafusion::arrow::datatypes::{DataType, SchemaRef, TimeUnit};
use datafusion::catalog::Session;
use datafusion::common::tree_node::{Transformed, TreeNode, TreeNodeRecursion};
use datafusion::common::{
    DataFusionError, ScalarValue, internal_datafusion_err, internal_err, not_impl_err,
    plan_datafusion_err, plan_err,
};
use datafusion::datasource::{TableProvider, TableType, provider_as_source};
use datafusion::error::Result;
use datafusion::execution::SessionState;
use datafusion::logical_expr::dml::InsertOp;
use datafusion::logical_expr::{Expr, LogicalPlan, Projection, WriteOp, lit};
use datafusion::physical_plan::ExecutionPlan;
use datafusion::sql::planner::object_name_to_table_reference;
use datafusion::sql::sqlparser::ast::{
    BinaryOperator, DataType as SqlType, Expr as SqlExpr, Ident, Insert, ObjectName,
    Statement as SqlStatement, TableObject, TypedString, UnaryOperator, Value,
};

use super::ident_normalizer;
use crate::IcebergTableProvider;
use crate::write::overwrite::{PartitionValues, partition_column};

/// A clause that was taken off its statement.
pub(super) struct PartitionClause {
    table: IcebergTableProvider,
    values: Vec<(String, ScalarValue)>,
    /// The columns the query has to return, if the statement doesn't list them.
    unlisted: Option<Vec<String>>,
}

impl PartitionClause {
    /// Takes the clause off `statement`, and lists the columns that the query fills instead.
    pub(super) async fn take(
        state: &SessionState,
        statement: &mut SqlStatement,
        iceberg_table: impl Fn(&dyn TableProvider) -> Option<IcebergTableProvider>,
    ) -> Result<Option<Self>> {
        let SqlStatement::Insert(insert) = statement else {
            return Ok(None);
        };
        let Some(clause) = insert.partitioned.take() else {
            return Ok(None);
        };
        if !insert.overwrite {
            return not_impl_err!(
                "PARTITION only works with INSERT OVERWRITE. In an INSERT INTO, let the \
                 query return those columns"
            );
        }
        let provider = target(state, insert).await?;
        let Some(table) = iceberg_table(provider.as_ref()) else {
            return not_impl_err!("PARTITION only works with Iceberg tables");
        };
        let (metadata, _) = table.resolve().await?;
        let schema = table.schema();
        let names = ident_normalizer(state);
        let mut seen: Vec<String> = vec![];
        let mut values = vec![];
        for expr in &clause {
            let (name, value) = column_and_value(expr)?;
            let name = names.normalize(name.clone());
            partition_column(&metadata, &name)?;
            if seen.contains(&name) {
                return plan_err!("PARTITION has {name} twice. Write it once");
            }
            if let Some(value) = value {
                let field = schema.field_with_name(&name)?;
                values.push((name.clone(), constant(value, &name, field.data_type())?));
            }
            seen.push(name);
        }
        PartitionValues::try_new(&metadata, &values)?;

        let has_value = |name: &str| values.iter().any(|(column, _)| column == name);
        for column in &insert.columns {
            if let [part] = column.0.as_slice()
                && let Some(column) = part.as_ident()
                && let name = names.normalize(column.clone())
                && has_value(&name)
            {
                return plan_err!(
                    "PARTITION already gives {name} its value. Leave {name} out of the \
                     column list"
                );
            }
        }
        let mut unlisted = None;
        if insert.columns.is_empty() && !values.is_empty() {
            let columns = schema.fields().iter().map(|field| field.name().clone());
            let columns: Vec<_> = columns.filter(|name| !has_value(name)).collect();
            if columns.is_empty() {
                return plan_err!(
                    "PARTITION gives every column a value. Leave one to the query"
                );
            }
            insert.columns = columns
                .iter()
                .map(|name| ObjectName::from(vec![Ident::with_quote('"', name)]))
                .collect();
            unlisted = Some(columns);
        }
        Ok(Some(Self {
            table,
            values,
            unlisted,
        }))
    }

    /// Says which columns the query has to return if it returned another number of them.
    pub(super) fn explain_error(&self, error: DataFusionError) -> DataFusionError {
        match &self.unlisted {
            Some(columns) if error.message().contains("Column count doesn't match") => {
                let given: Vec<&str> =
                    self.values.iter().map(|(name, _)| name.as_str()).collect();
                plan_datafusion_err!(
                    "The query must return {}, in this order. PARTITION gives the value of {}",
                    columns.join(", "),
                    given.join(", ")
                )
            }
            _ => error,
        }
    }

    /// Adds the clause to `plan`, which was planned without it.
    pub(super) fn apply(self, plan: LogicalPlan) -> Result<LogicalPlan> {
        if self.values.is_empty() {
            return Ok(plan);
        }
        let schema = self.table.schema();
        let values = self.values;
        let target = provider_as_source(Arc::new(PartitionOverwrite {
            table: self.table,
            values: values.clone(),
        }));
        let plan = plan.transform_down(|plan| {
            let LogicalPlan::Dml(mut dml) = plan else {
                return Ok(Transformed::no(plan));
            };
            let LogicalPlan::Projection(new_rows) = dml.input.as_ref() else {
                return internal_err!("An INSERT must project the columns of its table");
            };
            let is_overwrite = dml.op == WriteOp::Insert(InsertOp::Overwrite);
            let projected = new_rows.schema.fields().iter().map(|field| field.name());
            if !is_overwrite
                || !projected.eq(schema.fields().iter().map(|field| field.name()))
            {
                return internal_err!("PARTITION was applied to another statement");
            }
            let mut columns = new_rows.expr.clone();
            for (name, value) in &values {
                columns[schema.index_of(name)?] = lit(value.clone()).alias(name);
            }
            let new_rows = Projection::try_new(columns, Arc::clone(&new_rows.input))?;
            dml.input = Arc::new(LogicalPlan::Projection(new_rows));
            dml.target = Arc::clone(&target);
            Ok(Transformed::new(
                LogicalPlan::Dml(dml),
                true,
                TreeNodeRecursion::Stop,
            ))
        })?;
        if !plan.transformed {
            return internal_err!("PARTITION was lost while the statement was planned");
        }
        Ok(plan.data)
    }
}

async fn target(state: &SessionState, insert: &Insert) -> Result<Arc<dyn TableProvider>> {
    let TableObject::TableName(name) = &insert.table else {
        return not_impl_err!("PARTITION only works with a table, not {}", insert.table);
    };
    let normalize = state
        .config()
        .options()
        .sql_parser
        .enable_ident_normalization;
    let table = object_name_to_table_reference(name.clone(), normalize)?;
    let schema = state.schema_for_ref(table.clone())?;
    let provider = schema.table(table.table()).await?;
    provider.ok_or_else(|| plan_datafusion_err!("table '{table}' not found"))
}

fn column_and_value(expr: &SqlExpr) -> Result<(&Ident, Option<&SqlExpr>)> {
    match expr {
        SqlExpr::Identifier(column) => return Ok((column, None)),
        SqlExpr::BinaryOp {
            left,
            op: BinaryOperator::Eq,
            right,
        } => {
            if let SqlExpr::Identifier(column) = left.as_ref() {
                return Ok((column, Some(right)));
            }
        }
        _ => {}
    }
    plan_err!(
        "PARTITION can't have {expr}. Write a column, or a column and its value, and separate \
         them with commas, as in PARTITION (a = 1, b)"
    )
}

/// The exact value of `expr` in the type of `column`.
fn constant(expr: &SqlExpr, column: &str, data_type: &DataType) -> Result<ScalarValue> {
    use DataType::{Boolean, Date32, Decimal128, Int32, Int64, Timestamp, Utf8};

    let value = Constant::parse(expr);
    if let Some(Constant::Null) = value {
        return ScalarValue::try_from(data_type);
    }
    let needs = match data_type {
        Boolean => "TRUE or FALSE",
        Int32 | Int64 => "a whole number in the column's range",
        Decimal128(..) => "a number that the column can hold without rounding",
        Date32 => "a date such as '2026-12-23'",
        Timestamp(..) => "a timestamp such as '2026-12-23 10:30:00'",
        Utf8 => "text in single quotes",
        _ => {
            return not_impl_err!(
                "PARTITION can't have a value for {column}, as it is of type {data_type}. \
                 Leave out the value, and use the dynamic overwrite mode"
            );
        }
    };
    let value = match (value, data_type) {
        (Some(Constant::Boolean(value)), Boolean) => {
            Some(ScalarValue::Boolean(Some(value)))
        }
        (Some(Constant::Number(text)), Utf8) => {
            text.parse::<i64>().ok().map(|n| n.to_string().into())
        }
        (Some(Constant::Number(text)), Int32 | Int64 | Decimal128(..))
        | (Some(Constant::Date(text)), Date32)
        | (Some(Constant::Timestamp(text)), Timestamp(..))
        | (Some(Constant::Text(text)), _) => exact(text, data_type),
        (Some(Constant::Date(text)), Timestamp(..)) => {
            exact(text, &Date32).and_then(|date| date.cast_to(data_type).ok())
        }
        _ => None,
    };
    value.ok_or_else(|| {
        plan_datafusion_err!(
            "PARTITION can't have {column} = {expr}. The value must be {needs}, or NULL"
        )
    })
}

/// The value that `text` stands for, unless a cast to `data_type` would change it.
fn exact(text: String, data_type: &DataType) -> Option<ScalarValue> {
    let fraction = text.split_once('.').map_or("", |(_, fraction)| fraction);
    match data_type {
        DataType::Int32 | DataType::Int64 => {
            let number = ScalarValue::Int64(Some(text.parse().ok()?));
            return number.cast_to(data_type).ok();
        }
        DataType::Decimal128(_, scale) => {
            let is_plain = text
                .bytes()
                .all(|byte| byte.is_ascii_digit() || b"+-.".contains(&byte));
            let digits = fraction.trim_end_matches('0').len();
            let has_digits = text.bytes().any(|byte| byte.is_ascii_digit());
            if !is_plain || !has_digits || digits > usize::try_from(*scale).ok()? {
                return None;
            }
        }
        DataType::Timestamp(unit, zone) => {
            let digits = fraction.bytes().take_while(u8::is_ascii_digit).count();
            let precision = match unit {
                TimeUnit::Microsecond => 6,
                TimeUnit::Nanosecond => 9,
                _ => return None,
            };
            let is_local = text
                .bytes()
                .all(|byte| byte.is_ascii_digit() || b"-:. T".contains(&byte));
            let has_offset = !is_local || text.bytes().skip(10).any(|byte| byte == b'-');
            let is_leap_second = text.get(17..19) == Some("60");
            if digits > precision || is_leap_second || (zone.is_none() && has_offset) {
                return None;
            }
        }
        _ => {}
    }
    let value = ScalarValue::from(text.as_str()).cast_to(data_type).ok()?;
    if matches!(data_type, DataType::Boolean | DataType::Date32) {
        let round_trip = value.cast_to(&DataType::Utf8).ok()?;
        if !round_trip.try_as_str()??.eq_ignore_ascii_case(&text) {
            return None;
        }
    }
    Some(value)
}

enum Constant {
    Null,
    Boolean(bool),
    Number(String),
    Text(String),
    Date(String),
    Timestamp(String),
}

impl Constant {
    fn parse(expr: &SqlExpr) -> Option<Self> {
        match expr {
            SqlExpr::Value(value) => match &value.value {
                Value::Null => Some(Self::Null),
                Value::Boolean(value) => Some(Self::Boolean(*value)),
                Value::Number(number, _) => Some(Self::Number(number.clone())),
                Value::SingleQuotedString(text) => Some(Self::Text(text.clone())),
                _ => None,
            },
            SqlExpr::UnaryOp { op, expr } => match (op, Self::parse(expr)?) {
                (UnaryOperator::Minus, Self::Number(number))
                    if !number.starts_with('-') =>
                {
                    Some(Self::Number(format!("-{number}")))
                }
                _ => None,
            },
            SqlExpr::TypedString(TypedString {
                data_type, value, ..
            }) => {
                let Value::SingleQuotedString(text) = &value.value else {
                    return None;
                };
                match data_type {
                    SqlType::Date => Some(Self::Date(text.clone())),
                    SqlType::Timestamp(None, _) => Some(Self::Timestamp(text.clone())),
                    _ => None,
                }
            }
            _ => None,
        }
    }
}

/// The target of an `INSERT OVERWRITE` with values in its `PARTITION` clause, which the
/// planner has no other place for.
#[derive(Debug)]
struct PartitionOverwrite {
    table: IcebergTableProvider,
    values: Vec<(String, ScalarValue)>,
}

#[async_trait]
impl TableProvider for PartitionOverwrite {
    fn schema(&self) -> SchemaRef {
        self.table.schema()
    }

    fn table_type(&self) -> TableType {
        self.table.table_type()
    }

    async fn scan(
        &self,
        state: &dyn Session,
        projection: Option<&[usize]>,
        filters: &[Expr],
        limit: Option<usize>,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        self.table.scan(state, projection, filters, limit).await
    }

    async fn insert_into(
        &self,
        state: &dyn Session,
        input: Arc<dyn ExecutionPlan>,
        insert_op: InsertOp,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        if insert_op != InsertOp::Overwrite {
            return Err(internal_datafusion_err!(
                "PARTITION was applied to {insert_op}"
            ));
        }
        self.table
            .insert(state, input, insert_op, &self.values)
            .await
    }
}
