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

//! Plans SQL so that `UPDATE` and `DELETE` on Iceberg tables do all they say, or fail.
//!
//! DataFusion's own planner ignores parts of these statements, such as `TABLESAMPLE`, and
//! then changes every row. Only statements planned here run.

use std::collections::HashSet;

use datafusion::common::{not_impl_err, plan_err};
use datafusion::error::Result;
use datafusion::execution::SessionState;
use datafusion::logical_expr::LogicalPlan;
use datafusion::sql::parser::Statement;
use datafusion::sql::planner::IdentNormalizer;
use datafusion::sql::sqlparser::ast::{
    Assignment, AssignmentTarget, Delete, FromTable, Ident, ObjectName, ObjectNamePart,
    Statement as SqlStatement, TableAlias, TableFactor, TableWithJoins, Update,
};

use crate::table_provider::prepare_row_changes;

/// [`SessionState::create_logical_plan`], also for `UPDATE` and `DELETE` on Iceberg tables.
///
/// Run the plan with `SessionContext::execute_logical_plan`.
pub async fn create_logical_plan(state: &SessionState, sql: &str) -> Result<LogicalPlan> {
    let dialect = state.config().options().sql_parser.dialect;
    let statement = state.sql_to_statement(sql, &dialect)?;
    statement_to_plan(state, statement).await
}

/// [`SessionState::statement_to_plan`], also for `UPDATE` and `DELETE` on Iceberg tables.
pub async fn statement_to_plan(
    state: &SessionState,
    mut statement: Statement,
) -> Result<LogicalPlan> {
    let normalize = state
        .config()
        .options()
        .sql_parser
        .enable_ident_normalization;
    let names = IdentNormalizer::new(normalize);
    let is_checked = check_statement(&mut statement, &names)?;
    let plan = state.statement_to_plan(statement).await?;
    if is_checked {
        prepare_row_changes(state, plan)
    } else {
        Ok(plan)
    }
}

/// Whether `statement` is an `UPDATE` or `DELETE`, or an `EXPLAIN` of one. Fails if the
/// planner would ignore a part of it, and reduces `SET` targets to the column names.
fn check_statement(statement: &mut Statement, names: &IdentNormalizer) -> Result<bool> {
    match statement {
        Statement::Explain(explain) => check_statement(&mut explain.statement, names),
        Statement::Statement(statement) => match statement.as_mut() {
            SqlStatement::Update(update) => check_update(update, names).map(|()| true),
            SqlStatement::Delete(delete) => check_delete(delete).map(|()| true),
            _ => Ok(false),
        },
        _ => Ok(false),
    }
}

fn check_delete(delete: &Delete) -> Result<()> {
    let Delete {
        delete_token: _,
        optimizer_hints,
        tables,
        from,
        using,
        selection: _,
        returning,
        output,
        order_by,
        limit,
    } = delete;
    refuse(
        "DELETE",
        &[
            ("optimizer hints", !optimizer_hints.is_empty()),
            ("a table list", !tables.is_empty()),
            ("USING", using.is_some()),
            ("RETURNING", returning.is_some()),
            ("OUTPUT", output.is_some()),
            ("ORDER BY", !order_by.is_empty()),
            ("LIMIT", limit.is_some()),
        ],
    )?;
    let (FromTable::WithFromKeyword(from) | FromTable::WithoutKeyword(from)) = from;
    let [table] = from.as_slice() else {
        return not_impl_err!("DELETE doesn't support several tables");
    };
    let (_, alias) = check_target("DELETE", table)?;
    // The planner drops the alias, and may then resolve `alias.a` to field `a` of a struct.
    refuse(
        "DELETE",
        &[("a table alias, use the table's name", alias.is_some())],
    )
}

fn check_update(update: &mut Update, names: &IdentNormalizer) -> Result<()> {
    let Update {
        update_token: _,
        optimizer_hints,
        table,
        assignments,
        from,
        selection: _,
        returning,
        output,
        or,
        order_by,
        limit,
    } = update;
    refuse(
        "UPDATE",
        &[
            ("optimizer hints", !optimizer_hints.is_empty()),
            ("FROM", from.is_some()),
            ("RETURNING", returning.is_some()),
            ("OUTPUT", output.is_some()),
            ("OR", or.is_some()),
            ("ORDER BY", !order_by.is_empty()),
            ("LIMIT", limit.is_some()),
        ],
    )?;
    let (table, alias) = check_target("UPDATE", table)?;
    let qualifier = match alias {
        Some(alias) => vec![names.normalize(alias.clone())],
        None => normalize_name(table, names)?,
    };
    let mut assigned = HashSet::new();
    for Assignment { target, value: _ } in assignments {
        let AssignmentTarget::ColumnName(name) = target else {
            return not_impl_err!("UPDATE doesn't support SET with a list of columns");
        };
        let mut parts = normalize_name(name, names)?;
        let Some(column) = parts.pop() else {
            return plan_err!("UPDATE has a SET without a column");
        };
        if !qualifier.ends_with(&parts) {
            return not_impl_err!(
                "UPDATE can't SET {name}: it names neither a column of the table nor one \
                 qualified with the table's name or alias. Set a whole struct column \
                 instead of its field"
            );
        }
        if !assigned.insert(column.clone()) {
            return plan_err!("UPDATE sets column {column} more than once");
        }
        *name = ObjectName::from(vec![Ident::with_quote('"', column)]);
    }
    Ok(())
}

/// The name and alias of a target that is a plain table.
fn check_target<'a>(
    statement: &str,
    target: &'a TableWithJoins,
) -> Result<(&'a ObjectName, Option<&'a Ident>)> {
    let TableWithJoins { relation, joins } = target;
    refuse(statement, &[("joins", !joins.is_empty())])?;
    let TableFactor::Table {
        name,
        alias,
        args,
        with_hints,
        version,
        with_ordinality,
        partitions,
        json_path,
        sample,
        index_hints,
    } = relation
    else {
        return not_impl_err!("{statement} only supports a table as its target");
    };
    refuse(
        statement,
        &[
            ("arguments after the table's name", args.is_some()),
            ("WITH hints", !with_hints.is_empty()),
            ("a table version", version.is_some()),
            ("WITH ORDINALITY", *with_ordinality),
            ("PARTITION", !partitions.is_empty()),
            ("a path into the table", json_path.is_some()),
            ("TABLESAMPLE", sample.is_some()),
            ("index hints", !index_hints.is_empty()),
        ],
    )?;
    let Some(alias) = alias else {
        return Ok((name, None));
    };
    let TableAlias {
        explicit: _,
        name: alias,
        columns,
        at,
    } = alias;
    refuse(
        statement,
        &[
            ("column names in the table's alias", !columns.is_empty()),
            ("AT in the table's alias", at.is_some()),
        ],
    )?;
    Ok((name, Some(alias)))
}

fn refuse(statement: &str, clauses: &[(&str, bool)]) -> Result<()> {
    match clauses.iter().find(|(_, is_present)| *is_present) {
        Some((clause, _)) => not_impl_err!("{statement} doesn't support {clause}"),
        None => Ok(()),
    }
}

fn normalize_name(name: &ObjectName, names: &IdentNormalizer) -> Result<Vec<String>> {
    let parts = name.0.iter().map(|part| match part {
        ObjectNamePart::Identifier(ident) => Ok(names.normalize(ident.clone())),
        ObjectNamePart::Function(_) => not_impl_err!("{name} isn't a plain name"),
    });
    parts.collect()
}
