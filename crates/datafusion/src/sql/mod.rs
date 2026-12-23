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

//! Plans SQL so that a statement does all it says, or fails. DataFusion's planner ignores
//! some parts, such as `TABLESAMPLE`.

mod check;
mod parse;
mod partition_clause;

use datafusion::datasource::TableProvider;
use datafusion::error::Result;
use datafusion::execution::SessionState;
use datafusion::logical_expr::LogicalPlan;
use datafusion::sql::parser::Statement;
use datafusion::sql::planner::IdentNormalizer;
use datafusion::sql::sqlparser::ast::{
    AssignmentTarget, Ident, ObjectName, Statement as SqlStatement,
};

pub use self::check::check_statement;
pub use self::parse::{parse_statement, tokenize};
use self::partition_clause::PartitionClause;
use crate::table_provider::{IcebergTableProvider, prepare_row_changes};

/// Plans any statement that passes [`check_statement`], for
/// `SessionContext::execute_logical_plan`.
pub async fn create_logical_plan(state: &SessionState, sql: &str) -> Result<LogicalPlan> {
    statement_to_plan(state, parse_statement(state, sql)?).await
}

/// [`create_logical_plan`] for a parsed statement.
pub async fn statement_to_plan(
    state: &SessionState,
    statement: Statement,
) -> Result<LogicalPlan> {
    statement_to_plan_with(state, statement, |provider| {
        provider.downcast_ref::<IcebergTableProvider>().cloned()
    })
    .await
}

/// [`statement_to_plan`] for providers that wrap an [`IcebergTableProvider`]. A write with a
/// `PARTITION` clause goes to the table that `iceberg_table` returns, not to the wrapper.
pub async fn statement_to_plan_with(
    state: &SessionState,
    mut statement: Statement,
    iceberg_table: impl Fn(&dyn TableProvider) -> Option<IcebergTableProvider>,
) -> Result<LogicalPlan> {
    check_statement(state, &statement)?;
    let mut clause = None;
    if let Some(statement) = innermost(&mut statement) {
        normalize_assignments(statement, &ident_normalizer(state));
        clause = PartitionClause::take(state, statement, iceberg_table).await?;
    }
    let plan = state.statement_to_plan(statement).await;
    let plan = match clause {
        Some(clause) => {
            let plan = plan.map_err(|error| clause.explain_error(error))?;
            clause.apply(plan)?
        }
        None => plan?,
    };
    prepare_row_changes(state, plan)
}

fn ident_normalizer(state: &SessionState) -> IdentNormalizer {
    let options = &state.config().options().sql_parser;
    IdentNormalizer::new(options.enable_ident_normalization)
}

/// The statement in any number of `EXPLAIN`s and `PREPARE`s.
fn innermost(mut statement: &mut Statement) -> Option<&mut SqlStatement> {
    while let Statement::Explain(explain) = statement {
        statement = &mut explain.statement;
    }
    let Statement::Statement(statement) = statement else {
        return None;
    };
    let mut statement = statement.as_mut();
    while let SqlStatement::Explain {
        statement: inner, ..
    }
    | SqlStatement::Prepare {
        statement: inner, ..
    } = statement
    {
        statement = inner.as_mut();
    }
    Some(statement)
}

/// The planner doesn't normalize the columns in `SET`.
fn normalize_assignments(statement: &mut SqlStatement, names: &IdentNormalizer) {
    let SqlStatement::Update(update) = statement else {
        return;
    };
    for assignment in &mut update.assignments {
        if let AssignmentTarget::ColumnName(name) = &mut assignment.target
            && let Some(column) = name.0.last().and_then(|part| part.as_ident())
        {
            let column = names.normalize(column.clone());
            *name = ObjectName::from(vec![Ident::with_quote('"', column)]);
        }
    }
}
