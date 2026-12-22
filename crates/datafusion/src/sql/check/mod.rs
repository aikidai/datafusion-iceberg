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

//! Destructure sqlparser's structs without `..`, so that a new field breaks the build. Bind
//! a field to `_` only if the planner honors or refuses it, or it can't change the result.

mod expr;
mod query;

use std::collections::HashSet;

use datafusion::common::format::ExplainStatementOptions;
use datafusion::common::{not_impl_err, plan_err};
use datafusion::error::Result;
use datafusion::execution::SessionState;
use datafusion::sql::parser::{
    CopyToSource, CopyToStatement, CreateExternalTable, ExplainStatement, Statement,
};
use datafusion::sql::planner::IdentNormalizer;
use datafusion::sql::sqlparser::ast::{
    Assignment, AssignmentTarget, CheckConstraint, ColumnDef, ColumnOption,
    ColumnOptionDef, CreateFunction, CreateFunctionBody, CreateIndex, CreateTable,
    CreateView, Delete, DescribeAlias, DropFunction, FromTable, FunctionDesc,
    FunctionReturnType, IndexColumn, Insert, Merge, MergeAction, MergeClause,
    MergeInsertExpr, MergeInsertKind, MergeUpdateExpr, MergeUpdateKind,
    NullsDistinctOption, ObjectName, ObjectNamePart, ObjectType, OperateFunctionArg,
    PrimaryKeyConstraint, Query, SchemaName, Statement as SqlStatement, TableAlias,
    TableConstraint, TableFactor, TableWithJoins, UniqueConstraint, Update,
    ViewColumnDef,
};

use super::ident_normalizer;

/// Fails if DataFusion's planner would ignore a part of `statement`, or misread it.
/// Also refuses `EXPLAIN ANALYZE` of `MERGE`, `UPDATE` and `DELETE`, which runs them.
///
/// What the planner refuses itself passes. `state` has the functions the statement can call.
pub fn check_statement(state: &SessionState, statement: &Statement) -> Result<()> {
    let checker = Checker {
        state,
        names: ident_normalizer(state),
    };
    checker.statement(statement)
}

struct Checker<'a> {
    state: &'a SessionState,
    names: IdentNormalizer,
}

#[derive(Clone, Copy, Default)]
struct Scope<'a> {
    ctes: Option<&'a Names<'a>>,
    params: Option<&'a Names<'a>>,
    /// The planner forgets `ctes` and `params` inside an array.
    array_depth: usize,
    is_statement: bool,
    resolves_windows: bool,
    is_new_value: bool,
}

struct Names<'a> {
    names: Vec<String>,
    array_depth: usize,
    outer: Option<&'a Names<'a>>,
}

impl Scope<'_> {
    fn nested(self) -> Self {
        Self {
            is_statement: false,
            resolves_windows: false,
            is_new_value: false,
            ..self
        }
    }

    fn forgets(&self, mut names: Option<&Names>, name: &str) -> bool {
        while let Some(scope) = names {
            if scope.names.iter().any(|other| other == name) {
                return scope.array_depth < self.array_depth;
            }
            names = scope.outer;
        }
        false
    }
}

fn refuse(parts: &[(&str, bool)]) -> Result<()> {
    match parts.iter().find(|(_, is_present)| *is_present) {
        Some((part, _)) => {
            not_impl_err!("DataFusion would ignore a part of this statement: {part}")
        }
        None => Ok(()),
    }
}

impl Checker<'_> {
    fn statement(&self, statement: &Statement) -> Result<()> {
        match statement {
            Statement::Statement(statement) => self.sql_statement(statement),
            Statement::Explain(ExplainStatement { options, statement }) => {
                let ExplainStatementOptions {
                    analyze,
                    verbose: _,
                    format: _,
                    analyze_level: _,
                    analyze_categories: _,
                    show_statistics: _,
                } = options;
                if let Statement::Statement(statement) = statement.as_ref() {
                    check_explain(*analyze, statement)?;
                }
                self.statement(statement)
            }
            Statement::CopyTo(CopyToStatement {
                source,
                target: _,
                partitioned_by: _,
                stored_as,
                options: _,
            }) => {
                if let Some(format) = stored_as
                    && self.state.get_file_format_factory(format).is_none()
                {
                    return plan_err!("Unknown file format in STORED AS: {format}");
                }
                match source {
                    CopyToSource::Relation(_) => Ok(()),
                    CopyToSource::Query(query) => self.query(query, Scope::default()),
                }
            }
            Statement::CreateExternalTable(CreateExternalTable {
                name: _,
                columns,
                file_type: _,
                locations: _,
                table_partition_cols: _,
                order_exprs,
                if_not_exists: _,
                or_replace: _,
                temporary: _,
                unbounded: _,
                options: _,
                constraints,
            }) => {
                self.columns(columns)?;
                constraints.iter().try_for_each(check_constraint)?;
                for exprs in order_exprs {
                    self.order_by(exprs, Scope::default())?;
                }
                Ok(())
            }
            Statement::CreateExternalCatalog(_) | Statement::Reset(_) => Ok(()),
        }
    }

    fn sql_statement(&self, statement: &SqlStatement) -> Result<()> {
        match statement {
            SqlStatement::Query(query) => self.query(
                query,
                Scope {
                    is_statement: true,
                    ..Scope::default()
                },
            ),
            SqlStatement::Insert(insert) => self.insert(insert),
            SqlStatement::Update(update) => self.update(update),
            SqlStatement::Delete(delete) => self.delete(delete),
            SqlStatement::Merge(merge) => self.merge(merge),
            SqlStatement::Explain {
                describe_alias,
                analyze,
                verbose,
                query_plan,
                estimate,
                statement,
                format,
                options,
            } => {
                let is_describe = *describe_alias != DescribeAlias::Explain;
                refuse(&[
                    (
                        "options of DESCRIBE",
                        is_describe && (*analyze || *verbose || format.is_some()),
                    ),
                    ("EXPLAIN QUERY PLAN", *query_plan),
                    ("EXPLAIN ESTIMATE", *estimate),
                    ("options of EXPLAIN", options.is_some()),
                ])?;
                check_explain(*analyze, statement)?;
                self.sql_statement(statement)
            }
            SqlStatement::ExplainTable {
                describe_alias: _,
                hive_format,
                has_table_keyword: _,
                table_name: _,
            } => refuse(&[("EXTENDED and FORMATTED", hive_format.is_some())]),
            SqlStatement::Prepare {
                name: _,
                data_types,
                statement,
            } => {
                for data_type in data_types {
                    self.data_type(data_type)?;
                }
                self.sql_statement(statement)
            }
            SqlStatement::Execute {
                name: _,
                parameters,
                has_parentheses: _,
                immediate: _,
                into: _,
                using: _,
                output: _,
                default: _,
            } => self.exprs(parameters, Scope::default()),
            SqlStatement::CreateTable(table) => self.create_table(table),
            SqlStatement::CreateView(view) => self.create_view(view),
            SqlStatement::CreateFunction(function) => self.create_function(function),
            SqlStatement::CreateIndex(index) => self.create_index(index),
            SqlStatement::CreateSchema {
                schema_name,
                or_replace,
                if_not_exists: _,
                with,
                options,
                default_collate_spec,
                clone,
            } => refuse(&[
                (
                    "AUTHORIZATION",
                    !matches!(schema_name, SchemaName::Simple(_)),
                ),
                ("OR REPLACE", *or_replace),
                (
                    "options of a schema",
                    with.is_some() || options.is_some() || default_collate_spec.is_some(),
                ),
                ("CLONE", clone.is_some()),
            ]),
            SqlStatement::CreateDatabase {
                db_name: _,
                if_not_exists: _,
                location,
                managed_location,
                or_replace,
                transient,
                clone,
                data_retention_time_in_days,
                max_data_extension_time_in_days,
                external_volume,
                catalog,
                replace_invalid_characters,
                default_ddl_collation,
                storage_serialization_policy,
                comment,
                default_charset,
                default_collation,
                catalog_sync,
                catalog_sync_namespace_mode,
                catalog_sync_namespace_flatten_delimiter,
                with_tags,
                with_contacts,
            } => refuse(&[
                ("OR REPLACE", *or_replace),
                ("TRANSIENT", *transient),
                ("CLONE", clone.is_some()),
                (
                    "options of a database",
                    location.is_some()
                        || managed_location.is_some()
                        || data_retention_time_in_days.is_some()
                        || max_data_extension_time_in_days.is_some()
                        || external_volume.is_some()
                        || catalog.is_some()
                        || replace_invalid_characters.is_some()
                        || default_ddl_collation.is_some()
                        || storage_serialization_policy.is_some()
                        || comment.is_some()
                        || default_charset.is_some()
                        || default_collation.is_some()
                        || catalog_sync.is_some()
                        || catalog_sync_namespace_mode.is_some()
                        || catalog_sync_namespace_flatten_delimiter.is_some()
                        || with_tags.is_some()
                        || with_contacts.is_some(),
                ),
            ]),
            SqlStatement::Drop {
                object_type,
                if_exists: _,
                names: _,
                cascade,
                restrict: _,
                purge,
                temporary,
                table,
            } => refuse(&[
                (
                    "CASCADE of a table or view",
                    *cascade
                        && matches!(object_type, ObjectType::Table | ObjectType::View),
                ),
                ("PURGE", *purge),
                ("TEMPORARY", *temporary),
                ("ON", table.is_some()),
            ]),
            SqlStatement::DropFunction(DropFunction {
                if_exists: _,
                func_desc,
                drop_behavior,
            }) => {
                let has_args = |function: &FunctionDesc| {
                    let FunctionDesc { name: _, args } = function;
                    args.is_some()
                };
                refuse(&[
                    ("several functions", func_desc.len() > 1),
                    (
                        "arguments after a function's name",
                        func_desc.iter().any(has_args),
                    ),
                    ("CASCADE and RESTRICT", drop_behavior.is_some()),
                ])
            }
            SqlStatement::Set(_)
            | SqlStatement::ShowVariable { .. }
            | SqlStatement::ShowTables { .. }
            | SqlStatement::ShowColumns { .. }
            | SqlStatement::ShowFunctions { .. }
            | SqlStatement::ShowCreate { .. }
            | SqlStatement::StartTransaction { .. }
            | SqlStatement::Commit { .. }
            | SqlStatement::Rollback { .. }
            | SqlStatement::Deallocate { .. }
            | SqlStatement::Truncate(_) => Ok(()),
            other => not_impl_err!("DataFusion doesn't support this statement: {other}"),
        }
    }

    fn insert(&self, insert: &Insert) -> Result<()> {
        let Insert {
            insert_token: _,
            optimizer_hints: _,
            or: _,
            ignore: _,
            into: _,
            table: _,
            table_alias: _,
            columns: _,
            overwrite: _,
            source,
            assignments: _,
            partitioned: _,
            after_columns: _,
            has_table_keyword: _,
            on: _,
            returning: _,
            output: _,
            replace_into: _,
            priority: _,
            insert_alias: _,
            settings: _,
            format_clause: _,
            multi_table_insert_type: _,
            multi_table_into_clauses: _,
            multi_table_when_clauses: _,
            multi_table_else_clause: _,
        } = insert;
        match source {
            Some(source) => self.query(source, Scope::default()),
            None => Ok(()),
        }
    }

    fn update(&self, update: &Update) -> Result<()> {
        let Update {
            update_token: _,
            optimizer_hints: _,
            table,
            assignments,
            from: _,
            selection,
            returning: _,
            output: _,
            or: _,
            order_by: _,
            limit: _,
        } = update;
        let normalize = |name: &ObjectName| -> Result<Vec<String>> {
            let parts = name.0.iter().map(|part| match part {
                ObjectNamePart::Identifier(ident) => {
                    Ok(self.names.normalize(ident.clone()))
                }
                ObjectNamePart::Function(_) => not_impl_err!("{name} isn't a plain name"),
            });
            parts.collect()
        };
        let (table, alias) = self.target(table)?;
        let table = match alias {
            Some(alias) => vec![self.names.normalize(alias.name.clone())],
            None => normalize(table)?,
        };
        let new_value = Scope {
            is_new_value: true,
            ..Scope::default()
        };
        let mut assigned = HashSet::new();
        for Assignment { target, value } in assignments {
            self.expr(value, new_value)?;
            let AssignmentTarget::ColumnName(name) = target else {
                continue;
            };
            let mut parts = normalize(name)?;
            let column = parts.pop();
            if !table.ends_with(&parts) {
                return not_impl_err!(
                    "UPDATE can't SET {name}: it names neither a column of the table nor \
                     one qualified with the table's name or alias. Set a whole struct \
                     column instead of its field"
                );
            }
            if !assigned.insert(column) {
                return plan_err!("UPDATE sets column {name} more than once");
            }
        }
        self.exprs(selection, Scope::default())
    }

    fn delete(&self, delete: &Delete) -> Result<()> {
        let Delete {
            delete_token: _,
            optimizer_hints: _,
            tables: _,
            from,
            using: _,
            selection,
            returning: _,
            output: _,
            order_by: _,
            limit: _,
        } = delete;
        let (FromTable::WithFromKeyword(from) | FromTable::WithoutKeyword(from)) = from;
        for table in from {
            let (_, alias) = self.target(table)?;
            // Without its alias, `alias.a` may be field `a` of a struct column.
            refuse(&[("an alias in DELETE; use the table's name", alias.is_some())])?;
        }
        self.exprs(selection, Scope::default())
    }

    fn target<'a>(
        &self,
        target: &'a TableWithJoins,
    ) -> Result<(&'a ObjectName, Option<&'a TableAlias>)> {
        let TableWithJoins { relation, joins } = target;
        let TableFactor::Table {
            name, alias, args, ..
        } = relation
        else {
            return not_impl_err!("Only a table can be changed, not {relation}");
        };
        let alias = alias.as_ref();
        refuse(&[
            ("joins of the table to change", !joins.is_empty()),
            ("arguments after the name of a table", args.is_some()),
            (
                "columns in the alias of the table to change",
                alias.is_some_and(|alias| !alias.columns.is_empty()),
            ),
        ])?;
        self.table_factor(relation, Scope::default())?;
        Ok((name, alias))
    }

    fn merge(&self, merge: &Merge) -> Result<()> {
        let Merge {
            merge_token: _,
            optimizer_hints: _,
            into: _,
            table,
            source,
            on,
            clauses,
            output: _,
        } = merge;
        let scope = Scope::default();
        let new_value = Scope {
            is_new_value: true,
            ..scope
        };
        self.table_factor(table, scope)?;
        self.table_factor(source, scope)?;
        self.expr(on, scope)?;
        for MergeClause {
            when_token: _,
            clause_kind: _,
            predicate,
            action,
        } in clauses
        {
            self.exprs(predicate, scope)?;
            match action {
                MergeAction::Insert(MergeInsertExpr {
                    insert_token: _,
                    columns: _,
                    kind_token: _,
                    kind,
                    insert_predicate: _,
                }) => match kind {
                    MergeInsertKind::Values(values) => self.values(values, new_value)?,
                    MergeInsertKind::Row | MergeInsertKind::Wildcard => {}
                },
                MergeAction::Update(MergeUpdateExpr {
                    update_token: _,
                    kind,
                    update_predicate: _,
                    delete_predicate: _,
                }) => match kind {
                    MergeUpdateKind::Set(assignments) => {
                        for Assignment { target: _, value } in assignments {
                            self.expr(value, new_value)?;
                        }
                    }
                    MergeUpdateKind::Wildcard => {}
                },
                MergeAction::Delete { delete_token: _ }
                | MergeAction::DoNothing {
                    do_token: _,
                    nothing_token: _,
                } => {}
            }
        }
        Ok(())
    }

    fn create_table(&self, table: &CreateTable) -> Result<()> {
        let CreateTable {
            or_replace: _,
            temporary: _,
            unlogged: _,
            external: _,
            dynamic: _,
            global: _,
            if_not_exists: _,
            transient: _,
            volatile: _,
            iceberg: _,
            snapshot: _,
            name: _,
            columns,
            constraints,
            hive_distribution: _,
            hive_formats: _,
            table_options: _,
            file_format: _,
            location: _,
            query,
            without_rowid: _,
            like: _,
            clone: _,
            version: _,
            comment: _,
            on_commit: _,
            on_cluster: _,
            primary_key: _,
            order_by: _,
            partition_by: _,
            cluster_by: _,
            clustered_by: _,
            inherits: _,
            partition_of: _,
            for_values: _,
            strict: _,
            copy_grants: _,
            enable_schema_evolution: _,
            change_tracking: _,
            data_retention_time_in_days: _,
            max_data_extension_time_in_days: _,
            default_ddl_collation: _,
            with_aggregation_policy: _,
            with_row_access_policy: _,
            with_storage_lifecycle_policy: _,
            with_tags: _,
            external_volume: _,
            with_connection: _,
            base_location: _,
            catalog: _,
            catalog_sync: _,
            storage_serialization_policy: _,
            target_lag: _,
            warehouse: _,
            refresh_mode: _,
            initialize: _,
            require_user: _,
            diststyle: _,
            distkey: _,
            sortkey: _,
            backup: _,
            multiset: _,
            fallback: _,
            with_data: _,
        } = table;
        self.columns(columns)?;
        constraints.iter().try_for_each(check_constraint)?;
        self.created_from(query.as_deref())
    }

    fn create_view(&self, view: &CreateView) -> Result<()> {
        let CreateView {
            or_alter,
            or_replace: _,
            materialized: _,
            secure,
            name: _,
            name_before_not_exists: _,
            columns,
            query,
            options: _,
            cluster_by: _,
            comment: _,
            with_no_schema_binding: _,
            if_not_exists: _,
            temporary: _,
            copy_grants: _,
            to: _,
            params,
        } = view;
        let has_type = |column: &ViewColumnDef| {
            let ViewColumnDef {
                name: _,
                data_type,
                options: _,
            } = column;
            data_type.is_some()
        };
        refuse(&[
            ("OR ALTER", *or_alter),
            ("SECURE", *secure),
            ("ALGORITHM, DEFINER and SQL SECURITY", params.is_some()),
            ("types of a view's columns", columns.iter().any(has_type)),
        ])?;
        self.created_from(Some(query))
    }

    fn created_from(&self, query: Option<&Query>) -> Result<()> {
        match query {
            Some(query) => self.query(query, Scope::default()),
            None => Ok(()),
        }
    }

    fn columns(&self, columns: &[ColumnDef]) -> Result<()> {
        for ColumnDef {
            name: _,
            data_type,
            options,
        } in columns
        {
            self.data_type(data_type)?;
            for ColumnOptionDef { name: _, option } in options {
                match option {
                    ColumnOption::Null | ColumnOption::NotNull => {}
                    ColumnOption::Default(expr) => self.expr(expr, Scope::default())?,
                    ColumnOption::PrimaryKey(constraint) => {
                        check_primary_key(constraint)?;
                    }
                    ColumnOption::Unique(constraint) => check_unique(constraint)?,
                    ColumnOption::ForeignKey(_) => {}
                    ColumnOption::Check(CheckConstraint { .. }) => {}
                    ColumnOption::Materialized(_)
                    | ColumnOption::Ephemeral(_)
                    | ColumnOption::Alias(_)
                    | ColumnOption::DialectSpecific(_)
                    | ColumnOption::CharacterSet(_)
                    | ColumnOption::Collation(_)
                    | ColumnOption::Comment(_)
                    | ColumnOption::OnUpdate(_)
                    | ColumnOption::Generated { .. }
                    | ColumnOption::Options(_)
                    | ColumnOption::Identity(_)
                    | ColumnOption::OnConflict(_)
                    | ColumnOption::Policy(_)
                    | ColumnOption::Tags(_)
                    | ColumnOption::Srid(_)
                    | ColumnOption::Invisible => {
                        refuse(&[(&format!("{option} of a column"), true)])?;
                    }
                }
            }
        }
        Ok(())
    }

    fn create_function(&self, function: &CreateFunction) -> Result<()> {
        let CreateFunction {
            or_alter,
            or_replace: _,
            temporary: _,
            if_not_exists,
            name: _,
            args,
            return_type,
            function_body,
            behavior: _,
            called_on_null,
            parallel,
            security,
            set_params,
            using,
            language: _,
            determinism_specifier,
            options,
            remote_connection,
        } = function;
        refuse(&[
            ("OR ALTER", *or_alter),
            ("IF NOT EXISTS", *if_not_exists),
            ("behavior for NULL", called_on_null.is_some()),
            ("PARALLEL", parallel.is_some()),
            ("SECURITY", security.is_some()),
            ("SET", !set_params.is_empty()),
            ("USING", using.is_some()),
            ("DETERMINISTIC", determinism_specifier.is_some()),
            ("OPTIONS", options.is_some()),
            ("REMOTE", remote_connection.is_some()),
        ])?;
        for OperateFunctionArg {
            mode,
            name: _,
            data_type,
            default_expr,
        } in args.iter().flatten()
        {
            refuse(&[("IN, OUT, INOUT and VARIADIC", mode.is_some())])?;
            self.data_type(data_type)?;
            self.exprs(default_expr, Scope::default())?;
        }
        if let Some(FunctionReturnType::DataType(data_type)) = return_type {
            self.data_type(data_type)?;
        }
        match function_body {
            Some(CreateFunctionBody::AsBeforeOptions { body, link_symbol }) => {
                refuse(&[("a link symbol", link_symbol.is_some())])?;
                self.expr(body, Scope::default())
            }
            Some(
                CreateFunctionBody::AsAfterOptions(body)
                | CreateFunctionBody::Return(body),
            ) => self.expr(body, Scope::default()),
            Some(
                CreateFunctionBody::AsBeginEnd(_)
                | CreateFunctionBody::AsReturnExpr(_)
                | CreateFunctionBody::AsReturnSelect(_),
            )
            | None => Ok(()),
        }
    }

    fn create_index(&self, index: &CreateIndex) -> Result<()> {
        let CreateIndex {
            name: _,
            table_name: _,
            using: _,
            columns,
            unique: _,
            concurrently,
            r#async,
            if_not_exists: _,
            include,
            nulls_distinct,
            with,
            predicate,
            index_options,
            alter_options,
        } = index;
        refuse(&[
            ("CONCURRENTLY", *concurrently),
            ("ASYNC", *r#async),
            ("INCLUDE", !include.is_empty()),
            ("NULLS DISTINCT", nulls_distinct.is_some()),
            ("WHERE of an index", predicate.is_some()),
            (
                "options of an index",
                !with.is_empty()
                    || !index_options.is_empty()
                    || !alter_options.is_empty(),
            ),
        ])?;
        for IndexColumn {
            column,
            operator_class,
        } in columns
        {
            refuse(&[("an operator class", operator_class.is_some())])?;
            self.order_by(std::slice::from_ref(column), Scope::default())?;
        }
        Ok(())
    }
}

fn check_explain(analyze: bool, statement: &SqlStatement) -> Result<()> {
    let changes_rows = matches!(
        statement,
        SqlStatement::Merge(_) | SqlStatement::Update(_) | SqlStatement::Delete(_)
    );
    if analyze && changes_rows {
        return not_impl_err!(
            "EXPLAIN ANALYZE runs the statement, so it isn't supported for MERGE, UPDATE \
             and DELETE. Use EXPLAIN"
        );
    }
    Ok(())
}

fn check_constraint(constraint: &TableConstraint) -> Result<()> {
    match constraint {
        TableConstraint::Unique(constraint) => check_unique(constraint),
        TableConstraint::PrimaryKey(constraint) => check_primary_key(constraint),
        TableConstraint::ForeignKey(_)
        | TableConstraint::Check(_)
        | TableConstraint::Index(_)
        | TableConstraint::FulltextOrSpatial(_)
        | TableConstraint::PrimaryKeyUsingIndex(_)
        | TableConstraint::UniqueUsingIndex(_)
        | TableConstraint::Exclude(_) => Ok(()),
    }
}

fn check_unique(constraint: &UniqueConstraint) -> Result<()> {
    let UniqueConstraint {
        name: _,
        index_name: _,
        index_type_display: _,
        index_type: _,
        columns: _,
        include: _,
        index_options: _,
        characteristics,
        nulls_distinct,
    } = constraint;
    refuse(&[
        (
            "DEFERRABLE, INITIALLY and ENFORCED",
            characteristics.is_some(),
        ),
        (
            "NULLS NOT DISTINCT",
            *nulls_distinct == NullsDistinctOption::NotDistinct,
        ),
    ])
}

fn check_primary_key(constraint: &PrimaryKeyConstraint) -> Result<()> {
    let PrimaryKeyConstraint {
        name: _,
        index_name: _,
        index_type: _,
        columns: _,
        include: _,
        index_options: _,
        characteristics,
    } = constraint;
    refuse(&[(
        "DEFERRABLE, INITIALLY and ENFORCED",
        characteristics.is_some(),
    )])
}
