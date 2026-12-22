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

//! Each field of a statement that DataFusion's planner ignores, refuses or honors. After an
//! update of DataFusion, compare its planner with sqlparser's structs again.

use std::error::Error;

use datafusion::common::config::Dialect;
use datafusion::execution::SessionState;
use datafusion::execution::context::SessionContext;
use datafusion::sql::parser::Statement;
use iceberg_datafusion::sql::check_statement;

type TestResult<T = ()> = Result<T, Box<dyn Error + Send + Sync>>;

/// Planned as if the part weren't there, so `check_statement` refuses them.
#[rustfmt::skip]
const IGNORED: &[(&str, &str, &str)] = &[
    ("Query.locks", "", "SELECT * FROM t FOR UPDATE"),
    ("Query.locks", "", "SELECT * FROM t FOR SHARE"),
    ("Query.for_clause", "MsSQL", "SELECT id FROM t FOR JSON AUTO"),
    ("Query.settings", "ClickHouse", "SELECT id FROM t SETTINGS max_threads = 1"),
    ("Query.format_clause", "ClickHouse", "SELECT id FROM t FORMAT CSV"),
    ("Cte.from", "", "WITH c (SELECT 1 AS x) FROM b SELECT * FROM c"),
    ("Query.limit_clause, recursive", "", "WITH RECURSIVE c AS (SELECT 1 AS x UNION ALL SELECT x + 1 FROM c WHERE x < 9 LIMIT 3) SELECT * FROM c"),
    ("Query.limit_clause, recursive", "", "WITH RECURSIVE c AS (SELECT 1 AS x UNION ALL SELECT 2 LIMIT 1) SELECT * FROM c"),
    ("Query.fetch, recursive", "", "WITH RECURSIVE c AS (SELECT 1 AS x UNION ALL SELECT 2 FETCH FIRST 1 ROW ONLY) SELECT * FROM c"),
    ("Query.with, recursive", "", "SELECT (WITH RECURSIVE c AS (WITH s AS (SELECT 7 AS id) SELECT 1 AS x UNION ALL SELECT id FROM s) SELECT max(x) FROM c) FROM s"),
    ("Query.pipe_operators, recursive", "BigQuery", "WITH RECURSIVE c AS (SELECT 1 AS x UNION ALL SELECT 2 |> WHERE x = 1) SELECT * FROM c"),
    ("Select.flavor", "", "FROM t"),
    ("Select.optimizer_hints", "MySQL", "SELECT /*+ NO_INDEX_MERGE(t) */ id FROM t"),
    ("Select.select_modifiers", "MySQL", "SELECT STRAIGHT_JOIN id FROM t"),
    ("Select.exclude", "Redshift", "SELECT *, 1 AS x EXCLUDE id FROM t"),
    ("Select.prewhere", "ClickHouse", "SELECT * FROM t PREWHERE id = 1"),
    ("Select.connect_by", "Snowflake", "SELECT id FROM t START WITH id = 1 CONNECT BY PRIOR id = v"),
    ("Select.value_table_mode", "BigQuery", "SELECT AS STRUCT id FROM t"),
    ("Select.group_by, modifiers", "MySQL", "SELECT id, count(*) FROM t GROUP BY id WITH ROLLUP"),
    ("Select.group_by, modifiers", "ClickHouse", "SELECT id, count(*) FROM t GROUP BY id WITH TOTALS"),
    ("Select.group_by, modifiers", "", "SELECT id, count(*) FROM t GROUP BY id GROUPING SETS (id, ())"),
    ("Select.group_by, modifiers", "ClickHouse", "SELECT id, count(*) FROM t GROUP BY ALL WITH TOTALS"),
    ("SelectInto.temporary", "", "SELECT id INTO TEMPORARY x FROM t"),
    ("SelectInto.unlogged", "", "SELECT id INTO UNLOGGED x FROM t"),
    ("Select.into, set operation", "", "SELECT id INTO x FROM t UNION ALL SELECT 1"),
    ("WildcardAdditionalOptions.opt_ilike", "Snowflake", "SELECT * ILIKE '%i%' FROM t"),
    ("ExprWithAliasAndOrderBy.order_by", "BigQuery", "SELECT * FROM t |> AGGREGATE count(*) AS n DESC GROUP BY id"),
    ("ExprWithAliasAndOrderBy.order_by", "BigQuery", "SELECT * FROM t |> AGGREGATE count(*) AS n GROUP BY id DESC"),
    ("Join.global", "ClickHouse", "SELECT * FROM t GLOBAL JOIN s ON t.id = s.id"),
    ("Join, NATURAL", "", "SELECT * FROM t NATURAL LEFT JOIN u"),
    ("TableFactor::Table.sample", "", "SELECT * FROM t TABLESAMPLE (10 PERCENT)"),
    ("TableFactor::Table.sample", "", "SELECT * FROM t WHERE id IN (SELECT id FROM s TABLESAMPLE (10 PERCENT))"),
    ("TableFactor::Table.sample", "", "WITH c AS (SELECT * FROM s TABLESAMPLE (1 ROWS)) SELECT * FROM c"),
    ("TableFactor::Table.sample", "", "INSERT INTO t SELECT * FROM s TABLESAMPLE (1 ROWS)"),
    ("TableFactor::Table.sample", "", "CREATE TABLE x AS SELECT * FROM s TABLESAMPLE (1 ROWS)"),
    ("TableFactor::Table.sample", "", "CREATE VIEW x AS SELECT * FROM s TABLESAMPLE (1 ROWS)"),
    ("TableFactor::Table.sample", "", "COPY (SELECT * FROM s TABLESAMPLE (1 ROWS)) TO 'x.csv'"),
    ("TableFactor::Table.sample", "", "PREPARE p AS SELECT * FROM s TABLESAMPLE (1 ROWS)"),
    ("TableFactor::Table.sample", "", "EXPLAIN SELECT * FROM s TABLESAMPLE (1 ROWS)"),
    ("TableFactor::Table.partitions", "MySQL", "SELECT * FROM t PARTITION (p0)"),
    ("TableFactor::Table.with_hints", "MsSQL", "SELECT * FROM t WITH (NOLOCK)"),
    ("TableFactor::Table.with_ordinality", "", "SELECT * FROM t WITH ORDINALITY"),
    ("TableFactor::Table.version", "Databricks", "SELECT * FROM t VERSION AS OF 1"),
    ("TableFactor::Table.version", "Databricks", "SELECT * FROM t TIMESTAMP AS OF '2020-01-01'"),
    ("TableFactor::Table.version", "BigQuery", "SELECT * FROM t FOR SYSTEM_TIME AS OF '2020-01-01'"),
    ("TableFactor::Table.version", "Snowflake", "SELECT * FROM t AT(OFFSET => -60)"),
    ("TableFactor::Table.json_path", "Redshift", "SELECT * FROM t[0]"),
    ("TableFactor::Table.index_hints", "MySQL", "SELECT * FROM t USE INDEX (i)"),
    ("TableFunctionArgs.settings", "ClickHouse", "SELECT * FROM generate_series(1, 2, SETTINGS a = 1)"),
    ("TableFactor::Table.name, function", "", "SELECT * FROM generate_series.x(1, 2)"),
    ("TableFactor::Derived.sample", "", "SELECT * FROM (SELECT * FROM t) TABLESAMPLE (1 ROWS)"),
    ("TableFactor::Derived.sample", "", "SELECT * FROM s, (SELECT 1) TABLESAMPLE (1 ROWS)"),
    ("TableFactor::Function.with_ordinality", "", "SELECT * FROM t, LATERAL generate_series(1, 2) WITH ORDINALITY"),
    ("TableFactor::Function.name", "", "SELECT * FROM t, LATERAL a.generate_series(1, 2)"),
    ("TableFactor::Function.args, names", "", "SELECT * FROM t, LATERAL generate_series(stop => 1, start => 3)"),
    ("TableAlias.at", "Redshift", "SELECT * FROM t AS x AT y"),
    ("TableAliasColumnDef.data_type", "", "SELECT * FROM (SELECT 1.5) AS x (a INT)"),
    ("Function.parameters", "ClickHouse", "SELECT sum(1)(v) FROM t"),
    ("Function.args, query", "Snowflake", "SELECT count(SELECT 1) FROM t"),
    ("Function.filter, scalar", "", "SELECT coalesce(v, 0) FILTER (WHERE id < 3) FROM t"),
    ("Function.filter, unnest", "", "SELECT unnest(tags) FILTER (WHERE id < 3) FROM t"),
    ("Function.filter, higher-order", "DuckDB", "SELECT array_transform(tags, x -> x) FILTER (WHERE id < 3) FROM t"),
    ("Function.filter, map", "", "SELECT make_map('a', v) FILTER (WHERE id < 3) FROM t"),
    ("Function.over, scalar", "", "SELECT abs(v) OVER (PARTITION BY id) FROM t"),
    ("Function.over, name", "BigQuery", "SELECT * FROM t |> EXTEND sum(v) OVER w AS x"),
    ("Function.over, name", "", "SELECT DISTINCT ON (sum(v) OVER (w ORDER BY id)) id FROM t WINDOW w AS (PARTITION BY id)"),
    ("Function.over, name", "", "VALUES (sum(1) OVER w)"),
    ("Function.within_group, scalar", "", "SELECT abs(v) WITHIN GROUP (ORDER BY id) FROM t"),
    ("Function.null_treatment, scalar", "", "SELECT abs(v) IGNORE NULLS FROM t"),
    ("Function.null_treatment, scalar", "", "SELECT abs(v) RESPECT NULLS FROM t"),
    ("Function.null_treatment, scalar", "", "SELECT abs(v IGNORE NULLS) FROM t"),
    ("Function.null_treatment, window", "", "SELECT row_number() IGNORE NULLS OVER (ORDER BY v) FROM t"),
    ("Function.null_treatment, aggregate window", "", "SELECT sum(v) IGNORE NULLS OVER () FROM t"),
    ("FunctionArgumentList.duplicate_treatment, scalar", "", "SELECT abs(DISTINCT v) FROM t"),
    ("FunctionArgumentList.duplicate_treatment, window", "", "SELECT lag(DISTINCT v) OVER (ORDER BY v) FROM t"),
    ("FunctionArgumentList.clauses, scalar", "", "SELECT abs(v ORDER BY id) FROM t"),
    ("FunctionArg::Named, unnest", "", "SELECT unnest(x => tags) FROM t"),
    ("FunctionArg::Named, higher-order", "DuckDB", "SELECT array_transform(x => tags, e -> e) FROM t"),
    ("FunctionArg::Named, map", "", "SELECT make_map(b => 'a', a => v) FROM t"),
    ("WindowFrame, INTERVAL", "", "SELECT sum(v) OVER (ORDER BY d RANGE INTERVAL '1' YEAR TO MONTH PRECEDING) FROM t"),
    ("Expr::Trim.trim_characters", "Snowflake", "SELECT TRIM(name, 'n', '1') FROM t"),
    ("Expr::Array, name in WITH", "", "SELECT (WITH s AS (SELECT 7 AS id) SELECT ARRAY[(SELECT max(id) FROM s)]) FROM s"),
    ("Expr::Array, parameter of lambda", "DuckDB", "SELECT array_transform(tags, v -> [v]) FROM t"),
    ("Expr::Array, parameter of lambda", "DuckDB", "SELECT array_transform(tags, st -> [abs(st.v)]) FROM t"),
    ("Expr::Interval, minus", "MySQL", "SELECT - INTERVAL 1 + 1 DAY"),
    ("Expr::Identifier, DEFAULT", "", "UPDATE dflt SET v = DEFAULT"),
    ("Expr::Identifier, DEFAULT", "", "UPDATE dflt SET v = (DEFAULT)"),
    ("Expr::Identifier, DEFAULT", "", "MERGE INTO dflt USING s ON dflt.id = s.id WHEN MATCHED THEN UPDATE SET v = DEFAULT"),
    ("Expr::Identifier, DEFAULT", "", "MERGE INTO dflt USING s ON dflt.id = s.id WHEN NOT MATCHED THEN INSERT (id, v) VALUES (s.id, DEFAULT)"),
    ("DataType::Varchar", "", "SELECT CAST(name AS VARCHAR(2)) FROM t"),
    ("DataType::Char", "", "SELECT name::CHAR(2) FROM t"),
    ("DataType::String", "BigQuery", "SELECT CAST(name AS STRING(2)) FROM t"),
    ("DataType::Varchar", "", "CREATE TABLE x (a VARCHAR(2)[])"),
    ("DataType::Float", "", "SELECT CAST(v AS FLOAT(53)) FROM t"),
    ("StructField.options", "BigQuery", "SELECT CAST(NULL AS STRUCT<a INT OPTIONS(description = 'x')>)"),
    ("Update.table, alias", "", "UPDATE u AS y (z) SET x = y.z"),
    ("Update.table, joins", "", "UPDATE t JOIN s ON t.id = s.id SET v = 0"),
    ("Update.table", "", "UPDATE t TABLESAMPLE (10 PERCENT) SET v = 0"),
    ("Update.table", "MySQL", "UPDATE t PARTITION (p0) SET v = 0"),
    ("Assignment.target", "", "UPDATE t SET st.v = 7"),
    ("Assignment.target", "", "UPDATE t SET nosuch.v = 7"),
    ("Assignment.target", "", "UPDATE t SET v = 1, v = 2"),
    ("Delete.from, alias", "", "DELETE FROM t AS st WHERE st.v = 1"),
    ("Delete.from", "", "DELETE FROM t TABLESAMPLE (10 PERCENT)"),
    ("Delete.from", "MySQL", "DELETE FROM t PARTITION (p0)"),
    ("Delete.from, function", "", "DELETE FROM t(5) WHERE id = 1"),
    ("Merge.table, alias", "Redshift", "MERGE INTO t AS x AT y USING s ON x.id = s.id WHEN MATCHED THEN DELETE"),
    ("Merge.source", "", "MERGE INTO t USING s TABLESAMPLE (10 PERCENT) ON t.id = s.id WHEN MATCHED THEN DELETE"),
    ("Merge.source", "", "MERGE INTO t USING (SELECT * FROM s TABLESAMPLE (10 PERCENT)) AS s ON t.id = s.id WHEN MATCHED THEN DELETE"),
    ("Merge.on", "", "MERGE INTO t USING s ON t.id = s.id AND coalesce(s.v, 0) FILTER (WHERE s.id = 1) >= 0 WHEN MATCHED THEN DELETE"),
    ("MergeClause.predicate", "", "MERGE INTO t USING s ON t.id = s.id WHEN MATCHED AND abs(DISTINCT s.v) = 1 THEN DELETE"),
    ("Statement::Explain, ANALYZE", "", "EXPLAIN ANALYZE DELETE FROM t"),
    ("Statement::Explain, ANALYZE", "", "EXPLAIN ANALYZE VERBOSE UPDATE t SET v = 0"),
    ("Statement::Explain, ANALYZE", "", "EXPLAIN ANALYZE MERGE INTO t USING s ON t.id = s.id WHEN MATCHED THEN DELETE"),
    ("Statement::Explain, ANALYZE", "PostgreSQL", "EXPLAIN (ANALYZE) DELETE FROM t"),
    ("Statement::Explain, ANALYZE", "PostgreSQL", "EXPLAIN (VERBOSE, ANALYZE true) DELETE FROM t"),
    ("Statement::Explain, ANALYZE", "", "PREPARE p AS EXPLAIN ANALYZE DELETE FROM t"),
    ("Statement::Explain, DESCRIBE", "", "DESCRIBE ANALYZE SELECT 1"),
    ("Statement::Explain.query_plan", "", "PREPARE p AS EXPLAIN QUERY PLAN SELECT 1"),
    ("Statement::Explain.estimate", "", "PREPARE p AS EXPLAIN ESTIMATE SELECT 1"),
    ("Statement::Explain.options", "PostgreSQL", "PREPARE p AS EXPLAIN (ANALYZE) SELECT 1"),
    ("Statement::ExplainTable.hive_format", "Hive", "DESCRIBE FORMATTED t"),
    ("CopyToStatement.stored_as", "", "COPY (SELECT 1) TO 'x.csv' STORED AS nosuch"),
    ("ColumnDef.options", "", "CREATE TABLE x (a INT COMMENT 'x')"),
    ("ColumnDef.options", "", "CREATE TABLE x (a TEXT COLLATE \"C\")"),
    ("ColumnDef.options", "", "CREATE TABLE x (a INT, b INT GENERATED ALWAYS AS (a + 1) STORED)"),
    ("UniqueConstraint.nulls_distinct", "", "CREATE TABLE x (a INT, UNIQUE NULLS NOT DISTINCT (a))"),
    ("PrimaryKeyConstraint.characteristics", "", "CREATE TABLE x (a INT, PRIMARY KEY (a) DEFERRABLE)"),
    ("CreateView.or_alter", "MsSQL", "CREATE OR ALTER VIEW x AS SELECT 1 AS a"),
    ("CreateView.secure", "Snowflake", "CREATE SECURE VIEW x AS SELECT 1 AS a"),
    ("CreateView.params", "MySQL", "CREATE ALGORITHM = MERGE VIEW x AS SELECT 1 AS a"),
    ("ViewColumnDef.data_type", "ClickHouse", "CREATE VIEW x (a String) AS SELECT 1 AS a"),
    ("Statement::CreateSchema", "", "CREATE SCHEMA AUTHORIZATION me"),
    ("Statement::CreateSchema", "BigQuery", "CREATE SCHEMA x OPTIONS(a = 1)"),
    ("Statement::CreateDatabase", "Hive", "CREATE DATABASE x LOCATION 'y'"),
    ("Statement::Drop.cascade", "", "DROP TABLE t CASCADE"),
    ("Statement::Drop.purge", "", "DROP TABLE t PURGE"),
    ("Statement::Drop.temporary", "MySQL", "DROP TEMPORARY TABLE t"),
    ("DropFunction.func_desc", "", "DROP FUNCTION a, b"),
    ("DropFunction.func_desc", "", "DROP FUNCTION a(INT)"),
    ("DropFunction.drop_behavior", "", "DROP FUNCTION a CASCADE"),
    ("CreateFunction.parallel", "PostgreSQL", "CREATE FUNCTION f(INT) RETURNS INT PARALLEL SAFE RETURN $1"),
    ("CreateFunction.called_on_null", "PostgreSQL", "CREATE FUNCTION f(INT) RETURNS INT STRICT RETURN $1"),
    ("OperateFunctionArg.mode", "PostgreSQL", "CREATE FUNCTION f(OUT INT) RETURNS INT RETURN $1"),
    ("CreateIndex.predicate", "", "CREATE INDEX i ON t (id) WHERE id > 1"),
    ("CreateIndex.include", "", "CREATE INDEX i ON t (id) INCLUDE (v)"),
    ("CreateIndex.concurrently", "", "CREATE INDEX CONCURRENTLY i ON t (id)"),
];
/// `check_statement` leaves these to DataFusion.
#[rustfmt::skip]
const REFUSED_BY_DATAFUSION: &[(&str, &str, &str)] = &[
    ("Query.fetch", "", "SELECT * FROM t FETCH FIRST 1 ROW ONLY"),
    ("LimitClause.limit_by", "ClickHouse", "SELECT * FROM t LIMIT 1 BY id"),
    ("OrderBy.interpolate", "ClickHouse", "SELECT id FROM t ORDER BY id WITH FILL INTERPOLATE"),
    ("OrderByExpr.with_fill", "ClickHouse", "SELECT id FROM t ORDER BY id WITH FILL"),
    ("OrderByOptions.sort, USING", "PostgreSQL", "SELECT id FROM t ORDER BY id USING <"),
    ("Values.value_keyword", "MySQL", "SELECT * FROM (VALUE (1)) AS x"),
    ("SetExpr::Table", "", "SELECT * FROM t UNION TABLE t"),
    ("Select.top", "MsSQL", "SELECT TOP 1 id FROM t"),
    ("Select.lateral_views", "Hive", "SELECT * FROM t LATERAL VIEW explode(tags) x AS y"),
    ("Select.cluster_by", "Hive", "SELECT * FROM t CLUSTER BY id"),
    ("Select.sort_by", "Hive", "SELECT * FROM t SORT BY id"),
    ("WildcardAdditionalOptions.opt_rename", "Snowflake", "SELECT * RENAME id AS x FROM t"),
    ("PipeOperator::TableSample", "BigQuery", "SELECT * FROM t |> TABLESAMPLE SYSTEM (1 PERCENT)"),
    ("PipeOperator::Drop", "BigQuery", "SELECT * FROM t |> DROP id"),
    ("JoinOperator::CrossApply", "MsSQL", "SELECT * FROM t CROSS APPLY s"),
    ("JoinOperator::StraightJoin", "MySQL", "SELECT * FROM t STRAIGHT_JOIN s ON t.id = s.id"),
    ("JoinOperator::CrossJoin, ON", "MySQL", "SELECT * FROM t CROSS JOIN s ON t.id = s.id"),
    ("TableFactor::UNNEST.with_ordinality", "", "SELECT * FROM unnest([1]) WITH ORDINALITY"),
    ("TableFactor::UNNEST.with_offset", "BigQuery", "SELECT * FROM unnest([1]) WITH OFFSET"),
    ("TableFactor::TableFunction", "", "SELECT * FROM TABLE(generate_series(1, 2))"),
    ("TableFactor::Pivot", "Snowflake", "SELECT * FROM t PIVOT (sum(v) FOR id IN (1, 2))"),
    ("TableFactor::Unpivot", "Snowflake", "SELECT * FROM t UNPIVOT (a FOR b IN (id, v))"),
    ("Function.filter, window", "", "SELECT row_number() FILTER (WHERE id < 3) OVER () FROM t"),
    ("Function.filter, window", "", "SELECT first_value(v) FILTER (WHERE id < 3) OVER () FROM t"),
    ("Function.within_group, window", "", "SELECT sum(v) WITHIN GROUP (ORDER BY v) OVER () FROM t"),
    ("Function.within_group, aggregate", "", "SELECT sum(v) WITHIN GROUP (ORDER BY v) FROM t"),
    ("Function.null_treatment, aggregate", "", "SELECT sum(v) IGNORE NULLS FROM t"),
    ("FunctionArgumentList.clauses, window", "", "SELECT sum(v ORDER BY v) OVER () FROM t"),
    ("FunctionArgumentClause::Limit", "BigQuery", "SELECT array_agg(v LIMIT 1) FROM t"),
    ("FunctionArgumentClause::Having", "BigQuery", "SELECT array_agg(v HAVING MAX id) FROM t"),
    ("FunctionArgumentClause::Separator", "MySQL", "SELECT string_agg(name SEPARATOR ',') FROM t"),
    ("FunctionArgumentClause::OnOverflow", "", "SELECT string_agg(name, ',' ON OVERFLOW ERROR) FROM t"),
    ("FunctionArgExpr::WildcardWithOptions", "Snowflake", "SELECT count(* EXCLUDE id) FROM t"),
    ("LambdaFunctionParameter.data_type", "DuckDB", "SELECT array_transform(tags, (x INT) -> x) FROM t"),
    ("Expr::Cast.format", "BigQuery", "SELECT CAST(d AS STRING FORMAT 'YYYY') FROM t"),
    ("Expr::Like.any", "Snowflake", "SELECT name LIKE ANY ('a', 'b') FROM t"),
    ("Expr::Floor.field", "", "SELECT floor(d TO DAY) FROM t"),
    ("Expr::Collate", "", "SELECT name COLLATE \"C\" FROM t"),
    ("Interval.leading_precision", "", "SELECT INTERVAL '1' DAY(3)"),
    ("Interval.last_field", "", "SELECT INTERVAL '1' YEAR TO MONTH"),
    ("DataType::Timestamp", "", "SELECT CAST(d AS TIMESTAMP(4)) FROM t"),
    ("DataType::Time", "", "SELECT CAST(d AS TIME(3)) FROM t"),
    ("DataType::Varbinary", "", "SELECT CAST(name AS VARBINARY(3)) FROM t"),
    ("Update.from", "", "UPDATE t SET v = s.v FROM s WHERE t.id = s.id"),
    ("Update.returning", "", "UPDATE t SET v = 0 RETURNING id"),
    ("Update.output", "MsSQL", "UPDATE t SET v = 0 OUTPUT inserted.id"),
    ("Update.or", "SQLite", "UPDATE OR IGNORE t SET v = 0"),
    ("Update.order_by", "MySQL", "UPDATE t SET v = 0 ORDER BY id"),
    ("Update.limit", "MySQL", "UPDATE t SET v = 0 LIMIT 1"),
    ("Update.optimizer_hints", "MySQL", "UPDATE /*+ x */ t SET v = 0"),
    ("Update.table, function", "", "UPDATE t(5) SET v = 0"),
    ("Assignment.target, list", "", "UPDATE t SET (id, v) = (1, 2)"),
    ("Delete.tables", "MySQL", "DELETE t FROM t"),
    ("Delete.using", "", "DELETE FROM t USING s WHERE t.id = s.id"),
    ("Delete.returning", "", "DELETE FROM t RETURNING id"),
    ("Delete.output", "MsSQL", "DELETE FROM t OUTPUT deleted.id"),
    ("Delete.order_by", "MySQL", "DELETE FROM t ORDER BY id"),
    ("Delete.limit", "", "DELETE FROM t LIMIT 1"),
    ("Delete.optimizer_hints", "MySQL", "DELETE /*+ x */ FROM t"),
    ("Delete.from, several", "", "DELETE FROM t, s"),
    ("Merge.table, columns", "", "MERGE INTO t AS x (a, b) USING s ON x.a = s.id WHEN MATCHED THEN DELETE"),
    ("Merge.output", "", "MERGE INTO t USING s ON t.id = s.id WHEN MATCHED THEN DELETE OUTPUT deleted.id"),
    ("Merge.output", "", "MERGE INTO t USING s ON t.id = s.id WHEN MATCHED THEN DELETE RETURNING id"),
    ("Merge.optimizer_hints", "MySQL", "MERGE /*+ x */ INTO t USING s ON t.id = s.id WHEN MATCHED THEN DELETE"),
    ("MergeUpdateExpr.update_predicate", "", "MERGE INTO t USING s ON t.id = s.id WHEN MATCHED THEN UPDATE SET v = 0 WHERE t.id = 1"),
    ("MergeUpdateExpr.delete_predicate", "", "MERGE INTO t USING s ON t.id = s.id WHEN MATCHED THEN UPDATE SET v = 0 DELETE WHERE t.id = 1"),
    ("MergeUpdateExpr.kind", "", "MERGE INTO t USING s ON t.id = s.id WHEN MATCHED THEN UPDATE SET *"),
    ("MergeInsertExpr.insert_predicate", "", "MERGE INTO t USING s ON t.id = s.id WHEN NOT MATCHED THEN INSERT (id) VALUES (s.id) WHERE s.id = 1"),
    ("MergeInsertExpr.kind", "BigQuery", "MERGE INTO t USING s ON t.id = s.id WHEN NOT MATCHED THEN INSERT ROW"),
    ("Assignment.target, MERGE", "", "MERGE INTO t USING s ON t.id = s.id WHEN MATCHED THEN UPDATE SET st.v = 7"),
    ("Assignment.target, MERGE", "", "MERGE INTO t USING s ON t.id = s.id WHEN MATCHED THEN UPDATE SET v = 1, v = 2"),
    ("Insert.table_alias", "PostgreSQL", "INSERT INTO t AS x SELECT * FROM s"),
    ("Insert.partitioned", "Hive", "INSERT INTO t PARTITION (id = 1) SELECT * FROM s"),
    ("Insert.returning", "", "INSERT INTO t SELECT * FROM s RETURNING id"),
    ("Insert.on", "", "INSERT INTO t SELECT * FROM s ON CONFLICT DO NOTHING"),
    ("Insert, DEFAULT", "", "INSERT INTO dflt (id, v) VALUES (1, DEFAULT)"),
    ("Statement::Explain, nested", "", "EXPLAIN EXPLAIN SELECT 1"),
    ("Statement::AlterTable", "", "ALTER TABLE t ADD COLUMN x INT"),
];

/// Valid statements, which `check_statement` must not refuse.
#[rustfmt::skip]
const HONORED: &[(&str, &str)] = &[
    ("", "SELECT 1"),
    ("", "SELECT DISTINCT id, v + 1 AS x FROM t WHERE v > 1 AND name LIKE 'a%' ESCAPE '!' OR v IS NULL ORDER BY x DESC NULLS LAST LIMIT 10 OFFSET 5"),
    ("", "SELECT ALL id FROM t"),
    ("", "SELECT DISTINCT ON (id) id, v FROM t ORDER BY id, v"),
    ("", "SELECT * EXCLUDE (id) FROM t"),
    ("BigQuery", "SELECT * EXCEPT (id) REPLACE (v + 1 AS v) FROM t"),
    ("", "SELECT t.*, s.id AS sid FROM t JOIN s ON t.id = s.id LEFT JOIN u ON u.x = t.id"),
    ("", "SELECT * FROM t JOIN s USING (id) FULL OUTER JOIN u ON true CROSS JOIN u AS w"),
    ("", "SELECT * FROM t NATURAL JOIN s"),
    ("", "SELECT * FROM t LEFT SEMI JOIN s ON t.id = s.id"),
    ("", "SELECT * FROM t LEFT ANTI JOIN s ON t.id = s.id"),
    ("", "SELECT * FROM t, s AS x WHERE t.id = x.id"),
    ("", "SELECT * FROM (t JOIN s ON t.id = s.id) JOIN u ON u.x = t.id"),
    ("", "SELECT * FROM t, LATERAL (SELECT * FROM s WHERE s.id = t.id) AS x"),
    ("", "SELECT * FROM t CROSS JOIN LATERAL generate_series(1, 3) AS g(i)"),
    ("", "SELECT * FROM (SELECT id FROM t) AS x (a) WHERE a IN (SELECT id FROM s) AND NOT EXISTS (SELECT 1 FROM u WHERE u.x = a)"),
    ("", "WITH a AS (SELECT id FROM t), b (y) AS (SELECT id FROM a) SELECT * FROM a JOIN b ON a.id = b.y"),
    ("PostgreSQL", "WITH a AS MATERIALIZED (SELECT id FROM t) SELECT * FROM a, a AS b"),
    ("", "WITH a AS (SELECT id FROM t) SELECT ARRAY[id, 1], ARRAY[(SELECT max(id) FROM s)] FROM a"),
    ("", "WITH RECURSIVE c (n) AS (SELECT 1 UNION ALL SELECT n + 1 FROM c WHERE n < 5) SELECT * FROM c ORDER BY n LIMIT 3"),
    ("", "WITH RECURSIVE a AS (SELECT id FROM t LIMIT 3) SELECT * FROM a"),
    ("", "WITH RECURSIVE a AS ((SELECT 1 AS x UNION ALL SELECT 2 LIMIT 1)) SELECT * FROM a"),
    ("", "SELECT id FROM t UNION ALL SELECT id FROM s UNION SELECT x FROM u ORDER BY id"),
    ("", "SELECT id FROM t EXCEPT SELECT id FROM s INTERSECT SELECT x FROM u"),
    ("", "(SELECT id FROM t LIMIT 1) UNION BY NAME (SELECT id, v FROM s)"),
    ("", "VALUES (1, 'a'), (2, 'b')"),
    ("", "SELECT * FROM (VALUES (1, 'a')) AS x (n, s)"),
    ("", "SELECT id, count(*), sum(v), avg(v) FROM t GROUP BY id HAVING count(*) > 1"),
    ("", "SELECT id, count(*) FROM t GROUP BY ALL"),
    ("", "SELECT count(DISTINCT v), count(DISTINCT v) FILTER (WHERE id > 1), sum(ALL v) FROM t"),
    ("", "SELECT count(*) FILTER (WHERE id > 1), string_agg(name, ',' ORDER BY id DESC), array_agg(v ORDER BY v) FROM t"),
    ("", "SELECT first_value(v ORDER BY id) IGNORE NULLS, last_value(v ORDER BY id) RESPECT NULLS FROM t"),
    ("", "SELECT percentile_cont(0.5) WITHIN GROUP (ORDER BY v), approx_percentile_cont(v, 0.9), median(v) FROM t"),
    ("", "SELECT id, name, sum(v), grouping(id) FROM t GROUP BY GROUPING SETS ((id), (id, name), ())"),
    ("", "SELECT id, sum(v) FROM t GROUP BY ROLLUP (id)"),
    ("", "SELECT id, name, sum(v) FROM t GROUP BY CUBE (id, name)"),
    ("", "SELECT row_number() OVER (PARTITION BY id ORDER BY v), sum(v) OVER (ORDER BY id ROWS BETWEEN 1 PRECEDING AND CURRENT ROW) FROM t"),
    ("", "SELECT sum(v) FILTER (WHERE id > 1) OVER (PARTITION BY id), count(DISTINCT v) OVER () FROM t"),
    ("", "SELECT lag(v, 1, 0) IGNORE NULLS OVER (ORDER BY id), first_value(v) IGNORE NULLS OVER (ORDER BY id) FROM t"),
    ("", "SELECT sum(v) OVER w, rank() OVER (w ORDER BY v) FROM t WINDOW w AS (PARTITION BY id) ORDER BY max(v) OVER w"),
    ("", "SELECT sum(v) OVER (ORDER BY d RANGE BETWEEN INTERVAL '1' DAY PRECEDING AND CURRENT ROW) FROM t"),
    ("", "SELECT id FROM t QUALIFY row_number() OVER (PARTITION BY id ORDER BY v) = 1"),
    ("", "SELECT id FROM t WINDOW w AS (PARTITION BY id ORDER BY v) QUALIFY row_number() OVER w = 1"),
    ("", "SELECT id, unnest(tags) FROM t"),
    ("", "SELECT * FROM t CROSS JOIN unnest(t.tags) AS x (tag)"),
    ("", "SELECT * FROM unnest([1, 2], ['a', 'b']) AS x (n, s)"),
    ("", "SELECT * FROM generate_series(1, 10, 2)"),
    ("", "SELECT * FROM range(1, 10) AS r (i)"),
    ("DuckDB", "SELECT array_transform(tags, x -> x * 2) FROM t"),
    ("", "SELECT CASE WHEN v > 1 THEN 'a' ELSE 'b' END, CASE id WHEN 1 THEN 2 END, coalesce(v, 0), nullif(v, 0) FROM t"),
    ("", "SELECT CAST(v AS BIGINT) AS a, v::TEXT AS b, TRY_CAST(name AS INT) AS c, CAST(v AS DECIMAL(10, 2)) AS d, CAST(name AS VARCHAR) AS e, CAST(v AS DOUBLE) AS f, CAST(v AS FLOAT) AS g FROM t"),
    ("", "SELECT DATE '2020-01-01', TIMESTAMP '2020-01-01T00:00:00', INTERVAL '1' DAY, INTERVAL '1 month 2 days', - INTERVAL '1' DAY"),
    ("", "SELECT CAST(d AS TIMESTAMP(3)) AS a, CAST(d AS TIMESTAMP WITH TIME ZONE) AS b FROM t"),
    ("", "SELECT date_trunc('day', d), date_part('month', d) FROM t"),
    ("", "SELECT trim(name), trim(BOTH 'n' FROM name), trim(LEADING 'n' FROM name) FROM t"),
    ("BigQuery", "SELECT TRIM(name, 'n') FROM t"),
    ("", "SELECT ceil(1.5), floor(1.5), name || 'x', v % 2, v BETWEEN 1 AND 2, v IN (1, 2), name ~ 'a.*', name SIMILAR TO 'a%' FROM t"),
    ("", "SELECT tags[1], tags[1:2], st['v'], named_struct('a', 1), struct(1 AS a) AS x, {a: 1} AS y, MAP {'a': 1}, make_map('b', 1), [1, 2] FROM t"),
    ("", "SELECT v = ANY(tags), v = ANY (SELECT id FROM s), v > ALL (SELECT id FROM s) FROM t"),
    ("", "SELECT v IS DISTINCT FROM id, (v > 1) IS TRUE, (v > 1) IS NOT UNKNOWN FROM t"),
    ("", "SELECT (SELECT max(id) FROM s WHERE s.id = t.id), current_date, now() FROM t"),
    ("", "SELECT \"default\" FROM dflt"),
    ("", "SELECT default FROM dflt"),
    ("DuckDB", "FROM t SELECT id WHERE v > 1"),
    ("BigQuery", "SELECT * FROM t |> WHERE id > 1 |> EXTEND v + 1 AS x |> AGGREGATE sum(x) AS n GROUP BY id |> ORDER BY n DESC |> LIMIT 5"),
    ("", "SELECT id INTO x FROM t"),
    ("", "CREATE TABLE x (a INT PRIMARY KEY, b TEXT NOT NULL DEFAULT 'b', c INT UNIQUE)"),
    ("", "CREATE TABLE x AS SELECT * FROM t"),
    ("", "CREATE OR REPLACE VIEW x (a) AS SELECT id FROM t"),
    ("", "CREATE EXTERNAL TABLE x (a INT) STORED AS CSV LOCATION 'x.csv' OPTIONS ('format.has_header' 'true')"),
    ("", "COPY (SELECT id FROM t) TO 'x.parquet' STORED AS PARQUET"),
    ("", "CREATE SCHEMA IF NOT EXISTS x"),
    ("", "DROP TABLE IF EXISTS t"),
    ("", "DROP SCHEMA x CASCADE"),
    ("", "SET datafusion.execution.batch_size = 100"),
    ("", "RESET datafusion.execution.batch_size"),
    ("", "DESCRIBE t"),
    ("", "TRUNCATE TABLE t"),
    ("", "EXPLAIN SELECT * FROM t"),
    ("", "EXPLAIN ANALYZE SELECT * FROM t"),
    ("", "EXPLAIN ANALYZE INSERT INTO t SELECT * FROM s"),
    ("", "EXPLAIN DELETE FROM t WHERE id = 1"),
    ("", "EXPLAIN VERBOSE UPDATE t SET v = 0"),
    ("", "PREPARE p (INT) AS SELECT * FROM t WHERE id = $1"),
    ("", "EXECUTE p (1)"),
    ("", "INSERT INTO t SELECT * FROM s WHERE id > 1"),
    ("", "INSERT INTO t (id, v) VALUES (1, 2), (3, NULL)"),
    ("", "INSERT OVERWRITE t SELECT * FROM s"),
    ("", "DELETE FROM t"),
    ("", "DELETE FROM t WHERE t.id = 1 AND st.v > 2"),
    ("", "UPDATE t AS x SET v = x.id + 1, name = NULL WHERE x.id = 1"),
    ("", "UPDATE dflt SET v = \"default\""),
    ("", "MERGE INTO t AS x USING (SELECT id, max(v) FILTER (WHERE v > 1) AS v FROM s GROUP BY id) AS y ON x.id = y.id WHEN MATCHED AND y.v IS NULL THEN DELETE WHEN MATCHED THEN UPDATE SET v = y.v WHEN NOT MATCHED THEN INSERT (id, v) VALUES (y.id, y.v) WHEN NOT MATCHED BY SOURCE THEN UPDATE SET v = 0"),
];

struct Planner {
    state: SessionState,
}

impl Planner {
    async fn new() -> TestResult<Self> {
        let ctx = SessionContext::new();
        for table in ["t", "s"] {
            ctx.sql(&format!(
                "CREATE TABLE {table} (
                    id INT, v INT, name TEXT, tags INT[], st STRUCT<v INT>, d TIMESTAMP
                )"
            ))
            .await?;
        }
        ctx.sql("CREATE TABLE u (x INT)").await?;
        ctx.sql("CREATE TABLE dflt (id INT, v INT, \"default\" INT)")
            .await?;
        Ok(Self { state: ctx.state() })
    }

    fn parse(&self, dialect: &str, sql: &str) -> TestResult<Statement> {
        let dialect = match dialect {
            "" => Dialect::Generic,
            dialect => dialect.parse()?,
        };
        Ok(self.state.sql_to_statement(sql, &dialect)?)
    }

    fn check(&self, statement: &Statement) -> Result<(), String> {
        check_statement(&self.state, statement).map_err(|e| e.to_string())
    }

    async fn plan(&self, statement: Statement) -> Result<(), String> {
        let plan = self.state.statement_to_plan(statement).await;
        plan.map(|_| ()).map_err(|e| e.to_string())
    }
}

#[tokio::test]
async fn refuses_what_the_planner_ignores() -> TestResult {
    let planner = Planner::new().await?;
    let mut wrong = vec![];
    for (part, dialect, sql) in IGNORED {
        let statement = planner.parse(dialect, sql)?;
        let checked = planner.check(&statement);
        let planned = planner.plan(statement).await;
        if checked.is_ok() || planned.is_err() {
            wrong.push(format!("{part}: {sql}: {checked:?}, {planned:?}"));
        }
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
    Ok(())
}

#[tokio::test]
async fn leaves_what_the_planner_refuses() -> TestResult {
    let planner = Planner::new().await?;
    let mut wrong = vec![];
    for (part, dialect, sql) in REFUSED_BY_DATAFUSION {
        let Ok(statement) = planner.parse(dialect, sql) else {
            wrong.push(format!("{part}: {sql} doesn't parse"));
            continue;
        };
        if planner.plan(statement).await.is_ok() {
            wrong.push(format!("{part}: {sql}"));
        }
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
    Ok(())
}

#[tokio::test]
async fn passes_valid_statements() -> TestResult {
    let planner = Planner::new().await?;
    let mut wrong = vec![];
    for (dialect, sql) in HONORED {
        let statement = match planner.parse(dialect, sql) {
            Ok(statement) => statement,
            Err(error) => {
                wrong.push(format!("{sql}: {error}"));
                continue;
            }
        };
        let checked = planner.check(&statement);
        let planned = planner.plan(statement).await;
        if checked.is_err() || planned.is_err() {
            wrong.push(format!("{sql}: {checked:?}, {planned:?}"));
        }
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
    Ok(())
}

#[tokio::test]
async fn long_chains_do_not_overflow_the_stack() -> TestResult {
    let planner = Planner::new().await?;
    for (first, next) in [
        ("SELECT * FROM t WHERE id = 0", " OR id = 1"),
        ("SELECT 1", " UNION ALL SELECT 1"),
    ] {
        let sql = format!("{first}{}", next.repeat(2_000));
        planner.check(&planner.parse("", &sql)?)?;
    }
    Ok(())
}
