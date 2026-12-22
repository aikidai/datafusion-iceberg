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

//! Which `UPDATE` and `DELETE` statements run, that those do all they say, and how.

use std::collections::HashMap;
use std::error::Error;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use datafusion::arrow::array::{
    ArrayRef, AsArray, BooleanArray, Float64Array, Int32Array, ListArray, RecordBatch,
    StructArray,
};
use datafusion::arrow::datatypes::{
    DataType, Field, Int32Type, Schema as ArrowSchema, UInt64Type,
};
use datafusion::common::Result as DataFusionResult;
use datafusion::datasource::empty::EmptyTable;
use datafusion::datasource::provider_as_source;
use datafusion::execution::context::{SessionConfig, SessionContext};
use datafusion::execution::memory_pool::{
    MemoryConsumer, MemoryPool, MemoryReservation, UnboundedMemoryPool,
};
use datafusion::execution::runtime_env::RuntimeEnvBuilder;
use datafusion::logical_expr::{
    ColumnarValue, LogicalPlan, LogicalPlanBuilder, Volatility, WriteOp, col, create_udf,
    dml::DmlStatement, lit,
};
use datafusion::physical_plan::{collect, displayable};
use iceberg::spec::{
    DataContentType, DataFile, FormatVersion, ListType, NestedField, PrimitiveType,
    Schema, StructType, Transform, Type,
};
use iceberg::table::Table;
use iceberg::transaction::{AddColumn, ApplyTransactionAction, Transaction};
use iceberg::{Catalog, CommitErrorKind, ErrorKind, TableCreation, TableIdent};
use iceberg_datafusion::sql::create_logical_plan;
use iceberg_datafusion::{
    IcebergCatalogProvider, IcebergDataFusionConfig, from_datafusion_error,
    prepare_row_changes,
};
use iceberg_datafusion_test_tools::{FixtureCatalog, FixtureTable};

type TestResult<T = ()> = Result<T, Box<dyn Error + Send + Sync>>;

const MERGE_ON_READ: &str = "merge-on-read";
const COPY_ON_WRITE: &str = "copy-on-write";
const VERSIONS: [FormatVersion; 2] = [FormatVersion::V2, FormatVersion::V3];

/// `iceberg.ns.t`, with a column for each kind of type.
struct TestTable {
    _fixtures: FixtureCatalog,
    catalog: Arc<dyn Catalog>,
    ident: TableIdent,
    ctx: SessionContext,
}

impl TestTable {
    async fn build(
        version: FormatVersion,
        properties: &[(&str, &str)],
        ctx: SessionContext,
    ) -> TestResult<(Self, FixtureTable)> {
        let fixtures = FixtureCatalog::try_new().await?;
        let int = || Type::Primitive(PrimitiveType::Int);
        let st = StructType::new(vec![NestedField::optional(10, "a", int()).into()]);
        let element = NestedField::list_element(11, int(), false).into();
        let double = Type::Primitive(PrimitiveType::Double);
        let schema = Schema::builder()
            .with_fields(vec![
                NestedField::required(1, "id", int()).into(),
                NestedField::optional(2, "v", int()).into(),
                NestedField::optional(3, "V", int()).into(),
                NestedField::optional(4, "a", int()).into(),
                NestedField::optional(5, "st", Type::Struct(st)).into(),
                NestedField::optional(6, "tags", Type::List(ListType::new(element)))
                    .into(),
                NestedField::optional(7, "f", double).into(),
            ])
            .build()?;
        let ident = TableIdent::from_strs(["ns", "t"])?;
        let mut table = fixtures
            .table(ident.clone(), schema)
            .format_version(version);
        for (key, value) in properties {
            table = table.property(*key, *value);
        }
        let fixture = table.create().await?;
        let catalog = fixtures.catalog();
        let provider = IcebergCatalogProvider::catalog_builder(Arc::clone(&catalog));
        ctx.register_catalog("iceberg", Arc::new(provider.build().await?));
        let table = Self {
            _fixtures: fixtures,
            catalog,
            ident,
            ctx,
        };
        Ok((table, fixture))
    }

    /// Two files with three rows each, `id` 1 to 6 and `v` 10 to 60.
    async fn with_rows(
        version: FormatVersion,
        properties: &[(&str, &str)],
    ) -> TestResult<Self> {
        let (table, _) = Self::build(version, properties, session()).await?;
        for ids in [[1, 2, 3], [4, 5, 6]] {
            table.ctx.register_batch("new_rows", rows(ids)?)?;
            let insert = "INSERT INTO iceberg.ns.t SELECT * FROM new_rows";
            assert_eq!(table.run(insert).await?, 3);
            table.ctx.deregister_table("new_rows")?;
        }
        Ok(table)
    }

    async fn load(&self) -> TestResult<Table> {
        Ok(self.catalog.load_table(&self.ident).await?)
    }

    async fn run(&self, sql: &str) -> TestResult<u64> {
        let plan = create_logical_plan(&self.ctx.state(), sql).await?;
        self.run_plan(plan).await
    }

    async fn run_plan(&self, plan: LogicalPlan) -> TestResult<u64> {
        let batches = self.ctx.execute_logical_plan(plan).await?.collect().await?;
        Ok(batches[0].column(0).as_primitive::<UInt64Type>().value(0))
    }

    async fn explain(&self, sql: &str) -> TestResult<String> {
        let state = self.ctx.state();
        let plan = create_logical_plan(&state, sql).await?;
        let plan = state.create_physical_plan(&plan).await?;
        Ok(displayable(plan.as_ref()).indent(true).to_string())
    }

    async fn query(&self, sql: &str) -> TestResult<Vec<Option<i32>>> {
        let batches = self.ctx.sql(sql).await?.collect().await?;
        let columns = batches
            .iter()
            .map(|b| b.column(0).as_primitive::<Int32Type>());
        Ok(columns.flat_map(|column| column.iter()).collect())
    }

    async fn ids(&self) -> TestResult<Vec<Option<i32>>> {
        self.query("SELECT id FROM iceberg.ns.t ORDER BY id").await
    }

    async fn files(&self, content: DataContentType) -> TestResult<Vec<DataFile>> {
        let table = self.load().await?;
        let Some(snapshot) = table.metadata().current_snapshot() else {
            return Ok(vec![]);
        };
        let mut files = vec![];
        for manifest in table.manifest_list_reader(snapshot).load().await?.entries() {
            let manifest = table.manifest_reader().read(manifest).await?;
            let live = manifest.entries().iter().filter(|entry| entry.is_alive());
            files.extend(live.map(|entry| entry.data_file().clone()));
        }
        files.retain(|file| file.content_type() == content);
        Ok(files)
    }
}

fn rows(ids: [i32; 3]) -> TestResult<RecordBatch> {
    let ints = |value: fn(i32) -> Option<i32>| -> ArrayRef {
        Arc::new(Int32Array::from_iter(ids.map(value)))
    };
    let a = Arc::new(Field::new("a", DataType::Int32, true));
    let st = StructArray::from(vec![(a, ints(Some))]);
    let tags = ids.map(|id| (id % 2 != 0).then_some([Some(1), Some(2)]));
    let f = [
        Some(1.5),
        Some(-0.0),
        Some(f64::NAN),
        Some(2.5),
        None,
        Some(0.0),
    ];
    let f = ids.map(|id| f[id as usize - 1]);
    Ok(RecordBatch::try_from_iter_with_nullable([
        ("id", ints(Some), false),
        ("v", ints(|id| (id < 6).then_some(id * 10)), true),
        ("V", ints(Some), true),
        ("a", ints(|_| Some(0)), true),
        ("st", Arc::new(st) as ArrayRef, true),
        (
            "tags",
            Arc::new(ListArray::from_iter_primitive::<Int32Type, _, _>(tags)),
            true,
        ),
        ("f", Arc::new(Float64Array::from_iter(f)), true),
    ])?)
}

fn session() -> SessionContext {
    let config = SessionConfig::new()
        .with_option_extension(IcebergDataFusionConfig::default())
        .with_target_partitions(3);
    SessionContext::new_with_config(config)
}

const MERGE_ON_READ_ALWAYS: [(&str, &str); 2] = [
    ("write.delete.mode", MERGE_ON_READ),
    ("write.update.mode", MERGE_ON_READ),
];

/// Each of these would change other rows or columns than it names if it ran.
#[tokio::test]
async fn refuses_statements_that_would_run_only_partly() -> TestResult {
    for version in VERSIONS {
        let table = TestTable::with_rows(version, &[]).await?;
        let snapshot = table.load().await?.metadata().current_snapshot_id();
        for (sql, message) in [
            (
                "DELETE FROM iceberg.ns.t TABLESAMPLE (10 PERCENT)",
                "TABLESAMPLE",
            ),
            ("DELETE FROM iceberg.ns.t PARTITION (p0)", "PARTITION"),
            ("DELETE FROM iceberg.ns.t(5) WHERE id = 1", "arguments"),
            (
                "DELETE FROM iceberg.ns.t AS x (v, id) WHERE id = 1",
                "columns in the alias",
            ),
            ("DELETE FROM iceberg.ns.t AS st WHERE st.a = 1", "alias"),
            ("DELETE FROM iceberg.ns.t LIMIT 1", "Delete-limit"),
            ("DELETE FROM iceberg.ns.t ORDER BY id LIMIT 1", "Delete-order-by"),
            ("DELETE FROM iceberg.ns.t RETURNING id", "Delete-returning"),
            ("DELETE FROM iceberg.ns.t USING iceberg.ns.t AS u", "Using clause"),
            ("DELETE FROM iceberg.ns.t, iceberg.ns.t", "single table"),
            (
                "DELETE FROM iceberg.ns.t JOIN iceberg.ns.t AS u ON true",
                "joins",
            ),
            (
                "EXPLAIN DELETE FROM iceberg.ns.t PARTITION (p0)",
                "PARTITION",
            ),
            ("DELETE FROM iceberg.ns.t WHERE random() < 0.5", "volatile"),
            (
                "DELETE FROM iceberg.ns.t WHERE random() < 0.5 AND random() < 0.5",
                "volatile",
            ),
            (
                "UPDATE iceberg.ns.t SET v = 0 WHERE random() < 0.5",
                "volatile",
            ),
            ("DELETE FROM iceberg.ns.t WHERE id = $1", "parameters"),
            ("UPDATE iceberg.ns.t SET v = $1", "parameters"),
            (
                "DELETE FROM iceberg.ns.t WHERE id IN (SELECT 1)",
                "subqueries",
            ),
            (
                "DELETE FROM iceberg.ns.t WHERE EXISTS (SELECT 1 WHERE false)",
                "subqueries",
            ),
            (
                "DELETE FROM iceberg.ns.t WHERE id = (SELECT 1)",
                "subqueries",
            ),
            ("UPDATE iceberg.ns.t SET v = (SELECT 1)", "subqueries"),
            (
                "UPDATE iceberg.ns.t TABLESAMPLE (10 PERCENT) SET v = 0",
                "TABLESAMPLE",
            ),
            ("UPDATE iceberg.ns.t PARTITION (p0) SET v = 0", "PARTITION"),
            (
                "UPDATE iceberg.ns.t AS x (v, id) SET a = x.id",
                "columns in the alias",
            ),
            ("UPDATE iceberg.ns.t SET st.a = 77", "st.a"),
            ("UPDATE iceberg.ns.t SET nosuch.v = 0", "nosuch.v"),
            ("UPDATE iceberg.ns.t AS x SET t.v = 0", "t.v"),
            (
                "UPDATE iceberg.ns.t SET v = 1, v = 2",
                "column v more than once",
            ),
            (
                "UPDATE iceberg.ns.t SET v = 1, V = 2",
                "column V more than once",
            ),
            (
                "UPDATE iceberg.ns.t SET v = 1, t.v = 2",
                "column t.v more than once",
            ),
            ("UPDATE iceberg.ns.t SET (v, a) = (1, 2)", "Tuples"),
            ("UPDATE iceberg.ns.t SET nosuch = 0", "nosuch"),
            (
                "UPDATE iceberg.ns.t SET v = 0 FROM iceberg.ns.t AS u",
                "FROM",
            ),
            ("UPDATE iceberg.ns.t SET v = 0 RETURNING id", "Update-returning"),
            ("UPDATE iceberg.ns.t SET v = 0 LIMIT 1", "Update-limit"),
            ("UPDATE iceberg.ns.t SET v = DEFAULT", "DEFAULT"),
            (
                "DELETE FROM iceberg.ns.t WHERE coalesce(v, 0) FILTER (WHERE id < 3) >= 0",
                "FILTER on the scalar function coalesce",
            ),
            (
                "UPDATE iceberg.ns.t SET v = abs(v) FILTER (WHERE id = 1)",
                "FILTER on the scalar function abs",
            ),
            (
                "MERGE INTO iceberg.ns.t AS t USING iceberg.ns.t AS s TABLESAMPLE (10 PERCENT)
                 ON t.id = s.id WHEN MATCHED THEN DELETE",
                "TABLESAMPLE",
            ),
            (
                "MERGE INTO iceberg.ns.t AS t
                 USING (SELECT * FROM iceberg.ns.t TABLESAMPLE (10 PERCENT)) AS s
                 ON t.id = s.id WHEN MATCHED THEN DELETE",
                "TABLESAMPLE",
            ),
            (
                "MERGE INTO iceberg.ns.t AS t USING iceberg.ns.t AS s
                 ON t.id = s.id AND coalesce(s.v, 0) FILTER (WHERE s.id = 1) >= 0
                 WHEN MATCHED THEN DELETE",
                "FILTER on the scalar function coalesce",
            ),
            (
                "MERGE INTO iceberg.ns.t AS t USING iceberg.ns.t AS s ON t.id = s.id
                 WHEN MATCHED THEN UPDATE SET v = DEFAULT",
                "DEFAULT",
            ),
            ("EXPLAIN ANALYZE DELETE FROM iceberg.ns.t", "Use EXPLAIN"),
            (
                "EXPLAIN (ANALYZE, VERBOSE) UPDATE iceberg.ns.t SET v = 0",
                "Use EXPLAIN",
            ),
            (
                "EXPLAIN ANALYZE MERGE INTO iceberg.ns.t AS t USING iceberg.ns.t AS s
                 ON t.id = s.id WHEN MATCHED THEN DELETE",
                "Use EXPLAIN",
            ),
            (
                "UPDATE iceberg.ns.t JOIN iceberg.ns.t AS u ON true SET v = 0",
                "joins",
            ),
        ] {
            let error = match table.run(sql).await {
                Ok(count) => panic!("{sql} changed {count} rows"),
                Err(error) => error.to_string(),
            };
            assert!(error.contains(message), "{sql}: {error}");
        }
        assert_eq!(
            table.load().await?.metadata().current_snapshot_id(),
            snapshot
        );
    }
    Ok(())
}

/// DataFusion's own planner checks none of the above, so its plans never run.
#[tokio::test]
async fn refuses_statements_planned_elsewhere() -> TestResult {
    let table = TestTable::with_rows(FormatVersion::V3, &[]).await?;
    for sql in [
        "DELETE FROM iceberg.ns.t",
        "DELETE FROM iceberg.ns.t TABLESAMPLE (10 PERCENT)",
        "UPDATE iceberg.ns.t SET v = 0",
        "MERGE INTO iceberg.ns.t AS t USING iceberg.ns.t AS s ON t.id = s.id
         WHEN MATCHED THEN DELETE",
    ] {
        for sql in [sql.to_string(), format!("EXPLAIN ANALYZE {sql}")] {
            let error = table.ctx.sql(&sql).await?.collect().await.unwrap_err();
            assert!(error.to_string().contains("create_logical_plan"), "{error}");
        }
        let plan = table.ctx.state().create_logical_plan(sql).await?;
        let plan = LogicalPlanBuilder::from(plan)
            .explain(false, true)?
            .build()?;
        let error = prepare_row_changes(&table.ctx.state(), plan).unwrap_err();
        assert!(error.to_string().contains("Use EXPLAIN"), "{error}");
    }
    assert_eq!(table.ids().await?.len(), 6);
    Ok(())
}

#[tokio::test]
async fn resolves_set_targets_as_identifiers() -> TestResult {
    for version in VERSIONS {
        for (sql, v, upper) in [
            ("UPDATE iceberg.ns.t SET V = 0", 0, 1),
            ("UPDATE iceberg.ns.t SET \"V\" = 0", 10, 0),
            ("UPDATE iceberg.ns.t SET v = 0, \"V\" = 5", 0, 5),
            ("UPDATE iceberg.ns.t SET T.v = 0", 0, 1),
            ("UPDATE iceberg.ns.t SET iceberg.ns.t.v = 0", 0, 1),
            ("UPDATE iceberg.ns.t AS X SET x.V = x.id - 1", 0, 1),
        ] {
            let table = TestTable::with_rows(version, &[]).await?;
            assert_eq!(table.run(sql).await?, 6);
            let row = |column: &str| {
                format!("SELECT \"{column}\" FROM iceberg.ns.t WHERE id = 1")
            };
            assert_eq!(table.query(&row("v")).await?, [Some(v)], "{sql}");
            assert_eq!(table.query(&row("V")).await?, [Some(upper)], "{sql}");
        }
    }
    Ok(())
}

/// A condition deletes and updates the rows a query returns, whatever the optimizer makes
/// of it.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn conditions_match_the_rows_of_a_query() -> TestResult {
    let conditions = [
        "coalesce(v, 0) = 0",
        "v * 2 > 10 AND v * 2 < 60",
        "abs(v) = 10 OR abs(v) = 20",
        "st['a'] = 2",
        "st['a'] > 1 AND st['a'] < 5 AND a = 0",
        "st IS NULL",
        "st IS NOT NULL AND id > 4",
        "tags IS NULL",
        "tags IS NOT NULL OR id = 2",
        "NOT (tags IS NULL)",
        "f NOT IN (1.5, 2.5)",
        "f NOT IN (0.0, 1.5, 2.5, 3.5, 4.5)",
        "f IN (0.0, 1.5)",
        "f <> 'NaN'",
        "f NOT IN ('inf', 1.5, 3.5, 4.5, 5.5)",
        "v <> 10 AND 100 / (v - 10) > 0",
        "100 / (v - 10) > 0 AND v <> 10",
        "id > 1 AND id > 1",
        "v = 10 OR v IS NULL",
        "id BETWEEN 2 AND 3 AND now() > '2020-01-01'",
        "id < 0",
        "id = 1 AND id = 2",
        "NULL",
        "false",
        "true",
    ];
    for version in VERSIONS {
        for (properties, pushdown) in [
            (&[] as &[_], false),
            (&[], true),
            (&MERGE_ON_READ_ALWAYS, false),
            (&MERGE_ON_READ_ALWAYS, true),
        ] {
            for condition in conditions {
                let context =
                    format!("{version:?} {properties:?} {pushdown} {condition}");
                let table = TestTable::with_rows(version, properties).await?;
                let set = "SET datafusion.execution.parquet.pushdown_filters";
                table.ctx.sql(&format!("{set} = {pushdown}")).await?;
                let query =
                    format!("SELECT id FROM iceberg.ns.t WHERE {condition} ORDER BY id");
                let matching = table
                    .query(&query)
                    .await
                    .map_err(|e| format!("{context}: {e}"))?;
                let snapshots = table.load().await?.metadata().snapshots().count();

                let update = format!(
                    "UPDATE iceberg.ns.t SET a = v + 1, v = v + 1 WHERE {condition}"
                );
                let count = table
                    .run(&update)
                    .await
                    .map_err(|e| format!("{context}: {e}"))?;
                assert_eq!(count as usize, matching.len(), "{context}");
                let updated = "SELECT id FROM iceberg.ns.t \
                               WHERE a IS DISTINCT FROM 0 ORDER BY id";
                assert_eq!(table.query(updated).await?, matching, "{context}");
                let undo = "UPDATE iceberg.ns.t SET a = 0, v = v - 1 \
                            WHERE a IS DISTINCT FROM 0";
                table.run(undo).await?;

                let delete = format!("DELETE FROM iceberg.ns.t WHERE {condition}");
                let count = table.run(&delete).await?;
                assert_eq!(count as usize, matching.len(), "{context}");
                let mut remaining: Vec<_> = (1..=6).map(Some).collect();
                remaining.retain(|id| !matching.contains(id));
                assert_eq!(table.ids().await?, remaining, "{context}");
                let commits = if matching.is_empty() { 0 } else { 3 };
                let after = table.load().await?.metadata().snapshots().count();
                assert_eq!(after, snapshots + commits, "{context}");
            }
        }
    }
    Ok(())
}

/// Plans that weren't made from SQL can hold nodes that change which rows a statement
/// affects.
#[tokio::test]
async fn refuses_plans_with_more_than_a_filter() -> TestResult {
    let table = TestTable::with_rows(FormatVersion::V3, &[]).await?;
    let state = table.ctx.state();
    let sql = "SELECT * FROM iceberg.ns.t";
    let LogicalPlan::Projection(select) = state.create_logical_plan(sql).await? else {
        return Err("not a projection".into());
    };
    let LogicalPlan::TableScan(scan) = select.input.as_ref() else {
        return Err("not a scan".into());
    };
    let dml = |op: WriteOp, input: LogicalPlan| {
        let (name, source) = (scan.table_name.clone(), Arc::clone(&scan.source));
        LogicalPlan::Dml(DmlStatement::new(name, source, op, Arc::new(input)))
    };
    let rows = || LogicalPlanBuilder::from(select.input.as_ref().clone());
    let all = || select.expr.clone();
    let fetching = |fetch, skip| {
        let mut scan = scan.clone();
        (scan.fetch, scan.skip) = (fetch, skip);
        LogicalPlan::TableScan(scan)
    };
    for input in [
        rows().limit(0, Some(1))?.build()?,
        rows().limit(1, None)?.build()?,
        rows()
            .sort_with_limit(vec![col("id").sort(true, true)], Some(1))?
            .build()?,
        rows()
            .project(all())?
            .filter(col("id").eq(lit(1)))?
            .build()?,
        rows().distinct()?.build()?,
        fetching(Some(1), None),
        fetching(None, Some(1)),
    ] {
        let update = LogicalPlanBuilder::from(input.clone())
            .project(all())?
            .build()?;
        for plan in [dml(WriteOp::Delete, input), dml(WriteOp::Update, update)] {
            let error = prepare_row_changes(&state, plan).unwrap_err().to_string();
            assert!(
                error.contains("only support a plan that filters"),
                "{error}"
            );
        }
    }
    let other_table =
        LogicalPlanBuilder::scan("iceberg.ns.other", Arc::clone(&scan.source), None)?;
    let columns = Arc::new(ArrowSchema::new(vec![Field::new(
        "id",
        DataType::Int32,
        true,
    )]));
    let other_columns = LogicalPlanBuilder::scan(
        scan.table_name.clone(),
        provider_as_source(Arc::new(EmptyTable::new(columns))),
        None,
    )?;
    for input in [other_table, other_columns] {
        let input = input.filter(col("id").eq(lit(1)))?.build()?;
        let plan = dml(WriteOp::Delete, input);
        let error = prepare_row_changes(&state, plan).unwrap_err().to_string();
        assert!(
            error.contains("only support a plan that filters"),
            "{error}"
        );
    }
    let partial = rows().project(vec![col("id")])?.build()?;
    let error = prepare_row_changes(&state, dml(WriteOp::Update, partial)).unwrap_err();
    assert!(error.to_string().contains("exactly the columns"), "{error}");

    let input = rows()
        .filter(col("id").gt(lit(4)))?
        .filter(col("v").is_null())?;
    let plan = prepare_row_changes(&state, dml(WriteOp::Delete, input.build()?))?;
    // Preparing or optimizing twice changes nothing.
    let plan = prepare_row_changes(&state, plan)?;
    let plan = state.optimize(&plan)?;
    assert_eq!(table.run_plan(plan).await?, 1);
    let mut scan = scan.clone();
    scan.filters = vec![col("id").lt(lit(3))];
    let plan = dml(WriteOp::Delete, LogicalPlan::TableScan(scan));
    assert_eq!(table.run_plan(prepare_row_changes(&state, plan)?).await?, 2);
    assert_eq!(table.ids().await?, [3, 4, 5].map(Some));
    Ok(())
}

/// Files are removed by name, and the number of deleted rows comes from their metadata.
#[tokio::test]
async fn deletes_all_rows_without_a_scan() -> TestResult {
    for version in VERSIONS {
        for sql in [
            "DELETE FROM iceberg.ns.t",
            "DELETE FROM iceberg.ns.t WHERE true",
            "DELETE FROM iceberg.ns.t WHERE 1 = 1 OR v = 3",
        ] {
            let table = TestTable::with_rows(version, &MERGE_ON_READ_ALWAYS).await?;
            assert_eq!(table.run("DELETE FROM iceberg.ns.t WHERE id = 2").await?, 1);
            let plan = table.explain(sql).await?;
            assert!(plan.contains("IcebergDeleteAllSink"), "{plan}");
            assert!(!plan.contains("DataSourceExec"), "{plan}");
            assert_eq!(table.run(sql).await?, 5, "{sql}");
            for content in [DataContentType::Data, DataContentType::PositionDeletes] {
                assert_eq!(table.files(content).await?, [], "{sql}");
            }
            let snapshots = table.load().await?.metadata().snapshots().count();
            assert_eq!(table.run(sql).await?, 0);
            assert_eq!(
                table.load().await?.metadata().snapshots().count(),
                snapshots
            );
        }
    }
    let table = TestTable::with_rows(FormatVersion::V3, &[]).await?;
    let state = table.ctx.state();
    let plan = create_logical_plan(&state, "DELETE FROM iceberg.ns.t").await?;
    let plan = state.create_physical_plan(&plan).await?;
    table
        .run("UPDATE iceberg.ns.t SET v = 0 WHERE id = 1")
        .await?;
    assert!(collect(plan, state.task_ctx()).await.is_err());
    assert_eq!(table.ids().await?.len(), 6);
    Ok(())
}

/// Unlike other statements, it writes no files that need a partition.
#[tokio::test]
async fn deletes_all_rows_after_a_partition_spec_change() -> TestResult {
    for version in VERSIONS {
        let table = TestTable::with_rows(version, &[]).await?;
        let state = table.ctx.state();
        let plan = create_logical_plan(&state, "DELETE FROM iceberg.ns.t").await?;
        let plan = state.create_physical_plan(&plan).await?;
        let tx = Transaction::new(&table.load().await?);
        tx.update_partition_spec()
            .add_field("id_bucket", "id", Transform::Bucket(4))
            .apply(tx)?
            .commit(table.catalog.as_ref())
            .await?;
        collect(plan, state.task_ctx()).await?;
        assert_eq!(table.ids().await?, []);
        assert_eq!(table.files(DataContentType::Data).await?, []);
        table
            .run("INSERT INTO iceberg.ns.t (id) VALUES (7)")
            .await?;
        assert_eq!(table.ids().await?, [Some(7)]);
    }
    Ok(())
}

/// A logical plan has the columns of the table as it was, but reads its current rows.
#[tokio::test]
async fn logical_plans_run_on_the_current_table() -> TestResult {
    for sql in [
        "DELETE FROM iceberg.ns.t WHERE id <= 2",
        "UPDATE iceberg.ns.t SET v = 0 WHERE id <= 2",
        "MERGE INTO iceberg.ns.t AS t USING (VALUES (0), (1), (2)) AS s(id) ON t.id = s.id
         WHEN MATCHED THEN DELETE",
    ] {
        let table = TestTable::with_rows(FormatVersion::V3, &[]).await?;
        let plan = create_logical_plan(&table.ctx.state(), sql).await?;
        table
            .run("INSERT INTO iceberg.ns.t (id) VALUES (0)")
            .await?;
        assert_eq!(table.run_plan(plan.clone()).await?, 3, "{sql}");

        let tx = Transaction::new(&table.load().await?);
        let int = Type::Primitive(PrimitiveType::Int);
        tx.update_schema()
            .add_column(AddColumn::optional("new", int))
            .apply(tx)?
            .commit(table.catalog.as_ref())
            .await?;
        let error = table.ctx.execute_logical_plan(plan).await?.collect().await;
        let error = from_datafusion_error(error.unwrap_err());
        let stale = ErrorKind::Commit(CommitErrorKind::StaleSnapshot);
        assert_eq!(error.kind(), stale, "{error}");
    }
    Ok(())
}

/// DataFusion can take a null of one timestamp type for a null of the other.
#[tokio::test]
async fn sets_timestamps_with_and_without_time_zone_to_null() -> TestResult {
    let table = TestTable::with_rows(FormatVersion::V3, &[]).await?;
    let time = Type::Primitive(PrimitiveType::Timestamp);
    let instant = Type::Primitive(PrimitiveType::Timestamptz);
    let schema = Schema::builder()
        .with_fields(vec![
            NestedField::optional(1, "time", time).into(),
            NestedField::optional(2, "instant", instant).into(),
        ])
        .build()?;
    let creation = TableCreation::builder()
        .name("times".to_string())
        .schema(schema)
        .build();
    let namespace = table.ident.namespace();
    table.catalog.create_table(namespace, creation).await?;
    let times = "'2020-01-01T00:00:00', '2020-01-01T00:00:00Z'";
    for sql in [
        format!("INSERT INTO iceberg.ns.times VALUES ({times})"),
        "UPDATE iceberg.ns.times SET time = NULL, instant = NULL".to_string(),
        "UPDATE iceberg.ns.times SET time = '2020-01-01T00:00:00',
         instant = '2020-01-01T00:00:00Z'"
            .to_string(),
        format!(
            "MERGE INTO iceberg.ns.times AS t USING (VALUES (1)) AS s(id) ON t.time IS NULL
             WHEN NOT MATCHED THEN INSERT (time, instant) VALUES ({times})"
        ),
    ] {
        assert_eq!(table.run(&sql).await?, 1, "{sql}");
    }
    Ok(())
}

/// A statement planned for a dropped table doesn't change a new one with its name.
#[tokio::test]
async fn never_changes_a_recreated_table() -> TestResult {
    for version in VERSIONS {
        for properties in [&[] as &[_], &MERGE_ON_READ_ALWAYS] {
            for sql in [
                "DELETE FROM iceberg.ns.t",
                "DELETE FROM iceberg.ns.t WHERE id = 1",
                "UPDATE iceberg.ns.t SET v = 0 WHERE id = 1",
            ] {
                let table = TestTable::with_rows(version, properties).await?;
                let state = table.ctx.state();
                let plan = create_logical_plan(&state, sql).await?;
                let plan = state.create_physical_plan(&plan).await?;
                let schema = table.load().await?.metadata().current_schema().clone();
                table.catalog.drop_table(&table.ident).await?;
                let creation = TableCreation::builder()
                    .name(table.ident.name().to_string())
                    .schema(schema.as_ref().clone())
                    .build();
                let namespace = table.ident.namespace();
                table.catalog.create_table(namespace, creation).await?;
                let error = collect(plan, state.task_ctx()).await.unwrap_err();
                let replaced = ErrorKind::Commit(CommitErrorKind::TableReplaced);
                assert_eq!(from_datafusion_error(error).kind(), replaced, "{sql}");
                assert_eq!(table.load().await?.metadata().snapshots().count(), 0);
            }
        }
    }
    Ok(())
}

#[tokio::test]
async fn each_statement_has_its_own_mode() -> TestResult {
    let statements = [
        ("write.delete.mode", "DELETE FROM iceberg.ns.t WHERE id = 1"),
        (
            "write.update.mode",
            "UPDATE iceberg.ns.t SET v = 0 WHERE id = 1",
        ),
        (
            "write.merge.mode",
            "MERGE INTO iceberg.ns.t AS t USING (VALUES (1)) AS s(id) ON t.id = s.id
             WHEN MATCHED THEN UPDATE SET v = 0",
        ),
    ];
    for (mode, sql) in statements {
        for (property, _) in statements {
            for others in [None, Some(COPY_ON_WRITE)] {
                let mut properties = vec![(property, MERGE_ON_READ)];
                properties.extend(others.into_iter().flat_map(|others| {
                    let rest = statements.iter().filter(|(p, _)| *p != property);
                    rest.map(move |(p, _)| (*p, others))
                }));
                let table = TestTable::with_rows(FormatVersion::V3, &properties).await?;
                assert_eq!(table.run(sql).await?, 1);
                let vectors = table.files(DataContentType::PositionDeletes).await?.len();
                assert_eq!(vectors, usize::from(mode == property), "{property} {sql}");
            }
        }
        let table = TestTable::with_rows(FormatVersion::V3, &[]).await?;
        assert_eq!(table.run(sql).await?, 1);
        assert_eq!(
            table.files(DataContentType::PositionDeletes).await?,
            [],
            "{sql}"
        );
    }
    Ok(())
}

#[tokio::test]
async fn evaluates_the_condition_once_per_row() -> TestResult {
    for properties in [&[] as &[_], &MERGE_ON_READ_ALWAYS] {
        for sql in [
            "DELETE FROM iceberg.ns.t WHERE counted(id)",
            "UPDATE iceberg.ns.t SET v = 0, a = 1 WHERE counted(id)",
        ] {
            let table = TestTable::with_rows(FormatVersion::V3, properties).await?;
            let calls = Arc::new(AtomicUsize::new(0));
            let counter = Arc::clone(&calls);
            let counted = create_udf(
                "counted",
                vec![DataType::Int32],
                DataType::Boolean,
                Volatility::Immutable,
                Arc::new(move |args: &[ColumnarValue]| {
                    let ids = ColumnarValue::values_to_arrays(args)?;
                    let ids = ids[0].as_primitive::<Int32Type>();
                    counter.fetch_add(ids.len(), Ordering::Relaxed);
                    let even = ids.iter().map(|id| id.map(|id| id % 2 == 0));
                    Ok(ColumnarValue::Array(Arc::new(
                        even.collect::<BooleanArray>(),
                    )))
                }),
            );
            table.ctx.register_udf(counted);
            assert_eq!(table.run(sql).await?, 3);
            assert_eq!(calls.load(Ordering::Relaxed), 6, "{properties:?} {sql}");
        }
    }
    Ok(())
}

/// Two position delete files that delete the same rows don't make the file look empty.
#[tokio::test]
async fn overlapping_position_deletes_keep_the_other_rows() -> TestResult {
    let (table, mut fixture) =
        TestTable::build(FormatVersion::V2, &MERGE_ON_READ_ALWAYS, session()).await?;
    let sql = "SELECT * FROM (VALUES (1), (2), (3), (4), (5)) AS v(id)";
    let rows = table
        .ctx
        .sql(&sql.replace('*', "CAST(id AS INT) AS id"))
        .await?;
    let batch = rows.collect().await?.remove(0);
    let files = fixture.append().file(batch).commit().await?;
    for _ in 0..2 {
        let deleted = [(&files[0], 0), (&files[0], 1)];
        fixture.delete_positions(&deleted).await?;
    }
    let tx = Transaction::new(&table.load().await?);
    tx.upgrade_table_version()
        .set_format_version(FormatVersion::V3)
        .apply(tx)?
        .commit(table.catalog.as_ref())
        .await?;
    assert_eq!(table.run("DELETE FROM iceberg.ns.t WHERE id = 3").await?, 1);
    assert_eq!(table.ids().await?, [Some(4), Some(5)]);
    assert_eq!(table.run("DELETE FROM iceberg.ns.t WHERE id = 4").await?, 1);
    assert_eq!(table.ids().await?, [Some(5)]);
    assert_eq!(table.run("DELETE FROM iceberg.ns.t").await?, 1);
    assert_eq!(table.ids().await?, []);
    Ok(())
}

/// Remembers the most memory each kind of consumer held at once.
#[derive(Debug, Default)]
struct RecordingPool {
    pool: UnboundedMemoryPool,
    most: Mutex<HashMap<String, (usize, usize)>>,
}

impl RecordingPool {
    fn record(&self, consumer: &MemoryConsumer, change: impl Fn(usize) -> usize) {
        let name = consumer.name().split('[').next().unwrap_or_default();
        let mut most = self.most.lock().unwrap();
        let (now, max) = most.entry(name.to_string()).or_default();
        *now = change(*now);
        *max = (*max).max(*now);
    }
}

impl std::fmt::Display for RecordingPool {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "RecordingPool")
    }
}

impl MemoryPool for RecordingPool {
    fn name(&self) -> &str {
        "recording"
    }

    fn grow(&self, reservation: &MemoryReservation, additional: usize) {
        self.pool.grow(reservation, additional);
        self.record(reservation.consumer(), |now| now + additional);
    }

    fn shrink(&self, reservation: &MemoryReservation, shrink: usize) {
        self.pool.shrink(reservation, shrink);
        self.record(reservation.consumer(), |now| now - shrink);
    }

    fn try_grow(
        &self,
        reservation: &MemoryReservation,
        additional: usize,
    ) -> DataFusionResult<()> {
        self.grow(reservation, additional);
        Ok(())
    }

    fn reserved(&self) -> usize {
        self.pool.reserved()
    }
}

#[tokio::test]
async fn reserves_memory_for_rows_and_positions() -> TestResult {
    const ROWS: usize = 20_000;
    for (properties, delete, consumer, least) in [
        (
            &MERGE_ON_READ_ALWAYS as &[_],
            "id > 0",
            "IcebergMergeWriteExec",
            2 * (ROWS - 1) * size_of::<i64>(),
        ),
        (
            &MERGE_ON_READ_ALWAYS,
            "id > 0",
            "IcebergMergeSink",
            (ROWS - 1) * size_of::<i64>(),
        ),
        (
            &[],
            "id = 19999",
            "IcebergMergeWriteExec",
            (ROWS / 2) * 5 * size_of::<i32>(),
        ),
    ] {
        let pool = Arc::new(RecordingPool::default());
        let runtime = RuntimeEnvBuilder::new()
            .with_memory_pool(Arc::clone(&pool) as _)
            .build_arc()?;
        let config = SessionConfig::new()
            .with_option_extension(IcebergDataFusionConfig::default())
            .with_target_partitions(1);
        let ctx = SessionContext::new_with_config_rt(config, runtime);
        let (table, _) = TestTable::build(FormatVersion::V3, properties, ctx).await?;
        let insert =
            format!("INSERT INTO iceberg.ns.t (id) SELECT value FROM range(0, {ROWS})");
        table.run(&insert).await?;
        let delete = format!("DELETE FROM iceberg.ns.t WHERE {delete}");
        table.run(&delete).await?;
        let most = pool.most.lock().unwrap();
        let (_, most) = most.get(consumer).ok_or("no reservation")?;
        assert!(*most >= least, "{delete}: {consumer} {most} {least}");
    }
    Ok(())
}
