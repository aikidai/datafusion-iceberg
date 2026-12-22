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

//! `MERGE INTO` through a catalog-backed provider: which rows and files it changes,
//! and what makes it fail.

use std::collections::BTreeSet;
use std::error::Error;
use std::sync::Arc;

use datafusion::arrow::array::{ArrayRef, AsArray, Int32Array, RecordBatch};
use datafusion::arrow::datatypes::{Int32Type, UInt64Type};
use datafusion::common::DFSchema;
use datafusion::datasource::TableProvider;
use datafusion::execution::context::{SessionConfig, SessionContext};
use datafusion::logical_expr::dml::{
    MergeIntoAction, MergeIntoClause, MergeIntoClauseKind,
};
use datafusion::logical_expr::{col, lit};
use datafusion::physical_plan::{ExecutionPlan, collect, displayable};
use iceberg::TableIdent;
use iceberg::spec::{
    FormatVersion, NestedField, Operation, PrimitiveType, Schema, Transform, Type,
};
use iceberg_datafusion::{
    IcebergCatalogProvider, IcebergDataFusionConfig, IcebergTableProvider,
};
use iceberg_datafusion_test_tools::{FixtureCatalog, FixtureTable};
use tokio::task::JoinSet;

type TestResult<T = ()> = Result<T, Box<dyn Error + Send + Sync>>;

/// `ns.t`, with a required `id` and an optional `v`.
async fn create_table(
    fixtures: &FixtureCatalog,
    partition: Option<(&str, Transform)>,
) -> TestResult<FixtureTable> {
    let schema = Schema::builder()
        .with_fields(vec![
            NestedField::required(1, "id", Type::Primitive(PrimitiveType::Int)).into(),
            NestedField::optional(2, "v", Type::Primitive(PrimitiveType::Int)).into(),
        ])
        .build()?;
    let mut table = fixtures.table(TableIdent::from_strs(["ns", "t"])?, schema);
    if let Some((source, transform)) = partition {
        table = table.partition_by(source, transform);
    }
    Ok(table.create().await?)
}

fn batch(rows: &[(i32, i32)]) -> TestResult<RecordBatch> {
    let (ids, values): (Vec<_>, Vec<_>) = rows.iter().copied().unzip();
    Ok(RecordBatch::try_from_iter_with_nullable([
        ("id", Arc::new(Int32Array::from(ids)) as ArrayRef, false),
        ("v", Arc::new(Int32Array::from(values)) as ArrayRef, true),
    ])?)
}

async fn session(
    fixtures: &FixtureCatalog,
    target_partitions: usize,
) -> TestResult<SessionContext> {
    let config = SessionConfig::new()
        .with_target_partitions(target_partitions)
        .with_batch_size(4);
    let ctx = SessionContext::new_with_config(config);
    ctx.register_catalog(
        "iceberg",
        Arc::new(
            IcebergCatalogProvider::catalog_builder(fixtures.catalog())
                .build()
                .await?,
        ),
    );
    Ok(ctx)
}

/// A table with rows 1 and 2 in one file and 3 and 4 in another.
async fn two_files() -> TestResult<(FixtureCatalog, FixtureTable, SessionContext)> {
    let fixtures = FixtureCatalog::try_new().await?;
    let mut table = create_table(&fixtures, None).await?;
    table
        .append()
        .file(batch(&[(1, 10), (2, 20)])?)
        .file(batch(&[(3, 30), (4, 40)])?)
        .commit()
        .await?;
    let ctx = session(&fixtures, 3).await?;
    Ok((fixtures, table, ctx))
}

async fn plan(ctx: &SessionContext, sql: &str) -> TestResult<Arc<dyn ExecutionPlan>> {
    Ok(ctx.sql(sql).await?.create_physical_plan().await?)
}

/// Runs a merge into `ns.t` and returns its count.
async fn merge(ctx: &SessionContext, rest: &str) -> TestResult<u64> {
    let plan = plan(ctx, &format!("MERGE INTO iceberg.ns.t AS t {rest}")).await?;
    let batches = collect(plan, ctx.task_ctx()).await?;
    Ok(batches[0].column(0).as_primitive::<UInt64Type>().value(0))
}

async fn rows(ctx: &SessionContext) -> TestResult<Vec<(i32, Option<i32>)>> {
    let plan = plan(ctx, "SELECT id, v FROM iceberg.ns.t").await?;
    let mut rows = vec![];
    for batch in collect(plan, ctx.task_ctx()).await? {
        let ids = batch.column(0).as_primitive::<Int32Type>();
        let values = batch.column(1).as_primitive::<Int32Type>();
        rows.extend(ids.values().iter().copied().zip(values.iter()));
    }
    rows.sort_unstable();
    Ok(rows)
}

async fn live_files(table: &FixtureTable) -> TestResult<BTreeSet<String>> {
    let table = table.catalog().load_table(table.ident()).await?;
    let Some(snapshot) = table.metadata().current_snapshot() else {
        return Ok(BTreeSet::new());
    };
    let mut files = BTreeSet::new();
    for manifest in table.manifest_list_reader(snapshot).load().await?.entries() {
        let manifest = table.manifest_reader().read(manifest).await?;
        let live = manifest.entries().iter().filter(|entry| entry.is_alive());
        files.extend(live.map(|entry| entry.data_file().file_path().to_string()));
    }
    Ok(files)
}

async fn snapshots(table: &FixtureTable) -> TestResult<usize> {
    let table = table.catalog().load_table(table.ident()).await?;
    Ok(table.metadata().snapshots().count())
}

/// Updates, deletes and inserts in one snapshot, leaving files without changes alone.
#[tokio::test]
async fn updates_deletes_and_inserts() -> TestResult {
    let (_fixtures, table, ctx) = two_files().await?;
    let before = live_files(&table).await?;

    let count = merge(
        &ctx,
        "USING (VALUES (1, 11), (2, -1), (9, 90)) AS s(id, v) ON t.id = s.id
         WHEN MATCHED AND s.v < 0 THEN DELETE
         WHEN MATCHED THEN UPDATE SET v = s.v + t.v
         WHEN NOT MATCHED THEN INSERT (id, v) VALUES (s.id, s.v)",
    )
    .await?;
    assert_eq!(count, 3);
    assert_eq!(
        rows(&ctx).await?,
        [(1, Some(21)), (3, Some(30)), (4, Some(40)), (9, Some(90))]
    );

    let after = live_files(&table).await?;
    assert_eq!(before.intersection(&after).count(), 1);
    assert_eq!(snapshots(&table).await?, 2);
    let current = table.catalog().load_table(table.ident()).await?;
    let summary = current.metadata().current_snapshot().unwrap().summary();
    assert_eq!(summary.operation, Operation::Overwrite);
    assert_eq!(summary.additional_properties["deleted-data-files"], "1");
    assert_eq!(summary.additional_properties["total-records"], "4");
    Ok(())
}

/// The first clause whose condition holds applies, and a null condition doesn't hold.
/// Rows without a clause stay as they are.
#[tokio::test]
async fn applies_the_first_matching_clause() -> TestResult {
    let (_fixtures, _table, ctx) = two_files().await?;
    let count = merge(
        &ctx,
        "USING (VALUES (1, 1), (2, NULL), (3, 3), (8, 1), (9, NULL)) AS s(id, v)
         ON t.id = s.id
         WHEN MATCHED AND s.v = 1 THEN UPDATE SET v = 100
         WHEN MATCHED AND s.v >= 1 AND t.v > 1000 THEN DELETE
         WHEN MATCHED AND s.v >= 1 THEN UPDATE SET v = NULL
         WHEN NOT MATCHED AND s.v = 1 THEN INSERT (id) VALUES (s.id)",
    )
    .await?;
    assert_eq!(count, 3);
    assert_eq!(
        rows(&ctx).await?,
        [
            (1, Some(100)),
            (2, Some(20)),
            (3, None),
            (4, Some(40)),
            (8, None)
        ]
    );
    Ok(())
}

/// Target rows without a source row can be changed too.
#[tokio::test]
async fn changes_rows_not_matched_by_source() -> TestResult {
    let (_fixtures, _table, ctx) = two_files().await?;
    let count = merge(
        &ctx,
        "USING (VALUES (1, 11), (5, 55)) AS s(id, v) ON t.id = s.id
         WHEN MATCHED THEN UPDATE SET v = s.v
         WHEN NOT MATCHED BY TARGET THEN INSERT VALUES (s.id, s.v)
         WHEN NOT MATCHED BY SOURCE AND t.id = 4 THEN UPDATE SET v = t.v + 1
         WHEN NOT MATCHED BY SOURCE THEN DELETE",
    )
    .await?;
    assert_eq!(count, 5);
    assert_eq!(
        rows(&ctx).await?,
        [(1, Some(11)), (4, Some(41)), (5, Some(55))]
    );
    Ok(())
}

/// A merge that only inserts adds files without rewriting any, and doesn't read the
/// target's other columns.
#[tokio::test]
async fn only_appends_when_only_inserting() -> TestResult {
    let (_fixtures, table, ctx) = two_files().await?;
    let before = live_files(&table).await?;
    let sql = "USING (VALUES (1, 11), (5, 50), (5, 51)) AS s(id, v) ON t.id = s.id
               WHEN NOT MATCHED THEN INSERT VALUES (s.id, s.v)";

    let plan = plan(&ctx, &format!("MERGE INTO iceberg.ns.t AS t {sql}")).await?;
    let plan = displayable(plan.as_ref()).indent(false).to_string();
    assert!(plan.contains("Anti"), "{plan}");
    assert!(plan.contains("projection=[id]"), "{plan}");
    assert!(!plan.contains("SortExec"), "{plan}");

    assert_eq!(merge(&ctx, sql).await?, 2);
    assert!(live_files(&table).await?.is_superset(&before));
    assert_eq!(rows(&ctx).await?[4..], [(5, Some(50)), (5, Some(51))]);

    assert_eq!(merge(&ctx, sql).await?, 0);
    assert_eq!(snapshots(&table).await?, 2);
    Ok(())
}

/// Several source rows may match a target row as long as at most one changes it.
#[tokio::test]
async fn rejects_changing_a_row_twice() -> TestResult {
    let (_fixtures, table, ctx) = two_files().await?;
    let source = "USING (VALUES (1, 11), (1, 12), (1, 13)) AS s(id, v) ON t.id = s.id";
    for action in ["UPDATE SET v = s.v", "DELETE"] {
        let error = merge(&ctx, &format!("{source} WHEN MATCHED THEN {action}"))
            .await
            .unwrap_err();
        assert!(
            error
                .to_string()
                .contains("update or delete the same target row more than once"),
            "{error}"
        );
    }
    assert_eq!(snapshots(&table).await?, 1);

    let count = merge(
        &ctx,
        &format!("{source} WHEN MATCHED AND s.v = 12 THEN UPDATE SET v = s.v"),
    )
    .await?;
    assert_eq!(count, 1);
    assert_eq!(
        rows(&ctx).await?,
        [(1, Some(12)), (2, Some(20)), (3, Some(30)), (4, Some(40))]
    );
    Ok(())
}

/// A row whose partition value changes moves to its new partition.
#[tokio::test]
async fn moves_rows_between_partitions() -> TestResult {
    for fanout in ["true", "false"] {
        let fixtures = FixtureCatalog::try_new().await?;
        let schema = Schema::builder()
            .with_fields(vec![
                NestedField::required(1, "id", Type::Primitive(PrimitiveType::Int))
                    .into(),
                NestedField::optional(2, "v", Type::Primitive(PrimitiveType::Int)).into(),
            ])
            .build()?;
        let mut table = fixtures
            .table(TableIdent::from_strs(["ns", "t"])?, schema)
            .partition_by("v", Transform::Identity)
            .property("write.datafusion.fanout.enabled", fanout)
            .create()
            .await?;
        table
            .append()
            .file(batch(&[(1, 1), (2, 1)])?)
            .file(batch(&[(3, 2), (4, 2)])?)
            .commit()
            .await?;
        let ctx = session(&fixtures, 3).await?;
        merge(
            &ctx,
            "USING (VALUES (1, 2), (3, 1), (5, 1), (6, NULL)) AS s(id, v) ON t.id = s.id
             WHEN MATCHED THEN UPDATE SET v = s.v
             WHEN NOT MATCHED THEN INSERT VALUES (s.id, s.v)",
        )
        .await?;
        assert_eq!(
            rows(&ctx).await?,
            [
                (1, Some(2)),
                (2, Some(1)),
                (3, Some(1)),
                (4, Some(2)),
                (5, Some(1)),
                (6, None)
            ]
        );
        let ones = plan(&ctx, "SELECT id FROM iceberg.ns.t WHERE v = 1").await?;
        let ones = collect(ones, ctx.task_ctx()).await?;
        assert_eq!(ones.iter().map(RecordBatch::num_rows).sum::<usize>(), 3);
    }
    Ok(())
}

/// Rows removed by position deletes neither match nor come back when their file is
/// rewritten.
#[tokio::test]
async fn respects_position_deletes() -> TestResult {
    let fixtures = FixtureCatalog::try_new().await?;
    let mut table = create_table(&fixtures, None).await?;
    let files = table
        .append()
        .file(batch(&[(1, 10), (2, 20), (3, 30)])?)
        .commit()
        .await?;
    table.delete_positions(&[(&files[0], 0)]).await?;
    let ctx = session(&fixtures, 2).await?;
    let count = merge(
        &ctx,
        "USING (VALUES (1, 11), (2, 22)) AS s(id, v) ON t.id = s.id
         WHEN MATCHED THEN UPDATE SET v = s.v
         WHEN NOT MATCHED THEN INSERT VALUES (s.id, s.v + 100)",
    )
    .await?;
    assert_eq!(count, 2);
    assert_eq!(
        rows(&ctx).await?,
        [(1, Some(111)), (2, Some(22)), (3, Some(30))]
    );
    Ok(())
}

/// Any commit after planning fails the merge, also one that only inserts: the new rows
/// could match the source.
#[tokio::test]
async fn rejects_concurrent_commits() -> TestResult {
    for clause in [
        "MATCHED THEN UPDATE SET v = s.v",
        "NOT MATCHED THEN INSERT VALUES (s.id, s.v)",
    ] {
        let (_fixtures, table, ctx) = two_files().await?;
        let merge = plan(
            &ctx,
            &format!(
                "MERGE INTO iceberg.ns.t AS t USING (VALUES (1, 0), (5, 0)) AS s(id, v)
                 ON t.id = s.id WHEN {clause}"
            ),
        )
        .await?;
        let insert = plan(&ctx, "INSERT INTO iceberg.ns.t VALUES (5, 50)").await?;
        collect(insert, ctx.task_ctx()).await?;
        let error = collect(merge, ctx.task_ctx()).await.unwrap_err();
        assert!(
            error
                .to_string()
                .contains("IcebergError(CommitStaleSnapshot)"),
            "{error}"
        );
        assert_eq!(snapshots(&table).await?, 2);
        assert_eq!(rows(&ctx).await?.len(), 5);
    }
    Ok(())
}

/// A merge doesn't follow the table's name to a table created later.
#[tokio::test]
async fn rejects_a_recreated_table() -> TestResult {
    let fixtures = FixtureCatalog::try_new().await?;
    let table = create_table(&fixtures, None).await?;
    let ctx = session(&fixtures, 2).await?;
    let merge = plan(
        &ctx,
        "MERGE INTO iceberg.ns.t AS t USING (VALUES (1, 10)) AS s(id, v) ON t.id = s.id
         WHEN NOT MATCHED THEN INSERT VALUES (s.id, s.v)",
    )
    .await?;

    fixtures.catalog().drop_table(table.ident()).await?;
    let recreated = create_table(&fixtures, None).await?;
    assert!(collect(merge, ctx.task_ctx()).await.is_err());
    assert_eq!(snapshots(&recreated).await?, 0);
    Ok(())
}

/// Deletes from a self-merge planned by calling the provider: rows whose `id` is 1, and
/// rows the source doesn't have.
async fn plan_self_merge(
    ctx: &SessionContext,
    provider: &IcebergTableProvider,
    source: Arc<dyn ExecutionPlan>,
) -> datafusion::error::Result<Arc<dyn ExecutionPlan>> {
    let target_schema = DFSchema::try_from_qualified_schema("t", &provider.schema())?;
    let source_schema = DFSchema::try_from_qualified_schema("s", &source.schema())?;
    let delete = |kind, predicate| MergeIntoClause {
        kind,
        predicate,
        action: MergeIntoAction::Delete,
    };
    provider
        .merge_into(
            &ctx.state(),
            source,
            Arc::new(target_schema.join(&source_schema)?),
            col("t.id").eq(col("s.id")),
            vec![
                delete(MergeIntoClauseKind::Matched, Some(col("t.id").eq(lit(1)))),
                delete(MergeIntoClauseKind::NotMatchedBySource, None),
            ],
        )
        .await
}

/// A source that read an older snapshot of the target would delete the rows committed
/// since, so planning fails.
#[tokio::test]
async fn rejects_a_stale_scan_of_the_target() -> TestResult {
    for eager in [false, true] {
        let fixtures = FixtureCatalog::try_new().await?;
        let mut table = create_table(&fixtures, None).await?;
        table.append().file(batch(&[(1, 10)])?).commit().await?;
        let ctx = SessionContext::new_with_config(
            SessionConfig::new()
                .with_option_extension(IcebergDataFusionConfig::default())
                .set_bool("iceberg.execution.eager_file_planning", eager),
        );
        let provider =
            IcebergTableProvider::from_catalog(fixtures.catalog(), table.ident().clone())
                .await?;
        let source = provider.scan(&ctx.state(), None, &[], None).await?;
        plan_self_merge(&ctx, &provider, Arc::clone(&source)).await?;
        table.append().file(batch(&[(2, 20)])?).commit().await?;
        let error = plan_self_merge(&ctx, &provider, source).await.unwrap_err();
        assert!(
            error
                .to_string()
                .contains("IcebergError(CommitStaleSnapshot)"),
            "{error}"
        );
    }
    Ok(())
}

/// Without DataFusion's physical optimizer, a file's rows may be spread over several
/// tasks, and those without a change would lose their part of it.
#[tokio::test]
async fn rejects_an_unoptimized_plan() -> TestResult {
    let fixtures = FixtureCatalog::try_new().await?;
    let mut table = create_table(&fixtures, None).await?;
    let input: Vec<_> = (0..256).map(|id| (id, id)).collect();
    table.append().file(batch(&input)?).commit().await?;
    let config = SessionConfig::new()
        .with_target_partitions(4)
        .with_batch_size(4)
        .set_usize(
            "datafusion.optimizer.hash_join_single_partition_threshold",
            0,
        )
        .set_usize(
            "datafusion.optimizer.hash_join_single_partition_threshold_rows",
            0,
        );
    let ctx = SessionContext::new_with_config(config);
    let provider =
        IcebergTableProvider::from_catalog(fixtures.catalog(), table.ident().clone())
            .await?;
    let source = provider.scan(&ctx.state(), None, &[], None).await?;
    let plan = plan_self_merge(&ctx, &provider, source).await?;
    let error = collect(Arc::clone(&plan), ctx.task_ctx())
        .await
        .unwrap_err();
    assert!(error.to_string().contains("does not satisfy"), "{error}");
    assert_eq!(snapshots(&table).await?, 1);

    let mut optimized = plan;
    for rule in ctx.state().physical_optimizers() {
        optimized = rule.optimize(optimized, ctx.state().config_options())?;
    }
    collect(optimized, ctx.task_ctx()).await?;
    let ids: Vec<_> = rows(&session(&fixtures, 2).await?)
        .await?
        .into_iter()
        .map(|(id, _)| id)
        .collect();
    assert_eq!(ids, (0..256).filter(|id| *id != 1).collect::<Vec<_>>());
    Ok(())
}

/// A file whose rows are all deleted is removed without a replacement.
#[tokio::test]
async fn deletes_whole_files() -> TestResult {
    let (_fixtures, table, ctx) = two_files().await?;
    let before = live_files(&table).await?;
    let count = merge(
        &ctx,
        "USING (SELECT * FROM (VALUES (1), (2), (3)) ORDER BY 1 LIMIT 2) AS s(id)
         ON t.id = s.id WHEN MATCHED THEN DELETE",
    )
    .await?;
    assert_eq!(count, 2);
    assert_eq!(rows(&ctx).await?, [(3, Some(30)), (4, Some(40))]);
    let after = live_files(&table).await?;
    assert_eq!(after.len(), 1);
    assert!(after.is_subset(&before));
    Ok(())
}

/// Conditions other than equality work, as do sources with repeated column names and
/// sources that read the target.
#[tokio::test]
async fn joins_on_any_condition_and_source() -> TestResult {
    let (_fixtures, _table, ctx) = two_files().await?;
    merge(
        &ctx,
        "USING (VALUES (3, 5)) AS s(low, add) ON t.id >= s.low
         WHEN MATCHED THEN UPDATE SET v = t.v + s.add",
    )
    .await?;
    merge(
        &ctx,
        "USING (
             SELECT * FROM (VALUES (1, 7), (2, 8)) AS a(id, v)
             JOIN (VALUES (1, 70), (2, 80)) AS b(id, v) ON a.id = b.id
         ) AS s(x, y, id, v) ON t.id = s.id AND s.x = 1
         WHEN MATCHED THEN UPDATE SET v = s.y + s.v",
    )
    .await?;
    merge(
        &ctx,
        "USING (SELECT id + 10 AS id, v FROM iceberg.ns.t WHERE id = 2) AS s
         ON t.id = s.id WHEN NOT MATCHED THEN INSERT VALUES (s.id, s.v)",
    )
    .await?;
    assert_eq!(
        rows(&ctx).await?,
        [
            (1, Some(77)),
            (2, Some(20)),
            (3, Some(35)),
            (4, Some(45)),
            (12, Some(20))
        ]
    );
    Ok(())
}

/// A merge into a table without snapshots inserts, whatever its other clauses.
#[tokio::test]
async fn merges_into_an_empty_table() -> TestResult {
    let fixtures = FixtureCatalog::try_new().await?;
    create_table(&fixtures, None).await?;
    let ctx = session(&fixtures, 2).await?;
    let count = merge(
        &ctx,
        "USING (VALUES (1, 10)) AS s(id, v) ON t.id = s.id
         WHEN MATCHED THEN DELETE
         WHEN NOT MATCHED THEN INSERT VALUES (s.id, s.v)",
    )
    .await?;
    assert_eq!(count, 1);
    assert_eq!(rows(&ctx).await?, [(1, Some(10))]);
    Ok(())
}

#[tokio::test]
async fn rejects_nulls_in_required_columns() -> TestResult {
    let (_fixtures, table, ctx) = two_files().await?;
    for clause in [
        "MATCHED THEN UPDATE SET id = NULL",
        "NOT MATCHED THEN INSERT (v) VALUES (s.v)",
    ] {
        let error = merge(
            &ctx,
            &format!(
                "USING (VALUES (1, 0), (5, 0)) AS s(id, v) ON t.id = s.id WHEN {clause}"
            ),
        )
        .await
        .unwrap_err();
        assert!(error.to_string().contains("non-nullable"), "{error}");
    }
    assert_eq!(snapshots(&table).await?, 1);
    Ok(())
}

#[tokio::test]
async fn rejects_subqueries_in_clauses() -> TestResult {
    let (_fixtures, _table, ctx) = two_files().await?;
    let error = merge(
        &ctx,
        "USING (VALUES (1, 0)) AS s(id, v) ON t.id = s.id
         WHEN MATCHED THEN UPDATE SET v = (SELECT max(v) FROM iceberg.ns.t)",
    )
    .await
    .unwrap_err();
    assert!(error.to_string().contains("subqueries"), "{error}");
    Ok(())
}

/// Rewriting a file of a V3 table would lose its rows' lineage, so only inserts work.
#[tokio::test]
async fn only_inserts_into_v3_tables() -> TestResult {
    let fixtures = FixtureCatalog::try_new().await?;
    let schema = Schema::builder()
        .with_fields(vec![
            NestedField::required(1, "id", Type::Primitive(PrimitiveType::Int)).into(),
            NestedField::optional(2, "v", Type::Primitive(PrimitiveType::Int)).into(),
        ])
        .build()?;
    let creation = iceberg::TableCreation::builder()
        .name("t".to_string())
        .schema(schema)
        .format_version(FormatVersion::V3)
        .build();
    let namespace = iceberg::NamespaceIdent::new("ns".to_string());
    let catalog = fixtures.catalog();
    catalog
        .create_namespace(&namespace, Default::default())
        .await?;
    catalog.create_table(&namespace, creation).await?;
    let ctx = session(&fixtures, 2).await?;
    let insert = "USING (VALUES (1, 10)) AS s(id, v) ON t.id = s.id
                  WHEN NOT MATCHED THEN INSERT VALUES (s.id, s.v)";
    assert_eq!(merge(&ctx, insert).await?, 1);
    let error = merge(&ctx, &format!("{insert} WHEN MATCHED THEN DELETE"))
        .await
        .unwrap_err();
    assert!(error.to_string().contains("row lineage"), "{error}");
    Ok(())
}

/// Iceberg reads columns with its metadata columns' names as metadata, so rewriting a
/// file would replace their values.
#[tokio::test]
async fn rejects_columns_with_reserved_names() -> TestResult {
    for (name, reserved) in [
        ("_row_id", true),
        ("_deleted", true),
        ("__merge_op", true),
        ("__merge_clause", true),
        ("_op", false),
    ] {
        let fixtures = FixtureCatalog::try_new().await?;
        let int = || Type::Primitive(PrimitiveType::Int);
        let schema = Schema::builder()
            .with_fields(vec![
                NestedField::required(1, "id", int()).into(),
                NestedField::optional(2, name, int()).into(),
            ])
            .build()?;
        let ident = TableIdent::from_strs(["ns", "t"])?;
        fixtures.table(ident, schema).create().await?;
        let ctx = session(&fixtures, 2).await?;
        let result = merge(
            &ctx,
            "USING (VALUES (1, 10)) AS s(id, v) ON t.id = s.id
             WHEN MATCHED THEN DELETE WHEN NOT MATCHED THEN INSERT VALUES (s.id, s.v)",
        )
        .await;
        if reserved {
            let error = result.unwrap_err().to_string();
            assert!(error.contains(&format!("column named {name}")), "{error}");
        } else {
            assert_eq!(result?, 1);
        }
    }
    Ok(())
}

/// A small deterministic generator, so that failures reproduce from the seed.
struct Random(u64);

impl Random {
    fn below(&mut self, limit: u64) -> i32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 % limit) as i32
    }

    fn rows(&mut self, count: u64, ids: u64) -> Vec<(i32, i32)> {
        let count = self.below(count + 1);
        (0..count)
            .map(|_| (self.below(ids), self.below(6)))
            .collect()
    }
}

/// Merges random rows with random conditions, and checks the rows, count and errors
/// against a row-by-row model. Returns whether the merge changed a row twice.
async fn check_random_merge(seed: u64) -> TestResult<bool> {
    let mut random = Random(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15));
    let files: Vec<_> = (0..random.below(5)).map(|_| random.rows(6, 12)).collect();
    let source = random.rows(14, 16);
    let (update_from, delete_from) = (random.below(8), random.below(8));
    let (insert_from, by_source) = (random.below(8), random.below(8));

    let fixtures = FixtureCatalog::try_new().await?;
    let partition = (random.below(2) == 1).then_some(("id", Transform::Bucket(3)));
    create_table(&fixtures, partition).await?;
    let ctx = session(&fixtures, 1 + random.below(4) as usize).await?;
    for file in files.iter().filter(|file| !file.is_empty()) {
        let values: Vec<_> = file.iter().map(|(id, v)| format!("({id}, {v})")).collect();
        let sql = format!("INSERT INTO iceberg.ns.t VALUES {}", values.join(","));
        collect(plan(&ctx, &sql).await?, ctx.task_ctx()).await?;
    }

    let mut expected = vec![];
    let mut changed = 0;
    let mut conflict = false;
    for &(id, v) in files.iter().flatten() {
        let matches: Vec<_> = source.iter().filter(|(s, _)| *s == id).collect();
        let mut results = vec![];
        for (_, s) in &matches {
            if *s >= delete_from {
                results.push(None);
            } else if *s >= update_from {
                results.push(Some((id, Some(v + 100 * s))));
            }
        }
        if matches.is_empty() && v >= by_source {
            results.push(Some((id, None)));
        }
        conflict |= results.len() > 1;
        changed += results.len().min(1) as u64;
        expected.extend(results.pop().unwrap_or(Some((id, Some(v)))));
    }
    for &(id, v) in &source {
        let matched = files.iter().flatten().any(|(target, _)| *target == id);
        if !matched && v >= insert_from {
            expected.push((id, Some(v)));
            changed += 1;
        }
    }
    expected.sort_unstable();

    let values: Vec<_> = source
        .iter()
        .chain([&(-1, -1)])
        .map(|(id, v)| format!("({id}, {v})"))
        .collect();
    let result = merge(
        &ctx,
        &format!(
            "USING (SELECT * FROM (VALUES {}) AS x(id, v) WHERE id >= 0) AS s
             ON t.id = s.id
             WHEN MATCHED AND s.v >= {delete_from} THEN DELETE
             WHEN MATCHED AND s.v >= {update_from} THEN UPDATE SET v = t.v + 100 * s.v
             WHEN NOT MATCHED AND s.v >= {insert_from}
               THEN INSERT (v, id) VALUES (s.v, s.id)
             WHEN NOT MATCHED BY SOURCE AND t.v >= {by_source}
               THEN UPDATE SET v = NULL",
            values.join(",")
        ),
    )
    .await;
    if conflict {
        let error = result.unwrap_err().to_string();
        assert!(error.contains("more than once"), "seed {seed}: {error}");
    } else {
        assert_eq!(result?, changed, "seed {seed}");
        assert_eq!(rows(&ctx).await?, expected, "seed {seed}");
    }
    Ok(conflict)
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn agrees_with_a_row_by_row_model() -> TestResult {
    let mut checks = JoinSet::new();
    for seed in 1..=150 {
        checks.spawn(check_random_merge(seed));
    }
    let mut conflicts = 0;
    while let Some(conflict) = checks.join_next().await {
        conflicts += usize::from(conflict??);
    }
    assert!((15..120).contains(&conflicts), "{conflicts} conflicts");
    Ok(())
}
