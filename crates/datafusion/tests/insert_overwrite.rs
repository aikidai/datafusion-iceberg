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

//! `INSERT OVERWRITE` through a catalog-backed provider: which files it replaces,
//! and what happens when other writers commit in between.

use std::error::Error;
use std::sync::Arc;

use datafusion::arrow::array::{ArrayRef, Int32Array, RecordBatch};
use datafusion::arrow::util::pretty::pretty_format_batches;
use datafusion::datasource::TableProvider;
use datafusion::execution::context::{SessionConfig, SessionContext};
use datafusion::logical_expr::dml::InsertOp;
use datafusion::physical_plan::{ExecutionPlan, collect, displayable};
use iceberg::TableIdent;
use iceberg::spec::{NestedField, Operation, PrimitiveType, Schema, Transform, Type};
use iceberg::table::Table;
use iceberg_datafusion::{
    IcebergCatalogProvider, IcebergDataFusionConfig, IcebergTableProvider,
};
use iceberg_datafusion_test_tools::{FixtureCatalog, FixtureTable};

const TABLE: &str = "iceberg.ns.t";

async fn create_table(
    fixtures: &FixtureCatalog,
    partitioned: bool,
) -> Result<FixtureTable, Box<dyn Error>> {
    let schema = Schema::builder()
        .with_fields(vec![
            NestedField::required(1, "id", Type::Primitive(PrimitiveType::Int)).into(),
            NestedField::required(2, "cat", Type::Primitive(PrimitiveType::Int)).into(),
        ])
        .build()?;
    let mut table = fixtures.table(TableIdent::from_strs(["ns", "t"])?, schema);
    if partitioned {
        table = table.partition_by("cat", Transform::Identity);
    }
    Ok(table.create().await?)
}

fn batch(ids: &[i32], cats: &[i32]) -> Result<RecordBatch, Box<dyn Error>> {
    Ok(RecordBatch::try_from_iter([
        ("id", Arc::new(Int32Array::from(ids.to_vec())) as ArrayRef),
        ("cat", Arc::new(Int32Array::from(cats.to_vec())) as ArrayRef),
    ])?)
}

async fn session(fixtures: &FixtureCatalog) -> Result<SessionContext, Box<dyn Error>> {
    let ctx =
        SessionContext::new_with_config(SessionConfig::new().with_target_partitions(2));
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

async fn plan(
    ctx: &SessionContext,
    sql: &str,
) -> Result<Arc<dyn ExecutionPlan>, Box<dyn Error>> {
    Ok(ctx.sql(sql).await?.create_physical_plan().await?)
}

async fn query(ctx: &SessionContext, sql: &str) -> Result<String, Box<dyn Error>> {
    let batches = collect(plan(ctx, sql).await?, ctx.task_ctx()).await?;
    Ok(pretty_format_batches(&batches)?.to_string())
}

async fn rows(ctx: &SessionContext) -> Result<String, Box<dyn Error>> {
    query(ctx, &format!("SELECT * FROM {TABLE} ORDER BY id")).await
}

async fn reload(table: &FixtureTable) -> Result<Table, Box<dyn Error>> {
    Ok(table.catalog().load_table(table.ident()).await?)
}

/// The operation and selected summary counts of the current snapshot.
fn summary(table: &Table) -> (Operation, [String; 3]) {
    let summary = table.metadata().current_snapshot().unwrap().summary();
    let count = |key: &str| {
        summary
            .additional_properties
            .get(key)
            .cloned()
            .unwrap_or_default()
    };
    (
        summary.operation.clone(),
        [
            count("added-data-files"),
            count("deleted-data-files"),
            count("total-records"),
        ],
    )
}

/// Every existing file is replaced, including those of partitions the new rows
/// don't touch, in one snapshot.
#[tokio::test]
async fn replaces_every_partition() -> Result<(), Box<dyn Error>> {
    let fixtures = FixtureCatalog::try_new().await?;
    let mut table = create_table(&fixtures, true).await?;
    table
        .append()
        .file(batch(&[1, 2], &[1, 1])?)
        .file(batch(&[3], &[2])?)
        .commit()
        .await?;
    table.append().file(batch(&[4], &[3])?).commit().await?;
    let ctx = session(&fixtures).await?;

    let plan = plan(
        &ctx,
        &format!("INSERT OVERWRITE {TABLE} VALUES (10, 1), (11, 9)"),
    )
    .await?;
    insta::assert_snapshot!(displayable(plan.as_ref()).indent(false).to_string().lines().next().unwrap(), @"DataSinkExec: sink=IcebergCommitSink(table=ns.t, overwrite=true)");
    let count = collect(plan, ctx.task_ctx()).await?;
    insta::assert_snapshot!(pretty_format_batches(&count)?, @r"
    +-------+
    | count |
    +-------+
    | 2     |
    +-------+
    ");
    insta::assert_snapshot!(rows(&ctx).await?, @r"
    +----+-----+
    | id | cat |
    +----+-----+
    | 10 | 1   |
    | 11 | 9   |
    +----+-----+
    ");

    let table = reload(&table).await?;
    assert_eq!(table.metadata().snapshots().count(), 3);
    assert_eq!(
        summary(&table),
        (Operation::Overwrite, ["2", "3", "2"].map(String::from))
    );
    Ok(())
}

/// A table can be rewritten from its own rows.
#[tokio::test]
async fn reads_the_table_it_replaces() -> Result<(), Box<dyn Error>> {
    let fixtures = FixtureCatalog::try_new().await?;
    let mut table = create_table(&fixtures, false).await?;
    table
        .append()
        .file(batch(&[1, 2, 3], &[1, 2, 3])?)
        .file(batch(&[4], &[4])?)
        .commit()
        .await?;
    let ctx = session(&fixtures).await?;

    query(
        &ctx,
        &format!(
            "INSERT OVERWRITE {TABLE} SELECT id, cat * 10 FROM {TABLE} WHERE id > 1"
        ),
    )
    .await?;
    insta::assert_snapshot!(rows(&ctx).await?, @r"
    +----+-----+
    | id | cat |
    +----+-----+
    | 2  | 20  |
    | 3  | 30  |
    | 4  | 40  |
    +----+-----+
    ");
    Ok(())
}

/// An empty source empties the table, and commits nothing if the table is empty.
#[tokio::test]
async fn empty_source_empties_the_table() -> Result<(), Box<dyn Error>> {
    let fixtures = FixtureCatalog::try_new().await?;
    let mut table = create_table(&fixtures, false).await?;
    let ctx = session(&fixtures).await?;
    let sql = format!("INSERT OVERWRITE {TABLE} SELECT 1 AS id, 1 AS cat WHERE false");

    query(&ctx, &sql).await?;
    assert_eq!(reload(&table).await?.metadata().snapshots().count(), 0);

    table
        .append()
        .file(batch(&[1, 2], &[1, 2])?)
        .commit()
        .await?;
    query(&ctx, &sql).await?;
    insta::assert_snapshot!(query(&ctx, &format!("SELECT count(*) AS n FROM {TABLE}")).await?, @r"
    +---+
    | n |
    +---+
    | 0 |
    +---+
    ");
    let table = reload(&table).await?;
    assert_eq!(
        summary(&table),
        (Operation::Delete, ["", "1", "0"].map(String::from))
    );
    Ok(())
}

/// Position deletes against replaced files don't affect the new rows.
#[tokio::test]
async fn replaces_files_with_position_deletes() -> Result<(), Box<dyn Error>> {
    let fixtures = FixtureCatalog::try_new().await?;
    let mut table = create_table(&fixtures, false).await?;
    let files = table
        .append()
        .file(batch(&[1, 2], &[1, 2])?)
        .commit()
        .await?;
    table.delete_positions(&[(&files[0], 0)]).await?;
    let ctx = session(&fixtures).await?;

    query(
        &ctx,
        &format!("INSERT OVERWRITE {TABLE} SELECT id + 10, cat FROM {TABLE}"),
    )
    .await?;
    insta::assert_snapshot!(rows(&ctx).await?, @r"
    +----+-----+
    | id | cat |
    +----+-----+
    | 12 | 2   |
    +----+-----+
    ");
    Ok(())
}

/// Any commit after planning makes the overwrite fail: the new rows may come from the
/// rows it changed.
#[tokio::test]
async fn rejects_concurrent_commits() -> Result<(), Box<dyn Error>> {
    for change in ["append", "overwrite", "delete rows"] {
        let fixtures = FixtureCatalog::try_new().await?;
        let mut table = create_table(&fixtures, false).await?;
        let files = table
            .append()
            .file(batch(&[1, 2], &[1, 2])?)
            .commit()
            .await?;
        let ctx = session(&fixtures).await?;
        let sql = format!("INSERT OVERWRITE {TABLE} SELECT * FROM {TABLE}");
        let overwrite = plan(&ctx, &sql).await?;

        match change {
            "append" => {
                table.append().file(batch(&[3], &[3])?).commit().await?;
            }
            "overwrite" => {
                query(&ctx, &format!("INSERT OVERWRITE {TABLE} VALUES (4, 4)")).await?;
            }
            _ => {
                table.delete_positions(&[(&files[0], 0)]).await?;
            }
        }
        let before = rows(&ctx).await?;
        let error = collect(overwrite, ctx.task_ctx()).await.unwrap_err();
        assert!(
            error
                .to_string()
                .contains("IcebergError(PreconditionFailed)"),
            "{change}: {error}"
        );
        assert_eq!(rows(&ctx).await?, before, "{change}");
    }
    Ok(())
}

/// With a pinned provider, every scan of a statement reads the snapshot the overwrite
/// replaces, also those of scalar subqueries. A commit since then makes it fail.
#[tokio::test]
async fn pins_a_statement_to_one_snapshot() -> Result<(), Box<dyn Error>> {
    let fixtures = FixtureCatalog::try_new().await?;
    let mut table = create_table(&fixtures, false).await?;
    table
        .append()
        .file(batch(&[1, 2], &[1, 2])?)
        .commit()
        .await?;
    let ctx = session(&fixtures).await?;
    let pinned = async || -> Result<(), Box<dyn Error>> {
        ctx.deregister_table("t")?;
        let provider =
            IcebergTableProvider::pinned(fixtures.catalog(), reload(&table).await?)?;
        ctx.register_table("t", Arc::new(provider))?;
        Ok(())
    };
    let overwrite = "INSERT OVERWRITE t SELECT id, cat + 1 FROM t
                     WHERE id <= (SELECT max(id) FROM t)";

    pinned().await?;
    query(&ctx, overwrite).await?;
    insta::assert_snapshot!(rows(&ctx).await?, @r"
    +----+-----+
    | id | cat |
    +----+-----+
    | 1  | 2   |
    | 2  | 3   |
    +----+-----+
    ");

    pinned().await?;
    query(&ctx, &format!("INSERT INTO {TABLE} VALUES (3, 3)")).await?;
    for sql in [
        overwrite,
        "MERGE INTO t USING (SELECT max(id) AS id FROM t) AS s ON t.id = s.id
         WHEN MATCHED THEN DELETE",
    ] {
        let error = query(&ctx, sql).await.unwrap_err();
        assert!(
            error
                .to_string()
                .contains("IcebergError(PreconditionFailed)"),
            "{sql}: {error}"
        );
    }
    query(&ctx, "INSERT INTO t VALUES (4, 4)").await?;
    insta::assert_snapshot!(rows(&ctx).await?, @r"
    +----+-----+
    | id | cat |
    +----+-----+
    | 1  | 2   |
    | 2  | 3   |
    | 3  | 3   |
    | 4  | 4   |
    +----+-----+
    ");
    Ok(())
}

/// An overwrite doesn't follow the table's name to a table created later.
#[tokio::test]
async fn rejects_a_recreated_table() -> Result<(), Box<dyn Error>> {
    let fixtures = FixtureCatalog::try_new().await?;
    let table = create_table(&fixtures, false).await?;
    let ctx = session(&fixtures).await?;
    let overwrite =
        plan(&ctx, &format!("INSERT OVERWRITE {TABLE} VALUES (1, 1)")).await?;

    fixtures.catalog().drop_table(table.ident()).await?;
    let recreated = create_table(&fixtures, false).await?;
    assert!(collect(overwrite, ctx.task_ctx()).await.is_err());
    assert_eq!(reload(&recreated).await?.metadata().snapshots().count(), 0);
    Ok(())
}

/// An overwrite whose input scanned an older snapshot of the table would lose the
/// rows committed since, so planning fails.
#[tokio::test]
async fn rejects_a_stale_scan_of_the_replaced_table() -> Result<(), Box<dyn Error>> {
    for eager in [false, true] {
        let fixtures = FixtureCatalog::try_new().await?;
        let mut table = create_table(&fixtures, false).await?;
        table.append().file(batch(&[1], &[1])?).commit().await?;
        let ctx = SessionContext::new_with_config(
            SessionConfig::new()
                .with_option_extension(IcebergDataFusionConfig::default())
                .set_bool("iceberg.execution.eager_file_planning", eager),
        );
        let provider =
            IcebergTableProvider::from_catalog(fixtures.catalog(), table.ident().clone())
                .await?;

        let state = ctx.state();
        let scan = provider.scan(&state, None, &[], None).await?;
        provider
            .insert_into(&state, Arc::clone(&scan), InsertOp::Overwrite)
            .await?;
        table.append().file(batch(&[2], &[2])?).commit().await?;
        let error = provider
            .insert_into(&state, scan, InsertOp::Overwrite)
            .await
            .unwrap_err();
        assert_eq!(
            error.strip_backtrace(),
            "Execution error: Table ns.t changed while a statement that reads and writes \
             it was being planned; run the statement again"
        );
    }
    Ok(())
}

/// A snapshot the query selects itself may be older: that restores its rows.
#[tokio::test]
async fn restores_a_selected_snapshot() -> Result<(), Box<dyn Error>> {
    let fixtures = FixtureCatalog::try_new().await?;
    let mut table = create_table(&fixtures, false).await?;
    table.append().file(batch(&[1], &[1])?).commit().await?;
    let old = reload(&table).await?;
    let snapshot = old.metadata().current_snapshot_id();
    let ctx = session(&fixtures).await?;
    ctx.register_table(
        "old",
        Arc::new(IcebergTableProvider::from_table(old, snapshot)?),
    )?;
    table.append().file(batch(&[2], &[2])?).commit().await?;

    query(&ctx, &format!("INSERT OVERWRITE {TABLE} SELECT * FROM old")).await?;
    insta::assert_snapshot!(rows(&ctx).await?, @r"
    +----+-----+
    | id | cat |
    +----+-----+
    | 1  | 1   |
    +----+-----+
    ");
    Ok(())
}
