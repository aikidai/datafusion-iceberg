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

//! `INSERT OVERWRITE` through a catalog-backed provider: which files it replaces in each
//! overwrite mode, and what happens when other writers commit in between.

use std::collections::BTreeMap;
use std::error::Error;
use std::sync::Arc;

use datafusion::arrow::array::{ArrayRef, Int32Array, RecordBatch};
use datafusion::arrow::util::pretty::pretty_format_batches;
use datafusion::datasource::TableProvider;
use datafusion::datasource::sink::DataSinkExec;
use datafusion::execution::context::{SessionConfig, SessionContext};
use datafusion::logical_expr::dml::InsertOp;
use datafusion::physical_plan::{ExecutionPlan, collect, displayable};
use iceberg::spec::{
    FormatVersion, NestedField, Operation, PrimitiveType, Schema, Transform, Type,
    UnboundPartitionField, UnboundPartitionSpec,
};
use iceberg::table::Table;
use iceberg::{CommitErrorKind, ErrorKind, NamespaceIdent, TableCreation, TableIdent};
use iceberg_datafusion::sql::create_logical_plan;
use iceberg_datafusion::write::{IcebergCommitSink, Overwrite};
use iceberg_datafusion::{
    IcebergCatalogProvider, IcebergDataFusionConfig, IcebergTableProvider,
    from_datafusion_error,
};
use iceberg_datafusion_test_tools::{FixtureCatalog, FixtureTable};

const TABLE: &str = "iceberg.ns.t";

async fn create_table(
    fixtures: &FixtureCatalog,
    partitioned: bool,
) -> Result<FixtureTable, Box<dyn Error>> {
    create_table_by(fixtures, partitioned.then_some(Transform::Identity)).await
}

async fn create_table_by(
    fixtures: &FixtureCatalog,
    transform: Option<Transform>,
) -> Result<FixtureTable, Box<dyn Error>> {
    let schema = Schema::builder()
        .with_fields(vec![
            NestedField::required(1, "id", Type::Primitive(PrimitiveType::Int)).into(),
            NestedField::required(2, "cat", Type::Primitive(PrimitiveType::Int)).into(),
        ])
        .build()?;
    let mut table = fixtures.table(TableIdent::from_strs(["ns", "t"])?, schema);
    if let Some(transform) = transform {
        table = table.partition_by("cat", transform);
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
    let config = SessionConfig::new()
        .with_target_partitions(2)
        .with_option_extension(IcebergDataFusionConfig::default());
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

async fn dynamic_session(
    fixtures: &FixtureCatalog,
) -> Result<SessionContext, Box<dyn Error>> {
    let ctx = session(fixtures).await?;
    query(&ctx, "SET iceberg.write.overwrite_mode = 'dynamic'").await?;
    Ok(ctx)
}

async fn plan(
    ctx: &SessionContext,
    sql: &str,
) -> Result<Arc<dyn ExecutionPlan>, Box<dyn Error>> {
    let plan = create_logical_plan(&ctx.state(), sql).await?;
    let rows = ctx.execute_logical_plan(plan).await?;
    Ok(rows.create_physical_plan().await?)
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
    insta::assert_snapshot!(displayable(plan.as_ref()).indent(false).to_string().lines().next().unwrap(), @"DataSinkExec: sink=IcebergCommitSink(table=ns.t, overwrite=static, replaces=[all rows])");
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
                .contains("IcebergError(CommitStaleSnapshot)"),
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
                .contains("IcebergError(CommitStaleSnapshot)"),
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
        let error = from_datafusion_error(error);
        let stale = ErrorKind::Commit(CommitErrorKind::StaleSnapshot);
        assert_eq!(error.kind(), stale);
        assert_eq!(
            error.message(),
            "Table ns.t changed while a statement that reads and writes it was being \
             planned; run the statement again"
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

/// Only the partitions that receive rows are replaced, also when a kept file shares a
/// manifest with a replaced one. The mode is the one set when the insert was planned.
#[tokio::test]
async fn dynamic_replaces_the_partitions_it_writes() -> Result<(), Box<dyn Error>> {
    let fixtures = FixtureCatalog::try_new().await?;
    let mut table = create_table(&fixtures, true).await?;
    table
        .append()
        .file(batch(&[1, 2], &[1, 1])?)
        .file(batch(&[3], &[2])?)
        .commit()
        .await?;
    table
        .append()
        .file(batch(&[4], &[1])?)
        .file(batch(&[5], &[3])?)
        .commit()
        .await?;
    let ctx = dynamic_session(&fixtures).await?;

    let plan = plan(
        &ctx,
        &format!("INSERT OVERWRITE {TABLE} VALUES (10, 1), (11, 9)"),
    )
    .await?;
    query(&ctx, "SET iceberg.write.overwrite_mode = 'static'").await?;
    insta::assert_snapshot!(displayable(plan.as_ref()).indent(false).to_string().lines().next().unwrap(), @"DataSinkExec: sink=IcebergCommitSink(table=ns.t, overwrite=dynamic, replaces=[partitions that receive rows])");
    collect(plan, ctx.task_ctx()).await?;
    insta::assert_snapshot!(rows(&ctx).await?, @r"
    +----+-----+
    | id | cat |
    +----+-----+
    | 3  | 2   |
    | 5  | 3   |
    | 10 | 1   |
    | 11 | 9   |
    +----+-----+
    ");
    assert_eq!(
        summary(&reload(&table).await?),
        (Operation::Overwrite, ["2", "2", "4"].map(String::from))
    );
    Ok(())
}

#[tokio::test]
async fn dynamic_without_rows_changes_nothing() -> Result<(), Box<dyn Error>> {
    for partitioned in [true, false] {
        let fixtures = FixtureCatalog::try_new().await?;
        let mut table = create_table(&fixtures, partitioned).await?;
        table.append().file(batch(&[1], &[1])?).commit().await?;
        let ctx = dynamic_session(&fixtures).await?;

        query(
            &ctx,
            &format!("INSERT OVERWRITE {TABLE} SELECT * FROM {TABLE} WHERE id > 1"),
        )
        .await?;
        assert_eq!(
            reload(&table).await?.metadata_location(),
            table.table().metadata_location()
        );
    }
    Ok(())
}

/// A table whose only partition field is void has a single partition too.
#[tokio::test]
async fn dynamic_replaces_an_unpartitioned_table() -> Result<(), Box<dyn Error>> {
    for transform in [None, Some(Transform::Void)] {
        let fixtures = FixtureCatalog::try_new().await?;
        create_table_by(&fixtures, transform).await?;
        let ctx = dynamic_session(&fixtures).await?;

        query(&ctx, &format!("INSERT INTO {TABLE} VALUES (1, 1), (2, 2)")).await?;
        query(&ctx, &format!("INSERT OVERWRITE {TABLE} VALUES (3, 3)")).await?;
        let rows = rows(&ctx).await?;
        insta::allow_duplicates! {
            insta::assert_snapshot!(rows, @r"
            +----+-----+
            | id | cat |
            +----+-----+
            | 3  | 3   |
            +----+-----+
            ");
        }
    }
    Ok(())
}

/// Files with another partition spec have no partition to compare, so nothing is written.
/// Once they are gone, the overwrite works.
#[tokio::test]
async fn dynamic_refuses_files_of_another_partition_spec() -> Result<(), Box<dyn Error>> {
    let fixtures = FixtureCatalog::try_new().await?;
    let mut table = create_table(&fixtures, true).await?;
    table.append().file(batch(&[1], &[1])?).commit().await?;
    let spec = UnboundPartitionSpec::builder()
        .add_partition_field(
            UnboundPartitionField::builder()
                .source_ids(vec![1])
                .name("id".to_string())
                .transform(Transform::Identity)
                .build()?,
        )?
        .build();
    let metadata = table.table().metadata().clone().into_builder(None);
    table
        .commit(metadata.add_default_partition_spec(spec)?.build()?.metadata)
        .await?;
    table.append().file(batch(&[2], &[2])?).commit().await?;
    let ctx = dynamic_session(&fixtures).await?;
    let overwrite = format!("INSERT OVERWRITE {TABLE} VALUES (2, 3)");

    // The sink checks too, for plans that weren't built by `insert_into`.
    let insert = plan(&ctx, &format!("INSERT INTO {TABLE} VALUES (2, 3)")).await?;
    let sink = IcebergCommitSink::new(reload(&table).await?, fixtures.catalog())
        .with_overwrite(Some(Overwrite::Dynamic));
    let write = Arc::clone(insert.children()[0]);
    let rebuilt = Arc::new(DataSinkExec::new(write, Arc::new(sink), None));
    let error = collect(rebuilt, ctx.task_ctx()).await.unwrap_err();
    assert!(error.to_string().contains("older partition layout"));

    let error = plan(&ctx, &overwrite).await.unwrap_err();
    insta::assert_snapshot!(error, @"This feature is not implemented: Table ns.t still has data files from an older partition layout, so a dynamic overwrite can't tell which of them to replace; rewrite them with the current layout or replace the whole table");
    assert_eq!(
        reload(&table).await?.metadata_location(),
        table.table().metadata_location()
    );

    query(&ctx, "SET iceberg.write.overwrite_mode = 'static'").await?;
    query(
        &ctx,
        &format!("INSERT OVERWRITE {TABLE} SELECT * FROM {TABLE}"),
    )
    .await?;
    query(&ctx, "SET iceberg.write.overwrite_mode = 'dynamic'").await?;
    query(&ctx, &overwrite).await?;
    insta::assert_snapshot!(rows(&ctx).await?, @r"
    +----+-----+
    | id | cat |
    +----+-----+
    | 1  | 1   |
    | 2  | 3   |
    +----+-----+
    ");
    Ok(())
}

/// Null is a partition of its own.
#[tokio::test]
async fn dynamic_replaces_null_partitions() -> Result<(), Box<dyn Error>> {
    let fixtures = FixtureCatalog::try_new().await?;
    let int = || Type::Primitive(PrimitiveType::Int);
    let schema = Schema::builder()
        .with_fields(vec![
            NestedField::required(1, "id", int()).into(),
            NestedField::optional(2, "a", int()).into(),
            NestedField::optional(3, "b", int()).into(),
        ])
        .build()?;
    fixtures
        .table(TableIdent::from_strs(["ns", "t"])?, schema)
        .partition_by("a", Transform::Identity)
        .partition_by("b", Transform::Identity)
        .create()
        .await?;
    let ctx = dynamic_session(&fixtures).await?;
    query(
        &ctx,
        &format!(
            "INSERT INTO {TABLE} VALUES
             (1, NULL, NULL), (2, NULL, 0), (3, 0, NULL), (4, 0, 0), (5, NULL, NULL)"
        ),
    )
    .await?;

    query(
        &ctx,
        &format!("INSERT OVERWRITE {TABLE} VALUES (10, NULL, NULL), (11, 0, NULL)"),
    )
    .await?;
    insta::assert_snapshot!(rows(&ctx).await?, @r"
    +----+---+---+
    | id | a | b |
    +----+---+---+
    | 2  |   | 0 |
    | 4  | 0 | 0 |
    | 10 |   |   |
    | 11 | 0 |   |
    +----+---+---+
    ");
    Ok(())
}

/// Partitions are compared by their transformed values.
#[tokio::test]
async fn dynamic_with_hidden_partitioning() -> Result<(), Box<dyn Error>> {
    let mut results = vec![];
    for (column, transform) in [
        ("ts", Transform::Day),
        ("name", Transform::Truncate(1)),
        ("id", Transform::Bucket(2)),
    ] {
        let fixtures = FixtureCatalog::try_new().await?;
        let schema = Schema::builder()
            .with_fields(vec![
                NestedField::required(1, "id", Type::Primitive(PrimitiveType::Int))
                    .into(),
                NestedField::optional(2, "ts", Type::Primitive(PrimitiveType::Timestamp))
                    .into(),
                NestedField::optional(3, "name", Type::Primitive(PrimitiveType::String))
                    .into(),
            ])
            .build()?;
        fixtures
            .table(TableIdent::from_strs(["ns", "t"])?, schema)
            .partition_by(column, transform)
            .create()
            .await?;
        let ctx = dynamic_session(&fixtures).await?;
        query(
            &ctx,
            &format!(
                "INSERT INTO {TABLE} VALUES
                 (0, TIMESTAMP '2026-01-01 00:00:00', 'banana'),
                 (1, TIMESTAMP '2026-01-01 08:00:00', 'apple'),
                 (2, TIMESTAMP '2026-01-02 00:00:00', 'avocado'),
                 (3, TIMESTAMP '1969-12-31 23:00:00', 'cherry')"
            ),
        )
        .await?;
        query(
            &ctx,
            &format!(
                "INSERT OVERWRITE {TABLE}
                 VALUES (8, TIMESTAMP '2026-01-01 23:59:59', 'apricot')"
            ),
        )
        .await?;
        results.push(format!("{transform}({column})\n{}", rows(&ctx).await?));
    }
    insta::assert_snapshot!(results.join("\n"), @r"
    day(ts)
    +----+---------------------+---------+
    | id | ts                  | name    |
    +----+---------------------+---------+
    | 2  | 2026-01-02T00:00:00 | avocado |
    | 3  | 1969-12-31T23:00:00 | cherry  |
    | 8  | 2026-01-01T23:59:59 | apricot |
    +----+---------------------+---------+
    truncate[1](name)
    +----+---------------------+---------+
    | id | ts                  | name    |
    +----+---------------------+---------+
    | 0  | 2026-01-01T00:00:00 | banana  |
    | 3  | 1969-12-31T23:00:00 | cherry  |
    | 8  | 2026-01-01T23:59:59 | apricot |
    +----+---------------------+---------+
    bucket[2](id)
    +----+---------------------+---------+
    | id | ts                  | name    |
    +----+---------------------+---------+
    | 0  | 2026-01-01T00:00:00 | banana  |
    | 1  | 2026-01-01T08:00:00 | apple   |
    | 2  | 2026-01-02T00:00:00 | avocado |
    | 8  | 2026-01-01T23:59:59 | apricot |
    +----+---------------------+---------+
    ");
    Ok(())
}

/// A partition written before its source column was promoted holds an int, and one
/// written since then a long.
#[tokio::test]
async fn dynamic_matches_partitions_of_a_promoted_column() -> Result<(), Box<dyn Error>> {
    let fixtures = FixtureCatalog::try_new().await?;
    let mut table = create_table(&fixtures, true).await?;
    table
        .append()
        .file(batch(&[1], &[1])?)
        .file(batch(&[2], &[2])?)
        .commit()
        .await?;
    let schema = Schema::builder()
        .with_fields(vec![
            NestedField::required(1, "id", Type::Primitive(PrimitiveType::Int)).into(),
            NestedField::required(2, "cat", Type::Primitive(PrimitiveType::Long)).into(),
        ])
        .build()?;
    let metadata = table.table().metadata().clone().into_builder(None);
    table
        .commit(metadata.add_current_schema(schema)?.build()?.metadata)
        .await?;
    let ctx = dynamic_session(&fixtures).await?;

    query(&ctx, &format!("INSERT OVERWRITE {TABLE} VALUES (3, 1)")).await?;
    insta::assert_snapshot!(rows(&ctx).await?, @r"
    +----+-----+
    | id | cat |
    +----+-----+
    | 2  | 2   |
    | 3  | 1   |
    +----+-----+
    ");
    Ok(())
}

/// Rows deleted from a kept partition stay deleted, and deletes in a replaced one don't
/// affect the new rows.
#[tokio::test]
async fn dynamic_keeps_position_deletes() -> Result<(), Box<dyn Error>> {
    let fixtures = FixtureCatalog::try_new().await?;
    let mut table = create_table(&fixtures, true).await?;
    let files = table
        .append()
        .file(batch(&[1, 2], &[1, 1])?)
        .file(batch(&[3, 4], &[2, 2])?)
        .commit()
        .await?;
    table.delete_positions(&[(&files[0], 0)]).await?;
    table.delete_positions(&[(&files[1], 0)]).await?;
    let ctx = dynamic_session(&fixtures).await?;

    query(
        &ctx,
        &format!(
            "INSERT OVERWRITE {TABLE} SELECT id + 10, cat FROM {TABLE} WHERE cat = 1"
        ),
    )
    .await?;
    insta::assert_snapshot!(rows(&ctx).await?, @r"
    +----+-----+
    | id | cat |
    +----+-----+
    | 4  | 2   |
    | 12 | 1   |
    +----+-----+
    ");
    Ok(())
}

/// The path and first row id of each live file of `table`.
async fn first_row_ids(
    table: &Table,
) -> Result<BTreeMap<String, Option<i64>>, Box<dyn Error>> {
    let snapshot = table.metadata().current_snapshot().unwrap();
    let mut ids = BTreeMap::new();
    for manifest in table.manifest_list_reader(snapshot).load().await?.entries() {
        let manifest = table.manifest_reader().read(manifest).await?;
        for entry in manifest.entries().iter().filter(|entry| entry.is_alive()) {
            let file = entry.data_file();
            ids.insert(file.file_path().to_string(), file.first_row_id());
        }
    }
    Ok(ids)
}

/// The rows of kept files keep their row ids, although the manifest is rewritten.
#[tokio::test]
async fn dynamic_keeps_row_ids_of_v3_tables() -> Result<(), Box<dyn Error>> {
    let fixtures = FixtureCatalog::try_new().await?;
    let v2 = create_table(&FixtureCatalog::try_new().await?, true).await?;
    let metadata = v2.table().metadata();
    let namespace = NamespaceIdent::new("ns".to_string());
    let catalog = fixtures.catalog();
    catalog
        .create_namespace(&namespace, Default::default())
        .await?;
    let creation = TableCreation::builder()
        .name("t".to_string())
        .schema(metadata.current_schema().as_ref().clone())
        .partition_spec(metadata.default_partition_spec().as_ref().clone())
        .format_version(FormatVersion::V3)
        .build();
    catalog.create_table(&namespace, creation).await?;
    let ident = TableIdent::from_strs(["ns", "t"])?;
    let ctx = dynamic_session(&fixtures).await?;
    query(
        &ctx,
        &format!("INSERT INTO {TABLE} VALUES (1, 1), (2, 2), (3, 3)"),
    )
    .await?;
    let before = first_row_ids(&catalog.load_table(&ident).await?).await?;

    query(&ctx, &format!("INSERT OVERWRITE {TABLE} VALUES (10, 1)")).await?;
    let after = first_row_ids(&catalog.load_table(&ident).await?).await?;
    let kept = before
        .iter()
        .filter(|(path, id)| after.get(*path) == Some(id));
    assert_eq!(kept.count(), 2, "{before:?} {after:?}");
    assert!(after.values().all(Option::is_some), "{after:?}");
    insta::assert_snapshot!(rows(&ctx).await?, @r"
    +----+-----+
    | id | cat |
    +----+-----+
    | 2  | 2   |
    | 3  | 3   |
    | 10 | 1   |
    +----+-----+
    ");
    Ok(())
}

/// Any commit after planning makes the overwrite fail, also one to a partition it keeps.
#[tokio::test]
async fn dynamic_rejects_concurrent_commits() -> Result<(), Box<dyn Error>> {
    for category in [1, 2, 3] {
        let fixtures = FixtureCatalog::try_new().await?;
        let mut table = create_table(&fixtures, true).await?;
        table
            .append()
            .file(batch(&[1], &[1])?)
            .file(batch(&[2], &[2])?)
            .commit()
            .await?;
        let ctx = dynamic_session(&fixtures).await?;
        let overwrite =
            plan(&ctx, &format!("INSERT OVERWRITE {TABLE} VALUES (10, 1)")).await?;

        table
            .append()
            .file(batch(&[3], &[category])?)
            .commit()
            .await?;
        let before = rows(&ctx).await?;
        let error = collect(overwrite, ctx.task_ctx()).await.unwrap_err();
        assert!(
            error
                .to_string()
                .contains("IcebergError(CommitStaleSnapshot)"),
            "{error}"
        );
        assert_eq!(rows(&ctx).await?, before);
    }
    Ok(())
}
