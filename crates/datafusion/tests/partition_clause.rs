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

//! `INSERT OVERWRITE … PARTITION (…)`: which rows it replaces, what it refuses, and that it
//! changes nothing when it fails.

use std::collections::BTreeSet;
use std::error::Error;
use std::sync::Arc;

use datafusion::arrow::array::{ArrayRef, AsArray, Int32Array, RecordBatch, StringArray};
use datafusion::arrow::compute::cast;
use datafusion::arrow::datatypes::DataType;
use datafusion::common::ScalarValue;
use datafusion::datasource::sink::DataSinkExec;
use datafusion::execution::context::{SessionConfig, SessionContext};
use datafusion::parquet::file::properties::{EnabledStatistics, WriterProperties};
use datafusion::physical_plan::{ExecutionPlan, collect};
use iceberg::TableIdent;
use iceberg::spec::{FormatVersion, NestedField, PrimitiveType, Schema, Transform, Type};
use iceberg::table::Table;
use iceberg::transaction::{
    ApplyTransactionAction, Transaction, UpdatePartitionSpecAction,
};
use iceberg_datafusion::sql::create_logical_plan;
use iceberg_datafusion::write::{IcebergCommitSink, Overwrite, PartitionValues};
use iceberg_datafusion::{IcebergCatalogProvider, IcebergDataFusionConfig};
use iceberg_datafusion_test_tools::{FixtureCatalog, FixtureTable};

type TestResult<T> = Result<T, Box<dyn Error>>;

const VERSIONS: [FormatVersion; 2] = [FormatVersion::V2, FormatVersion::V3];
const REGION_AND_CAT: [(&str, Transform); 2] = [
    ("region", Transform::Identity),
    ("cat", Transform::Identity),
];

/// The table `t`, with the columns `id`, `region`, `cat`, `ts` and `Name`.
struct TestTable {
    fixtures: FixtureCatalog,
    table: FixtureTable,
    ctx: SessionContext,
}

impl TestTable {
    async fn new(
        version: FormatVersion,
        partition_by: &[(&str, Transform)],
    ) -> TestResult<Self> {
        Self::with_schema(version, schema(PrimitiveType::Int)?, partition_by).await
    }

    async fn with_schema(
        version: FormatVersion,
        schema: Schema,
        partition_by: &[(&str, Transform)],
    ) -> TestResult<Self> {
        let fixtures = FixtureCatalog::try_new().await?;
        let mut table = fixtures
            .table(TableIdent::from_strs(["ns", "t"])?, schema)
            .format_version(version)
            .property("write.delete.mode", "merge-on-read");
        for (column, transform) in partition_by {
            table = table.partition_by(*column, *transform);
        }
        let table = table.create().await?;
        let config = SessionConfig::new()
            .with_target_partitions(2)
            .with_default_catalog_and_schema("iceberg", "ns")
            .with_create_default_catalog_and_schema(false)
            .with_option_extension(IcebergDataFusionConfig::default());
        let ctx = SessionContext::new_with_config(config);
        let catalog = IcebergCatalogProvider::catalog_builder(fixtures.catalog());
        ctx.register_catalog("iceberg", Arc::new(catalog.build().await?));
        Ok(Self {
            fixtures,
            table,
            ctx,
        })
    }

    /// Partitioned by `region` and `cat`, with each row in a partition of its own.
    async fn with_rows(version: FormatVersion) -> TestResult<Self> {
        let table = Self::new(version, &REGION_AND_CAT).await?;
        table
            .run(
                "INSERT INTO t (id, region, cat) VALUES (1, 'fi', 1), (2, 'fi', 2),
                 (3, 'fi', NULL), (4, 'se', 1), (5, NULL, 1), (6, NULL, NULL)",
            )
            .await?;
        Ok(table)
    }

    async fn plan(&self, sql: &str) -> TestResult<Arc<dyn ExecutionPlan>> {
        let plan = create_logical_plan(&self.ctx.state(), sql).await?;
        let rows = self.ctx.execute_logical_plan(plan).await?;
        Ok(rows.create_physical_plan().await?)
    }

    async fn run(&self, sql: &str) -> TestResult<()> {
        self.execute(self.plan(sql).await?).await
    }

    async fn execute(&self, plan: Arc<dyn ExecutionPlan>) -> TestResult<()> {
        collect(plan, self.ctx.task_ctx()).await?;
        Ok(())
    }

    async fn use_dynamic_mode(&self) -> TestResult<()> {
        self.run("SET iceberg.write.overwrite_mode = 'dynamic'")
            .await
    }

    /// The `id`, `region` and `cat` of each row.
    async fn rows(&self) -> TestResult<String> {
        self.text(
            "SELECT concat_ws(' ', id, coalesce(region, '-'), coalesce(cat::text, '-'))
             FROM t ORDER BY id",
        )
        .await
    }

    /// The only column of a query.
    async fn text(&self, sql: &str) -> TestResult<String> {
        let mut rows = vec![];
        for batch in self.ctx.sql(sql).await?.collect().await? {
            let column = cast(batch.column(0), &DataType::Utf8)?;
            let values = column.as_string::<i32>().iter();
            rows.extend(values.map(|value| value.unwrap_or("NULL").to_string()));
        }
        Ok(rows.join(", "))
    }

    /// What `EXPLAIN` says about the write of `sql`.
    async fn explain(&self, sql: &str) -> TestResult<String> {
        let sql = format!("EXPLAIN {sql}");
        let plan = create_logical_plan(&self.ctx.state(), &sql).await?;
        for batch in self.ctx.execute_logical_plan(plan).await?.collect().await? {
            for text in batch.column(1).as_string::<i32>().iter().flatten() {
                if let Some(start) = text.find("overwrite=") {
                    let line = text[start..].lines().next().unwrap_or_default();
                    return Ok(line.trim_end_matches(')').to_string());
                }
            }
        }
        Err("EXPLAIN shows no overwrite".into())
    }

    async fn load(&self) -> TestResult<Table> {
        let catalog = self.fixtures.catalog();
        Ok(catalog.load_table(self.table.ident()).await?)
    }

    async fn files(&self) -> TestResult<BTreeSet<String>> {
        let table = self.load().await?;
        let snapshot = table.metadata().current_snapshot().ok_or("no snapshot")?;
        let mut files = BTreeSet::new();
        for manifest in table.manifest_list_reader(snapshot).load().await?.entries() {
            let manifest = table.manifest_reader().read(manifest).await?;
            let live = manifest.entries().iter().filter(|entry| entry.is_alive());
            files.extend(live.map(|entry| entry.data_file().file_path().to_string()));
        }
        Ok(files)
    }

    /// The error of `sql`, which must change nothing.
    async fn refused(&self, sql: &str) -> TestResult<String> {
        let before = self.load().await?;
        let Err(error) = self.run(sql).await else {
            return Err(format!("{sql} didn't fail").into());
        };
        let after = self.load().await?;
        assert_eq!(
            after.metadata_location(),
            before.metadata_location(),
            "{sql}"
        );
        Ok(error.to_string())
    }

    /// Changes how new files are partitioned.
    async fn repartition(
        &self,
        change: impl FnOnce(UpdatePartitionSpecAction) -> UpdatePartitionSpecAction,
    ) -> TestResult<()> {
        let table = self.load().await?;
        let tx = Transaction::new(&table);
        let tx = change(tx.update_partition_spec()).apply(tx)?;
        tx.commit(self.fixtures.catalog().as_ref()).await?;
        Ok(())
    }
}

fn schema(cat: PrimitiveType) -> TestResult<Schema> {
    let optional = |id, name, column_type| {
        NestedField::optional(id, name, Type::Primitive(column_type)).into()
    };
    let id = NestedField::required(1, "id", Type::Primitive(PrimitiveType::Int));
    Ok(Schema::builder()
        .with_fields(vec![
            id.into(),
            optional(2, "region", PrimitiveType::String),
            optional(3, "cat", cat),
            optional(4, "ts", PrimitiveType::Timestamp),
            optional(5, "Name", PrimitiveType::String),
        ])
        .build()?)
}

fn batch(ids: &[i32], region: &str, cat: i32) -> TestResult<RecordBatch> {
    let regions = StringArray::from(vec![region; ids.len()]);
    let cats = Int32Array::from(vec![cat; ids.len()]);
    Ok(RecordBatch::try_from_iter([
        ("id", Arc::new(Int32Array::from(ids.to_vec())) as ArrayRef),
        ("region", Arc::new(regions) as ArrayRef),
        ("cat", Arc::new(cats) as ArrayRef),
    ])?)
}

/// What `EXPLAIN` says for each clause and query, and the rows afterwards.
async fn replaced_rows(is_dynamic: bool) -> TestResult<String> {
    let some = "SELECT 10, 1, NULL, 'new'";
    let cases = [
        ("(region = 'fi')", some),
        ("(region = 'fi') (cat, id)", "SELECT 7, 10"),
        ("(region = 'fi') (id)", "SELECT 10"),
        ("(region = 'fi')", "SELECT 10, 1, NULL, 'new' WHERE false"),
        ("(region = 'fi', cat = 1)", "SELECT 10, NULL, 'new'"),
        ("(cat = 1, region = 'fi')", "SELECT 10, NULL, 'new'"),
        ("(region = 'fi', cat)", some),
        ("(cat, region = 'fi')", some),
        ("(cat = 1)", "SELECT 10, 'fi', NULL, 'new'"),
        ("(region = NULL)", some),
        ("(region = NULL, cat = NULL)", "SELECT 10, NULL, 'new'"),
        ("(region = 'no')", some),
        ("(region = 'no')", "SELECT 10, 1, NULL, 'new' WHERE false"),
        ("(region)", "SELECT 10, 'fi', 1, NULL, 'new'"),
        (
            "(region, cat)",
            "SELECT 10, 'fi', 1, NULL, 'new' WHERE false",
        ),
    ];
    let mut results = [vec![], vec![]];
    for (version, results) in VERSIONS.into_iter().zip(&mut results) {
        for (clause, query) in cases {
            let table = TestTable::with_rows(version).await?;
            if is_dynamic {
                table.use_dynamic_mode().await?;
            }
            let before = table.files().await?;
            let sql = format!("INSERT OVERWRITE t PARTITION {clause} {query}");
            let explained = table.explain(&sql).await?;
            table.run(&sql).await?;
            let kept = table.files().await?.intersection(&before).count();
            let rows = table.rows().await?;
            results.push(format!(
                "{clause} {query}\n  {explained}\n  {kept} files kept: {rows}"
            ));
        }
    }
    let [v2, v3] = results.map(|results| results.join("\n"));
    assert_eq!(v2, v3);
    Ok(v3)
}

#[tokio::test]
async fn static_mode_replaces_the_rows_of_the_clause() -> TestResult<()> {
    insta::assert_snapshot!(replaced_rows(false).await?, @r"
    (region = 'fi') SELECT 10, 1, NULL, 'new'
      overwrite=static, replaces=[region = 'fi']
      3 files kept: 4 se 1, 5 - 1, 6 - -, 10 fi 1
    (region = 'fi') (cat, id) SELECT 7, 10
      overwrite=static, replaces=[region = 'fi']
      3 files kept: 4 se 1, 5 - 1, 6 - -, 10 fi 7
    (region = 'fi') (id) SELECT 10
      overwrite=static, replaces=[region = 'fi']
      3 files kept: 4 se 1, 5 - 1, 6 - -, 10 fi -
    (region = 'fi') SELECT 10, 1, NULL, 'new' WHERE false
      overwrite=static, replaces=[region = 'fi']
      3 files kept: 4 se 1, 5 - 1, 6 - -
    (region = 'fi', cat = 1) SELECT 10, NULL, 'new'
      overwrite=static, replaces=[region = 'fi' AND cat = 1]
      5 files kept: 2 fi 2, 3 fi -, 4 se 1, 5 - 1, 6 - -, 10 fi 1
    (cat = 1, region = 'fi') SELECT 10, NULL, 'new'
      overwrite=static, replaces=[cat = 1 AND region = 'fi']
      5 files kept: 2 fi 2, 3 fi -, 4 se 1, 5 - 1, 6 - -, 10 fi 1
    (region = 'fi', cat) SELECT 10, 1, NULL, 'new'
      overwrite=static, replaces=[region = 'fi']
      3 files kept: 4 se 1, 5 - 1, 6 - -, 10 fi 1
    (cat, region = 'fi') SELECT 10, 1, NULL, 'new'
      overwrite=static, replaces=[region = 'fi']
      3 files kept: 4 se 1, 5 - 1, 6 - -, 10 fi 1
    (cat = 1) SELECT 10, 'fi', NULL, 'new'
      overwrite=static, replaces=[cat = 1]
      3 files kept: 2 fi 2, 3 fi -, 6 - -, 10 fi 1
    (region = NULL) SELECT 10, 1, NULL, 'new'
      overwrite=static, replaces=[region IS NULL]
      4 files kept: 1 fi 1, 2 fi 2, 3 fi -, 4 se 1, 10 - 1
    (region = NULL, cat = NULL) SELECT 10, NULL, 'new'
      overwrite=static, replaces=[region IS NULL AND cat IS NULL]
      5 files kept: 1 fi 1, 2 fi 2, 3 fi -, 4 se 1, 5 - 1, 10 - -
    (region = 'no') SELECT 10, 1, NULL, 'new'
      overwrite=static, replaces=[region = 'no']
      6 files kept: 1 fi 1, 2 fi 2, 3 fi -, 4 se 1, 5 - 1, 6 - -, 10 no 1
    (region = 'no') SELECT 10, 1, NULL, 'new' WHERE false
      overwrite=static, replaces=[region = 'no']
      6 files kept: 1 fi 1, 2 fi 2, 3 fi -, 4 se 1, 5 - 1, 6 - -
    (region) SELECT 10, 'fi', 1, NULL, 'new'
      overwrite=static, replaces=[all rows]
      0 files kept: 10 fi 1
    (region, cat) SELECT 10, 'fi', 1, NULL, 'new' WHERE false
      overwrite=static, replaces=[all rows]
      0 files kept:
    ");
    Ok(())
}

#[tokio::test]
async fn dynamic_mode_replaces_the_partitions_it_writes() -> TestResult<()> {
    insta::assert_snapshot!(replaced_rows(true).await?, @r"
    (region = 'fi') SELECT 10, 1, NULL, 'new'
      overwrite=dynamic, replaces=[partitions that receive rows]
      5 files kept: 2 fi 2, 3 fi -, 4 se 1, 5 - 1, 6 - -, 10 fi 1
    (region = 'fi') (cat, id) SELECT 7, 10
      overwrite=dynamic, replaces=[partitions that receive rows]
      6 files kept: 1 fi 1, 2 fi 2, 3 fi -, 4 se 1, 5 - 1, 6 - -, 10 fi 7
    (region = 'fi') (id) SELECT 10
      overwrite=dynamic, replaces=[partitions that receive rows]
      5 files kept: 1 fi 1, 2 fi 2, 4 se 1, 5 - 1, 6 - -, 10 fi -
    (region = 'fi') SELECT 10, 1, NULL, 'new' WHERE false
      overwrite=dynamic, replaces=[partitions that receive rows]
      6 files kept: 1 fi 1, 2 fi 2, 3 fi -, 4 se 1, 5 - 1, 6 - -
    (region = 'fi', cat = 1) SELECT 10, NULL, 'new'
      overwrite=dynamic, replaces=[partitions that receive rows]
      5 files kept: 2 fi 2, 3 fi -, 4 se 1, 5 - 1, 6 - -, 10 fi 1
    (cat = 1, region = 'fi') SELECT 10, NULL, 'new'
      overwrite=dynamic, replaces=[partitions that receive rows]
      5 files kept: 2 fi 2, 3 fi -, 4 se 1, 5 - 1, 6 - -, 10 fi 1
    (region = 'fi', cat) SELECT 10, 1, NULL, 'new'
      overwrite=dynamic, replaces=[partitions that receive rows]
      5 files kept: 2 fi 2, 3 fi -, 4 se 1, 5 - 1, 6 - -, 10 fi 1
    (cat, region = 'fi') SELECT 10, 1, NULL, 'new'
      overwrite=dynamic, replaces=[partitions that receive rows]
      5 files kept: 2 fi 2, 3 fi -, 4 se 1, 5 - 1, 6 - -, 10 fi 1
    (cat = 1) SELECT 10, 'fi', NULL, 'new'
      overwrite=dynamic, replaces=[partitions that receive rows]
      5 files kept: 2 fi 2, 3 fi -, 4 se 1, 5 - 1, 6 - -, 10 fi 1
    (region = NULL) SELECT 10, 1, NULL, 'new'
      overwrite=dynamic, replaces=[partitions that receive rows]
      5 files kept: 1 fi 1, 2 fi 2, 3 fi -, 4 se 1, 6 - -, 10 - 1
    (region = NULL, cat = NULL) SELECT 10, NULL, 'new'
      overwrite=dynamic, replaces=[partitions that receive rows]
      5 files kept: 1 fi 1, 2 fi 2, 3 fi -, 4 se 1, 5 - 1, 10 - -
    (region = 'no') SELECT 10, 1, NULL, 'new'
      overwrite=dynamic, replaces=[partitions that receive rows]
      6 files kept: 1 fi 1, 2 fi 2, 3 fi -, 4 se 1, 5 - 1, 6 - -, 10 no 1
    (region = 'no') SELECT 10, 1, NULL, 'new' WHERE false
      overwrite=dynamic, replaces=[partitions that receive rows]
      6 files kept: 1 fi 1, 2 fi 2, 3 fi -, 4 se 1, 5 - 1, 6 - -
    (region) SELECT 10, 'fi', 1, NULL, 'new'
      overwrite=dynamic, replaces=[partitions that receive rows]
      5 files kept: 2 fi 2, 3 fi -, 4 se 1, 5 - 1, 6 - -, 10 fi 1
    (region, cat) SELECT 10, 'fi', 1, NULL, 'new' WHERE false
      overwrite=dynamic, replaces=[partitions that receive rows]
      6 files kept: 1 fi 1, 2 fi 2, 3 fi -, 4 se 1, 5 - 1, 6 - -
    ");
    Ok(())
}

/// The columns may also come before the clause, and names and keywords ignore case.
#[tokio::test]
async fn accepts_other_spellings() -> TestResult<()> {
    for sql in [
        "INSERT OVERWRITE t (cat, id) PARTITION (region = 'fi') SELECT 7, 10",
        "INSERT OVERWRITE TABLE t PARTITION (region = 'fi') (cat, id) SELECT 7, 10",
        "insert overwrite into iceberg.ns.t partition(REGION='fi')(CAT,\"id\")select 7,10",
        "INSERT OVERWRITE t PARTITION (region = 'fi') -- the columns
         (cat, id) VALUES (7, 10)",
        "INSERT OVERWRITE t PARTITION (region = 'fi') (cat, id) (SELECT 7, 10)",
        "INSERT OVERWRITE t PARTITION (region = 'fi') (cat, id)
         WITH s AS (SELECT 7, 10) SELECT * FROM s",
    ] {
        let table = TestTable::with_rows(FormatVersion::V3).await?;
        table.run(sql).await?;
        assert_eq!(
            table.rows().await?,
            "4 se 1, 5 - 1, 6 - -, 10 fi 7",
            "{sql}"
        );
    }

    let table = TestTable::with_rows(FormatVersion::V3).await?;
    table
        .run("PREPARE p(INT) AS INSERT OVERWRITE t PARTITION (region = 'fi') (id) SELECT $1")
        .await?;
    table.run("EXECUTE p(11)").await?;
    assert_eq!(table.rows().await?, "4 se 1, 5 - 1, 6 - -, 11 fi -");
    Ok(())
}

/// The query may read the rows it replaces.
#[tokio::test]
async fn reads_the_rows_it_replaces() -> TestResult<()> {
    let table = TestTable::with_rows(FormatVersion::V3).await?;
    table
        .run(
            "INSERT OVERWRITE t PARTITION (region = 'fi')
             SELECT id + 10, cat, ts, \"Name\" FROM t
             WHERE region = 'fi' AND id < (SELECT max(cat) FROM t) + 1",
        )
        .await?;
    assert_eq!(
        table.rows().await?,
        "4 se 1, 5 - 1, 6 - -, 11 fi 1, 12 fi 2"
    );
    Ok(())
}

#[tokio::test]
async fn refuses_other_clauses() -> TestResult<()> {
    let table = TestTable::new(
        FormatVersion::V3,
        &[
            ("region", Transform::Identity),
            ("cat", Transform::Bucket(4)),
            ("ts", Transform::Day),
            ("id", Transform::Identity),
        ],
    )
    .await?;
    table
        .run("INSERT INTO t (id, region) VALUES (1, 'fi')")
        .await?;
    let mut errors = vec![];
    for sql in [
        "INSERT OVERWRITE t PARTITION (cat = 1) SELECT 1",
        "INSERT OVERWRITE t PARTITION (region = 'fi', ts) SELECT 1",
        "INSERT OVERWRITE t PARTITION (\"Name\" = 'x') SELECT 1",
        "INSERT OVERWRITE t PARTITION (name = 'x') SELECT 1",
        "INSERT OVERWRITE t PARTITION (country = 'fi') SELECT 1",
        "INSERT OVERWRITE t PARTITION (region = 'fi', REGION = 'se') SELECT 1",
        "INSERT OVERWRITE t PARTITION (region, region) SELECT 1",
        "INSERT OVERWRITE t PARTITION (id = NULL) SELECT 'fi', 1, NULL, 'x'",
        "INSERT OVERWRITE t PARTITION (region = 'fi') SELECT 1, 'fi', 2, NULL, 'x'",
        "INSERT OVERWRITE t PARTITION (region = 'fi') (id, region) SELECT 1, 'fi'",
        "INSERT OVERWRITE t PARTITION (region = 'fi') (id, cat) SELECT 1",
        "INSERT OVERWRITE t (id) PARTITION (region = 'fi') (cat) SELECT 1",
        "INSERT OVERWRITE t PARTITION (region > 'fi') SELECT 1",
        "INSERT OVERWRITE t PARTITION (region = 'fi' AND id = 1) SELECT 1",
        "INSERT OVERWRITE t PARTITION (t.region = 'fi') SELECT 1",
        "INSERT OVERWRITE t PARTITION (day(ts) = DATE '2026-01-01') SELECT 1",
        "INSERT OVERWRITE t PARTITION (region = lower('FI')) SELECT 1",
        "INSERT OVERWRITE t PARTITION (region = \"fi\") SELECT 1",
        "INSERT INTO t PARTITION (region = 'fi') (id) SELECT 1",
        "INSERT OVERWRITE missing PARTITION (region = 'fi') SELECT 1",
    ] {
        errors.push(format!("{sql}\n  {}", table.refused(sql).await?));
    }
    insta::assert_snapshot!(errors.join("\n"), @r#"
    INSERT OVERWRITE t PARTITION (cat = 1) SELECT 1
      Error during planning: Table ns.t is partitioned by bucket[4](cat), not by cat as it is, so PARTITION can't take cat. Leave it out. To replace only the partitions that receive rows, use the dynamic overwrite mode
    INSERT OVERWRITE t PARTITION (region = 'fi', ts) SELECT 1
      Error during planning: Table ns.t is partitioned by day(ts), not by ts as it is, so PARTITION can't take ts. Leave it out. To replace only the partitions that receive rows, use the dynamic overwrite mode
    INSERT OVERWRITE t PARTITION ("Name" = 'x') SELECT 1
      Error during planning: Table ns.t isn't partitioned by Name. PARTITION can take region, id
    INSERT OVERWRITE t PARTITION (name = 'x') SELECT 1
      Error during planning: Table ns.t has no column name. PARTITION can take region, id
    INSERT OVERWRITE t PARTITION (country = 'fi') SELECT 1
      Error during planning: Table ns.t has no column country. PARTITION can take region, id
    INSERT OVERWRITE t PARTITION (region = 'fi', REGION = 'se') SELECT 1
      Error during planning: PARTITION has region twice. Write it once
    INSERT OVERWRITE t PARTITION (region, region) SELECT 1
      Error during planning: PARTITION has region twice. Write it once
    INSERT OVERWRITE t PARTITION (id = NULL) SELECT 'fi', 1, NULL, 'x'
      Error during planning: id is never NULL in this table, so PARTITION can't have id = NULL
    INSERT OVERWRITE t PARTITION (region = 'fi') SELECT 1, 'fi', 2, NULL, 'x'
      Error during planning: The query must return id, cat, ts, Name, in this order. PARTITION gives the value of region
    INSERT OVERWRITE t PARTITION (region = 'fi') (id, region) SELECT 1, 'fi'
      Error during planning: PARTITION already gives region its value. Leave region out of the column list
    INSERT OVERWRITE t PARTITION (region = 'fi') (id, cat) SELECT 1
      Error during planning: Column count doesn't match insert query!
    INSERT OVERWRITE t (id) PARTITION (region = 'fi') (cat) SELECT 1
      SQL error: ParserError("Expected: SELECT, VALUES, or a subquery in the query body, found: cat at Line: 1, Column: 52")
    INSERT OVERWRITE t PARTITION (region > 'fi') SELECT 1
      Error during planning: PARTITION can't have region > 'fi'. Write a column, or a column and its value, and separate them with commas, as in PARTITION (a = 1, b)
    INSERT OVERWRITE t PARTITION (region = 'fi' AND id = 1) SELECT 1
      Error during planning: PARTITION can't have region = 'fi' AND id = 1. Write a column, or a column and its value, and separate them with commas, as in PARTITION (a = 1, b)
    INSERT OVERWRITE t PARTITION (t.region = 'fi') SELECT 1
      Error during planning: PARTITION can't have t.region = 'fi'. Write a column, or a column and its value, and separate them with commas, as in PARTITION (a = 1, b)
    INSERT OVERWRITE t PARTITION (day(ts) = DATE '2026-01-01') SELECT 1
      Error during planning: PARTITION can't have day(ts) = DATE '2026-01-01'. Write a column, or a column and its value, and separate them with commas, as in PARTITION (a = 1, b)
    INSERT OVERWRITE t PARTITION (region = lower('FI')) SELECT 1
      Error during planning: PARTITION can't have region = lower('FI'). The value must be text in single quotes, or NULL
    INSERT OVERWRITE t PARTITION (region = "fi") SELECT 1
      Error during planning: PARTITION can't have region = "fi". The value must be text in single quotes, or NULL
    INSERT INTO t PARTITION (region = 'fi') (id) SELECT 1
      This feature is not implemented: PARTITION only works with INSERT OVERWRITE. In an INSERT INTO, let the query return those columns
    INSERT OVERWRITE missing PARTITION (region = 'fi') SELECT 1
      Error during planning: table 'missing' not found
    "#);

    let table = TestTable::new(FormatVersion::V3, &[]).await?;
    let error = table
        .refused("INSERT OVERWRITE t PARTITION (region = 'fi') SELECT 1")
        .await?;
    insta::assert_snapshot!(error, @"Error during planning: Table ns.t isn't partitioned by region. This table has no column that PARTITION can take. Use DELETE and INSERT INTO to replace some of its rows");
    Ok(())
}

/// A value has to be one of the column's, not just something that can be cast to one.
#[tokio::test]
async fn converts_values_exactly() -> TestResult<()> {
    let decimal = PrimitiveType::Decimal {
        precision: 9,
        scale: 2,
    };
    let date = "'2026-12-23', DATE '2026-12-23', NULL";
    let cases: [(PrimitiveType, &str, &str); 9] = [
        (
            PrimitiveType::Int,
            "7, -7, '7', 2147483647, NULL",
            "7.0, 7.5, '7.5', 2147483648, 'x', '', ' 7', TRUE, 1e1",
        ),
        (
            PrimitiveType::Long,
            "7, 9223372036854775807, '-9223372036854775808'",
            "9223372036854775808, 1e3, DATE '2026-12-23'",
        ),
        (
            decimal,
            "7, 7.5, 7.50, 7.500, -7.25, '7.25', 1234567.89",
            "7.255, '7.255', 12345678.9, 1e1, '1e-5', '', '.', TRUE",
        ),
        (
            PrimitiveType::String,
            "'fi', '', 'it''s', 7, -7, 007, NULL",
            "7.5, TRUE, DATE '2026-12-23', 1e3",
        ),
        (
            PrimitiveType::Boolean,
            "TRUE, 'false', NULL",
            "1, 'yes', 't', ''",
        ),
        (
            PrimitiveType::Date,
            date,
            "'2026-12-23 10:00:00', '2026-1-5', '2026', 20000, '2026-02-30', TIMESTAMP '2026-12-23 00:00:00'",
        ),
        (
            PrimitiveType::Timestamp,
            "'2026-12-23 10:30:00.123456', TIMESTAMP '2026-12-23T10:30:00', DATE '2026-12-23'",
            "'2026-12-23 10:30:00.1234567', '2026-12-23 10:30:00+02:00', '2026-12-23 10:30:00-02:00', '2026-12-23 10:30:00Z', 5, DATE '2026-12-23 10:00:00'",
        ),
        (
            PrimitiveType::Timestamptz,
            "'2026-12-23 10:30:00', '2026-12-23 10:30:00+02:00', DATE '2026-12-23'",
            "'2026-12-23 10:30:00.1234567', '2026-12-23 10:30:00 Nowhere', '2026-12-23 10:30:60', DATE '2026-12-23 10:00:00'",
        ),
        (PrimitiveType::Double, "NULL", "1.5, 1, 'x'"),
    ];
    let mut results = vec![];
    for (column_type, accepted, refused) in cases {
        let name = column_type.to_string();
        let table = TestTable::with_schema(
            FormatVersion::V3,
            schema(column_type)?,
            &[("cat", Transform::Identity)],
        )
        .await?;
        for value in accepted.split(", ") {
            table.run("DELETE FROM t").await?;
            let sql =
                format!("INSERT OVERWRITE t PARTITION (cat = {value}) (id) SELECT 1");
            let explained = table.explain(&sql).await?;
            table.run(&sql).await?;
            table.run(&sql).await?;
            results.push(format!(
                "{name}: {value} as {}, {}",
                table.text("SELECT cat FROM t").await?,
                explained.trim_start_matches("overwrite=static, ")
            ));
        }
        for value in refused.split(", ") {
            let sql =
                format!("INSERT OVERWRITE t PARTITION (cat = {value}) (id) SELECT 1");
            let error = table.refused(&sql).await?;
            let error = error.trim_start_matches("Error during planning: ");
            results.push(format!("{name}: {error}"));
        }
    }
    insta::assert_snapshot!(results.join("\n"), @r"
    int: 7 as 7, replaces=[cat = 7]
    int: -7 as -7, replaces=[cat = -7]
    int: '7' as 7, replaces=[cat = 7]
    int: 2147483647 as 2147483647, replaces=[cat = 2147483647]
    int: NULL as NULL, replaces=[cat IS NULL]
    int: PARTITION can't have cat = 7.0. The value must be a whole number in the column's range, or NULL
    int: PARTITION can't have cat = 7.5. The value must be a whole number in the column's range, or NULL
    int: PARTITION can't have cat = '7.5'. The value must be a whole number in the column's range, or NULL
    int: PARTITION can't have cat = 2147483648. The value must be a whole number in the column's range, or NULL
    int: PARTITION can't have cat = 'x'. The value must be a whole number in the column's range, or NULL
    int: PARTITION can't have cat = ''. The value must be a whole number in the column's range, or NULL
    int: PARTITION can't have cat = ' 7'. The value must be a whole number in the column's range, or NULL
    int: PARTITION can't have cat = true. The value must be a whole number in the column's range, or NULL
    int: PARTITION can't have cat = 1e1. The value must be a whole number in the column's range, or NULL
    long: 7 as 7, replaces=[cat = 7]
    long: 9223372036854775807 as 9223372036854775807, replaces=[cat = 9223372036854775807]
    long: '-9223372036854775808' as -9223372036854775808, replaces=[cat = -9223372036854775808]
    long: PARTITION can't have cat = 9223372036854775808. The value must be a whole number in the column's range, or NULL
    long: PARTITION can't have cat = 1e3. The value must be a whole number in the column's range, or NULL
    long: PARTITION can't have cat = DATE '2026-12-23'. The value must be a whole number in the column's range, or NULL
    decimal(9, 2): 7 as 7.00, replaces=[cat = 7.00]
    decimal(9, 2): 7.5 as 7.50, replaces=[cat = 7.50]
    decimal(9, 2): 7.50 as 7.50, replaces=[cat = 7.50]
    decimal(9, 2): 7.500 as 7.50, replaces=[cat = 7.50]
    decimal(9, 2): -7.25 as -7.25, replaces=[cat = -7.25]
    decimal(9, 2): '7.25' as 7.25, replaces=[cat = 7.25]
    decimal(9, 2): 1234567.89 as 1234567.89, replaces=[cat = 1234567.89]
    decimal(9, 2): PARTITION can't have cat = 7.255. The value must be a number that the column can hold without rounding, or NULL
    decimal(9, 2): PARTITION can't have cat = '7.255'. The value must be a number that the column can hold without rounding, or NULL
    decimal(9, 2): PARTITION can't have cat = 12345678.9. The value must be a number that the column can hold without rounding, or NULL
    decimal(9, 2): PARTITION can't have cat = 1e1. The value must be a number that the column can hold without rounding, or NULL
    decimal(9, 2): PARTITION can't have cat = '1e-5'. The value must be a number that the column can hold without rounding, or NULL
    decimal(9, 2): PARTITION can't have cat = ''. The value must be a number that the column can hold without rounding, or NULL
    decimal(9, 2): PARTITION can't have cat = '.'. The value must be a number that the column can hold without rounding, or NULL
    decimal(9, 2): PARTITION can't have cat = true. The value must be a number that the column can hold without rounding, or NULL
    string: 'fi' as fi, replaces=[cat = 'fi']
    string: '' as , replaces=[cat = '']
    string: 'it''s' as it's, replaces=[cat = 'it''s']
    string: 7 as 7, replaces=[cat = '7']
    string: -7 as -7, replaces=[cat = '-7']
    string: 007 as 7, replaces=[cat = '7']
    string: NULL as NULL, replaces=[cat IS NULL]
    string: PARTITION can't have cat = 7.5. The value must be text in single quotes, or NULL
    string: PARTITION can't have cat = true. The value must be text in single quotes, or NULL
    string: PARTITION can't have cat = DATE '2026-12-23'. The value must be text in single quotes, or NULL
    string: PARTITION can't have cat = 1e3. The value must be text in single quotes, or NULL
    boolean: TRUE as true, replaces=[cat = true]
    boolean: 'false' as false, replaces=[cat = false]
    boolean: NULL as NULL, replaces=[cat IS NULL]
    boolean: PARTITION can't have cat = 1. The value must be TRUE or FALSE, or NULL
    boolean: PARTITION can't have cat = 'yes'. The value must be TRUE or FALSE, or NULL
    boolean: PARTITION can't have cat = 't'. The value must be TRUE or FALSE, or NULL
    boolean: PARTITION can't have cat = ''. The value must be TRUE or FALSE, or NULL
    date: '2026-12-23' as 2026-12-23, replaces=[cat = '2026-12-23']
    date: DATE '2026-12-23' as 2026-12-23, replaces=[cat = '2026-12-23']
    date: NULL as NULL, replaces=[cat IS NULL]
    date: PARTITION can't have cat = '2026-12-23 10:00:00'. The value must be a date such as '2026-12-23', or NULL
    date: PARTITION can't have cat = '2026-1-5'. The value must be a date such as '2026-12-23', or NULL
    date: PARTITION can't have cat = '2026'. The value must be a date such as '2026-12-23', or NULL
    date: PARTITION can't have cat = 20000. The value must be a date such as '2026-12-23', or NULL
    date: PARTITION can't have cat = '2026-02-30'. The value must be a date such as '2026-12-23', or NULL
    date: PARTITION can't have cat = TIMESTAMP '2026-12-23 00:00:00'. The value must be a date such as '2026-12-23', or NULL
    timestamp: '2026-12-23 10:30:00.123456' as 2026-12-23T10:30:00.123456, replaces=[cat = '2026-12-23T10:30:00.123456']
    timestamp: TIMESTAMP '2026-12-23T10:30:00' as 2026-12-23T10:30:00, replaces=[cat = '2026-12-23T10:30:00']
    timestamp: DATE '2026-12-23' as 2026-12-23T00:00:00, replaces=[cat = '2026-12-23T00:00:00']
    timestamp: PARTITION can't have cat = '2026-12-23 10:30:00.1234567'. The value must be a timestamp such as '2026-12-23 10:30:00', or NULL
    timestamp: PARTITION can't have cat = '2026-12-23 10:30:00+02:00'. The value must be a timestamp such as '2026-12-23 10:30:00', or NULL
    timestamp: PARTITION can't have cat = '2026-12-23 10:30:00-02:00'. The value must be a timestamp such as '2026-12-23 10:30:00', or NULL
    timestamp: PARTITION can't have cat = '2026-12-23 10:30:00Z'. The value must be a timestamp such as '2026-12-23 10:30:00', or NULL
    timestamp: PARTITION can't have cat = 5. The value must be a timestamp such as '2026-12-23 10:30:00', or NULL
    timestamp: PARTITION can't have cat = DATE '2026-12-23 10:00:00'. The value must be a timestamp such as '2026-12-23 10:30:00', or NULL
    timestamptz: '2026-12-23 10:30:00' as 2026-12-23T10:30:00Z, replaces=[cat = '2026-12-23T10:30:00Z']
    timestamptz: '2026-12-23 10:30:00+02:00' as 2026-12-23T08:30:00Z, replaces=[cat = '2026-12-23T08:30:00Z']
    timestamptz: DATE '2026-12-23' as 2026-12-23T00:00:00Z, replaces=[cat = '2026-12-23T00:00:00Z']
    timestamptz: PARTITION can't have cat = '2026-12-23 10:30:00.1234567'. The value must be a timestamp such as '2026-12-23 10:30:00', or NULL
    timestamptz: PARTITION can't have cat = '2026-12-23 10:30:00 Nowhere'. The value must be a timestamp such as '2026-12-23 10:30:00', or NULL
    timestamptz: PARTITION can't have cat = '2026-12-23 10:30:60'. The value must be a timestamp such as '2026-12-23 10:30:00', or NULL
    timestamptz: PARTITION can't have cat = DATE '2026-12-23 10:00:00'. The value must be a timestamp such as '2026-12-23 10:30:00', or NULL
    double: NULL as NULL, replaces=[cat IS NULL]
    double: This feature is not implemented: PARTITION can't have a value for cat, as it is of type Float64. Leave out the value, and use the dynamic overwrite mode
    double: This feature is not implemented: PARTITION can't have a value for cat, as it is of type Float64. Leave out the value, and use the dynamic overwrite mode
    double: This feature is not implemented: PARTITION can't have a value for cat, as it is of type Float64. Leave out the value, and use the dynamic overwrite mode
    ");
    Ok(())
}

/// Files from before the table was partitioned by the column are told apart by their
/// statistics. Nothing changes if one may hold rows of both kinds.
#[tokio::test]
async fn decides_by_statistics_for_older_layouts() -> TestResult<()> {
    let mut results = vec![];
    for (rows, clause) in [
        ("(1, 'fi', 1), (2, 'fi', 2)", "(region = 'fi')"),
        ("(1, 'de', 1), (2, 'ee', 2)", "(region = 'fi')"),
        ("(1, 'de', 1), (2, 'fi', 2)", "(region = 'fi')"),
        ("(1, 'fi', 1), (2, 'se', 2)", "(region = 'fi')"),
        ("(1, 'de', 1), (2, 'se', 2)", "(region = 'fi')"),
        ("(1, 'fi', 1), (2, NULL, 2)", "(region = 'fi')"),
        ("(1, NULL, 1), (2, NULL, 2)", "(region = 'fi')"),
        ("(1, NULL, 1), (2, NULL, 2)", "(region = NULL)"),
        ("(1, 'fi', 1), (2, NULL, 2)", "(region = NULL)"),
        ("(1, 'fi', 1), (2, 'se', 2)", "(region = NULL)"),
        ("(1, 'fi', 1), (2, 'fi', 2)", "(region = 'fi', cat = 1)"),
        ("(1, 'fi', 1), (2, 'fi', 1)", "(region = 'fi', cat = 1)"),
        ("(1, 'fi', 5), (2, 'se', 6)", "(region = 'fi', cat = 1)"),
    ] {
        for version in VERSIONS {
            let table = TestTable::new(version, &[]).await?;
            let old = format!("INSERT INTO t (id, region, cat) VALUES {rows}");
            table.run(&old).await?;
            table
                .repartition(|spec| {
                    spec.add_field("region", "region", Transform::Identity)
                        .add_field("cat", "cat", Transform::Identity)
                })
                .await?;
            table
                .run("INSERT INTO t (id, region, cat) VALUES (3, 'fi', 1), (4, 'de', 1)")
                .await?;
            let columns = if clause.contains("cat") {
                "id"
            } else {
                "id, cat"
            };
            let values = if clause.contains("cat") {
                "10"
            } else {
                "10, 1"
            };
            let sql = format!(
                "INSERT OVERWRITE t PARTITION {clause} ({columns}) VALUES ({values})"
            );
            let outcome = match table.plan(&sql).await {
                Ok(plan) => {
                    table.execute(plan).await?;
                    table.rows().await?
                }
                Err(_) => {
                    let error = table.refused(&sql).await?;
                    assert!(error.contains("older partition layout"), "{error}");
                    "refused".to_string()
                }
            };
            results.push(format!("{version}: {rows} {clause}: {outcome}"));
        }
    }
    insta::assert_snapshot!(results.join("\n"), @r"
    v2: (1, 'fi', 1), (2, 'fi', 2) (region = 'fi'): 4 de 1, 10 fi 1
    v3: (1, 'fi', 1), (2, 'fi', 2) (region = 'fi'): 4 de 1, 10 fi 1
    v2: (1, 'de', 1), (2, 'ee', 2) (region = 'fi'): 1 de 1, 2 ee 2, 4 de 1, 10 fi 1
    v3: (1, 'de', 1), (2, 'ee', 2) (region = 'fi'): 1 de 1, 2 ee 2, 4 de 1, 10 fi 1
    v2: (1, 'de', 1), (2, 'fi', 2) (region = 'fi'): refused
    v3: (1, 'de', 1), (2, 'fi', 2) (region = 'fi'): refused
    v2: (1, 'fi', 1), (2, 'se', 2) (region = 'fi'): refused
    v3: (1, 'fi', 1), (2, 'se', 2) (region = 'fi'): refused
    v2: (1, 'de', 1), (2, 'se', 2) (region = 'fi'): refused
    v3: (1, 'de', 1), (2, 'se', 2) (region = 'fi'): refused
    v2: (1, 'fi', 1), (2, NULL, 2) (region = 'fi'): refused
    v3: (1, 'fi', 1), (2, NULL, 2) (region = 'fi'): refused
    v2: (1, NULL, 1), (2, NULL, 2) (region = 'fi'): 1 - 1, 2 - 2, 4 de 1, 10 fi 1
    v3: (1, NULL, 1), (2, NULL, 2) (region = 'fi'): 1 - 1, 2 - 2, 4 de 1, 10 fi 1
    v2: (1, NULL, 1), (2, NULL, 2) (region = NULL): 3 fi 1, 4 de 1, 10 - 1
    v3: (1, NULL, 1), (2, NULL, 2) (region = NULL): 3 fi 1, 4 de 1, 10 - 1
    v2: (1, 'fi', 1), (2, NULL, 2) (region = NULL): refused
    v3: (1, 'fi', 1), (2, NULL, 2) (region = NULL): refused
    v2: (1, 'fi', 1), (2, 'se', 2) (region = NULL): 1 fi 1, 2 se 2, 3 fi 1, 4 de 1, 10 - 1
    v3: (1, 'fi', 1), (2, 'se', 2) (region = NULL): 1 fi 1, 2 se 2, 3 fi 1, 4 de 1, 10 - 1
    v2: (1, 'fi', 1), (2, 'fi', 2) (region = 'fi', cat = 1): refused
    v3: (1, 'fi', 1), (2, 'fi', 2) (region = 'fi', cat = 1): refused
    v2: (1, 'fi', 1), (2, 'fi', 1) (region = 'fi', cat = 1): 4 de 1, 10 fi 1
    v3: (1, 'fi', 1), (2, 'fi', 1) (region = 'fi', cat = 1): 4 de 1, 10 fi 1
    v2: (1, 'fi', 5), (2, 'se', 6) (region = 'fi', cat = 1): 1 fi 5, 2 se 6, 4 de 1, 10 fi 1
    v3: (1, 'fi', 5), (2, 'se', 6) (region = 'fi', cat = 1): 1 fi 5, 2 se 6, 4 de 1, 10 fi 1
    ");
    Ok(())
}

/// Without statistics any file from before may hold matching rows.
#[tokio::test]
async fn refuses_older_files_without_statistics() -> TestResult<()> {
    let mut table = TestTable::new(FormatVersion::V2, &[]).await?;
    let properties = WriterProperties::builder()
        .set_statistics_enabled(EnabledStatistics::None)
        .build();
    table
        .table
        .append()
        .writer_properties(properties)
        .file(batch(&[1], "fi", 1)?)
        .commit()
        .await?;
    table
        .repartition(|spec| spec.add_field("region", "region", Transform::Identity))
        .await?;
    for region in ["'fi'", "'se'", "NULL"] {
        let error = table
            .refused(&format!(
                "INSERT OVERWRITE t PARTITION (region = {region}) (id) SELECT 1"
            ))
            .await?;
        assert!(error.contains("older partition layout"), "{error}");
    }
    Ok(())
}

/// Files keep the values of an earlier layout that already had the column as it is.
#[tokio::test]
async fn compares_partitions_of_another_layout() -> TestResult<()> {
    for version in VERSIONS {
        let table = TestTable::with_rows(version).await?;
        table
            .repartition(|spec| {
                spec.remove_field("cat")
                    .add_field("ts_day", "ts", Transform::Day)
            })
            .await?;
        table
            .run("INSERT INTO t VALUES (7, 'fi', 9, NULL, 'x'), (8, 'se', 9, NULL, 'x')")
            .await?;
        let error = table
            .refused("INSERT OVERWRITE t PARTITION (cat = 1) (id) SELECT 10")
            .await?;
        assert!(error.contains("isn't partitioned by cat"), "{error}");
        table
            .run("INSERT OVERWRITE t PARTITION (region = 'fi') (id) SELECT 10")
            .await?;
        assert_eq!(table.rows().await?, "4 se 1, 5 - 1, 6 - -, 8 se 9, 10 fi -");
    }
    Ok(())
}

/// The value of a transform isn't mistaken for that of the column.
#[tokio::test]
async fn ignores_transforms_of_another_layout() -> TestResult<()> {
    for version in VERSIONS {
        let table = TestTable::new(version, &[]).await?;
        table
            .repartition(|spec| {
                spec.add_field("first_letter", "region", Transform::Truncate(1))
            })
            .await?;
        table
            .run("INSERT INTO t (id, region) VALUES (1, 'fi'), (2, 's')")
            .await?;
        table
            .repartition(|spec| {
                spec.remove_field("first_letter").add_field(
                    "region",
                    "region",
                    Transform::Identity,
                )
            })
            .await?;
        for sql in [
            "INSERT OVERWRITE t PARTITION (region = 'f') (id) SELECT 10",
            "INSERT OVERWRITE t PARTITION (region = 's') (id) SELECT 11",
        ] {
            table.run(sql).await?;
        }
        assert_eq!(table.rows().await?, "1 fi -, 10 f -, 11 s -");
    }
    Ok(())
}

/// The error comes before the query runs, and the commit checks the files again.
#[tokio::test]
async fn the_commit_checks_older_files_too() -> TestResult<()> {
    let table = TestTable::new(FormatVersion::V3, &[]).await?;
    let mixed = "INSERT INTO t (id, region) VALUES (1, 'fi'), (2, 'se')";
    table.run(mixed).await?;
    table
        .repartition(|spec| spec.add_field("region", "region", Transform::Identity))
        .await?;
    let error = table
        .refused("INSERT OVERWRITE t PARTITION (region = 'fi') (id) SELECT 1 / 0")
        .await?;
    assert!(error.contains("older partition layout"), "{error}");

    let insert = table
        .plan("INSERT INTO t (id, region) VALUES (3, 'fi')")
        .await?;
    let before = table.load().await?;
    for (region, message) in [
        ("fi", "older partition layout"),
        ("no", "The new rows of ns.t don't all have region = 'no'"),
    ] {
        let values = [("region".to_string(), ScalarValue::from(region))];
        let values = PartitionValues::try_new(&before, &values)?;
        let sink = IcebergCommitSink::new(before.clone(), table.fixtures.catalog())
            .with_overwrite(Some(Overwrite::Static(values)));
        let write = Arc::clone(insert.children()[0]);
        let overwrite = Arc::new(DataSinkExec::new(write, Arc::new(sink), None));
        let error = table.execute(overwrite).await.unwrap_err();
        assert!(error.to_string().contains(message), "{error}");
    }
    let after = table.load().await?;
    assert_eq!(after.metadata_location(), before.metadata_location());
    Ok(())
}

/// Rows deleted from a kept file stay deleted, and the deletes of a replaced file don't
/// affect the new rows.
#[tokio::test]
async fn keeps_deletion_vectors() -> TestResult<()> {
    let table =
        TestTable::new(FormatVersion::V3, &[("region", Transform::Identity)]).await?;
    table
        .run(
            "INSERT INTO t (id, region) VALUES (1, 'fi'), (2, 'fi'), (3, 'fi'),
             (4, 'se'), (5, 'se'), (6, 'se')",
        )
        .await?;
    let before = table.files().await?;
    table.run("DELETE FROM t WHERE id IN (1, 4)").await?;
    let after = table.files().await?;
    assert!(
        after
            .difference(&before)
            .all(|path| path.ends_with(".puffin"))
    );
    assert!(after.len() > before.len());
    table
        .run(
            "INSERT OVERWRITE t PARTITION (region = 'fi')
             SELECT id + 10, cat, ts, \"Name\" FROM t WHERE region = 'fi'",
        )
        .await?;
    assert_eq!(table.rows().await?, "5 se -, 6 se -, 12 fi -, 13 fi -");
    Ok(())
}

#[tokio::test]
async fn keeps_position_deletes() -> TestResult<()> {
    let mut table = TestTable::new(FormatVersion::V2, &REGION_AND_CAT).await?;
    let files = table
        .table
        .append()
        .file(batch(&[1, 2, 3], "fi", 1)?)
        .file(batch(&[4, 5, 6], "se", 1)?)
        .commit()
        .await?;
    for file in &files {
        table.table.delete_positions(&[(file, 0)]).await?;
    }
    table
        .run(
            "INSERT OVERWRITE t PARTITION (region = 'fi')
             SELECT id + 10, cat, ts, \"Name\" FROM t WHERE region = 'fi'",
        )
        .await?;
    assert_eq!(table.rows().await?, "5 se 1, 6 se 1, 12 fi 1, 13 fi 1");
    Ok(())
}

/// Files from before the column was promoted hold ints, in partitions and in statistics.
#[tokio::test]
async fn matches_promoted_columns() -> TestResult<()> {
    for partitioned in [true, false] {
        let by_cat: &[_] = if partitioned { &REGION_AND_CAT } else { &[] };
        let mut table = TestTable::new(FormatVersion::V2, by_cat).await?;
        table
            .table
            .append()
            .file(batch(&[1], "fi", 1)?)
            .file(batch(&[2], "fi", 2)?)
            .commit()
            .await?;
        let metadata = table.table.table().metadata().clone().into_builder(None);
        let metadata = metadata.add_current_schema(schema(PrimitiveType::Long)?)?;
        table.table.commit(metadata.build()?.metadata).await?;
        if !partitioned {
            table
                .repartition(|spec| spec.add_field("cat", "cat", Transform::Identity))
                .await?;
        }
        table
            .run("INSERT OVERWRITE t PARTITION (cat = 1) (id, region) SELECT 10, 'fi'")
            .await?;
        assert_eq!(table.rows().await?, "2 fi 2, 10 fi 1");
    }
    Ok(())
}

/// Any commit after planning makes it fail, also one to rows it keeps.
#[tokio::test]
async fn rejects_concurrent_commits() -> TestResult<()> {
    for version in VERSIONS {
        for change in [
            "INSERT INTO t (id, region) VALUES (7, 'fi')",
            "INSERT INTO t (id, region) VALUES (7, 'se')",
            "DELETE FROM t WHERE id = 4",
            "INSERT OVERWRITE t PARTITION (region = 'se') (id) SELECT 7",
        ] {
            let table = TestTable::with_rows(version).await?;
            let overwrite = table
                .plan("INSERT OVERWRITE t PARTITION (region = 'fi') (id) SELECT 10")
                .await?;
            table.run(change).await?;
            let before = table.rows().await?;
            let error = table.execute(overwrite).await.unwrap_err().to_string();
            assert!(error.contains("CommitStaleSnapshot"), "{change}: {error}");
            assert_eq!(table.rows().await?, before, "{change}");
        }

        let table = TestTable::with_rows(version).await?;
        let overwrite = table
            .plan("INSERT OVERWRITE t PARTITION (region = 'fi') (id) SELECT 10")
            .await?;
        table
            .repartition(|spec| spec.remove_field("region"))
            .await?;
        let before = table.rows().await?;
        assert!(table.execute(overwrite).await.is_err());
        assert_eq!(table.rows().await?, before);
    }
    Ok(())
}
