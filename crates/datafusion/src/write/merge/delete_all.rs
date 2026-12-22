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

//! Removes all rows of a table without reading them.

use std::fmt::Formatter;
use std::sync::Arc;

use async_trait::async_trait;
use datafusion::arrow::datatypes::{Schema, SchemaRef};
use datafusion::datasource::sink::{DataSink, DataSinkExec};
use datafusion::error::Result;
use datafusion::execution::{SendableRecordBatchStream, TaskContext};
use datafusion::physical_plan::empty::EmptyExec;
use datafusion::physical_plan::{DisplayAs, DisplayFormatType, ExecutionPlan};
use iceberg::Catalog;
use iceberg::table::Table;
use iceberg::transaction::{ApplyTransactionAction, Transaction};

use crate::to_datafusion_error;
use crate::write::commit::{live_data_files, live_deletion_vector_sizes};

/// Plans the removal of every data file in the current snapshot of `table`, which must have
/// no delete files but deletion vectors, as the rows are counted from metadata.
pub(crate) fn plan_delete_all(
    table: Table,
    catalog: Arc<dyn Catalog>,
) -> Arc<dyn ExecutionPlan> {
    let schema = Arc::new(Schema::empty());
    let sink = DeleteAllSink {
        table,
        catalog,
        schema: Arc::clone(&schema),
    };
    Arc::new(DataSinkExec::new(
        Arc::new(EmptyExec::new(schema)),
        Arc::new(sink),
        None,
    ))
}

#[derive(Debug)]
struct DeleteAllSink {
    table: Table,
    catalog: Arc<dyn Catalog>,
    schema: SchemaRef,
}

impl DisplayAs for DeleteAllSink {
    fn fmt_as(&self, _t: DisplayFormatType, f: &mut Formatter) -> std::fmt::Result {
        write!(f, "IcebergDeleteAllSink(table={})", self.table.identifier())
    }
}

#[async_trait]
impl DataSink for DeleteAllSink {
    fn schema(&self) -> &SchemaRef {
        &self.schema
    }

    async fn write_all(
        &self,
        _data: SendableRecordBatchStream,
        _context: &Arc<TaskContext>,
    ) -> Result<u64> {
        let files = live_data_files(&self.table).await?;
        let already_deleted = live_deletion_vector_sizes(&self.table).await?;
        let rows = files.iter().map(|file| {
            let deleted = already_deleted.get(file.file_path());
            file.record_count() - deleted.copied().unwrap_or_default()
        });
        let rows = rows.sum();
        if rows == 0 {
            return Ok(0);
        }
        let snapshot_id = self.table.metadata().current_snapshot_id();
        let tx = Transaction::new(&self.table).require_default_partition_spec();
        tx.overwrite()
            .delete_data_files(files)
            .require_snapshot(snapshot_id)
            .apply(tx)
            .map_err(to_datafusion_error)?
            .commit(self.catalog.as_ref())
            .await
            .map_err(to_datafusion_error)?;
        Ok(rows)
    }
}
