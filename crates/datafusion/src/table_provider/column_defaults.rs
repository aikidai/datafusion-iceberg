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

use std::collections::HashMap;

use datafusion::arrow::datatypes::{Decimal128Type, DecimalType};
use datafusion::common::{ScalarValue, not_impl_err};
use datafusion::error::Result;
use datafusion::logical_expr::{Expr, lit};
use iceberg::arrow::type_to_arrow_type;
use iceberg::spec::{Literal, PrimitiveLiteral, PrimitiveType, Schema, Type};

use crate::to_datafusion_error;

/// The write defaults of `schema`'s top-level columns, by column name.
///
/// A default of a nested column fails, so that a write can't replace it with a null.
pub(crate) fn column_defaults(schema: &Schema) -> Result<HashMap<String, Expr>> {
    let mut defaults = HashMap::new();
    for field in schema.as_struct().fields() {
        let Some(value) = &field.write_default else {
            continue;
        };
        let (Type::Primitive(ty), Literal::Primitive(value)) =
            (field.field_type.as_ref(), value)
        else {
            return not_impl_err!(
                "Writes to a table whose nested column {} has a write default",
                field.name
            );
        };
        defaults.insert(field.name.clone(), lit(scalar(ty, value)?));
    }
    Ok(defaults)
}

fn scalar(ty: &PrimitiveType, value: &PrimitiveLiteral) -> Result<ScalarValue> {
    // The cast turns integers into dates, times and timestamps, and bytes into a UUID.
    let stored = match (ty, value) {
        (PrimitiveType::Decimal { precision, scale }, PrimitiveLiteral::Int128(v)) => {
            // Parquet would cut off the digits of a larger value.
            Decimal128Type::validate_decimal_precision(
                *v,
                *precision as u8,
                *scale as i8,
            )?;
            ScalarValue::Decimal128(Some(*v), *precision as u8, *scale as i8)
        }
        (_, PrimitiveLiteral::Boolean(v)) => ScalarValue::Boolean(Some(*v)),
        (_, PrimitiveLiteral::Int(v)) => ScalarValue::Int32(Some(*v)),
        (_, PrimitiveLiteral::Long(v)) => ScalarValue::Int64(Some(*v)),
        (_, PrimitiveLiteral::Float(v)) => ScalarValue::Float32(Some(v.into_inner())),
        (_, PrimitiveLiteral::Double(v)) => ScalarValue::Float64(Some(v.into_inner())),
        (_, PrimitiveLiteral::String(v)) => ScalarValue::Utf8(Some(v.clone())),
        (_, PrimitiveLiteral::Binary(v)) => ScalarValue::Binary(Some(v.clone())),
        (_, PrimitiveLiteral::UInt128(v)) => {
            ScalarValue::Binary(Some(v.to_be_bytes().to_vec()))
        }
        _ => return not_impl_err!("The write default {value:?} of a {ty} column"),
    };
    let data_type =
        type_to_arrow_type(&Type::Primitive(ty.clone())).map_err(to_datafusion_error)?;
    stored.cast_to(&data_type)
}
