//! Concrete-value validation and disjointness proofs for compiled schemas.

use std::cmp::Ordering;

use serde_json::{Number, Value};

use super::schema_compile::{AdditionalProps, SchemaId, SchemaNode};

const CAT_NULL: u8 = 1;
const CAT_BOOL: u8 = 2;
const CAT_INT: u8 = 4;
const CAT_NUM: u8 = 8;
const CAT_STR: u8 = 16;
const CAT_ARR: u8 = 32;
const CAT_OBJ: u8 = 64;
const CAT_ALL: u8 = CAT_NULL | CAT_BOOL | CAT_INT | CAT_NUM | CAT_STR | CAT_ARR | CAT_OBJ;

/// Whether a concrete JSON value satisfies the compiled node `id`.
pub(crate) fn validate_literal(nodes: &[SchemaNode], id: SchemaId, value: &Value) -> bool {
    let Some(node) = nodes.get(id) else {
        return false;
    };
    match node {
        SchemaNode::Any => true,
        SchemaNode::Null => value.is_null(),
        SchemaNode::Bool => value.is_boolean(),
        SchemaNode::Integer => is_integral_value(value),
        SchemaNode::Number => value.is_number(),
        SchemaNode::String => value.is_string(),
        SchemaNode::Enum(variants) => variants.iter().any(|bytes| {
            serde_json::from_slice::<Value>(bytes)
                .is_ok_and(|variant| values_equal(&variant, value))
        }),
        SchemaNode::Array { items, min_items, max_items } => {
            let Some(arr) = value.as_array() else {
                return false;
            };
            arr.len() >= *min_items
                && max_items.is_none_or(|m| arr.len() <= m)
                && arr.iter().all(|elem| validate_literal(nodes, *items, elem))
        }
        SchemaNode::Object { properties, required, additional } => {
            let Some(obj) = value.as_object() else {
                return false;
            };
            if !required
                .iter()
                .all(|&i| properties.get(i).is_some_and(|p| obj.contains_key(&p.name)))
            {
                return false;
            }
            obj.iter().all(|(key, val)| {
                if let Some(prop) = properties.iter().find(|p| p.name == *key) {
                    validate_literal(nodes, prop.schema, val)
                } else {
                    match additional {
                        AdditionalProps::Deny => false,
                        AdditionalProps::Any => true,
                        AdditionalProps::Schema(sid) => validate_literal(nodes, *sid, val),
                    }
                }
            })
        }
        SchemaNode::Union(alts) => alts.iter().any(|&alt| validate_literal(nodes, alt, value)),
    }
}

/// Conservatively prove that no JSON value can satisfy both nodes.
pub(crate) fn nodes_disjoint(nodes: &[SchemaNode], a: SchemaId, b: SchemaId) -> bool {
    if a == b {
        return false;
    }
    if type_categories(nodes, a) & type_categories(nodes, b) == 0 {
        return true;
    }
    let (Some(na), Some(nb)) = (nodes.get(a), nodes.get(b)) else {
        return false;
    };
    match (na, nb) {
        (SchemaNode::Enum(va), _) => !variants_overlap_node(nodes, va, b),
        (_, SchemaNode::Enum(vb)) => !variants_overlap_node(nodes, vb, a),
        (SchemaNode::Union(alts), _) => alts.iter().all(|&alt| nodes_disjoint(nodes, alt, b)),
        (_, SchemaNode::Union(alts)) => alts.iter().all(|&alt| nodes_disjoint(nodes, a, alt)),
        (
            SchemaNode::Array { items: left_items, min_items: left_min, max_items: left_max },
            SchemaNode::Array { items: right_items, min_items: right_min, max_items: right_max },
        ) => {
            let disjoint_counts = left_max.is_some_and(|m| m < *right_min)
                || right_max.is_some_and(|m| m < *left_min);
            disjoint_counts
                || (*left_min > 0
                    && *right_min > 0
                    && nodes_disjoint(nodes, *left_items, *right_items))
        }
        _ => false,
    }
}

fn type_categories(nodes: &[SchemaNode], id: SchemaId) -> u8 {
    let Some(node) = nodes.get(id) else {
        return CAT_ALL;
    };
    match node {
        SchemaNode::Any => CAT_ALL,
        SchemaNode::Null => CAT_NULL,
        SchemaNode::Bool => CAT_BOOL,
        SchemaNode::Integer => CAT_INT,
        SchemaNode::Number => CAT_INT | CAT_NUM,
        SchemaNode::String => CAT_STR,
        SchemaNode::Enum(variants) => variants
            .iter()
            .map(|bytes| serde_json::from_slice::<Value>(bytes).map_or(CAT_ALL, |v| value_categories(&v)))
            .fold(0, |acc, cats| acc | cats),
        SchemaNode::Array { .. } => CAT_ARR,
        SchemaNode::Object { .. } => CAT_OBJ,
        SchemaNode::Union(alts) => alts
            .iter()
            .fold(0, |acc, &alt| acc | type_categories(nodes, alt)),
    }
}

fn value_categories(value: &Value) -> u8 {
    match value {
        Value::Null => CAT_NULL,
        Value::Bool(_) => CAT_BOOL,
        Value::String(_) => CAT_STR,
        Value::Array(_) => CAT_ARR,
        Value::Object(_) => CAT_OBJ,
        Value::Number(num) => {
            if number_is_integral(num) { CAT_INT | CAT_NUM } else { CAT_NUM }
        }
    }
}

fn number_is_integral(num: &Number) -> bool {
    num.is_i64()
        || num.is_u64()
        || num.as_f64().is_some_and(|f| f.fract().abs().to_bits() == 0)
}

fn is_integral_value(value: &Value) -> bool {
    let Value::Number(num) = value else {
        return false;
    };
    number_is_integral(num)
}

fn integer_value(num: &Number) -> Option<i128> {
    num.as_i64()
        .map(i128::from)
        .or_else(|| num.as_u64().map(i128::from))
}

#[expect(
    clippy::as_conversions,
    clippy::cast_possible_truncation,
    reason = "range-checked integral f64 in [-2^63, 2^64) converts exactly to i128"
)]
fn exact_float_integer(float: f64) -> Option<i128> {
    const MIN_INTEGER_F64: f64 = -9_223_372_036_854_775_808.0;
    const EXCLUSIVE_MAX_INTEGER_F64: f64 = 18_446_744_073_709_551_616.0;
    if !float.is_finite()
        || float.fract() != 0.0
        || !(MIN_INTEGER_F64..EXCLUSIVE_MAX_INTEGER_F64).contains(&float)
    {
        return None;
    }
    Some(float as i128)
}

fn numbers_equal(left: &Number, right: &Number) -> bool {
    if let (Some(a), Some(b)) = (integer_value(left), integer_value(right)) {
        return a == b;
    }
    let (Some(a), Some(b)) = (left.as_f64(), right.as_f64()) else {
        return false;
    };
    match (integer_value(left), integer_value(right)) {
        (Some(integer), None) => exact_float_integer(b) == Some(integer),
        (None, Some(integer)) => exact_float_integer(a) == Some(integer),
        _ => a.partial_cmp(&b) == Some(Ordering::Equal),
    }
}

pub(crate) fn values_equal(left: &Value, right: &Value) -> bool {
    match (left, right) {
        (Value::Number(a), Value::Number(b)) => numbers_equal(a, b),
        (Value::Array(a), Value::Array(b)) => {
            a.len() == b.len() && a.iter().zip(b).all(|(x, y)| values_equal(x, y))
        }
        (Value::Object(a), Value::Object(b)) => {
            a.len() == b.len()
                && a.iter()
                    .all(|(key, val)| b.get(key).is_some_and(|other| values_equal(val, other)))
        }
        _ => left == right,
    }
}

fn variants_overlap_node(nodes: &[SchemaNode], variants: &[Vec<u8>], other: SchemaId) -> bool {
    variants.iter().any(|bytes| match serde_json::from_slice::<Value>(bytes) {
        Ok(value) => validate_literal(nodes, other, &value),
        Err(_) => true,
    })
}
