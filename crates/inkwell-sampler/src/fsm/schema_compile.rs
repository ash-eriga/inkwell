//! JSON Schema validator and IR compiler for [`super::JsonSchemaConstraint`].

use rustc_hash::FxHashMap;
use serde_json::{Map, Value};

use super::schema_budget::check_expansion_budget;
use super::schema_validate::{nodes_disjoint, validate_literal};
use super::FsmError;

/// Index into [`CompiledSchema::nodes`].
pub(crate) type SchemaId = usize;

const METADATA_KEYWORDS: &[&str] = &[
    "title", "description", "default", "examples", "$schema", "$id", "$comment",
];

/// Compiled object property definition.
#[derive(Debug, Clone)]
pub(crate) struct SchemaProp {
    pub(crate) name: String,
    pub(crate) encoded_key: Vec<u8>,
    pub(crate) schema: SchemaId,
}

/// Handling of undeclared object properties.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum AdditionalProps { Deny, Any, Schema(SchemaId) }

/// Intermediate representation of a validated JSON Schema node.
#[derive(Debug, Clone)]
pub(crate) enum SchemaNode {
    Any,
    Null,
    Bool,
    Integer,
    Number,
    String,
    Enum(Vec<Vec<u8>>),
    Array { items: SchemaId, min_items: usize, max_items: Option<usize> },
    Object { properties: Vec<SchemaProp>, required: Vec<usize>, additional: AdditionalProps },
    Union(Vec<SchemaId>),
}

/// Compiled schema graph ready for byte-level execution.
#[derive(Debug, Clone)]
pub(crate) struct CompiledSchema {
    pub(crate) nodes: Vec<SchemaNode>,
    pub(crate) root: SchemaId,
    pub(crate) any_id: SchemaId,
}

/// Parameter schema summary used by Qwen4 tool-call constraints.
#[derive(Debug, Clone)]
pub(crate) struct ToolParamSchema {
    pub(crate) compiled: CompiledSchema,
    pub(crate) properties: Vec<SchemaProp>,
    pub(crate) required: Vec<usize>,
    pub(crate) additional: AdditionalProps,
}

/// Compile a JSON Schema value into a [`CompiledSchema`].
pub(crate) fn compile_schema(root_doc: &Value) -> Result<CompiledSchema, FsmError> {
    let mut compiler = Compiler::new(root_doc);
    let root = compiler.compile_node(root_doc)?;
    let schema = CompiledSchema { nodes: compiler.nodes, root, any_id: compiler.any_id };
    check_expansion_budget(&schema)?;
    Ok(schema)
}

fn normalize_object_schema(params: &Value) -> Value {
    if params.is_null() || params.as_object().is_some_and(Map::is_empty) {
        serde_json::json!({ "type": "object" })
    } else {
        params.clone()
    }
}

/// Compile a tool's `parameters` JSON Schema for Qwen4's XML parameter format.
pub(crate) fn compile_tool_params(params: &Value) -> Result<ToolParamSchema, FsmError> {
    let compiled = compile_schema(&normalize_object_schema(params))?;
    match &compiled.nodes[compiled.root] {
        SchemaNode::Object { properties, required, additional } => Ok(ToolParamSchema {
            properties: properties.clone(),
            required: required.clone(),
            additional: *additional,
            compiled,
        }),
        SchemaNode::Any => Ok(ToolParamSchema {
            properties: Vec::new(),
            required: Vec::new(),
            additional: AdditionalProps::Any,
            compiled,
        }),
        _ => Err(FsmError::InvalidSchema("tool parameters schema must describe an object".to_owned())),
    }
}

/// Build a compiled schema for Inkling's `{"name":"<tool>","args":<schema>}`.
pub(crate) fn compile_inkling_payload(tool_name: &str, params: &Value) -> Result<CompiledSchema, FsmError> {
    let args_schema = normalize_object_schema(params);
    let _ = compile_tool_params(&args_schema)?;
    let wrapper = serde_json::json!({
        "type": "object",
        "properties": { "name": { "const": tool_name }, "args": args_schema },
        "required": ["name", "args"],
        "additionalProperties": false
    });
    compile_schema(&wrapper)
}

struct Compiler<'a> {
    root_doc: &'a Value,
    nodes: Vec<SchemaNode>,
    any_id: SchemaId,
    active_refs: Vec<String>,
    compiled_refs: FxHashMap<String, SchemaId>,
}

impl<'a> Compiler<'a> {
    fn new(root_doc: &'a Value) -> Self {
        Self {
            root_doc, nodes: vec![SchemaNode::Any], any_id: 0,
            active_refs: Vec::new(), compiled_refs: FxHashMap::default(),
        }
    }

    fn push(&mut self, node: SchemaNode) -> SchemaId {
        let id = self.nodes.len();
        self.nodes.push(node);
        id
    }

    fn compile_node(&mut self, schema: &Value) -> Result<SchemaId, FsmError> {
        match schema {
            Value::Bool(true) => Ok(self.any_id),
            Value::Bool(false) => Err(FsmError::InvalidSchema("boolean schema `false` allows no values".to_owned())),
            Value::Object(map) => self.compile_object(map),
            _ => Err(FsmError::InvalidSchema("schema must be an object or boolean".to_owned())),
        }
    }

    fn compile_object(&mut self, map: &Map<String, Value>) -> Result<SchemaId, FsmError> {
        check_supported_keywords(map)?;
        if map.contains_key("const") || map.contains_key("enum") {
            return self.compile_literal_enum(map);
        }
        if let Some(ref_val) = map.get("$ref") {
            ensure_siblings_allowed(map, &["$ref"], "$ref")?;
            let ref_str = ref_val.as_str().ok_or_else(|| FsmError::InvalidSchema("$ref must be a string".to_owned()))?;
            return self.resolve_ref(ref_str);
        }
        if map.contains_key("anyOf") || map.contains_key("oneOf") {
            return self.compile_union(map);
        }
        if let Some(type_val) = map.get("type") {
            return self.compile_typed(type_val, map);
        }
        let has_object = map.contains_key("properties")
            || map.contains_key("required")
            || map.contains_key("additionalProperties");
        let has_array = map.contains_key("items")
            || map.contains_key("minItems")
            || map.contains_key("maxItems");
        if has_object && has_array {
            return Err(FsmError::UnsupportedCombination(
                "object and array keywords require an explicit `type`".to_owned(),
            ));
        }
        if has_object {
            return self.compile_object_schema(map);
        }
        if has_array {
            return self.compile_array_schema(map);
        }
        Ok(self.any_id)
    }

    fn compile_literal_enum(&mut self, map: &Map<String, Value>) -> Result<SchemaId, FsmError> {
        let mut candidates: Vec<&Value> = Vec::new();
        if let Some(const_val) = map.get("const") {
            candidates.push(const_val);
        }
        if let Some(enum_val) = map.get("enum") {
            let items = enum_val.as_array().ok_or_else(|| FsmError::InvalidSchema("enum must be an array".to_owned()))?;
            if items.is_empty() {
                return Err(FsmError::InvalidSchema("enum must not be empty".to_owned()));
            }
            if let Some(const_val) = map.get("const") {
                if !items.iter().any(|item| item == const_val) {
                    return Err(FsmError::InvalidSchema("const value is not a member of enum".to_owned()));
                }
            } else {
                candidates.extend(items.iter());
            }
        }
        let mut rest = map.clone();
        rest.remove("const");
        rest.remove("enum");
        let rest_id = self.compile_object(&rest)?;
        let mut variants = Vec::with_capacity(candidates.len());
        for value in candidates {
            if validate_literal(&self.nodes, rest_id, value) {
                variants.push(encode_json(value)?);
            }
        }
        if variants.is_empty() {
            return Err(FsmError::InvalidSchema(
                "no const/enum value satisfies sibling constraints".to_owned(),
            ));
        }
        Ok(self.push(SchemaNode::Enum(variants)))
    }

    fn compile_union(&mut self, map: &Map<String, Value>) -> Result<SchemaId, FsmError> {
        let kw = if map.contains_key("anyOf") { "anyOf" } else { "oneOf" };
        ensure_siblings_allowed(map, &[kw], kw)?;
        let union_val = map.get(kw).ok_or_else(|| FsmError::InvalidSchema(format!("{kw} must be an array")))?;
        let list = union_val.as_array().ok_or_else(|| FsmError::InvalidSchema(format!("{kw} must be an array")))?;
        if list.is_empty() {
            return Err(FsmError::InvalidSchema(format!("{kw} must not be empty")));
        }
        let mut alts = Vec::with_capacity(list.len());
        for item in list {
            alts.push(self.compile_node(item)?);
        }
        if kw == "oneOf" {
            for (i, &a) in alts.iter().enumerate() {
                for (j, &b) in alts.iter().enumerate().skip(i + 1) {
                    if !nodes_disjoint(&self.nodes, a, b) {
                        return Err(FsmError::UnsupportedCombination(format!(
                            "oneOf alternatives {i} and {j} may overlap; only provably disjoint alternatives are supported"
                        )));
                    }
                }
            }
        }
        Ok(self.push(SchemaNode::Union(alts)))
    }

    fn compile_typed(&mut self, type_val: &Value, map: &Map<String, Value>) -> Result<SchemaId, FsmError> {
        match type_val {
            Value::String(name) => self.compile_single_type(name, map),
            Value::Array(names) => {
                if names.is_empty() { return Err(FsmError::InvalidSchema("type array must not be empty".to_owned())); }
                let mut alts = Vec::with_capacity(names.len());
                for item in names {
                    let name = item.as_str().ok_or_else(|| FsmError::InvalidSchema("type array entries must be strings".to_owned()))?;
                    alts.push(self.compile_single_type(name, map)?);
                }
                Ok(self.push(SchemaNode::Union(alts)))
            }
            _ => Err(FsmError::InvalidSchema("type must be a string or array of strings".to_owned())),
        }
    }

    fn compile_single_type(&mut self, name: &str, map: &Map<String, Value>) -> Result<SchemaId, FsmError> {
        match name {
            "null" => Ok(self.push(SchemaNode::Null)),
            "boolean" => Ok(self.push(SchemaNode::Bool)),
            "integer" => Ok(self.push(SchemaNode::Integer)),
            "number" => Ok(self.push(SchemaNode::Number)),
            "string" => Ok(self.push(SchemaNode::String)),
            "array" => self.compile_array_schema(map),
            "object" => self.compile_object_schema(map),
            other => Err(FsmError::InvalidSchema(format!("unknown type `{other}`"))),
        }
    }

    fn compile_array_schema(&mut self, map: &Map<String, Value>) -> Result<SchemaId, FsmError> {
        let items = match map.get("items") {
            Some(schema) => self.compile_node(schema)?,
            None => self.any_id,
        };
        let min_items = match map.get("minItems") {
            Some(val) => parse_usize_keyword(val, "minItems")?,
            None => 0,
        };
        let max_items = match map.get("maxItems") {
            Some(val) => Some(parse_usize_keyword(val, "maxItems")?),
            None => None,
        };
        if let Some(max) = max_items {
            if min_items > max {
                return Err(FsmError::InvalidSchema(format!("minItems ({min_items}) exceeds maxItems ({max})")));
            }
        }
        Ok(self.push(SchemaNode::Array { items, min_items, max_items }))
    }

    fn compile_object_schema(&mut self, map: &Map<String, Value>) -> Result<SchemaId, FsmError> {
        let additional = match map.get("additionalProperties") {
            None | Some(Value::Bool(true)) => AdditionalProps::Any,
            Some(Value::Bool(false)) => AdditionalProps::Deny,
            Some(schema) => AdditionalProps::Schema(self.compile_node(schema)?),
        };
        let mut properties = Vec::new();
        let mut prop_index: FxHashMap<String, usize> = FxHashMap::default();
        if let Some(props_val) = map.get("properties") {
            let props_map = props_val.as_object().ok_or_else(|| FsmError::InvalidSchema("properties must be an object".to_owned()))?;
            for (name, prop_schema) in props_map {
                let schema = self.compile_node(prop_schema)?;
                prop_index.insert(name.clone(), properties.len());
                properties.push(SchemaProp { name: name.clone(), encoded_key: encode_key_inner(name)?, schema });
            }
        }
        let mut required = Vec::new();
        if let Some(req_val) = map.get("required") {
            let req_arr = req_val.as_array().ok_or_else(|| FsmError::InvalidSchema("required must be an array of strings".to_owned()))?;
            for entry in req_arr {
                let name = entry.as_str().ok_or_else(|| FsmError::InvalidSchema("required entries must be strings".to_owned()))?;
                let idx = if let Some(&existing) = prop_index.get(name) {
                    existing
                } else {
                    let fallback = match additional {
                        AdditionalProps::Deny => return Err(FsmError::InvalidSchema(format!(
                            "required property `{name}` is not declared and additionalProperties is false"
                        ))),
                        AdditionalProps::Any => self.any_id,
                        AdditionalProps::Schema(sid) => sid,
                    };
                    let idx = properties.len();
                    prop_index.insert(name.to_owned(), idx);
                    properties.push(SchemaProp { name: name.to_owned(), encoded_key: encode_key_inner(name)?, schema: fallback });
                    idx
                };
                if !required.contains(&idx) { required.push(idx); }
            }
        }
        Ok(self.push(SchemaNode::Object { properties, required, additional }))
    }

    fn resolve_ref(&mut self, ref_str: &str) -> Result<SchemaId, FsmError> {
        let rest = ref_str.strip_prefix("#/$defs/").map(|p| ("$defs", p))
            .or_else(|| ref_str.strip_prefix("#/definitions/").map(|p| ("definitions", p)))
            .ok_or_else(|| FsmError::InvalidRef(ref_str.to_owned()))?;
        if self.active_refs.iter().any(|active| active == ref_str) {
            return Err(FsmError::CyclicRef(ref_str.to_owned()));
        }
        if let Some(&cached) = self.compiled_refs.get(ref_str) {
            return Ok(cached);
        }
        let mut cursor = self.root_doc.get(rest.0).ok_or_else(|| FsmError::InvalidRef(ref_str.to_owned()))?;
        for seg in rest.1.split('/') {
            let unescaped = seg.replace("~1", "/").replace("~0", "~");
            cursor = cursor.get(&unescaped).ok_or_else(|| FsmError::InvalidRef(ref_str.to_owned()))?;
        }
        self.active_refs.push(ref_str.to_owned());
        let compiled = self.compile_node(cursor);
        self.active_refs.pop();
        let id = compiled?;
        self.compiled_refs.insert(ref_str.to_owned(), id);
        Ok(id)
    }
}

fn check_supported_keywords(map: &Map<String, Value>) -> Result<(), FsmError> {
    for key in map.keys() {
        let known = METADATA_KEYWORDS.contains(&key.as_str())
            || matches!(
                key.as_str(),
                "type" | "properties" | "required" | "additionalProperties" | "enum" | "const"
                    | "anyOf" | "oneOf" | "items" | "minItems" | "maxItems" | "$defs" | "definitions" | "$ref"
            );
        if !known {
            return Err(FsmError::UnsupportedKeyword(key.clone()));
        }
    }
    Ok(())
}

fn ensure_siblings_allowed(
    map: &Map<String, Value>,
    allowed: &[&str],
    context: &str,
) -> Result<(), FsmError> {
    for key in map.keys() {
        let key_str = key.as_str();
        let structural = METADATA_KEYWORDS.contains(&key_str)
            || matches!(key_str, "$defs" | "definitions")
            || allowed.contains(&key_str);
        if !structural {
            return Err(FsmError::UnsupportedCombination(format!(
                "`{context}` cannot be combined with `{key_str}`"
            )));
        }
    }
    Ok(())
}

fn parse_usize_keyword(val: &Value, name: &str) -> Result<usize, FsmError> {
    let raw = val.as_u64().ok_or_else(|| FsmError::InvalidSchema(format!("{name} must be a non-negative integer")))?;
    usize::try_from(raw).map_err(|_| FsmError::InvalidSchema(format!("{name} overflows usize")))
}

fn encode_json(value: &Value) -> Result<Vec<u8>, FsmError> {
    serde_json::to_vec(value).map_err(|err| FsmError::InvalidSchema(format!("failed to serialize schema literal: {err}")))
}

fn encode_key_inner(key: &str) -> Result<Vec<u8>, FsmError> {
    let quoted = serde_json::to_string(key).map_err(|err| FsmError::InvalidSchema(format!("failed to serialize property key: {err}")))?;
    Ok(quoted.as_bytes()[1..quoted.len() - 1].to_vec())
}
