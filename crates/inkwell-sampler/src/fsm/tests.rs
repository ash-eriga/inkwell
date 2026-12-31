//! Deterministic CPU unit and integration tests for grammar/tool-call FSMs.

use std::collections::HashSet;
use std::sync::Arc;

use serde_json::{json, Map, Value};

use super::schema_state::{Frame, SchemaBranch};
use super::{
    FsmError, FsmStateKey, JsonObjectConstraint, JsonSchemaConstraint, MaskCache,
    ReasoningPreamble, SpecialTokens, ToolChoiceConstraint, ToolChoiceMode, ToolDialect, ToolSpec,
    VocabTable,
};

impl SchemaBranch {
    pub(crate) fn retained_json_history_entries(&self) -> usize {
        let count = |frames: &[Frame]| frames.iter().map(|f| match f {
            Frame::Any(js) => js.retained_history_len(),
            _ => 0,
        }).sum::<usize>();
        count(&self.frames) + self.undo.iter().map(|(frames, _)| count(frames)).sum::<usize>()
    }

    pub(crate) fn retained_undo_entries(&self) -> usize {
        self.undo.len()
    }

    pub(crate) fn collect_key_node_ptrs(&self, out: &mut Vec<usize>) {
        let collect = |frames: &[Frame], out: &mut Vec<usize>| {
            for frame in frames {
                if let Frame::Object { key_buf, .. } = frame {
                    key_buf.collect_node_ptrs(out);
                }
            }
        };
        collect(&self.frames, out);
        for (frames, _) in &self.undo {
            collect(frames, out);
        }
    }
}
use crate::{Sampler, SamplerScratch, TokenBitmask, TokenConstraint};

const EOS_ID: u32 = 0;
const THINK_CLOSE_ID: u32 = 1;
const TOOL_OPEN_ID: u32 = 2;
const TOOL_CLOSE_ID: u32 = 3;
const INK_MODEL_ID: u32 = 4;
const INK_INVOKE_ID: u32 = 5;
const INK_END_ID: u32 = 6;
const EXTRA_CTRL_ID: u32 = 7;

fn build_vocab(extra_tokens: &[&[u8]]) -> Arc<VocabTable> {
    let mut slices: Vec<&[u8]> = vec![
        b"<|eos|>",
        b"</think>",
        b"<tool_call>",
        b"</tool_call>",
        b"<|message_model|>",
        b"<|content_invoke_tool_json|>",
        b"<|end_message|>",
        b"<|ctrl|>",
    ];
    // Single-byte tokens for printable ASCII + whitespace + JSON control tests.
    let singles: Vec<&[u8]> = (0x00_u8..=0x7F)
        .map(|b| std::slice::from_ref(&ASCII_BYTES[usize::from(b)]))
        .collect();
    slices.extend(singles);
    slices.extend_from_slice(extra_tokens);

    let mut special = SpecialTokens {
        eos: vec![EOS_ID],
        think_close: Some(THINK_CLOSE_ID),
        tool_call_open: Some(TOOL_OPEN_ID),
        tool_call_close: Some(TOOL_CLOSE_ID),
        inkling_message_model: Some(INK_MODEL_ID),
        inkling_invoke_tool_json: Some(INK_INVOKE_ID),
        inkling_end_message: Some(INK_END_ID),
        control_ids: HashSet::default(),
    };
    special.control_ids.insert(EXTRA_CTRL_ID);
    Arc::new(VocabTable::from_slices(&slices, special).expect("test vocab builds"))
}

#[expect(clippy::cast_possible_truncation, reason = "loop index is strictly below 128")]
const ASCII_BYTES: [u8; 128] = {
    let mut arr = [0_u8; 128];
    let mut i = 0;
    while i < 128 {
        arr[i] = i as u8;
        i += 1;
    }
    arr
};

fn tok_id(vocab: &VocabTable, bytes: &[u8]) -> u32 {
    (0..vocab.vocab_size())
        .map(|i| u32::try_from(i).expect("fits u32"))
        .find(|&id| !vocab.special_tokens().is_control(id) && vocab.token_bytes(id) == Some(bytes))
        .unwrap_or_else(|| panic!("token not found: {:?}", String::from_utf8_lossy(bytes)))
}

fn mask_for(constraint: &dyn TokenConstraint, vocab: &VocabTable) -> (bool, TokenBitmask) {
    let mut mask = TokenBitmask::new(vocab.vocab_size());
    let constrained = constraint.fill_mask(&mut mask);
    (constrained, mask)
}

fn feed_and_assert_allowed(constraint: &mut dyn TokenConstraint, vocab: &VocabTable, text: &str) {
    for byte in text.bytes() {
        let id = tok_id(vocab, std::slice::from_ref(&byte));
        let (constrained, mask) = mask_for(constraint, vocab);
        assert!(
            !constrained || mask.allows(id),
            "expected byte {:?} to be allowed in text {:?}",
            byte as char,
            text
        );
        constraint.advance(id);
    }
}

fn feed_token_assert_allowed(constraint: &mut dyn TokenConstraint, vocab: &VocabTable, id: u32) {
    let (constrained, mask) = mask_for(constraint, vocab);
    assert!(!constrained || mask.allows(id), "expected token {id} to be allowed");
    constraint.advance(id);
}

#[test]
fn vocab_trie_matches_brute_force_with_multibyte_tokens() {
    let vocab = build_vocab(&[
        b"{\"",
        b"\":",
        b"true",
        b"false",
        b"null",
        b"\"hello\"",
        b"} ",
        b"}x",
        b"123",
        b"01",
    ]);
    let constraint = JsonObjectConstraint::new(Arc::clone(&vocab), ReasoningPreamble::Inactive)
        .expect("json constraint");
    let (constrained, trie_mask) = mask_for(&constraint, &vocab);
    assert!(constrained);

    // Brute-force check over every token in vocab.
    for id in 0..u32::try_from(vocab.vocab_size()).expect("fits u32") {
        let expected = if vocab.special_tokens().is_control(id) {
            false
        } else {
            let bytes = vocab.token_bytes(id).expect("in range");
            // Only whitespace followed by `{` can start a JSON object.
            let mut started = false;
            let mut ok = !bytes.is_empty();
            for &b in bytes {
                if !started {
                    if matches!(b, b' ' | b'\t' | b'\r' | b'\n') {
                        continue;
                    }
                    if b == b'{' {
                        started = true;
                        continue;
                    }
                    ok = false;
                    break;
                }
                if matches!(b, b' ' | b'\t' | b'\r' | b'\n' | b'"' | b'}') {
                    // Valid right after `{`.
                    if b == b'"' || b == b'}' {
                        break;
                    }
                } else {
                    ok = false;
                    break;
                }
            }
            ok
        };
        assert_eq!(
            trie_mask.allows(id),
            expected,
            "mismatch on token {id} {:?}",
            vocab.token_bytes(id).map(String::from_utf8_lossy)
        );
    }
    assert!(trie_mask.allows(tok_id(&vocab, b"{\"")));
    assert!(!trie_mask.allows(tok_id(&vocab, b"true")));
    assert!(!trie_mask.allows(EOS_ID));
    assert!(!trie_mask.allows(EXTRA_CTRL_ID));
}

#[test]
fn mask_cache_is_bounded() {
    let mut cache = MaskCache::new(3);
    for i in 0_u8..5 {
        cache.insert(FsmStateKey::from_bytes(vec![i]), Arc::new(TokenBitmask::new(8)));
    }
    assert_eq!(cache.len(), 3);
    assert!(cache.get(&FsmStateKey::from_bytes(vec![0])).is_none());
    assert!(cache.get(&FsmStateKey::from_bytes(vec![1])).is_none());
    assert!(cache.get(&FsmStateKey::from_bytes(vec![4])).is_some());
}

#[test]
fn vocab_rejects_malformed_offsets() {
    let err = VocabTable::from_flat(vec![1, 2], vec![1, 2], SpecialTokens::default());
    assert!(matches!(err, Err(FsmError::InvalidVocab(_))));
    let err = VocabTable::from_flat(vec![1], vec![0, 2], SpecialTokens::default());
    assert!(matches!(err, Err(FsmError::InvalidVocab(_))));
    let err = VocabTable::from_flat(
        vec![b'a'],
        vec![0, 1],
        SpecialTokens { eos: vec![5], ..SpecialTokens::default() },
    );
    assert!(matches!(err, Err(FsmError::InvalidVocab(_))));
}

#[test]
fn json_object_accepts_nested_valid_and_rejects_invalid_and_premature_eos() {
    let vocab = build_vocab(&[b"} ", b"}x", b"\\n"]);
    let mut c = JsonObjectConstraint::new(Arc::clone(&vocab), ReasoningPreamble::Inactive)
        .expect("json constraint");
    let sample = r#" {"a":"hi\n\"\\/\u0041","b":-0.5e+2,"c":[true,false,null,{"d":123}],"e":{}} "#;
    for byte in sample.bytes() {
        let (_, mask) = mask_for(&c, &vocab);
        if !c.is_complete() {
            assert!(!mask.allows(EOS_ID), "EOS must be forbidden before root }}");
        }
        let id = tok_id(&vocab, std::slice::from_ref(&byte));
        assert!(mask.allows(id), "byte {:?} should be allowed", byte as char);
        c.advance(id);
    }
    assert!(c.is_complete());
    let (_, done_mask) = mask_for(&c, &vocab);
    assert!(done_mask.allows(EOS_ID));
    assert!(!done_mask.allows(tok_id(&vocab, b"x")));
    c.advance(EOS_ID);
    let (constrained, _) = mask_for(&c, &vocab);
    assert!(!constrained);

    // Reject unescaped control byte inside string and leading zero in number.
    let mut s = JsonObjectConstraint::new(Arc::clone(&vocab), ReasoningPreamble::Inactive).expect("ok");
    feed_and_assert_allowed(&mut s, &vocab, "{\"k\":\"");
    let (_, str_mask) = mask_for(&s, &vocab);
    assert!(!str_mask.allows(tok_id(&vocab, b"\n")));
    assert!(!str_mask.allows(tok_id(&vocab, b"\x00")));

    let mut n = JsonObjectConstraint::new(Arc::clone(&vocab), ReasoningPreamble::Inactive).expect("ok");
    feed_and_assert_allowed(&mut n, &vocab, "{\"n\":0");
    let (_, num_mask) = mask_for(&n, &vocab);
    assert!(!num_mask.allows(tok_id(&vocab, b"1")));
    assert!(num_mask.allows(tok_id(&vocab, b".")));
    assert!(num_mask.allows(tok_id(&vocab, b"}")));
}

#[test]
fn json_object_reasoning_preamble_transitions_on_think_close() {
    let vocab = build_vocab(&[]);
    let mut c = JsonObjectConstraint::new(Arc::clone(&vocab), ReasoningPreamble::Active).expect("ok");
    let (constrained, m) = mask_for(&c, &vocab);
    assert!(constrained);
    assert!(!m.allows(EOS_ID));
    assert!(m.allows(tok_id(&vocab, b"a")));
    assert!(m.allows(THINK_CLOSE_ID));
    c.advance(tok_id(&vocab, b"a"));
    c.advance(THINK_CLOSE_ID);
    let (_, body_mask) = mask_for(&c, &vocab);
    assert!(body_mask.allows(tok_id(&vocab, b"{")));
    assert!(!body_mask.allows(tok_id(&vocab, b"a")));
    feed_and_assert_allowed(&mut c, &vocab, "{}");
    assert!(c.is_complete());
}

#[test]
fn schema_enforces_required_additional_false_duplicate_keys_and_types() {
    let vocab = build_vocab(&[]);
    let schema = json!({
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "title": "Weather",
        "description": "Weather lookup",
        "type": "object",
        "properties": {
            "city": { "type": "string" },
            "unit": { "enum": ["c", "f"] },
            "days": { "type": "integer" },
            "tags": { "type": "array", "items": { "type": "string" }, "minItems": 1, "maxItems": 2 }
        },
        "required": ["city", "unit"],
        "additionalProperties": false
    });
    let mut c = JsonSchemaConstraint::new(Arc::clone(&vocab), &schema, ReasoningPreamble::Inactive)
        .expect("schema compiles");

    // Cannot close empty object when required keys are missing.
    feed_and_assert_allowed(&mut c, &vocab, "{");
    let (_, m) = mask_for(&c, &vocab);
    assert!(!m.allows(tok_id(&vocab, b"}")));
    assert!(!m.allows(EOS_ID));

    // Undeclared property rejected on first byte.
    feed_and_assert_allowed(&mut c, &vocab, "\"");
    let (_, km) = mask_for(&c, &vocab);
    assert!(km.allows(tok_id(&vocab, b"c")));
    assert!(km.allows(tok_id(&vocab, b"u")));
    assert!(km.allows(tok_id(&vocab, b"d")));
    assert!(km.allows(tok_id(&vocab, b"t")));
    assert!(!km.allows(tok_id(&vocab, b"z")));

    feed_and_assert_allowed(&mut c, &vocab, "city\":\"Paris\"");
    // Still missing required `unit`, so `}` forbidden.
    let (_, m2) = mask_for(&c, &vocab);
    assert!(!m2.allows(tok_id(&vocab, b"}")));
    assert!(m2.allows(tok_id(&vocab, b",")));

    // Duplicate `city` forbidden.
    feed_and_assert_allowed(&mut c, &vocab, ",\"");
    let (_, dup_m) = mask_for(&c, &vocab);
    assert!(!dup_m.allows(tok_id(&vocab, b"c")));
    assert!(dup_m.allows(tok_id(&vocab, b"u")));

    feed_and_assert_allowed(&mut c, &vocab, "unit\":\"c\"");
    let (_, ok_close) = mask_for(&c, &vocab);
    assert!(ok_close.allows(tok_id(&vocab, b"}")));

    // Integer forbids decimal point.
    feed_and_assert_allowed(&mut c, &vocab, ",\"days\":3");
    let (_, int_m) = mask_for(&c, &vocab);
    assert!(!int_m.allows(tok_id(&vocab, b".")));
    assert!(!int_m.allows(tok_id(&vocab, b"e")));

    // Array minItems=1 forbids immediate `]`; maxItems=2 forbids 3rd item.
    feed_and_assert_allowed(&mut c, &vocab, ",\"tags\":[");
    let (_, arr0) = mask_for(&c, &vocab);
    assert!(!arr0.allows(tok_id(&vocab, b"]")));
    feed_and_assert_allowed(&mut c, &vocab, "\"a\",\"b\"");
    let (_, arr2) = mask_for(&c, &vocab);
    assert!(arr2.allows(tok_id(&vocab, b"]")));
    assert!(!arr2.allows(tok_id(&vocab, b",")));
    feed_and_assert_allowed(&mut c, &vocab, "]}");
    assert!(c.is_complete());
    assert!(mask_for(&c, &vocab).1.allows(EOS_ID));
}

#[test]
fn schema_supports_const_anyof_oneof_defs_and_ref() {
    let vocab = build_vocab(&[]);
    let schema = json!({
        "$defs": {
            "kind": { "const": "ok" },
            "payload": {
                "anyOf": [
                    { "type": "null" },
                    { "type": "object", "properties": { "v": { "oneOf": [{"type": "integer"}, {"type": "boolean"}] } }, "required": ["v"], "additionalProperties": false }
                ]
            }
        },
        "type": "object",
        "properties": {
            "kind": { "$ref": "#/$defs/kind" },
            "data": { "$ref": "#/$defs/payload" }
        },
        "required": ["kind", "data"],
        "additionalProperties": false
    });
    let mut c1 = JsonSchemaConstraint::new(Arc::clone(&vocab), &schema, ReasoningPreamble::Inactive).expect("ok");
    feed_and_assert_allowed(&mut c1, &vocab, r#"{"kind":"ok","data":null}"#);
    assert!(c1.is_complete());

    let mut c2 = JsonSchemaConstraint::new(Arc::clone(&vocab), &schema, ReasoningPreamble::Inactive).expect("ok");
    feed_and_assert_allowed(&mut c2, &vocab, r#"{"kind":"ok","data":{"v":true}}"#);
    assert!(c2.is_complete());
}

#[test]
fn schema_honestly_rejects_unsupported_keywords_and_cyclic_refs() {
    let vocab = build_vocab(&[]);
    for bad in [
        json!({ "type": "string", "pattern": "^a+$" }),
        json!({ "allOf": [{ "type": "object" }] }),
        json!({ "not": { "type": "null" } }),
        json!({ "type": "integer", "minimum": 0 }),
    ] {
        let res = JsonSchemaConstraint::new(Arc::clone(&vocab), &bad, ReasoningPreamble::Inactive);
        assert!(matches!(res, Err(FsmError::UnsupportedKeyword(_))), "expected UnsupportedKeyword for {bad}");
    }
    let cyclic = json!({
        "$defs": {
            "a": { "$ref": "#/$defs/b" },
            "b": { "$ref": "#/$defs/a" }
        },
        "$ref": "#/$defs/a"
    });
    let res = JsonSchemaConstraint::new(Arc::clone(&vocab), &cyclic, ReasoningPreamble::Inactive);
    assert!(matches!(res, Err(FsmError::CyclicRef(_))));

    let external = json!({ "$ref": "https://example.com/schema.json" });
    let res = JsonSchemaConstraint::new(Arc::clone(&vocab), &external, ReasoningPreamble::Inactive);
    assert!(matches!(res, Err(FsmError::InvalidRef(_))));
}

#[test]
fn json_strings_validate_utf8_across_tokens_and_cache() {
    let vocab = build_vocab(&[b"\x80", b"\xC3", b"\xA9", b"\xE2", b"\x82", b"\xAC"]);
    let mut c = JsonObjectConstraint::new(Arc::clone(&vocab), ReasoningPreamble::Inactive)
        .expect("json constraint");
    feed_and_assert_allowed(&mut c, &vocab, "{\"k\":\"");
    let (_, ground_mask) = mask_for(&c, &vocab);
    let quote = tok_id(&vocab, b"\"");
    let lone = tok_id(&vocab, b"\x80");
    let lead = tok_id(&vocab, b"\xC3");
    let cont = tok_id(&vocab, b"\xA9");
    assert!(ground_mask.allows(quote));
    assert!(!ground_mask.allows(lone), "lone continuation byte must be rejected");

    // A multibyte character may be split across tokens; the mask cache must
    // distinguish the pending UTF-8 state from the ground state.
    assert!(mask_for(&c, &vocab).1.allows(lead));
    c.advance(lead);
    let (_, pending_mask) = mask_for(&c, &vocab);
    assert!(!pending_mask.allows(quote), "closing quote forbidden mid-sequence");
    assert!(!pending_mask.allows(tok_id(&vocab, b"\\")), "escape forbidden mid-sequence");
    assert!(pending_mask.allows(cont));
    c.advance(cont);
    feed_and_assert_allowed(&mut c, &vocab, "\"}");
    assert!(c.is_complete());

    let mut bad = JsonObjectConstraint::new(Arc::clone(&vocab), ReasoningPreamble::Inactive)
        .expect("json constraint");
    feed_and_assert_allowed(&mut bad, &vocab, "{\"k\":\"");
    bad.advance(lone);
    assert!(!mask_for(&bad, &vocab).1.allows(quote));
    assert!(!bad.is_complete());

    // Rollback restores the pending UTF-8 bytes.
    let mut r = JsonObjectConstraint::new(Arc::clone(&vocab), ReasoningPreamble::Inactive)
        .expect("json constraint");
    feed_and_assert_allowed(&mut r, &vocab, "{\"k\":\"");
    let cp = r.checkpoint();
    r.advance(lead);
    r.rollback(cp);
    assert_eq!(mask_for(&r, &vocab).1, ground_mask);
}

#[test]
fn schema_strings_and_keys_validate_utf8_across_tokens_and_rollback() {
    let vocab = build_vocab(&[b"\x80", b"\xC3", b"\xA9", b"\xE2", b"\x82", b"\xAC"]);
    let schema = json!({
        "type": "object",
        "properties": { "\u{e9}": { "type": "string" } },
        "required": ["\u{e9}"],
        "additionalProperties": false
    });
    let mut c = JsonSchemaConstraint::new(Arc::clone(&vocab), &schema, ReasoningPreamble::Inactive)
        .expect("schema compiles");
    feed_and_assert_allowed(&mut c, &vocab, "{\"");
    let quote = tok_id(&vocab, b"\"");
    let lone = tok_id(&vocab, b"\x80");
    let lead = tok_id(&vocab, b"\xC3");
    let cont = tok_id(&vocab, b"\xA9");
    let (_, key_ground) = mask_for(&c, &vocab);
    assert!(key_ground.allows(lead));
    assert!(!key_ground.allows(lone), "keys must reject lone continuation byte");

    c.advance(lead);
    let (_, key_pending) = mask_for(&c, &vocab);
    assert!(!key_pending.allows(quote));
    assert!(key_pending.allows(cont));
    c.advance(cont);
    feed_and_assert_allowed(&mut c, &vocab, "\":\"");

    let (_, val_ground) = mask_for(&c, &vocab);
    assert!(!val_ground.allows(lone), "values must reject lone continuation byte");
    let cp = c.checkpoint();
    let euro_lead = tok_id(&vocab, b"\xE2");
    c.advance(euro_lead);
    let (_, euro_pending) = mask_for(&c, &vocab);
    assert!(!euro_pending.allows(quote), "closing quote forbidden mid-sequence");
    c.rollback(cp);
    assert_eq!(mask_for(&c, &vocab).1, val_ground);

    c.advance(euro_lead);
    c.advance(tok_id(&vocab, b"\x82"));
    c.advance(tok_id(&vocab, b"\xAC"));
    feed_and_assert_allowed(&mut c, &vocab, "\"}");
    assert!(c.is_complete());
}

#[test]
fn schema_intersects_enum_and_const_with_sibling_assertions() {
    let vocab = build_vocab(&[]);
    let enum_array = json!({ "type": "array", "enum": [[], [1]], "minItems": 1 });
    let mut c = JsonSchemaConstraint::new(Arc::clone(&vocab), &enum_array, ReasoningPreamble::Inactive)
        .expect("enum is intersected with minItems");
    feed_and_assert_allowed(&mut c, &vocab, "[");
    let (_, mask) = mask_for(&c, &vocab);
    assert!(!mask.allows(tok_id(&vocab, b"]")), "empty array was filtered out by minItems");
    assert!(mask.allows(tok_id(&vocab, b"1")));
    feed_and_assert_allowed(&mut c, &vocab, "1]");
    assert!(c.is_complete());

    let const_array = json!({ "type": "array", "const": [1], "minItems": 1 });
    let mut k = JsonSchemaConstraint::new(Arc::clone(&vocab), &const_array, ReasoningPreamble::Inactive)
        .expect("const is intersected with minItems");
    feed_and_assert_allowed(&mut k, &vocab, "[");
    assert!(!mask_for(&k, &vocab).1.allows(tok_id(&vocab, b"]")));
    feed_and_assert_allowed(&mut k, &vocab, "1]");
    assert!(k.is_complete());

    let const_bad = json!({ "type": "array", "const": [], "minItems": 1 });
    let err = JsonSchemaConstraint::new(Arc::clone(&vocab), &const_bad, ReasoningPreamble::Inactive);
    assert!(
        matches!(err, Err(FsmError::InvalidSchema(_))),
        "unsatisfiable const sibling combination must be rejected"
    );

    let enum_mixed = json!({ "type": "string", "enum": ["a", 1] });
    let mut s = JsonSchemaConstraint::new(Arc::clone(&vocab), &enum_mixed, ReasoningPreamble::Inactive)
        .expect("type filters mixed enum values");
    feed_and_assert_allowed(&mut s, &vocab, "\"a\"");
    assert!(s.is_complete());

    let enum_bad = json!({ "type": "string", "enum": [1, true] });
    let err = JsonSchemaConstraint::new(Arc::clone(&vocab), &enum_bad, ReasoningPreamble::Inactive);
    assert!(matches!(err, Err(FsmError::InvalidSchema(_))));
}

#[test]
fn schema_enforces_oneof_exclusivity_policy_and_rejects_sibling_combinations() {
    let vocab = build_vocab(&[]);
    // Value 1 matches both branches, so oneOf exclusivity cannot be enforced.
    let overlap = json!({ "oneOf": [{ "type": "number" }, { "type": "integer" }] });
    let err = JsonSchemaConstraint::new(Arc::clone(&vocab), &overlap, ReasoningPreamble::Inactive);
    assert!(
        matches!(err, Err(FsmError::UnsupportedCombination(_))),
        "overlapping oneOf alternatives must be rejected"
    );

    // Provably disjoint oneOf is exact: 1 is accepted and 1.5 is rejected.
    let disjoint = json!({ "oneOf": [{ "type": "integer" }, { "type": "string" }] });
    let mut int_c = JsonSchemaConstraint::new(Arc::clone(&vocab), &disjoint, ReasoningPreamble::Inactive)
        .expect("disjoint oneOf compiles");
    feed_and_assert_allowed(&mut int_c, &vocab, "1");
    assert!(int_c.is_complete());

    let mut float_c = JsonSchemaConstraint::new(Arc::clone(&vocab), &disjoint, ReasoningPreamble::Inactive)
        .expect("disjoint oneOf compiles");
    feed_and_assert_allowed(&mut float_c, &vocab, "1");
    let (_, dot_mask) = mask_for(&float_c, &vocab);
    assert!(!dot_mask.allows(tok_id(&vocab, b".")), "1.5 is rejected by the integer branch");

    let mut str_c = JsonSchemaConstraint::new(Arc::clone(&vocab), &disjoint, ReasoningPreamble::Inactive)
        .expect("disjoint oneOf compiles");
    feed_and_assert_allowed(&mut str_c, &vocab, "\"a\"");
    assert!(str_c.is_complete());

    let sibling = json!({
        "type": "object",
        "properties": { "a": { "type": "integer" } },
        "anyOf": [{ "type": "object" }]
    });
    let err = JsonSchemaConstraint::new(Arc::clone(&vocab), &sibling, ReasoningPreamble::Inactive);
    assert!(matches!(err, Err(FsmError::UnsupportedCombination(_))));

    let ref_sibling = json!({
        "$defs": { "a": { "type": "integer" } },
        "$ref": "#/$defs/a",
        "type": "string"
    });
    let err = JsonSchemaConstraint::new(Arc::clone(&vocab), &ref_sibling, ReasoningPreamble::Inactive);
    assert!(matches!(err, Err(FsmError::UnsupportedCombination(_))));

    let both_unions = json!({ "anyOf": [{ "type": "integer" }], "oneOf": [{ "type": "string" }] });
    let err = JsonSchemaConstraint::new(Arc::clone(&vocab), &both_unions, ReasoningPreamble::Inactive);
    assert!(matches!(err, Err(FsmError::UnsupportedCombination(_))));

    let mixed_object_array = json!({
        "properties": { "a": { "type": "integer" } },
        "minItems": 1
    });
    let err = JsonSchemaConstraint::new(
        Arc::clone(&vocab),
        &mixed_object_array,
        ReasoningPreamble::Inactive,
    );
    assert!(matches!(err, Err(FsmError::UnsupportedCombination(_))));
}
#[test]
fn schema_oneof_treats_equivalent_json_numbers_as_overlapping() {
    let vocab = build_vocab(&[]);
    let integer_vs_decimal = json!({ "oneOf": [{ "type": "integer" }, { "const": 1.0 }] });
    let err = JsonSchemaConstraint::new(
        Arc::clone(&vocab),
        &integer_vs_decimal,
        ReasoningPreamble::Inactive,
    );
    assert!(
        matches!(err, Err(FsmError::UnsupportedCombination(_))),
        "const 1.0 and integer overlap because 1 and 1.0 are equal integers"
    );

    let const_pair = json!({ "oneOf": [{ "const": 1 }, { "const": 1.0 }] });
    let err = JsonSchemaConstraint::new(Arc::clone(&vocab), &const_pair, ReasoningPreamble::Inactive);
    assert!(
        matches!(err, Err(FsmError::UnsupportedCombination(_))),
        "const 1 and const 1.0 are numerically equal"
    );

    let enum_pair = json!({ "oneOf": [{ "enum": [1, 2] }, { "enum": [2.0, 3] }] });
    let err = JsonSchemaConstraint::new(Arc::clone(&vocab), &enum_pair, ReasoningPreamble::Inactive);
    assert!(
        matches!(err, Err(FsmError::UnsupportedCombination(_))),
        "enum values 2 and 2.0 are numerically equal"
    );

    let distinct = json!({ "oneOf": [{ "const": 1 }, { "const": 1.5 }] });
    let mut int_c = JsonSchemaConstraint::new(Arc::clone(&vocab), &distinct, ReasoningPreamble::Inactive)
        .expect("distinct numeric constants are disjoint");
    feed_and_assert_allowed(&mut int_c, &vocab, "1");
    assert!(int_c.is_complete());
    let mut float_c = JsonSchemaConstraint::new(Arc::clone(&vocab), &distinct, ReasoningPreamble::Inactive)
        .expect("distinct numeric constants are disjoint");
    feed_and_assert_allowed(&mut float_c, &vocab, "1.5");
    assert!(float_c.is_complete());
}
#[derive(Clone, Copy, Debug)]
enum BoolPlacement {
    First,
    Last,
}

fn anyof_bool_boundary_schema(total_alts: usize, placement: BoolPlacement) -> serde_json::Value {
    let mut alts: Vec<serde_json::Value> =
        (0..total_alts - 1).map(|i| json!({ "const": i })).collect();
    match placement {
        BoolPlacement::First => alts.insert(0, json!({ "const": true })),
        BoolPlacement::Last => alts.push(json!({ "const": true })),
    }
    json!({ "anyOf": alts })
}

#[test]
fn schema_enforces_union_expansion_budget_at_64_and_rejects_65() {
    let vocab = build_vocab(&[]);
    for placement in [BoolPlacement::First, BoolPlacement::Last] {
        let schema = anyof_bool_boundary_schema(64, placement);
        let mut c = JsonSchemaConstraint::new(Arc::clone(&vocab), &schema, ReasoningPreamble::Inactive)
            .unwrap_or_else(|err| panic!("64-way anyOf must compile ({placement:?}): {err}"));
        let (_, mask) = mask_for(&c, &vocab);
        assert!(
            mask.allows(tok_id(&vocab, b"t")),
            "boolean alternative must be reachable at the 64-way boundary ({placement:?})"
        );
        feed_and_assert_allowed(&mut c, &vocab, "true");
        assert!(c.is_complete(), "boolean alternative must complete ({placement:?})");
    }

    for placement in [BoolPlacement::First, BoolPlacement::Last] {
        let schema = anyof_bool_boundary_schema(65, placement);
        let err = JsonSchemaConstraint::new(Arc::clone(&vocab), &schema, ReasoningPreamble::Inactive);
        assert!(
            matches!(err, Err(FsmError::ExpansionBudget(_))),
            "65-way anyOf must be rejected instead of dropping an alternative ({placement:?})"
        );
    }

    let nested = json!({
        "type": "object",
        "properties": {
            "v": { "anyOf": (0..65).map(|i| json!({ "const": i })).collect::<Vec<_>>() }
        },
        "required": ["v"],
        "additionalProperties": false
    });
    let err = JsonSchemaConstraint::new(Arc::clone(&vocab), &nested, ReasoningPreamble::Inactive);
    assert!(
        matches!(err, Err(FsmError::ExpansionBudget(_))),
        "nested 65-way expansion must be rejected up front"
    );

    let nested_combined = json!({
        "anyOf": [
            {
                "type": "object",
                "properties": { "v": { "anyOf": (0..33).map(|i| json!({ "const": i })).collect::<Vec<_>>() } }
            },
            {
                "type": "object",
                "properties": { "w": { "anyOf": (100..133).map(|i| json!({ "const": i })).collect::<Vec<_>>() } }
            }
        ]
    });
    let err = JsonSchemaConstraint::new(Arc::clone(&vocab), &nested_combined, ReasoningPreamble::Inactive);
    assert!(
        matches!(err, Err(FsmError::ExpansionBudget(_))),
        "combined nested expansions must be rejected up front"
    );

    let mut deep = json!({ "const": 1 });
    for _ in 0..300 {
        deep = json!({ "anyOf": [deep] });
    }
    let err = JsonSchemaConstraint::new(Arc::clone(&vocab), &deep, ReasoningPreamble::Inactive);
    assert!(
        matches!(err, Err(FsmError::ExpansionBudget(_))),
        "deep nested union expansion steps must be rejected up front"
    );
}
#[test]
fn schema_object_keys_match_after_decoding_json_escapes() {
    let vocab = build_vocab(&[]);
    let schema = json!({
        "type": "object",
        "properties": { "x": { "type": "integer" } },
        "additionalProperties": true
    });
    let mut plain = JsonSchemaConstraint::new(Arc::clone(&vocab), &schema, ReasoningPreamble::Inactive)
        .expect("schema compiles");
    feed_and_assert_allowed(&mut plain, &vocab, "{\"x\":");
    let (_, plain_mask) = mask_for(&plain, &vocab);

    let mut escaped = JsonSchemaConstraint::new(Arc::clone(&vocab), &schema, ReasoningPreamble::Inactive)
        .expect("schema compiles");
    feed_and_assert_allowed(&mut escaped, &vocab, "{\"\\u0078\":");
    let (_, escaped_mask) = mask_for(&escaped, &vocab);
    let quote = tok_id(&vocab, b"\"");
    assert_eq!(escaped_mask, plain_mask, "escaped key must select the x property schema");
    assert!(!escaped_mask.allows(quote), "string value must be rejected for integer property x");
    assert!(escaped_mask.allows(tok_id(&vocab, b"1")));
    feed_and_assert_allowed(&mut escaped, &vocab, "1}");
    assert!(escaped.is_complete());

    let mut dup_plain = JsonSchemaConstraint::new(Arc::clone(&vocab), &schema, ReasoningPreamble::Inactive)
        .expect("schema compiles");
    feed_and_assert_allowed(&mut dup_plain, &vocab, "{\"x\":1,\"x");
    let (_, dup_plain_mask) = mask_for(&dup_plain, &vocab);
    let mut dup_escaped = JsonSchemaConstraint::new(Arc::clone(&vocab), &schema, ReasoningPreamble::Inactive)
        .expect("schema compiles");
    feed_and_assert_allowed(&mut dup_escaped, &vocab, "{\"x\":1,\"\\u0078");
    let (_, dup_escaped_mask) = mask_for(&dup_escaped, &vocab);
    assert_eq!(dup_escaped_mask, dup_plain_mask, "escaped duplicate must match plain duplicate");
    assert!(!dup_escaped_mask.allows(quote), "duplicate decoded key x must be rejected");

    let unicode_schema = json!({
        "type": "object",
        "properties": { "\u{e9}": { "type": "boolean" } },
        "additionalProperties": true
    });
    let mut unicode = JsonSchemaConstraint::new(Arc::clone(&vocab), &unicode_schema, ReasoningPreamble::Inactive)
        .expect("unicode schema compiles");
    feed_and_assert_allowed(&mut unicode, &vocab, "{\"\\u00e9\":");
    let (_, unicode_mask) = mask_for(&unicode, &vocab);
    assert!(!unicode_mask.allows(quote), "string value must be rejected for boolean property");
    assert!(unicode_mask.allows(tok_id(&vocab, b"t")));
    feed_and_assert_allowed(&mut unicode, &vocab, "true}");
    assert!(unicode.is_complete());
}

#[test]
fn schema_const_and_enum_membership_uses_numeric_equality() {
    let vocab = build_vocab(&[]);
    let scalar = json!({ "const": 1, "enum": [1.0] });
    let mut c = JsonSchemaConstraint::new(Arc::clone(&vocab), &scalar, ReasoningPreamble::Inactive)
        .expect("const 1 matches enum [1.0] numerically");
    feed_and_assert_allowed(&mut c, &vocab, "1");
    assert!(c.is_complete());

    let nested = json!({ "const": [1], "enum": [[1.0]] });
    let mut n = JsonSchemaConstraint::new(Arc::clone(&vocab), &nested, ReasoningPreamble::Inactive)
        .expect("recursive numeric equality applies inside arrays");
    feed_and_assert_allowed(&mut n, &vocab, "[1]");
    assert!(n.is_complete());

    let mismatch = json!({ "const": 1, "enum": [2.0] });
    let err = JsonSchemaConstraint::new(Arc::clone(&vocab), &mismatch, ReasoningPreamble::Inactive);
    assert!(
        matches!(err, Err(FsmError::InvalidSchema(_))),
        "const outside enum must still be rejected"
    );

    let large_mismatch = json!({ "const": 9_007_199_254_740_993_i64, "enum": [9_007_199_254_740_992.0] });
    let err = JsonSchemaConstraint::new(Arc::clone(&vocab), &large_mismatch, ReasoningPreamble::Inactive);
    assert!(
        matches!(err, Err(FsmError::InvalidSchema(_))),
        "large integer must not be rounded into an adjacent float enum value"
    );

    let large_match = json!({ "const": 9_007_199_254_740_992_i64, "enum": [9_007_199_254_740_992.0] });
    let mut m = JsonSchemaConstraint::new(Arc::clone(&vocab), &large_match, ReasoningPreamble::Inactive)
        .expect("exact integer and integral float beyond 2^53 match");
    feed_and_assert_allowed(&mut m, &vocab, "9007199254740992");
    assert!(m.is_complete());

    let disjoint = json!({
        "oneOf": [
            { "const": 9_007_199_254_740_993_i64 },
            { "const": 9_007_199_254_740_992.0 },
        ]
    });
    JsonSchemaConstraint::new(Arc::clone(&vocab), &disjoint, ReasoningPreamble::Inactive)
        .expect("distinct large integer and adjacent float constants are disjoint");
}

#[test]
fn schema_partial_key_escape_rejects_impossible_hex_digits() {
    let vocab = build_vocab(&[b"0078"]);
    let schema = json!({
        "type": "object",
        "properties": { "x": { "type": "integer" } },
        "additionalProperties": false
    });
    let mut c = JsonSchemaConstraint::new(Arc::clone(&vocab), &schema, ReasoningPreamble::Inactive)
        .expect("valid schema");
    feed_and_assert_allowed(&mut c, &vocab, "{\"\\u");

    let (_, mask) = mask_for(&c, &vocab);
    assert!(!mask.allows(tok_id(&vocab, b"F")), "F forces a codepoint above U+00FF");
    assert!(!mask.allows(tok_id(&vocab, b"a")), "hex letters outside x's high nibble are impossible");
    assert!(mask.allows(tok_id(&vocab, b"0")), "zero can still lead to U+0078");
    assert!(mask.allows(tok_id(&vocab, b"0078")), "complete escape for x remains possible");

    feed_token_assert_allowed(&mut c, &vocab, tok_id(&vocab, b"0"));
    let (_, next) = mask_for(&c, &vocab);
    assert!(!next.allows(tok_id(&vocab, b"F")), "F in the second nibble forces >= U+0F00");
    assert!(next.allows(tok_id(&vocab, b"0")), "second zero keeps U+0078 reachable");

    feed_and_assert_allowed(&mut c, &vocab, "078");
    feed_and_assert_allowed(&mut c, &vocab, "\":1}");
}

#[test]
fn inkling_parameter_local_refs_are_preserved() {
    let vocab = build_vocab(&[]);
    let tools = vec![ToolSpec {
        name: "set_flag".to_owned(),
        parameters: json!({
            "type": "object",
            "$defs": { "label": { "type": "string" } },
            "properties": { "x": { "$ref": "#/$defs/label" } },
            "required": ["x"],
            "additionalProperties": false
        }),
    }];
    let mut c = ToolChoiceConstraint::new(
        Arc::clone(&vocab),
        ToolDialect::Inkling,
        &tools,
        &ToolChoiceMode::Named("set_flag".to_owned()),
        ReasoningPreamble::Inactive,
    )
    .expect("inkling args keep their local $defs");

    c.advance(INK_MODEL_ID);
    feed_and_assert_allowed(&mut c, &vocab, "set_flag");
    feed_token_assert_allowed(&mut c, &vocab, INK_INVOKE_ID);
    feed_and_assert_allowed(&mut c, &vocab, r#"{"name":"set_flag","args":{"x":"ok"}}"#);
    assert_eq!(mask_for(&c, &vocab).1.single_allowed(), Some(INK_END_ID));
    c.advance(INK_END_ID);
    assert!(c.is_complete());
}
fn sample_tools() -> Vec<ToolSpec> {
    vec![
        ToolSpec {
            name: "get_weather".to_owned(),
            parameters: json!({
                "type": "object",
                "properties": {
                    "city": { "type": "string" },
                    "days": { "type": "integer" }
                },
                "required": ["city"],
                "additionalProperties": false
            }),
        },
        ToolSpec {
            name: "ping".to_owned(),
            parameters: json!({ "type": "object", "properties": {}, "additionalProperties": false }),
        },
    ]
}

#[test]
fn qwen4_tool_choice_forces_tags_enforces_required_and_unconstrains() {
    let vocab = build_vocab(&[]);
    let tools = sample_tools();
    let mut c = ToolChoiceConstraint::new(
        Arc::clone(&vocab),
        ToolDialect::Qwen4,
        &tools,
        &ToolChoiceMode::Named("get_weather".to_owned()),
        ReasoningPreamble::Active,
    )
    .expect("qwen constraint");

    // Reasoning forbids EOS until </think>.
    let (constrained, m_think) = mask_for(&c, &vocab);
    assert!(constrained);
    assert!(!m_think.allows(EOS_ID));
    assert!(m_think.allows(THINK_CLOSE_ID));
    c.advance(THINK_CLOSE_ID);

    // Singleton forced <tool_call>.
    let (_, m_open) = mask_for(&c, &vocab);
    assert_eq!(m_open.single_allowed(), Some(TOOL_OPEN_ID));
    c.advance(TOOL_OPEN_ID);

    feed_and_assert_allowed(&mut c, &vocab, "\n<function=get_weather>\n");
    // Missing required `city`, so `</function>` is forbidden after `<`.
    feed_and_assert_allowed(&mut c, &vocab, "<");
    let (_, tag_m) = mask_for(&c, &vocab);
    assert!(tag_m.allows(tok_id(&vocab, b"p")));
    assert!(!tag_m.allows(tok_id(&vocab, b"/")));

    feed_and_assert_allowed(&mut c, &vocab, "parameter=city>\nParis\n</parameter>\n");
    feed_and_assert_allowed(&mut c, &vocab, "<parameter=days>\n3\n</parameter>\n");
    feed_and_assert_allowed(&mut c, &vocab, "</function>\n");

    // Singleton forced </tool_call>.
    let (_, m_close) = mask_for(&c, &vocab);
    assert_eq!(m_close.single_allowed(), Some(TOOL_CLOSE_ID));
    c.advance(TOOL_CLOSE_ID);

    assert!(c.is_complete());
    let (still_constrained, _) = mask_for(&c, &vocab);
    assert!(!still_constrained);

    // Required mode allows either tool.
    let mut req = ToolChoiceConstraint::new(
        Arc::clone(&vocab),
        ToolDialect::Qwen4,
        &tools,
        &ToolChoiceMode::Required,
        ReasoningPreamble::Inactive,
    )
    .expect("required qwen constraint");
    assert_eq!(mask_for(&req, &vocab).1.single_allowed(), Some(TOOL_OPEN_ID));
    req.advance(TOOL_OPEN_ID);
    feed_and_assert_allowed(&mut req, &vocab, "\n<function=ping>\n</function>\n");
    assert_eq!(mask_for(&req, &vocab).1.single_allowed(), Some(TOOL_CLOSE_ID));
    req.advance(TOOL_CLOSE_ID);
    assert!(!mask_for(&req, &vocab).0);
}

#[test]
fn inkling_tool_choice_forces_header_schema_payload_and_unconstrains() {
    let vocab = build_vocab(&[]);
    let tools = sample_tools();
    let mut c = ToolChoiceConstraint::new(
        Arc::clone(&vocab),
        ToolDialect::Inkling,
        &tools,
        &ToolChoiceMode::Required,
        ReasoningPreamble::Inactive,
    )
    .expect("inkling constraint");

    assert_eq!(mask_for(&c, &vocab).1.single_allowed(), Some(INK_MODEL_ID));
    c.advance(INK_MODEL_ID);
    feed_and_assert_allowed(&mut c, &vocab, "get_weather");
    feed_token_assert_allowed(&mut c, &vocab, INK_INVOKE_ID);

    feed_and_assert_allowed(&mut c, &vocab, r#"{"name":"get_weather","args":{"city":"Tokyo"}}"#);
    assert_eq!(mask_for(&c, &vocab).1.single_allowed(), Some(INK_END_ID));
    c.advance(INK_END_ID);
    assert!(c.is_complete());
    assert!(!mask_for(&c, &vocab).0);

    // Named mode rejects the other tool's first byte.
    let mut named = ToolChoiceConstraint::new(
        Arc::clone(&vocab),
        ToolDialect::Inkling,
        &tools,
        &ToolChoiceMode::Named("ping".to_owned()),
        ReasoningPreamble::Inactive,
    )
    .expect("named inkling constraint");
    named.advance(INK_MODEL_ID);
    let (_, name_mask) = mask_for(&named, &vocab);
    assert!(name_mask.allows(tok_id(&vocab, b"p")));
    assert!(!name_mask.allows(tok_id(&vocab, b"g")));
    feed_and_assert_allowed(&mut named, &vocab, "ping");
    feed_token_assert_allowed(&mut named, &vocab, INK_INVOKE_ID);
    feed_and_assert_allowed(&mut named, &vocab, r#"{"name":"ping","args":{}}"#);
    assert_eq!(mask_for(&named, &vocab).1.single_allowed(), Some(INK_END_ID));
    named.advance(INK_END_ID);
    assert!(!mask_for(&named, &vocab).0);
}

#[test]
fn schema_multi_branch_retained_undo_grows_linearly_and_rolls_back_across_quote() {
    let vocab = build_vocab(&[]);
    let schema = json!({ "anyOf": [{}, { "type": "string" }] });
    let mut c = JsonSchemaConstraint::new(Arc::clone(&vocab), &schema, ReasoningPreamble::Inactive)
        .expect("branching schema compiles");
    let quote = tok_id(&vocab, b"\"");
    let x = tok_id(&vocab, b"x");
    c.advance(quote);
    let start = c.checkpoint();
    let start_mask = mask_for(&c, &vocab);

    for _ in 0..1024 {
        c.advance(x);
    }
    let small = c.retained_branch_undo_entries();
    for _ in 0..3072 {
        c.advance(x);
    }
    let large = c.retained_branch_undo_entries();
    assert!(
        large <= small * 4 + 256,
        "retained branch undo must grow linearly: {small} at 1K -> {large} at 4K"
    );

    let before_close = c.checkpoint();
    let before_mask = mask_for(&c, &vocab);
    c.advance(quote);
    assert!(c.is_complete(), "closed string satisfies both branches");
    c.rollback(before_close);
    assert!(!c.is_complete(), "rollback reopens the string");
    assert_eq!(mask_for(&c, &vocab), before_mask, "multi-branch rollback restores mask");

    c.advance(quote);
    assert!(c.is_complete());
    c.rollback(start);
    assert_eq!(mask_for(&c, &vocab), start_mask, "rollback crosses expansion boundary");

    let nested = json!({
        "type": "object",
        "properties": { "v": { "anyOf": [{ "type": "integer" }, { "type": "string" }] } },
        "required": ["v"],
        "additionalProperties": false
    });
    let mut n = JsonSchemaConstraint::new(Arc::clone(&vocab), &nested, ReasoningPreamble::Inactive)
        .expect("nested union schema compiles");
    let prefix = n.checkpoint();
    feed_and_assert_allowed(&mut n, &vocab, "{\"v\":1}");
    n.rollback(prefix);
    feed_and_assert_allowed(&mut n, &vocab, "{\"v\":\"ok\"}");
    assert!(n.is_complete(), "nested union rollback restores pre-expansion single-branch state");
}

#[test]
fn qwen4_rejects_duplicate_undeclared_parameters_and_rolls_back_extras() {
    let vocab = build_vocab(&[]);
    let tools = vec![ToolSpec { name: "log".to_owned(), parameters: json!({}) }];
    let mut c = ToolChoiceConstraint::new(
        Arc::clone(&vocab),
        ToolDialect::Qwen4,
        &tools,
        &ToolChoiceMode::Named("log".to_owned()),
        ReasoningPreamble::Inactive,
    )
    .expect("qwen constraint");
    c.advance(TOOL_OPEN_ID);
    feed_and_assert_allowed(&mut c, &vocab, "\n<function=log>\n");
    let before_first = c.checkpoint();
    feed_and_assert_allowed(&mut c, &vocab, "<parameter=x>\n1\n</parameter>\n");

    feed_and_assert_allowed(&mut c, &vocab, "<parameter=x");
    let (_, dup_mask) = mask_for(&c, &vocab);
    assert!(!dup_mask.allows(tok_id(&vocab, b">")), "duplicate extra parameter x rejected");

    c.rollback(before_first);
    feed_and_assert_allowed(&mut c, &vocab, "<parameter=x>\n1\n</parameter>\n");
    feed_and_assert_allowed(&mut c, &vocab, "<parameter=y>\n2\n</parameter>\n");
    feed_and_assert_allowed(&mut c, &vocab, "</function>\n");
    assert_eq!(mask_for(&c, &vocab).1.single_allowed(), Some(TOOL_CLOSE_ID));
    c.advance(TOOL_CLOSE_ID);
    assert!(c.is_complete());
}

#[test]
fn qwen4_long_parameter_key_retained_bytes_grow_linearly_and_roll_back() {
    let vocab = build_vocab(&[]);
    let tools = vec![ToolSpec { name: "log".to_owned(), parameters: json!({}) }];
    let mut c = ToolChoiceConstraint::new(
        Arc::clone(&vocab),
        ToolDialect::Qwen4,
        &tools,
        &ToolChoiceMode::Named("log".to_owned()),
        ReasoningPreamble::Inactive,
    )
    .expect("qwen constraint");
    c.advance(TOOL_OPEN_ID);
    feed_and_assert_allowed(&mut c, &vocab, "\n<function=log>\n<parameter=");
    let start = c.checkpoint();
    let x = tok_id(&vocab, b"x");
    for _ in 0..1024 {
        c.advance(x);
    }
    let small = c.retained_key_bytes();
    for _ in 0..3072 {
        c.advance(x);
    }
    let large = c.retained_key_bytes();
    assert!(
        large <= small * 4 + 256,
        "Qwen retained key bytes must grow linearly: {small} at 1K -> {large} at 4K"
    );

    let before_close = c.checkpoint();
    let before_mask = mask_for(&c, &vocab);
    feed_and_assert_allowed(&mut c, &vocab, ">\n1\n</parameter>\n</function>\n");
    assert_eq!(mask_for(&c, &vocab).1.single_allowed(), Some(TOOL_CLOSE_ID));
    c.rollback(before_close);
    assert_eq!(mask_for(&c, &vocab), before_mask, "rollback restores long Qwen key state");
    feed_and_assert_allowed(&mut c, &vocab, ">\n1\n</parameter>\n</function>\n");
    assert_eq!(mask_for(&c, &vocab).1.single_allowed(), Some(TOOL_CLOSE_ID));
    c.rollback(start);
    feed_and_assert_allowed(&mut c, &vocab, "k>\n2\n</parameter>\n</function>\n");
    assert_eq!(mask_for(&c, &vocab).1.single_allowed(), Some(TOOL_CLOSE_ID));
    c.advance(TOOL_CLOSE_ID);
    assert!(c.is_complete());
}

#[test]
fn tool_choice_long_arguments_retain_linear_state_and_rollback() {
    let vocab = build_vocab(&[]);
    let tools = vec![ToolSpec {
        name: "echo".to_owned(),
        parameters: json!({
            "type": "object",
            "properties": { "text": { "type": "string" } },
            "required": ["text"],
            "additionalProperties": false
        }),
    }];
    let x = tok_id(&vocab, b"x");

    let mut qwen = ToolChoiceConstraint::new(
        Arc::clone(&vocab),
        ToolDialect::Qwen4,
        &tools,
        &ToolChoiceMode::Named("echo".to_owned()),
        ReasoningPreamble::Inactive,
    )
    .expect("qwen constraint");
    qwen.advance(TOOL_OPEN_ID);
    feed_and_assert_allowed(&mut qwen, &vocab, "\n<function=echo>\n<parameter=text>\n");
    for _ in 0..1024 {
        qwen.advance(x);
    }
    let qwen_small = qwen.retained_undo_entries();
    for _ in 0..3072 {
        qwen.advance(x);
    }
    let qwen_large = qwen.retained_undo_entries();
    assert!(
        qwen_large <= qwen_small * 4 + 256,
        "Qwen retained state must grow linearly: {qwen_small} at 1K -> {qwen_large} at 4K"
    );
    let qwen_close = qwen.checkpoint();
    let qwen_mask = mask_for(&qwen, &vocab);
    feed_and_assert_allowed(&mut qwen, &vocab, "\n</parameter>\n");
    assert!(!qwen.is_complete());
    qwen.rollback(qwen_close);
    assert_eq!(mask_for(&qwen, &vocab), qwen_mask, "Qwen rollback restores raw argument state");
    feed_and_assert_allowed(&mut qwen, &vocab, "\n</parameter>\n</function>\n");
    assert_eq!(mask_for(&qwen, &vocab).1.single_allowed(), Some(TOOL_CLOSE_ID));
    qwen.advance(TOOL_CLOSE_ID);
    assert!(qwen.is_complete());

    let mut inkling = ToolChoiceConstraint::new(
        Arc::clone(&vocab),
        ToolDialect::Inkling,
        &tools,
        &ToolChoiceMode::Named("echo".to_owned()),
        ReasoningPreamble::Inactive,
    )
    .expect("inkling constraint");
    inkling.advance(INK_MODEL_ID);
    feed_and_assert_allowed(&mut inkling, &vocab, "echo");
    inkling.advance(INK_INVOKE_ID);
    feed_and_assert_allowed(&mut inkling, &vocab, r#"{"name":"echo","args":{"text":""#);
    for _ in 0..1024 {
        inkling.advance(x);
    }
    let ink_small = inkling.retained_undo_entries();
    for _ in 0..3072 {
        inkling.advance(x);
    }
    let ink_large = inkling.retained_undo_entries();
    assert!(
        ink_large <= ink_small * 4 + 256,
        "Inkling retained state must grow linearly: {ink_small} at 1K -> {ink_large} at 4K"
    );
    let ink_close = inkling.checkpoint();
    let ink_mask = mask_for(&inkling, &vocab);
    feed_and_assert_allowed(&mut inkling, &vocab, "\"}}");
    assert_eq!(mask_for(&inkling, &vocab).1.single_allowed(), Some(INK_END_ID));
    inkling.rollback(ink_close);
    assert_eq!(mask_for(&inkling, &vocab), ink_mask, "Inkling rollback restores payload state");
    feed_and_assert_allowed(&mut inkling, &vocab, "\"}}");
    assert_eq!(mask_for(&inkling, &vocab).1.single_allowed(), Some(INK_END_ID));
    inkling.advance(INK_END_ID);
    assert!(inkling.is_complete());
}

#[test]
fn schema_surrogate_key_escape_prunes_impossible_high_nibbles() {
    let vocab = build_vocab(&[]);
    let schema = json!({
        "type": "object",
        "properties": { "\u{1F600}": { "type": "integer" } },
        "required": ["\u{1F600}"],
        "additionalProperties": false
    });
    let mut c = JsonSchemaConstraint::new(Arc::clone(&vocab), &schema, ReasoningPreamble::Inactive)
        .expect("emoji key schema compiles");
    feed_and_assert_allowed(&mut c, &vocab, "{\"\\u");
    let (_, mask) = mask_for(&c, &vocab);
    assert!(mask.allows(tok_id(&vocab, b"D")), "high surrogate D83D starts with D");
    assert!(!mask.allows(tok_id(&vocab, b"0")), "0 cannot reach high surrogate D83D");

    feed_and_assert_allowed(&mut c, &vocab, "D83D\\uDE00");
    feed_and_assert_allowed(&mut c, &vocab, "\":1}");
    assert!(c.is_complete());
}

#[test]
fn schema_key_escapes_reject_isolated_low_surrogate_prefixes() {
    let vocab = build_vocab(&[]);
    let schema = json!({ "type": "object" });
    let mut c = JsonSchemaConstraint::new(Arc::clone(&vocab), &schema, ReasoningPreamble::Inactive)
        .expect("object schema compiles");
    feed_and_assert_allowed(&mut c, &vocab, "{\"\\uD");
    let (_, mask) = mask_for(&c, &vocab);
    assert!(!mask.allows(tok_id(&vocab, b"C")), "C would force low-surrogate range DC00..DCFF");
    assert!(mask.allows(tok_id(&vocab, b"8")), "8 keeps valid high-surrogate range D800..D8FF");

    feed_and_assert_allowed(&mut c, &vocab, "83D\\uDE00\":1}");
    assert!(c.is_complete(), "valid surrogate pair key still works with open properties");
}

#[test]
fn schema_long_key_drop_without_rollback_is_iterative() {
    let vocab = build_vocab(&[]);
    let schema = json!({ "type": "object" });
    let mut c = JsonSchemaConstraint::new(Arc::clone(&vocab), &schema, ReasoningPreamble::Inactive)
        .expect("object schema compiles");
    feed_and_assert_allowed(&mut c, &vocab, "{\"");
    let x = tok_id(&vocab, b"x");
    for _ in 0..65_536 {
        c.advance(x);
    }
    let (constrained, mask) = mask_for(&c, &vocab);
    assert!(constrained);
    assert!(mask.allows(x), "long key remains inside string state");
    feed_and_assert_allowed(&mut c, &vocab, "\":1}");
    assert!(c.is_complete());
    drop(c);
}

#[test]
fn schema_long_extra_key_retained_bytes_grow_linearly_and_roll_back() {
    let vocab = build_vocab(&[]);
    let schema = json!({ "type": "object" });
    let mut c = JsonSchemaConstraint::new(Arc::clone(&vocab), &schema, ReasoningPreamble::Inactive)
        .expect("object schema compiles");
    feed_and_assert_allowed(&mut c, &vocab, "{\"");
    let start = c.checkpoint();
    let x = tok_id(&vocab, b"x");
    for _ in 0..1024 {
        c.advance(x);
    }
    let small = c.retained_key_bytes();
    for _ in 0..3072 {
        c.advance(x);
    }
    let large = c.retained_key_bytes();
    assert!(
        large <= small * 4 + 256,
        "retained key bytes must grow linearly: {small} at 1K -> {large} at 4K"
    );

    let before_close = c.checkpoint();
    let before_mask = mask_for(&c, &vocab);
    feed_and_assert_allowed(&mut c, &vocab, "\":1}");
    assert!(c.is_complete());
    c.rollback(before_close);
    assert!(!c.is_complete());
    assert_eq!(mask_for(&c, &vocab), before_mask, "rollback restores long key state");
    feed_and_assert_allowed(&mut c, &vocab, "\":2}");
    assert!(c.is_complete());
    c.rollback(start);
    feed_and_assert_allowed(&mut c, &vocab, "k\":3}");
    assert!(c.is_complete(), "rollback to start restores empty key state");
}

#[test]
fn qwen4_rejects_unrepresentable_parameter_names_but_inkling_accepts_them() {
    let vocab = build_vocab(&[]);
    let params = |names: &[&str]| -> Value {
        let mut props = Map::new();
        for &name in names {
            props.insert(name.to_owned(), json!({ "type": "string" }));
        }
        let mut root = Map::new();
        root.insert("type".to_owned(), json!("object"));
        root.insert("properties".to_owned(), Value::Object(props));
        root.insert("required".to_owned(), json!(names));
        root.insert("additionalProperties".to_owned(), json!(false));
        Value::Object(root)
    };
    for name in ["", "a>b", "a\nb", "a\rb"] {
        let tools = vec![ToolSpec { name: "t".to_owned(), parameters: params(&[name]) }];
        let err = ToolChoiceConstraint::new(
            Arc::clone(&vocab),
            ToolDialect::Qwen4,
            &tools,
            &ToolChoiceMode::Named("t".to_owned()),
            ReasoningPreamble::Inactive,
        );
        assert!(
            matches!(err, Err(FsmError::InvalidSchema(_))),
            "Qwen4 must reject unrepresentable parameter name {name:?}"
        );
    }

    let names = ["a>b", "", "a\nb", "a\rb"];
    let tools = vec![ToolSpec { name: "t".to_owned(), parameters: params(&names) }];
    let mut c = ToolChoiceConstraint::new(
        Arc::clone(&vocab),
        ToolDialect::Inkling,
        &tools,
        &ToolChoiceMode::Named("t".to_owned()),
        ReasoningPreamble::Inactive,
    )
    .expect("Inkling represents these parameter names in JSON");
    c.advance(INK_MODEL_ID);
    feed_and_assert_allowed(&mut c, &vocab, "t");
    c.advance(INK_INVOKE_ID);
    feed_and_assert_allowed(
        &mut c,
        &vocab,
        r#"{"name":"t","args":{"a>b":"x","":"y","a\nb":"z","a\rb":"w"}}"#,
    );
    assert_eq!(mask_for(&c, &vocab).1.single_allowed(), Some(INK_END_ID));
    c.advance(INK_END_ID);
    assert!(c.is_complete());
}

#[test]
fn schema_long_string_rollback_and_retained_history_grows_linearly() {
    let vocab = build_vocab(&[]);
    let mut c = JsonSchemaConstraint::new(Arc::clone(&vocab), &json!({}), ReasoningPreamble::Inactive)
        .expect("empty schema compiles");
    let quote = tok_id(&vocab, b"\"");
    let x = tok_id(&vocab, b"x");
    c.advance(quote);
    let inside_mask = mask_for(&c, &vocab);
    let start = c.checkpoint();

    for _ in 0..1024 {
        c.advance(x);
    }
    let small = c.retained_json_history_entries();
    for _ in 0..3072 {
        c.advance(x);
    }
    let large = c.retained_json_history_entries();
    assert!(
        large <= small * 4 + 256,
        "retained JSON history must grow linearly: {small} at 1K -> {large} at 4K"
    );

    let before_close = c.checkpoint();
    let before_mask = mask_for(&c, &vocab);
    c.advance(quote);
    assert!(c.is_complete(), "closed root string accepts EOS");
    c.rollback(before_close);
    assert!(!c.is_complete(), "rollback reopens the string");
    assert_eq!(mask_for(&c, &vocab), before_mask, "mask restored after long rollback");

    c.advance(quote);
    assert!(c.is_complete());
    c.rollback(start);
    assert_eq!(mask_for(&c, &vocab), inside_mask, "rollback to start restores open string");
}

#[test]
fn mtp4_speculative_rollback_matches_fresh_fsm_bit_for_bit() {
    let vocab = build_vocab(&[]);
    let schema = json!({
        "type": "object",
        "properties": { "a": { "type": "integer" }, "b": { "type": "string" } },
        "required": ["a"],
        "additionalProperties": false
    });
    let mut spec = JsonSchemaConstraint::new(Arc::clone(&vocab), &schema, ReasoningPreamble::Inactive)
        .expect("schema ok");
    feed_and_assert_allowed(&mut spec, &vocab, "{\"");
    let cp = spec.checkpoint();

    // Advance 4 speculative tokens, then roll back.
    for byte in b"a\":1" {
        spec.advance(tok_id(&vocab, std::slice::from_ref(byte)));
    }
    spec.rollback(cp);

    // Replay a different valid path and compare bit-for-bit against a fresh FSM.
    let mut fresh = JsonSchemaConstraint::new(Arc::clone(&vocab), &schema, ReasoningPreamble::Inactive)
        .expect("schema ok");
    feed_and_assert_allowed(&mut fresh, &vocab, "{\"");

    for byte in b"b\":\"hi\",\"a\":42}" {
        let (_, m_spec) = mask_for(&spec, &vocab);
        let (_, m_fresh) = mask_for(&fresh, &vocab);
        assert_eq!(m_spec, m_fresh);
        let id = tok_id(&vocab, std::slice::from_ref(byte));
        spec.advance(id);
        fresh.advance(id);
    }
    assert_eq!(mask_for(&spec, &vocab), mask_for(&fresh, &vocab));
}

#[test]
fn sampler_distribution_masked_integrates_with_fsm_constraints() {
    let vocab = build_vocab(&[]);
    let sampler = Sampler::default();
    let mut scratch = SamplerScratch::new(64);
    let json_c = JsonObjectConstraint::new(Arc::clone(&vocab), ReasoningPreamble::Inactive).expect("ok");
    let (_, json_mask) = mask_for(&json_c, &vocab);
    let mut logits = vec![1.0_f32; vocab.vocab_size()];
    let dist = sampler
        .distribution_masked(&mut logits, &json_mask, &mut scratch)
        .expect("non-empty allowed distribution");
    assert!(dist.prob(tok_id(&vocab, b"{")) > 0.0);
    assert_eq!(dist.prob(tok_id(&vocab, b"a")).to_bits(), 0.0_f64.to_bits());
    assert_eq!(dist.prob(EOS_ID).to_bits(), 0.0_f64.to_bits());

    let tool_c = ToolChoiceConstraint::new(
        Arc::clone(&vocab),
        ToolDialect::Qwen4,
        &sample_tools(),
        &ToolChoiceMode::Named("ping".to_owned()),
        ReasoningPreamble::Inactive,
    )
    .expect("ok");
    let (_, tool_mask) = mask_for(&tool_c, &vocab);
    let mut logits = vec![0.0_f32; vocab.vocab_size()];
    let dist = sampler
        .distribution_masked(&mut logits, &tool_mask, &mut scratch)
        .expect("singleton tool_open");
    assert_eq!(dist.prob(TOOL_OPEN_ID).to_bits(), 1.0_f64.to_bits());

    let err = ToolChoiceConstraint::new(
        Arc::clone(&vocab),
        ToolDialect::Qwen4,
        &sample_tools(),
        &ToolChoiceMode::Named("missing".to_owned()),
        ReasoningPreamble::Inactive,
    );
    assert!(matches!(err, Err(FsmError::UnknownTool(_))));
    let err = ToolChoiceConstraint::new(
        Arc::clone(&vocab),
        ToolDialect::Qwen4,
        &[],
        &ToolChoiceMode::Required,
        ReasoningPreamble::Inactive,
    );
    assert!(matches!(err, Err(FsmError::EmptyToolList)));
}
