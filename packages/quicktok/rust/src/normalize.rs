// SPDX-License-Identifier: Apache-2.0

//! Single-owner OpenAI chat request normalizer (D10).
//!
//! Both `quickserve` and the Python golden generator call `qt_normalize_chat_request`
//! before rendering so the template step receives the exact same normalized `messages`,
//! `tools`, `add_generation_prompt`, and `chat_template_kwargs` payload.
//!
//! Normalization rules:
//! - Refuses `continue_final_message: true` and non-null `documents` (`UnsupportedFeature`).
//! - Validates `messages` is a non-empty array of objects, each with a non-empty string `role`.
//! - `content`:
//!   - string -> kept as string
//!   - `null` -> kept as JSON `null` (so Python/Jinja prints `None`, matching reference)
//!   - array -> every element must be `{"type":"text","text":"..."}`, flattened to one string;
//!     any non-`"text"` part (e.g. `image_url`) fails closed with `UnsupportedContentPart`.
//! - `tool_calls`: when `tool_call.function.arguments` (or `tool_call.arguments`) is a JSON
//!   string (OpenAI wire format), parses it into a key-order-preserving JSON object so
//!   templates calling `tool_call.arguments | items` (e.g. Qwen3.5) and `| tojson` (Qwen3)
//!   both receive the exact same mapping.
//! - Strips non-template OpenAI fields (`model`, `temperature`, `max_tokens`, `stream`, etc.).

use serde_json::{Map, Value};

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum NormalizeError {
    InvalidArg(String),
    UnsupportedFeature(String),
    UnsupportedContentPart(String),
}

fn normalize_tool_calls(arr: &[Value]) -> Result<Value, NormalizeError> {
    let mut out_calls = Vec::with_capacity(arr.len());
    for item in arr {
        let obj = item.as_object().ok_or_else(|| {
            NormalizeError::InvalidArg("every element of 'tool_calls' must be an object".into())
        })?;
        let mut copy = Map::with_capacity(obj.len());
        for (k, v) in obj {
            if k == "function" {
                let fobj = v.as_object().ok_or_else(|| {
                    NormalizeError::InvalidArg("'tool_calls[].function' must be an object".into())
                })?;
                let mut fcopy = Map::with_capacity(fobj.len());
                for (fk, fv) in fobj {
                    if fk == "arguments" {
                        fcopy.insert(fk.clone(), normalize_arguments(fv)?);
                    } else {
                        fcopy.insert(fk.clone(), fv.clone());
                    }
                }
                copy.insert(k.clone(), Value::Object(fcopy));
            } else if k == "arguments" {
                copy.insert(k.clone(), normalize_arguments(v)?);
            } else {
                copy.insert(k.clone(), v.clone());
            }
        }
        out_calls.push(Value::Object(copy));
    }
    Ok(Value::Array(out_calls))
}

fn normalize_arguments(v: &Value) -> Result<Value, NormalizeError> {
    match v {
        Value::Object(_) => Ok(v.clone()),
        Value::String(s) => {
            let parsed: Value = serde_json::from_str(s).map_err(|e| {
                NormalizeError::InvalidArg(format!("tool_call 'arguments' string is not valid JSON: {e}"))
            })?;
            if !parsed.is_object() {
                return Err(NormalizeError::InvalidArg(
                    "tool_call 'arguments' JSON must be an object".into(),
                ));
            }
            Ok(parsed)
        }
        _ => Err(NormalizeError::InvalidArg(
            "tool_call 'arguments' must be a JSON string or object".into(),
        )),
    }
}

fn normalize_message(item: &Value) -> Result<Value, NormalizeError> {
    let obj = item.as_object().ok_or_else(|| {
        NormalizeError::InvalidArg("every element of 'messages' must be an object".into())
    })?;
    let role = obj
        .get("role")
        .and_then(Value::as_str)
        .ok_or_else(|| NormalizeError::InvalidArg("every message must include a string 'role'".into()))?;
    if role.is_empty() {
        return Err(NormalizeError::InvalidArg(
            "message 'role' must not be empty".into(),
        ));
    }

    let mut copy = Map::with_capacity(obj.len());
    for (k, v) in obj {
        if k == "content" {
            match v {
                Value::String(_) | Value::Null => {
                    copy.insert(k.clone(), v.clone());
                }
                Value::Array(parts) => {
                    let mut joined = String::new();
                    for part in parts {
                        let po = part.as_object().ok_or_else(|| {
                            NormalizeError::InvalidArg(
                                "message 'content' array parts must be objects".into(),
                            )
                        })?;
                        let ptype = po.get("type").and_then(Value::as_str).ok_or_else(|| {
                            NormalizeError::InvalidArg(
                                "message content part must have a string 'type'".into(),
                            )
                        })?;
                        if ptype != "text" {
                            return Err(NormalizeError::UnsupportedContentPart(format!(
                                "only text content parts are supported (got '{ptype}')"
                            )));
                        }
                        let text = po.get("text").and_then(Value::as_str).ok_or_else(|| {
                            NormalizeError::InvalidArg(
                                "text content part must have a string 'text'".into(),
                            )
                        })?;
                        joined.push_str(text);
                    }
                    copy.insert(k.clone(), Value::String(joined));
                }
                _ => {
                    return Err(NormalizeError::InvalidArg(
                        "message 'content' must be a string, null, or array of text parts".into(),
                    ));
                }
            }
        } else if k == "tool_calls" {
            match v {
                Value::Null => {
                    copy.insert(k.clone(), Value::Null);
                }
                Value::Array(arr) => {
                    copy.insert(k.clone(), normalize_tool_calls(arr)?);
                }
                _ => {
                    return Err(NormalizeError::InvalidArg(
                        "message 'tool_calls' must be an array".into(),
                    ));
                }
            }
        } else {
            copy.insert(k.clone(), v.clone());
        }
    }
    Ok(Value::Object(copy))
}

pub fn normalize_chat_request_json(raw_json: &str) -> Result<String, NormalizeError> {
    let val: Value = serde_json::from_str(raw_json)
        .map_err(|e| NormalizeError::InvalidArg(format!("malformed JSON request: {e}")))?;
    let root = val
        .as_object()
        .ok_or_else(|| NormalizeError::InvalidArg("request body must be a JSON object".into()))?;

    // D4/QS-4: refuse `continue_final_message: true` and non-null `documents`.
    if let Some(cfm) = root.get("continue_final_message") {
        match cfm {
            Value::Null | Value::Bool(false) => {}
            Value::Bool(true) => {
                return Err(NormalizeError::UnsupportedFeature(
                    "'continue_final_message' is not supported".into(),
                ));
            }
            _ => {
                return Err(NormalizeError::InvalidArg(
                    "'continue_final_message' must be a boolean".into(),
                ));
            }
        }
    }
    if let Some(docs) = root.get("documents") {
        if !docs.is_null() {
            return Err(NormalizeError::UnsupportedFeature(
                "'documents' is not supported".into(),
            ));
        }
    }

    let msgs = root
        .get("messages")
        .and_then(Value::as_array)
        .ok_or_else(|| {
            NormalizeError::InvalidArg("'messages' must be a non-empty array".into())
        })?;
    if msgs.is_empty() {
        return Err(NormalizeError::InvalidArg(
            "'messages' must not be empty".into(),
        ));
    }
    let mut norm_msgs = Vec::with_capacity(msgs.len());
    for m in msgs {
        norm_msgs.push(normalize_message(m)?);
    }

    let add_generation_prompt = match root.get("add_generation_prompt") {
        None | Some(Value::Null) => true,
        Some(Value::Bool(b)) => *b,
        Some(_) => {
            return Err(NormalizeError::InvalidArg(
                "'add_generation_prompt' must be a boolean".into(),
            ));
        }
    };

    let mut out = Map::new();
    out.insert("messages".into(), Value::Array(norm_msgs));
    out.insert(
        "add_generation_prompt".into(),
        Value::Bool(add_generation_prompt),
    );

    if let Some(tools) = root.get("tools") {
        match tools {
            Value::Null => {}
            Value::Array(_) => {
                out.insert("tools".into(), tools.clone());
            }
            _ => {
                return Err(NormalizeError::InvalidArg(
                    "'tools' must be an array".into(),
                ));
            }
        }
    }

    if let Some(kwargs) = root.get("chat_template_kwargs") {
        match kwargs {
            Value::Null => {}
            Value::Object(kw_obj) => {
                if let Some(cfm) = kw_obj.get("continue_final_message") {
                    match cfm {
                        Value::Null | Value::Bool(false) => {}
                        Value::Bool(true) => {
                            return Err(NormalizeError::UnsupportedFeature(
                                "'continue_final_message' is not supported".into(),
                            ));
                        }
                        _ => {
                            return Err(NormalizeError::InvalidArg(
                                "'continue_final_message' must be a boolean".into(),
                            ));
                        }
                    }
                }
                if kw_obj.get("documents").is_some_and(|v| !v.is_null()) {
                    return Err(NormalizeError::UnsupportedFeature(
                        "'documents' is not supported".into(),
                    ));
                }
                out.insert("chat_template_kwargs".into(), kwargs.clone());
            }
            _ => {
                return Err(NormalizeError::InvalidArg(
                    "'chat_template_kwargs' must be an object".into(),
                ));
            }
        }
    }

    serde_json::to_string(&Value::Object(out))
        .map_err(|e| NormalizeError::InvalidArg(format!("failed to serialize normalized JSON: {e}")))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn preserves_null_flattens_text_and_parses_tool_args_in_order() {
        let raw = r#"{
            "model": "qwen3",
            "temperature": 0.2,
            "messages": [
                {"role": "user", "content": [{"type": "text", "text": "A"}, {"type": "text", "text": "B"}]},
                {"role": "assistant", "content": null, "tool_calls": [
                    {"function": {"name": "f", "arguments": "{\"z\": 1, \"a\": 2}"}}
                ]}
            ]
        }"#;
        let norm = normalize_chat_request_json(raw).unwrap();
        assert!(!norm.contains("temperature"));
        assert!(norm.contains(r#""content":"AB""#));
        assert!(norm.contains(r#""content":null"#));
        assert!(norm.find(r#""z":1"#).unwrap() < norm.find(r#""a":2"#).unwrap());
    }

    #[test]
    fn refuses_unsupported_features_and_multimodal() {
        assert!(matches!(
            normalize_chat_request_json(
                r#"{"messages":[{"role":"user","content":"hi"}],"continue_final_message":true}"#
            ),
            Err(NormalizeError::UnsupportedFeature(_))
        ));
        assert!(matches!(
            normalize_chat_request_json(
                r#"{"messages":[{"role":"user","content":"hi"}],"chat_template_kwargs":{"continue_final_message":1}}"#
            ),
            Err(NormalizeError::InvalidArg(_))
        ));
        assert!(matches!(
            normalize_chat_request_json(
                r#"{"messages":[{"role":"user","content":"hi"}],"documents":[{"text":"x"}]}"#
            ),
            Err(NormalizeError::UnsupportedFeature(_))
        ));
        assert!(matches!(
            normalize_chat_request_json(
                r#"{"messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":"x"}}]}]}"#
            ),
            Err(NormalizeError::UnsupportedContentPart(_))
        ));
    }
}
