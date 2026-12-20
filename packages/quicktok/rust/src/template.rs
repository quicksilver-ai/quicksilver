// SPDX-License-Identifier: Apache-2.0

//! Compiled `minijinja` chat template renderer with D4 SHA-256 candidate allowlist enforcement,
//! Python-compatible formatting shims, special-token globals, mandatory D10 normalization, and
//! injectable clock for `strftime_now`.

use std::cell::Cell;

use chrono::{DateTime, Utc};
use minijinja::value::Value as MjValue;
use minijinja::{Environment, Error, ErrorKind};
use serde_json::{Map, Value as JsonValue};

use crate::allowlist;
use crate::normalize::{self, NormalizeError};
use crate::pycompat;

thread_local! {
    /// Optional fixed Unix timestamp (seconds) bound during a single `render` call so
    /// `strftime_now(fmt)` is deterministic for golden vectors and live UTC in production.
    static RENDER_NOW_UNIX: Cell<Option<i64>> = const { Cell::new(None) };
}

#[derive(Debug)]
pub enum TemplateOpenError {
    NotAllowlisted(String),
    UnsupportedConstruct(String),
    InvalidConfig(String),
    CompileFailed(String),
}

#[derive(Debug)]
pub enum RenderError {
    Normalize(NormalizeError),
    Template(String),
}

pub struct QtTemplate {
    env: Environment<'static>,
    special_tokens: Map<String, JsonValue>,
}

fn has_generation_block(tpl: &str) -> bool {
    // Reject Jinja `{% generation %}` / `{%- generation %}` tags (unsupported by minijinja; D4).
    let bytes = tpl.as_bytes();
    let mut i = 0;
    while i + 2 < bytes.len() {
        if bytes[i] == b'{' && bytes[i + 1] == b'%' {
            let mut j = i + 2;
            if j < bytes.len() && (bytes[j] == b'-' || bytes[j] == b'+') {
                j += 1;
            }
            while j < bytes.len() && bytes[j].is_ascii_whitespace() {
                j += 1;
            }
            let rest = &tpl[j..];
            if rest.starts_with("generation") {
                let after = rest.as_bytes().get("generation".len()).copied().unwrap_or(b' ');
                if after.is_ascii_whitespace() || after == b'%' || after == b'-' || after == b'+' {
                    return true;
                }
            }
        }
        i += 1;
    }
    false
}

fn fn_raise_exception(msg: String) -> Result<String, Error> {
    Err(Error::new(ErrorKind::InvalidOperation, msg))
}

fn fn_strftime_now(fmt: String) -> Result<String, Error> {
    use std::fmt::Write as _;

    let dt: DateTime<Utc> = RENDER_NOW_UNIX.with(|cell| match cell.get() {
        Some(secs) => DateTime::<Utc>::from_timestamp(secs, 0)
            .ok_or_else(|| Error::new(ErrorKind::InvalidOperation, "invalid unix timestamp")),
        None => Ok(Utc::now()),
    })?;
    let mut out = String::new();
    write!(&mut out, "{}", dt.format(&fmt))
        .map_err(|_| Error::new(ErrorKind::InvalidOperation, "invalid strftime format"))?;
    Ok(out)
}

/// Extract HF special-token strings (`bos_token`, `eos_token`, `pad_token`, `unk_token`, etc.)
/// from a JSON object (supporting both plain strings and HF AddedToken objects `{"content": ...}`).
/// Null and empty string entries are omitted (matching HF `transformers`' `special_tokens_map`,
/// so templates observe `Undefined` rather than `None`).
fn parse_special_tokens(special_json: Option<&str>) -> Result<Map<String, JsonValue>, TemplateOpenError> {
    let Some(raw) = special_json else {
        return Ok(Map::new());
    };
    if raw.trim().is_empty() {
        return Ok(Map::new());
    }
    let val: JsonValue = serde_json::from_str(raw)
        .map_err(|e| TemplateOpenError::InvalidConfig(format!("invalid special_tokens_json: {e}")))?;
    let obj = val.as_object().ok_or_else(|| {
        TemplateOpenError::InvalidConfig("special_tokens_json must be a JSON object".into())
    })?;
    let mut out = Map::new();
    for (k, v) in obj {
        match v {
            JsonValue::String(s) if !s.is_empty() => {
                out.insert(k.clone(), JsonValue::String(s.clone()));
            }
            JsonValue::Object(inner) => {
                if let Some(JsonValue::String(content)) = inner.get("content") {
                    if !content.is_empty() {
                        out.insert(k.clone(), JsonValue::String(content.clone()));
                    }
                }
            }
            JsonValue::Array(arr) if !arr.is_empty() => {
                out.insert(k.clone(), JsonValue::Array(arr.clone()));
            }
            _ => {}
        }
    }
    Ok(out)
}

impl QtTemplate {
    pub fn open(
        template_str: &str,
        special_tokens_json: Option<&str>,
    ) -> Result<Self, TemplateOpenError> {
        if has_generation_block(template_str) {
            return Err(TemplateOpenError::UnsupportedConstruct(
                "template uses unsupported {% generation %} block".into(),
            ));
        }

        let sha_hex = allowlist::sha256_hex(template_str.as_bytes());
        if !allowlist::is_allowlisted(&sha_hex) {
            let hex_str = std::str::from_utf8(&sha_hex).unwrap_or("");
            return Err(TemplateOpenError::NotAllowlisted(format!(
                "chat template sha256 {hex_str} is not on the allowlist"
            )));
        }

        let special_tokens = parse_special_tokens(special_tokens_json)?;

        let mut env = Environment::new();
        env.set_trim_blocks(true);
        env.set_lstrip_blocks(true);
        env.set_formatter(pycompat::py_env_formatter);
        env.set_unknown_method_callback(minijinja_contrib::pycompat::unknown_method_callback);
        env.add_filter("tojson", pycompat::py_tojson_filter);
        env.add_filter("string", pycompat::py_string_filter);
        env.add_function("raise_exception", fn_raise_exception);
        env.add_function("strftime_now", fn_strftime_now);

        env.add_template_owned("chat".to_string(), template_str.to_string())
            .map_err(|e| TemplateOpenError::CompileFailed(format!("template compile error: {e}")))?;

        Ok(Self {
            env,
            special_tokens,
        })
    }

    pub fn render(&self, raw_or_normalized_json: &str, now_unix: Option<i64>) -> Result<String, RenderError> {
        // Always enforce D10 normalization before rendering so callers cannot bypass
        // request-layer refusals (`continue_final_message`, `documents`, non-text parts,
        // malformed JSON). `normalize_chat_request_json` is idempotent on its own output.
        let normalized_json = normalize::normalize_chat_request_json(raw_or_normalized_json)
            .map_err(RenderError::Normalize)?;
        let req_val: JsonValue = serde_json::from_str(&normalized_json)
            .map_err(|e| RenderError::Normalize(NormalizeError::InvalidArg(format!("invalid render input JSON: {e}"))))?;
        let req_obj = req_val.as_object().ok_or_else(|| {
            RenderError::Normalize(NormalizeError::InvalidArg(
                "render input must be a JSON object".to_string(),
            ))
        })?;

        // Build template context: special token globals -> HF defaults (`tools=None`,
        // `documents=None`) -> chat_template_kwargs -> top-level fields (`messages`,
        // `add_generation_prompt`, `tools`).
        let mut ctx = Map::new();
        for (k, v) in &self.special_tokens {
            ctx.insert(k.clone(), v.clone());
        }
        ctx.insert("tools".to_string(), JsonValue::Null);
        ctx.insert("documents".to_string(), JsonValue::Null);
        if let Some(JsonValue::Object(kwargs)) = req_obj.get("chat_template_kwargs") {
            for (k, v) in kwargs {
                ctx.insert(k.clone(), v.clone());
            }
        }
        for key in ["messages", "add_generation_prompt", "tools"] {
            if let Some(v) = req_obj.get(key) {
                ctx.insert(key.to_string(), v.clone());
            }
        }

        let mj_ctx = MjValue::from_serialize(JsonValue::Object(ctx));
        let tpl = self
            .env
            .get_template("chat")
            .map_err(|e| RenderError::Template(format!("template lookup error: {e}")))?;

        struct ClockGuard;
        impl Drop for ClockGuard {
            fn drop(&mut self) {
                RENDER_NOW_UNIX.with(|cell| cell.set(None));
            }
        }
        RENDER_NOW_UNIX.with(|cell| cell.set(now_unix));
        let _guard = ClockGuard;

        tpl.render(mj_ctx).map_err(|e| RenderError::Template(format!("{e}")))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn detects_generation_block() {
        assert!(has_generation_block("{% generation %}hi{% endgeneration %}"));
        assert!(has_generation_block("{%- generation -%}hi{%- endgeneration -%}"));
        assert!(!has_generation_block("{{ generation_prompt }}"));
    }

    #[test]
    fn strftime_now_injectable_clock_and_invalid_fmt_error() {
        RENDER_NOW_UNIX.with(|c| c.set(Some(1_700_000_000)));
        let formatted = fn_strftime_now("%Y-%m-%d".into()).unwrap();
        assert_eq!(formatted, "2023-11-14");
        assert!(fn_strftime_now("%Q".into()).is_err());
        RENDER_NOW_UNIX.with(|c| c.set(Some(i64::MAX)));
        assert!(fn_strftime_now("%Y".into()).is_err());
        RENDER_NOW_UNIX.with(|c| c.set(None));
    }

    #[test]
    fn raise_exception_returns_template_error() {
        assert!(fn_raise_exception("bad roles".into()).is_err());
    }

    #[test]
    fn null_and_empty_special_tokens_are_omitted() {
        let map = parse_special_tokens(Some(
            r#"{"pad_token": null, "eos_token": "", "unk_token": {"content": ""}, "bos_token": "<s>"}"#,
        ))
        .unwrap();
        assert!(!map.contains_key("pad_token"));
        assert!(!map.contains_key("eos_token"));
        assert!(!map.contains_key("unk_token"));
        assert_eq!(map.get("bos_token").and_then(|v| v.as_str()), Some("<s>"));
    }
}
