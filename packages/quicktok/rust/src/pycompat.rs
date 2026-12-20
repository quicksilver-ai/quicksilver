// SPDX-License-Identifier: Apache-2.0

//! Python-compatible formatting shims for `minijinja` targeting HuggingFace `transformers`'
//! Jinja2 environment (parity verified by PR 3's golden suite against `transformers`):
//! - Python `repr(float)` / `str(float)` (e.g. `1.0`, `1e+16`, `1e-05`, `nan`, `inf`, `-inf`)
//! - Python `str()` / `repr()` for `None`, `True`/`False`, single-quoted dicts/lists
//! - Python-compatible `json.dumps` for the `tojson` filter (`ensure_ascii`, `indent`,
//!   `separators`, `sort_keys`, key-order preservation, refusing `Undefined`)

use std::fmt::Write as _;

use minijinja::value::{Kwargs, Value, ValueKind};
use minijinja::{Error, ErrorKind, Output};

/// Format an `f64` identically to CPython `repr(float)` (and `json.dumps` when `json_mode=true`).
pub fn format_py_float(v: f64, json_mode: bool) -> String {
    if v.is_nan() {
        return if json_mode { "NaN" } else { "nan" }.to_string();
    }
    if v.is_infinite() {
        return if v.is_sign_negative() {
            if json_mode { "-Infinity" } else { "-inf" }
        } else if json_mode {
            "Infinity"
        } else {
            "inf"
        }
        .to_string();
    }
    if v == 0.0 {
        return if v.is_sign_negative() { "-0.0" } else { "0.0" }.to_string();
    }

    let neg = v.is_sign_negative();
    let abs = v.abs();

    // CPython uses scientific notation when |v| >= 1e16 or |v| < 1e-4, with at least
    // 2 exponent digits and explicit sign (`e+16`, `e-05`).
    if !(1e-4..1e16).contains(&abs) {
        let s = format!("{abs:e}");
        if let Some((mantissa, exp_str)) = s.split_once('e') {
            let exp: i32 = exp_str.parse().unwrap_or(0);
            let sign = if exp < 0 { '-' } else { '+' };
            let exp_abs = exp.unsigned_abs();
            let prefix = if neg { "-" } else { "" };
            return format!("{prefix}{mantissa}e{sign}{exp_abs:02}");
        }
    }

    // Standard shortest decimal representation (Rust Display uses Ryū/Dragonbox shortest repr).
    let mut s = format!("{abs}");
    if !s.contains('.') {
        s.push_str(".0");
    }
    if neg {
        format!("-{s}")
    } else {
        s
    }
}

fn write_py_single_quoted_str(out: &mut String, s: &str) {
    // Python repr(str) uses single quotes unless the string contains '\'' and no '"'.
    let use_double = s.contains('\'') && !s.contains('"');
    let quote = if use_double { '"' } else { '\'' };
    out.push(quote);
    for ch in s.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if c == quote => {
                out.push('\\');
                out.push(c);
            }
            c if (c as u32) < 0x20 || ((c as u32) >= 0x7f && (c as u32) <= 0xa0) => {
                let _ = write!(out, "\\x{:02x}", c as u32);
            }
            '\u{2028}' => out.push_str("\\u2028"),
            '\u{2029}' => out.push_str("\\u2029"),
            c => out.push(c),
        }
    }
    out.push(quote);
}

fn format_py_repr(val: &Value, out: &mut String) {
    match val.kind() {
        ValueKind::Undefined | ValueKind::None => out.push_str("None"),
        ValueKind::Bool => out.push_str(if val.is_true() { "True" } else { "False" }),
        ValueKind::Number => {
            if is_float_value(val) {
                if let Ok(f) = f64::try_from(val.clone()) {
                    out.push_str(&format_py_float(f, false));
                    return;
                }
            }
            if let Ok(i) = i128::try_from(val.clone()) {
                let _ = write!(out, "{i}");
            } else if let Ok(f) = f64::try_from(val.clone()) {
                out.push_str(&format_py_float(f, false));
            } else {
                let _ = write!(out, "{val}");
            }
        }
        ValueKind::String => {
            if let Some(s) = val.as_str() {
                write_py_single_quoted_str(out, s);
            }
        }
        ValueKind::Seq => {
            out.push('[');
            if let Ok(iter) = val.try_iter() {
                for (i, item) in iter.enumerate() {
                    if i > 0 {
                        out.push_str(", ");
                    }
                    format_py_repr(&item, out);
                }
            }
            out.push(']');
        }
        ValueKind::Map => {
            out.push('{');
            if let Ok(iter) = val.try_iter() {
                for (i, k) in iter.enumerate() {
                    if i > 0 {
                        out.push_str(", ");
                    }
                    format_py_repr(&k, out);
                    out.push_str(": ");
                    let v = val.get_item(&k).unwrap_or(Value::UNDEFINED);
                    format_py_repr(&v, out);
                }
            }
            out.push('}');
        }
        _ => {
            let _ = write!(out, "{val}");
        }
    }
}

/// Format a `minijinja::Value` identically to Python `str(val)` inside Jinja2 output.
pub fn format_py_str(val: &Value) -> String {
    match val.kind() {
        ValueKind::Undefined => String::new(),
        ValueKind::None => "None".to_string(),
        ValueKind::Bool => if val.is_true() { "True" } else { "False" }.to_string(),
        ValueKind::String => val.as_str().unwrap_or("").to_string(),
        ValueKind::Number => {
            // Distinguish integer vs float faithfully.
            if let Ok(f) = f64::try_from(val.clone()) {
                // `i128::try_from` succeeds for exact integers; check whether the Value is float.
                if is_float_value(val) {
                    return format_py_float(f, false);
                }
            }
            format!("{val}")
        }
        ValueKind::Seq | ValueKind::Map => {
            let mut s = String::new();
            format_py_repr(val, &mut s);
            s
        }
        _ => format!("{val}"),
    }
}

fn is_float_value(val: &Value) -> bool {
    val.kind() == ValueKind::Number && !val.is_integer()
}

/// Custom `minijinja` output formatter implementing Python `str()` semantics.
pub fn py_env_formatter(
    out: &mut Output,
    _state: &minijinja::State,
    value: &Value,
) -> Result<(), Error> {
    if value.is_undefined() {
        return Ok(());
    }
    let formatted = format_py_str(value);
    out.write_str(&formatted).map_err(Error::from)
}

/// Python-exact `| string` filter matching Jinja2's `str(val)`.
pub fn py_string_filter(val: Value) -> String {
    format_py_str(&val)
}

fn write_json_escaped_str(out: &mut String, s: &str, ensure_ascii: bool) {
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\x08' => out.push_str("\\b"),
            '\x0c' => out.push_str("\\f"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c if ensure_ascii && (c as u32) >= 0x7f => {
                let code = c as u32;
                if code <= 0xffff {
                    let _ = write!(out, "\\u{code:04x}");
                } else {
                    let mut buf = [0u16; 2];
                    for unit in c.encode_utf16(&mut buf) {
                        let _ = write!(out, "\\u{unit:04x}");
                    }
                }
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

struct PyJsonOpts<'a> {
    ensure_ascii: bool,
    indent: Option<usize>,
    item_sep: &'a str,
    key_sep: &'a str,
    sort_keys: bool,
}

fn write_py_json_value(
    val: &Value,
    out: &mut String,
    opts: &PyJsonOpts<'_>,
    depth: usize,
) -> Result<(), Error> {
    match val.kind() {
        ValueKind::Undefined => {
            return Err(Error::new(
                ErrorKind::InvalidOperation,
                "Object of type Undefined is not JSON serializable",
            ));
        }
        ValueKind::None => out.push_str("null"),
        ValueKind::Bool => out.push_str(if val.is_true() { "true" } else { "false" }),
        ValueKind::Number => {
            if is_float_value(val) {
                let f = f64::try_from(val.clone()).map_err(|_| {
                    Error::new(ErrorKind::InvalidOperation, "tojson: invalid float")
                })?;
                out.push_str(&format_py_float(f, true));
            } else if let Ok(i) = i128::try_from(val.clone()) {
                let _ = write!(out, "{i}");
            } else {
                let _ = write!(out, "{val}");
            }
        }
        ValueKind::String => {
            write_json_escaped_str(out, val.as_str().unwrap_or(""), opts.ensure_ascii);
        }
        ValueKind::Seq => {
            let items: Vec<Value> = val
                .try_iter()
                .map_err(|e| Error::new(ErrorKind::InvalidOperation, e.to_string()))?
                .collect();
            if items.is_empty() {
                out.push_str("[]");
                return Ok(());
            }
            out.push('[');
            let next_depth = depth + 1;
            for (i, item) in items.iter().enumerate() {
                if i > 0 {
                    out.push_str(opts.item_sep);
                }
                if let Some(ind) = opts.indent {
                    out.push('\n');
                    for _ in 0..(ind * next_depth) {
                        out.push(' ');
                    }
                }
                write_py_json_value(item, out, opts, next_depth)?;
            }
            if let Some(ind) = opts.indent {
                out.push('\n');
                for _ in 0..(ind * depth) {
                    out.push(' ');
                }
            }
            out.push(']');
        }
        ValueKind::Map => {
            let mut entries: Vec<(String, Value)> = Vec::new();
            let iter = val
                .try_iter()
                .map_err(|e| Error::new(ErrorKind::InvalidOperation, e.to_string()))?;
            for k in iter {
                let key_str = match k.kind() {
                    ValueKind::Bool => {
                        if k.is_true() {
                            "true".to_string()
                        } else {
                            "false".to_string()
                        }
                    }
                    ValueKind::None => "null".to_string(),
                    _ => format_py_str(&k),
                };
                let v = val.get_item(&k).unwrap_or(Value::UNDEFINED);
                entries.push((key_str, v));
            }
            if opts.sort_keys {
                entries.sort_by(|a, b| a.0.cmp(&b.0));
            }
            if entries.is_empty() {
                out.push_str("{}");
                return Ok(());
            }
            out.push('{');
            let next_depth = depth + 1;
            for (i, (k, v)) in entries.iter().enumerate() {
                if i > 0 {
                    out.push_str(opts.item_sep);
                }
                if let Some(ind) = opts.indent {
                    out.push('\n');
                    for _ in 0..(ind * next_depth) {
                        out.push(' ');
                    }
                }
                write_json_escaped_str(out, k, opts.ensure_ascii);
                out.push_str(opts.key_sep);
                write_py_json_value(v, out, opts, next_depth)?;
            }
            if let Some(ind) = opts.indent {
                out.push('\n');
                for _ in 0..(ind * depth) {
                    out.push(' ');
                }
            }
            out.push('}');
        }
        _ => {
            return Err(Error::new(
                ErrorKind::InvalidOperation,
                format!("tojson: unsupported value kind {:?}", val.kind()),
            ));
        }
    }
    Ok(())
}

/// Python `transformers` `tojson` filter:
/// `tojson(x, ensure_ascii=False, indent=None, separators=None, sort_keys=False)`
pub fn py_tojson_filter(val: Value, kwargs: Kwargs) -> Result<String, Error> {
    let ensure_ascii: bool = kwargs.get::<Option<bool>>("ensure_ascii")?.unwrap_or(false);
    let indent_val: Option<Value> = kwargs.get("indent")?;
    let indent: Option<usize> = match indent_val {
        None => None,
        Some(v) if v.is_none() || v.is_undefined() => None,
        Some(v) => {
            let n = i64::try_from(v).map_err(|_| {
                Error::new(ErrorKind::InvalidOperation, "tojson: indent must be an integer")
            })?;
            Some(if n < 0 { 0 } else { n as usize })
        }
    };
    let sort_keys: bool = kwargs.get::<Option<bool>>("sort_keys")?.unwrap_or(false);
    let sep_val: Option<Value> = kwargs.get("separators")?;
    let (item_sep, key_sep): (String, String) = match sep_val {
        None => default_separators(indent),
        Some(v) if v.is_none() || v.is_undefined() => default_separators(indent),
        Some(v) => {
            let parts: Vec<Value> = v
                .try_iter()
                .map_err(|_| {
                    Error::new(
                        ErrorKind::InvalidOperation,
                        "tojson: separators must be a 2-element sequence",
                    )
                })?
                .collect();
            if parts.len() != 2 {
                return Err(Error::new(
                    ErrorKind::InvalidOperation,
                    "tojson: separators must have length 2",
                ));
            }
            (
                parts[0]
                    .as_str()
                    .ok_or_else(|| {
                        Error::new(ErrorKind::InvalidOperation, "tojson: separator must be string")
                    })?
                    .to_string(),
                parts[1]
                    .as_str()
                    .ok_or_else(|| {
                        Error::new(ErrorKind::InvalidOperation, "tojson: separator must be string")
                    })?
                    .to_string(),
            )
        }
    };
    kwargs.assert_all_used()?;

    let opts = PyJsonOpts {
        ensure_ascii,
        indent,
        item_sep: &item_sep,
        key_sep: &key_sep,
        sort_keys,
    };
    let mut out = String::new();
    write_py_json_value(&val, &mut out, &opts, 0)?;
    Ok(out)
}

fn default_separators(indent: Option<usize>) -> (String, String) {
    if indent.is_some() {
        (",".to_string(), ": ".to_string())
    } else {
        (", ".to_string(), ": ".to_string())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use minijinja::Environment;

    fn render_expr(expr: &str, ctx_json: &str) -> String {
        let mut env = Environment::new();
        env.set_formatter(py_env_formatter);
        env.add_filter("tojson", py_tojson_filter);
        env.add_filter("string", py_string_filter);
        env.add_template("t", expr).unwrap();
        let val: serde_json::Value = serde_json::from_str(ctx_json).unwrap();
        env.get_template("t")
            .unwrap()
            .render(Value::from_serialize(val))
            .unwrap()
    }

    #[test]
    fn python_float_and_none_str_parity() {
        assert_eq!(render_expr("{{ x }}", r#"{"x": null}"#), "None");
        assert_eq!(render_expr("{{ x }}", r#"{"x": true}"#), "True");
        assert_eq!(render_expr("{{ x }}", r#"{"x": false}"#), "False");
        assert_eq!(render_expr("{{ x }}", r#"{"x": 1.0}"#), "1.0");
        assert_eq!(render_expr("{{ x }}", r#"{"x": 1e16}"#), "1e+16");
        assert_eq!(render_expr("{{ x }}", r#"{"x": 1e-5}"#), "1e-05");
        assert_eq!(format_py_float(f64::NAN, false), "nan");
        assert_eq!(format_py_float(f64::INFINITY, false), "inf");
        assert_eq!(format_py_float(f64::NAN, true), "NaN");
        assert_eq!(format_py_float(f64::NEG_INFINITY, true), "-Infinity");
    }

    #[test]
    fn tojson_preserves_order_and_utf8() {
        let out = render_expr(
            "{{ obj | tojson }}",
            r#"{"obj": {"z": 1.0, "a": "日本語", "big": 1e16, "small": 1e-5}}"#,
        );
        assert_eq!(
            out,
            r#"{"z": 1.0, "a": "日本語", "big": 1e+16, "small": 1e-05}"#
        );
        let ascii = render_expr(
            "{{ obj | tojson(ensure_ascii=true) }}",
            r#"{"obj": {"a": "😀\u007f"}}"#,
        );
        assert_eq!(ascii, r#"{"a": "\ud83d\ude00\u007f"}"#);

        let mut env = Environment::new();
        env.set_formatter(py_env_formatter);
        env.add_filter("tojson", py_tojson_filter);
        env.add_template("u", "{{ missing_var | tojson }}").unwrap();
        assert!(env.get_template("u").unwrap().render(Value::UNDEFINED).is_err());

        // Non-printable repr escapes (C1 controls, NBSP, line/paragraph separators).
        let mut repr_out = String::new();
        write_py_single_quoted_str(&mut repr_out, "\u{007f}\u{0085}\u{00a0}\u{2028}");
        assert_eq!(repr_out, r"'\x7f\x85\xa0\u2028'");

        // Boolean map keys serialize as lowercase JSON "true"/"false" in tojson.
        let mut m = std::collections::BTreeMap::new();
        m.insert(Value::from(true), Value::from(1));
        env.add_template("bk", "{{ m | tojson }}").unwrap();
        assert_eq!(
            env.get_template("bk")
                .unwrap()
                .render(minijinja::context!(m => Value::from(m)))
                .unwrap(),
            r#"{"true": 1}"#
        );
    }
}
