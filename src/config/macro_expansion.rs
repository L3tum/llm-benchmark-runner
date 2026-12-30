//! Minimal YAML preprocessor: variables + named macros with indirect reference.
//!
//! # Why this exists (YAML anchors can't replace it)
//!
//! YAML anchors/aliases are *static* references: `&name` / `*name` always point
//! to the same node. The config needs **indirect reference** — selecting which
//! named block to expand based on a variable:
//!
//! ```yaml
//! variables:
//!   profile: "all_no_docker"
//! macros:
//!   all: [bench_a, bench_b, ...]
//!   all_no_docker: [bench_a, ...]
//! benchmarks:
//!   !macro [{{profile}}, {}]   # ← picks the macro *named* by `profile`
//! ```
//!
//! No YAML syntax can express "use the list whose name equals the value of
//! another key." This module is the minimal preprocessor that provides that
//! one feature (plus `{{var}}` string interpolation and macro arguments).
//!
//! # Syntax
//!
//! | Syntax | Meaning |
//! |--------|---------|
//! | `variables: { key: scalar }` | Define a variable for `{{key}}` interpolation |
//! | `macros: { name: <any YAML> }` | Define a named template |
//! | `!macro [name, {arg: scalar}]` | Expand template `name` with args overriding vars |
//! | `{{var}}` | Interpolate variable `var` into a string |
//!
//! `variables` and `macros` sections are stripped from the output. Unknown
//! custom tags are unwrapped (their inner value is expanded normally).
//! Cycle detection: max 50-deep expansion, repeated name in the current chain
//! is an error.

use anyhow::{Context, Result, bail};
use std::collections::HashMap;
use yaml_serde::Value;

type MetadataTriple = (HashMap<String, String>, HashMap<String, Value>, Value);

/// Expand macros and variables in a YAML config string, returning the clean
/// `Value` tree for typed deserialization.
pub fn expand_config(content: &str) -> Result<Value> {
    expand_config_with_defaults(content, HashMap::new())
}

/// Expand a config with fallback variables for fields that are optional in
/// custom configs. Existing variables always take precedence.
pub fn expand_config_with_defaults(
    content: &str,
    defaults: HashMap<String, String>,
) -> Result<Value> {
    let parsed = yaml_serde::from_str(content).context("Failed to parse YAML")?;
    let (mut variables, macros, config) = extract_metadata(parsed)?;
    for (key, value) in defaults {
        variables.entry(key).or_insert(value);
    }
    expand_value(config, &variables, &macros, &mut Vec::new(), "<root>")
}

// ── metadata extraction ──────────────────────────────────────────────────────

fn extract_metadata(value: Value) -> Result<MetadataTriple> {
    match value {
        Value::Mapping(mut mapping) => {
            let vars_val = mapping.remove(Value::String("variables".into()));
            let macros_val = mapping.remove(Value::String("macros".into()));
            Ok((
                parse_scalars(vars_val, "variable")?,
                parse_macros(macros_val)?,
                if mapping.is_empty() {
                    Value::Null
                } else {
                    Value::Mapping(mapping)
                },
            ))
        }
        other => Ok((HashMap::new(), HashMap::new(), other)),
    }
}

/// Parse an optional mapping of string keys → scalar values into a
/// `HashMap<String, String>`. Used for both `variables` and macro arguments.
fn parse_scalars(value: Option<Value>, kind: &str) -> Result<HashMap<String, String>> {
    let mut map = HashMap::new();
    match value {
        None | Some(Value::Null) => {}
        Some(Value::Mapping(mapping)) => {
            for (k, v) in mapping {
                let key = match k {
                    Value::String(s) => s,
                    other => bail!("{kind} key must be a string, got: {other:?}"),
                };
                let val = scalar_to_string(&v, &key, kind)?;
                map.insert(key, val);
            }
        }
        Some(other) => bail!("{kind} section must be a mapping, got: {other:?}"),
    }
    Ok(map)
}

fn scalar_to_string(v: &Value, key: &str, kind: &str) -> Result<String> {
    match v {
        Value::String(s) => Ok(s.clone()),
        Value::Number(n) => Ok(n.to_string()),
        Value::Bool(b) => Ok(b.to_string()),
        Value::Null => Ok(String::new()),
        other => bail!("{kind} '{key}' value must be a scalar, got: {other:?}"),
    }
}

fn parse_macros(value: Option<Value>) -> Result<HashMap<String, Value>> {
    let mut map = HashMap::new();
    if let Some(Value::Mapping(mapping)) = value {
        for (k, v) in mapping {
            let key = match k {
                Value::String(s) => s,
                other => bail!("Macro name must be a string, got: {other:?}"),
            };
            map.insert(key, v);
        }
    }
    Ok(map)
}

// ── recursive expansion ──────────────────────────────────────────────────────

/// Recursively expand a YAML value: interpolate `{{var}}` in strings and
/// resolve `!macro` tags. `stack` tracks the macro expansion chain for
/// cycle detection.
fn expand_value(
    value: Value,
    vars: &HashMap<String, String>,
    macros: &HashMap<String, Value>,
    stack: &mut Vec<String>,
    path: &str,
) -> Result<Value> {
    match value {
        Value::Tagged(tagged) => {
            let is_macro = format!("{}", tagged.tag).contains("macro");
            if is_macro {
                expand_macro(tagged.as_ref(), vars, macros, stack)
            } else {
                // Unknown custom tag: unwrap and expand the inner value.
                expand_value(tagged.value, vars, macros, stack, path)
            }
        }
        Value::String(s) => Ok(Value::String(interpolate(&s, vars, path)?)),
        Value::Number(n) => Ok(Value::Number(n)),
        Value::Bool(b) => Ok(Value::Bool(b)),
        Value::Null => Ok(Value::Null),
        Value::Sequence(seq) => {
            let mut out = Vec::with_capacity(seq.len());
            for (i, item) in seq.into_iter().enumerate() {
                out.push(expand_value(
                    item,
                    vars,
                    macros,
                    stack,
                    &format!("{path}[{i}]"),
                )?);
            }
            Ok(Value::Sequence(out))
        }
        Value::Mapping(mapping) => {
            let mut out = mapping;
            let expansions: Vec<_> = out
                .iter()
                .map(|(k, v)| {
                    (
                        k.clone(),
                        expand_value(v.clone(), vars, macros, stack, &format!("{path}.<val>")),
                    )
                })
                .collect();
            for (k, v) in expansions {
                out.insert(k, v?);
            }
            Ok(Value::Mapping(out))
        }
    }
}

/// Resolve a `!macro [name, {args}]` tag: interpolate the name (allowing
/// indirect reference via `{{var}}`), look up the template, merge args over
/// global vars, and recursively expand the template.
fn expand_macro(
    tagged: &yaml_serde::value::TaggedValue,
    vars: &HashMap<String, String>,
    macros: &HashMap<String, Value>,
    stack: &mut Vec<String>,
) -> Result<Value> {
    // Extract [name, {args}] from the tagged sequence.
    let (raw_name, args_map) = match &tagged.value {
        Value::Sequence(seq) if !seq.is_empty() => {
            let name = match &seq[0] {
                Value::String(s) => s.clone(),
                other => bail!("Macro name must be a string, got: {other:?}"),
            };
            let args = match seq.len() {
                1 => None,
                _ => Some(match &seq[1] {
                    Value::Mapping(m) => m.clone(),
                    other => bail!("Macro arguments must be a mapping, got: {other:?}"),
                }),
            };
            (name, args)
        }
        other => bail!("Macro tag must be a sequence [name, args], got: {other:?}"),
    };

    // Interpolate the name — this is what enables indirect reference.
    let name = interpolate(&raw_name, vars, "macro name")?;

    // Cycle / depth detection.
    if stack.contains(&name) {
        bail!(
            "Circular macro reference: {} -> {}",
            stack.join(" -> "),
            name
        );
    }
    if stack.len() > 50 {
        bail!("Macro expansion depth exceeded (max 50)");
    }

    let template = macros
        .get(&name)
        .ok_or_else(|| anyhow::anyhow!("Macro '{name}' not found in macros section"))?;

    // Merge macro args over global vars.
    let mut merged = vars.clone();
    if let Some(args) = &args_map {
        for (k, v) in args {
            let key = match k {
                Value::String(s) => s.clone(),
                other => bail!("Macro argument key must be a string, got: {other:?}"),
            };
            let val = scalar_to_string(v, &key, "Macro argument")?;
            merged.insert(key, val);
        }
    }

    stack.push(name.clone());
    let result = expand_value(
        template.clone(),
        &merged,
        macros,
        stack,
        &format!("!macro[{name}]"),
    );
    stack.pop();
    result
}

// ── string interpolation ─────────────────────────────────────────────────────

/// Replace `{{key}}` occurrences in `s` with values from `vars`.
/// A lone `}` inside a variable name is treated as part of the name.
fn interpolate(s: &str, vars: &HashMap<String, String>, path: &str) -> Result<String> {
    let mut out = String::with_capacity(s.len());
    let mut chars = s.chars().peekable();

    while let Some(c) = chars.next() {
        if c == '{' && chars.peek() == Some(&'{') {
            chars.next();
            let mut key = String::new();
            while let Some(&nc) = chars.peek() {
                if nc == '}' {
                    chars.next();
                    if chars.peek() == Some(&'}') {
                        chars.next();
                        break;
                    }
                    key.push('}'); // lone } is part of the key
                    continue;
                }
                key.push(nc);
                chars.next();
            }
            if key.is_empty() {
                bail!("Empty variable in interpolation at {path}");
            }
            out.push_str(
                vars.get(&key)
                    .ok_or_else(|| anyhow::anyhow!("Undefined variable '{key}' at {path}"))?,
            );
        } else {
            out.push(c);
        }
    }

    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn simple_interpolation() {
        let vars = HashMap::from([("name".to_string(), "World".to_string())]);
        assert_eq!(
            interpolate("Hello {{name}}!", &vars, "test").unwrap(),
            "Hello World!"
        );
    }

    #[test]
    fn undefined_variable() {
        let vars = HashMap::new();
        assert!(interpolate("Hello {{nope}}!", &vars, "test").is_err());
    }

    #[test]
    fn non_mapping_variables_are_rejected() {
        let content = "variables: \"profile=quick\"\nmodels: []\n";
        assert!(expand_config_with_defaults(content, HashMap::new()).is_err());
    }

    #[test]
    fn multiple_interpolations() {
        let vars = HashMap::from([
            ("a".to_string(), "X".to_string()),
            ("b".to_string(), "Y".to_string()),
        ]);
        assert_eq!(interpolate("{{a}}+{{b}}", &vars, "t").unwrap(), "X+Y");
    }

    #[test]
    fn no_braces_passthrough() {
        let vars = HashMap::new();
        assert_eq!(interpolate("plain text", &vars, "t").unwrap(), "plain text");
    }

    #[test]
    fn stray_brace_in_variable_name() {
        let vars = HashMap::from([("na}me".to_string(), "World".to_string())]);
        assert_eq!(
            interpolate("Hello {{na}me}}!", &vars, "test").unwrap(),
            "Hello World!"
        );
    }

    #[test]
    fn macro_expansion_with_args() {
        let content = r#"
macros:
  greet:
    msg: "Hello {{name}}!"
hello:
  !macro [greet, {name: World}]
"#;
        let result = expand_config(content).unwrap();
        let msg = &result["hello"]["msg"];
        assert_eq!(msg, &Value::String("Hello World!".into()));
    }

    #[test]
    fn indirect_reference() {
        // The key feature: a variable selects which macro to expand.
        // NOTE: the template string must be quoted so YAML does not parse
        // `{{var}}` as a flow mapping.
        let content = r#"
variables:
  profile: "beta"
macros:
  alpha: [a1, a2]
  beta: [b1, b2]
list:
  !macro ["{{profile}}", {}]
"#;
        let result = expand_config(content).unwrap();
        let list = &result["list"];
        assert_eq!(
            list,
            &Value::Sequence(vec![Value::String("b1".into()), Value::String("b2".into()),])
        );
    }

    #[test]
    fn variables_and_macro() {
        let content = r#"
variables:
  greeting: "Hello"
macros:
  greet:
    msg: "{{greeting}} {{name}}!"
hello:
  !macro [greet, {name: World}]
"#;
        let result = expand_config(content).unwrap();
        let msg = &result["hello"]["msg"];
        assert_eq!(msg, &Value::String("Hello World!".into()));
    }

    #[test]
    fn nested_macro() {
        let content = r#"
macros:
  outer:
    msg: !macro [inner, {name: World}]
    extra: "field"
  inner:
    msg: "Hello {{name}}!"
result:
  !macro [outer, {}]
"#;
        let result = expand_config(content).unwrap();
        let r = &result["result"];
        // `inner` is a mapping template, so `!macro [inner, ..]` yields a
        // nested mapping: result.msg == { msg: "Hello World!" }.
        let mut expected = yaml_serde::Mapping::new();
        expected.insert("msg".into(), Value::String("Hello World!".into()));
        assert_eq!(r["msg"], Value::Mapping(expected));
        assert_eq!(r["extra"], Value::String("field".into()));
    }

    #[test]
    fn circular_macro_detected() {
        let content = r"
macros:
  a: !macro [b, {}]
  b: !macro [a, {}]
result:
  !macro [a, {}]
";
        assert!(expand_config(content).is_err());
    }

    #[test]
    fn missing_macro_errors() {
        let content = r"
macros:
  a: [1]
result:
  !macro [nonexistent, {}]
";
        let err = expand_config(content).unwrap_err();
        assert!(err.to_string().contains("not found"));
    }

    #[test]
    fn variables_stripped_from_output() {
        let content = r#"
variables:
  x: "1"
macros:
  lst: ["{{x}}"]
out:
  !macro [lst, {}]
"#;
        let result = expand_config(content).unwrap();
        if let Value::Mapping(ref m) = result {
            assert!(!m.contains_key(Value::String("variables".into())));
            assert!(!m.contains_key(Value::String("macros".into())));
            assert!(m.contains_key(Value::String("out".into())));
        } else {
            panic!("expected mapping");
        }
    }
}
