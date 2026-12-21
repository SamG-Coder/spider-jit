//! Finished pulses to JSON records in the shapes training tools read.

use crate::ast::Role;
use crate::ir::{Elem, Module, ToolSpec, Ty};
use crate::runtime::{show, txt, Ctx, Msg};

pub fn push_json_str(out: &mut String, s: &str) {
    out.push('"');
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
}

pub fn json_str(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    push_json_str(&mut out, s);
    out
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Format {
    /// {"messages": [...]}
    Chat,
    /// {"prompt": "...", "completion": "..."}
    Completion,
    /// {"prompt": [...], "chosen": [...], "rejected": [...]}
    Preference,
}

/// The `tools` list as JSON schema, the same for every record of a program.
pub fn tools_json(tools: &[ToolSpec]) -> String {
    let kind = |e: Elem| match e {
        Elem::Int | Elem::Row(_) => "integer",
        Elem::Real => "number",
        Elem::Bool => "boolean",
        Elem::Text => "string",
    };
    let mut out = String::from("[");
    for (i, t) in tools.iter().enumerate() {
        if i > 0 {
            out.push_str(", ");
        }
        out += &format!("{{\"type\": \"function\", \"function\": {{\"name\": {}", json_str(&t.name));
        if let Some(d) = &t.about {
            out += &format!(", \"description\": {}", json_str(d));
        }
        let props: Vec<String> = t
            .params
            .iter()
            .map(|(n, ty)| match ty {
                Ty::List(e) => format!("{}: {{\"type\": \"array\", \"items\": {{\"type\": \"{}\"}}}}", json_str(n), kind(*e)),
                t => format!("{}: {{\"type\": \"{}\"}}", json_str(n), kind(t.elem().unwrap())),
            })
            .collect();
        let names: Vec<String> = t.params.iter().map(|p| json_str(&p.0)).collect();
        out += &format!(
            ", \"parameters\": {{\"type\": \"object\", \"properties\": {{{}}}, \"required\": [{}]}}}}}}",
            props.join(", "),
            names.join(", ")
        );
    }
    out.push(']');
    out
}

fn message(role: &str, text: &str) -> String {
    format!("{{\"role\": \"{}\", \"content\": {}}}", role, json_str(text))
}

/// Every message of the pulse. Neighbouring tool calls join into one assistant turn, and
/// results answer the calls in the order they were made.
unsafe fn messages(ctx: &Ctx, m: &Module) -> Result<Vec<String>, String> {
    let mut out: Vec<String> = vec![];
    let mut calls: Vec<String> = vec![];
    let mut waiting = std::collections::VecDeque::new();
    let mut made = 0;
    let flush = |calls: &mut Vec<String>, out: &mut Vec<String>| {
        if !calls.is_empty() {
            out.push(format!("{{\"role\": \"assistant\", \"content\": null, \"tool_calls\": [{}]}}", calls.join(", ")));
            calls.clear();
        }
    };
    for msg in &ctx.msgs {
        match msg {
            Msg::Call(t, args) => {
                calls.push(format!(
                    "{{\"id\": \"call_{}\", \"type\": \"function\", \"function\": {{\"name\": {}, \"arguments\": {}}}}}",
                    made,
                    json_str(&m.tools[*t].name),
                    json_str(args)
                ));
                waiting.push_back(made);
                made += 1;
            }
            Msg::Say(role, t) => {
                flush(&mut calls, &mut out);
                let t = txt(*t);
                match role {
                    Role::System => out.push(message("system", t)),
                    Role::User => out.push(message("user", t)),
                    Role::Assistant => out.push(message("assistant", t)),
                    Role::Rejected => {}
                    Role::Result => match waiting.pop_front() {
                        Some(id) => out.push(format!(
                            "{{\"role\": \"tool\", \"tool_call_id\": \"call_{}\", \"content\": {}}}",
                            id,
                            json_str(t)
                        )),
                        None => return Err("a `result` has no `call` before it to answer".into()),
                    },
                }
            }
        }
    }
    flush(&mut calls, &mut out);
    Ok(out)
}

/// The part of a record that carries the data, without its id and tags.
///
/// # Safety
/// `ctx` must hold a pulse that just finished without a trap, before the next reset.
pub unsafe fn body(ctx: &Ctx, m: &Module, format: Format, tools: &str) -> Result<String, String> {
    if ctx.msgs.is_empty() {
        return Err("a pulse finished without writing any message".into());
    }
    let last_answer = match ctx.msgs.last() {
        Some(Msg::Say(Role::Assistant, t)) => Some(txt(*t)),
        _ => None,
    };
    match format {
        Format::Chat => {
            let all = messages(ctx, m)?;
            let mut s = format!("\"messages\": [{}]", all.join(", "));
            if !m.tools.is_empty() {
                s += &format!(", \"tools\": {}", tools);
            }
            Ok(s)
        }
        Format::Preference => {
            let (Some(good), Some(bad)) = (last_answer, ctx.rejected) else {
                return Err("preference data needs a final `assistant` message and a `rejected` one on every path".into());
            };
            let bad = txt(bad);
            if good == bad {
                return Err("the `rejected` answer is identical to the `assistant` answer".into());
            }
            let mut all = messages(ctx, m)?;
            all.pop();
            let mut s = format!(
                "\"prompt\": [{}], \"chosen\": [{}], \"rejected\": [{}]",
                all.join(", "),
                message("assistant", good),
                message("assistant", bad)
            );
            if !m.tools.is_empty() {
                s += &format!(", \"tools\": {}", tools);
            }
            Ok(s)
        }
        Format::Completion => {
            let mut prompt = vec![];
            for msg in &ctx.msgs[..ctx.msgs.len() - 1] {
                match msg {
                    Msg::Say(Role::System | Role::User, t) => prompt.push(txt(*t)),
                    _ => return Err("the completion format only fits one question and one answer; use chat".into()),
                }
            }
            match last_answer {
                Some(a) if !prompt.is_empty() => {
                    Ok(format!("\"prompt\": {}, \"completion\": {}", json_str(&prompt.join("\n\n")), json_str(a)))
                }
                _ => Err("the completion format needs a `user` message and then an `assistant` one".into()),
            }
        }
    }
}

/// The question side of a pulse: every system and user message, and the user's words alone
/// (or everything, if the user says nothing).
///
/// # Safety
/// As for `body`.
pub unsafe fn question(ctx: &Ctx) -> (String, String) {
    let (mut all, mut said) = (String::new(), String::new());
    for m in &ctx.msgs {
        if let Msg::Say(role @ (Role::System | Role::User), t) = m {
            all += txt(*t);
            all.push('\n');
            if let Role::User = role {
                said += txt(*t);
                said.push('\n');
            }
        }
    }
    if said.is_empty() {
        said = all.clone();
    }
    (all, said)
}

/// Tags as (name, JSON value) pairs.
///
/// # Safety
/// As for `body`.
pub unsafe fn tags(ctx: &Ctx) -> Result<Vec<(String, String)>, String> {
    ctx.tags
        .iter()
        .map(|(name, code, v)| {
            let mut s = String::new();
            show(*v, *code, true, &mut s)?;
            Ok((txt(*name).to_string(), s))
        })
        .collect()
}
