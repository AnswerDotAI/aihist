//! Export dialog cells as Markdown documents, plain-text parts, or Python scripts.

use percent_encoding::{AsciiSet, CONTROLS, utf8_percent_encode};
use serde_json::Value;

use crate::cells::{self, ai_fmt, kind, outputs, saved_reply, text_str, truthy};
use crate::output::{render_md, render_outputs_ai, render_text};
use crate::reply::{TOOL_INFO, USAGE_INFO, fenced_ch, fmt_tools, strip_blocks};

/// Characters encoded by Python's `urllib.parse.quote(s)` (default `safe='/'`)
const QUOTE_SET: &AsciiSet = &CONTROLS.add(b' ').add(b'!').add(b'"').add(b'#').add(b'$').add(b'%').add(b'&').add(b'\'').add(b'(').add(b')').add(b'*').add(b'+')
    .add(b',').add(b':').add(b';').add(b'<').add(b'=').add(b'>').add(b'?').add(b'@').add(b'[').add(b'\\').add(b']').add(b'^').add(b'`').add(b'{').add(b'|')
    .add(b'}');

fn quote_att(id: &str) -> String { utf8_percent_encode(id, QUOTE_SET).to_string() }

/// Rewrite `attachment:` references in `text` as data URIs from `cell`'s stored attachments
fn inline_atts(nb: Option<&Value>, cell: &Value, mut text: String) -> String {
    if !text.contains("attachment:") { return text; }
    let atts = nb.and_then(|n| cells::stored_atts(n, cell)).or_else(|| cell["attachments"].as_object());
    let Some(atts) = atts else { return text; };
    for (id, by_mime) in atts {
        let Some((mime, data_v)) = by_mime.as_object().and_then(|m| m.iter().next()) else { continue; };
        let b64: String = text_str(data_v).split_whitespace().collect();
        let uri = format!("data:{mime};base64,{b64}");
        let raw_ref = format!("attachment:{id}");
        let enc_ref = format!("attachment:{}", quote_att(id));
        text = text.replace(&raw_ref, &uri);
        if enc_ref != raw_ref { text = text.replace(&enc_ref, &uri); }
    }
    text
}

fn parse_directive(line: &str) -> Option<(&str, &str)> {
    let d = line.trim_start().strip_prefix('#')?.trim_start().strip_prefix('|')?.trim();
    let end = d.find(|c: char| c.is_whitespace() || c == ':').unwrap_or(d.len());
    let v = d[end..].trim_start();
    Some((&d[..end], v.strip_prefix(':').unwrap_or(v).trim()))
}

/// Strip leading `#|` directives and blank lines from `source`, returning `(remaining, directives)`.
pub fn strip_directives(source: &str) -> (String, serde_json::Map<String, Value>) {
    let (mut text, mut dirs, mut leading) = (String::new(), serde_json::Map::new(), true);
    for line in source.split_inclusive('\n') {
        if leading {
            if let Some((k, v)) = parse_directive(line) { if !k.is_empty() { dirs.insert(k.into(), if v.is_empty() { "true" } else { v }.into()); } continue; }
            let s = line.trim_start();
            if s.is_empty() { continue; }
            leading = s.starts_with("%%");
        }
        text.push_str(line);
    }
    (text, dirs)
}

/// Whether `cell` carries an nbdev `export` or `exports` directive in metadata or source comments
pub fn is_exported(cell: &Value) -> bool {
    let nbdev = &cell["metadata"]["nbdev"];
    let flag = |v: &Value| match v { Value::String(s) => s != "false", _ => truthy(v) };
    if flag(&nbdev["export"]) || flag(&nbdev["exports"]) { return true; }
    for line in cells::content(cell).lines() {
        if let Some((k, _)) = parse_directive(line) { if matches!(k, "export" | "exports") { return true; } continue; }
        let s = line.trim_start();
        if !s.is_empty() && !s.starts_with("%%") { break; }
    }
    false
}

/// One cell as Markdown, resolving prompt/code attachments from `nb` when present; `None` for empty code
pub fn msg2md_in(nb: Option<&Value>, cell: &Value, language: &str, weave: bool) -> Option<String> {
    match kind(cell) {
        "note" => Some(inline_atts(nb, cell, cells::content(cell))),
        "raw" => Some(fenced_ch(&cells::content(cell), "", '`')),
        "prompt" => {
            let mut parts = vec![fenced_ch(&inline_atts(nb, cell, cells::content(cell)), " prompt", ':')];
            let reply = saved_reply(cell);
            if !reply.trim().is_empty() { parts.push(fenced_ch(&inline_atts(nb, cell, fmt_tools(&reply)), " reply", ':')); }
            Some(parts.join("\n\n"))
        }
        _ => {
            let outs = outputs(cell);
            if weave { let text = render_text(outs, false, false); return (!text.is_empty()).then_some(text); }
            let mut parts = Vec::new();
            let source = cells::content(cell);
            if !source.trim().is_empty() { parts.push(fenced_ch(&source, language, '`')); }
            let rendered = render_md(outs, true);
            if !rendered.is_empty() { parts.push(fenced_ch(&rendered, " output", ':')); }
            (!parts.is_empty()).then(|| parts.join("\n\n"))
        }
    }
}

/// One cell as Markdown with `language` code fences and stored attachments inlined; `None` for empty code
pub fn msg2md(cell: &Value, language: &str) -> Option<String> { msg2md_in(None, cell, language, false) }

fn filter_exported(cells: &[Value]) -> Vec<&Value> {
    let exp: Vec<&Value> = cells.iter().filter(|c| is_exported(c)).collect();
    if !exp.is_empty() { exp } else { cells.iter().filter(|c| !truthy(&c["metadata"]["pinned"])).collect() }
}

/// A notebook as one Markdown document, with optional export filtering and `weave` output-only code cells
pub fn dlg2md_nb(nb: &Value, language: &str, exportfilter: bool, weave: bool) -> String {
    let cells = nb["cells"].as_array().map(Vec::as_slice).unwrap_or_default();
    let selected: Vec<&Value> = if exportfilter { filter_exported(cells) } else { cells.iter().collect() };
    let joined = selected.into_iter().filter_map(|c| msg2md_in(Some(nb), c, language, weave)).filter(|s| !s.is_empty()).collect::<Vec<_>>().join("\n\n");
    format!("{joined}\n")
}

/// Cells as one Markdown document with `language` code fences and stored attachments inlined
pub fn dlg2md(cells: &[Value], language: &str) -> String {
    let joined = cells.iter().filter_map(|c| msg2md(c, language)).filter(|s| !s.is_empty()).collect::<Vec<_>>().join("\n\n");
    format!("{joined}\n")
}

fn plain_output(cell: &Value) -> String {
    match kind(cell) {
        "prompt" => ai_fmt(&strip_blocks(&saved_reply(cell), &[TOOL_INFO, USAGE_INFO])), "code" => render_outputs_ai(outputs(cell), false), _ => String::new()
    }
}

/// Input source or plain-text output for copying one message part ("input" or "output")
pub fn msg2text(cell: &Value, part: &str) -> Result<String, &'static str> {
    match part { "input" => Ok(cells::content(cell)), "output" => Ok(plain_output(cell)), _ => Err("Choose input or output text") }
}

fn comment_lines(text: &str, prefix: &str) -> String {
    let trimmed = text.trim();
    if trimmed.is_empty() { return String::new(); }
    trimmed.lines().map(|l| format!("{prefix} {l}")).collect::<Vec<_>>().join("\n")
}

/// Marked exported Python code, or when `full`, every cell with non-code and outputs commented
pub fn msgs2py(cells: &[Value], full: bool) -> String {
    if !full {
        return cells.iter().filter(|c| kind(c) == "code" && is_exported(c)).map(cells::content).collect::<Vec<_>>().join("\n\n");
    }
    let mut parts = Vec::new();
    for cell in cells {
        let typ = kind(cell);
        let source = cells::content(cell);
        let id = cell["id"].as_str().unwrap_or("");
        parts.push(format!("# --- Cell: {id} ({typ}) ---"));
        parts.push(if typ == "code" { source } else { comment_lines(&source, "#") });
        if typ == "code" {
            let out = plain_output(cell);
            if !out.is_empty() { parts.push(comment_lines(&out, "#>")); }
        } else if typ == "prompt" && !outputs(cell).is_empty() {
            parts.push("# --- Assistant Response ---".to_owned());
            parts.push(comment_lines(&plain_output(cell), "#"));
        }
    }
    parts.join("\n\n")
}
