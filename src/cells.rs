//! One notebook cell as a dialog message, and as a model reads it. A cell is a note, code, a raw cell or a prompt, as aidialog's notebook format defines them.

use regex::Regex;
use serde_json::{Map, Value};
use std::{collections::HashSet, sync::LazyLock};

use crate::Caps;
use crate::media::{self, text, xml_attr};
use crate::{output, reply};

pub use rgapi::cell_refs as refs;

/// Attachments a message refers to: `![...](attachment:id)` and `<!-- last_output:uuid -->`
static ATT_REF: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"!\[[^\]]*\]\(attachment:([^)]+)\)|<!-- last_output:([0-9a-f-]{36}) -->").expect("a valid regex"));

static MEDIA_REF: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"!\[[^\]]*\]\(([^)#]+)#ai\)").expect("a valid regex"));

/// External media links marked #ai, in source order, from a note or prompt's content.
pub fn media_refs(cell: &Value) -> Vec<String> { links(cell, &content(cell)) }

pub(crate) fn links(cell: &Value, source: &str) -> Vec<String> {
    if cell["cell_type"] != "markdown" && !is_prompt(cell) { return vec![]; }
    MEDIA_REF.captures_iter(source).map(|c| c[1].to_owned()).filter(|s| !s.starts_with("attachment:")).collect()
}

/// A cell's attachments: its own, or for a code cell, the notebook's `metadata.attachments` entry for its id. nbformat allows attachments only on markdown and raw cells, so aidialog's notebook format keeps a code cell's there.
pub fn stored_atts<'a>(nb: &'a Value, cell: &'a Value) -> Option<&'a Map<String, Value>> {
    if let Some(m) = cell["attachments"].as_object() { return Some(m); }
    nb["metadata"]["attachments"][cell["id"].as_str()?].as_object()
}

pub use crate::output::text_str;

/// Python's truthiness, for metadata flags such as `skipped: 1`
pub fn truthy(v: &Value) -> bool {
    match v {
        Value::Null => false, Value::Bool(b) => *b, Value::Number(n) => n.as_f64() != Some(0.0), Value::String(s) => !s.is_empty(),
        Value::Array(a) => !a.is_empty(), Value::Object(o) => !o.is_empty()
    }
}

/// Whether `cell` is a prompt: its metadata has a truthy `solveit_ai`
pub fn is_prompt(cell: &Value) -> bool { truthy(&cell["metadata"]["solveit_ai"]) }

/// The dialog message type, without rendering its content or output.
pub fn kind(cell: &Value) -> &'static str {
    if is_prompt(cell) { "prompt" } else { match cell["cell_type"].as_str() { Some("markdown") => "note", Some("raw") => "raw", _ => "code" } }
}

/// Source of a prompt cell, including the magic line.
pub fn prompt_source(task: &str) -> String { format!("%%prompt\n{task}") }

/// Set the notebook flag for a prompt, or clear it for other cell types.
pub fn mark_prompt(meta: &mut Map<String, Value>, prompt: bool) {
    if prompt { meta.insert("solveit_ai".into(), true.into()); } else { meta.remove("solveit_ai"); }
}

/// An unanswered prompt cell for a new task.
pub fn prompt(id: &str, task: &str) -> Value {
    let mut meta = Map::new();
    mark_prompt(&mut meta, true);
    serde_json::json!({"id": id, "cell_type": "code", "source": prompt_source(task), "metadata": meta, "execution_count": null, "outputs": []})
}

/// A cell's input text, without a prompt's `%%prompt` first line.
pub fn content(cell: &Value) -> String {
    let src = text_str(&cell["source"]);
    if !is_prompt(cell) { return src; }
    match src.split_once('\n') { Some((h, rest)) if h.trim() == "%%prompt" => rest.into(), None if src.trim() == "%%prompt" => String::new(), _ => src }
}

/// A cell as a dialog message
pub struct Msg {
    /// "prompt", "note", "code" or "raw"
    pub typ: &'static str,
    /// The cell's text, without a prompt's `%%prompt` line or reply
    pub content: String,
    /// A prompt's reply, or the text a model sees for code outputs; empty for notes and raw cells
    pub out: String,
}

/// `cell` as a dialog message. A prompt is a code cell with `solveit_ai` metadata, a `%%prompt` first line and its reply in a Markdown output.
pub fn msg(cell: &Value) -> Msg {
    let typ = kind(cell);
    let out = match typ { "code" => output::render_code_text(outputs(cell)), "prompt" => saved_reply(cell), _ => String::new() };
    Msg { typ, content: content(cell), out }
}

pub(crate) fn outputs(cell: &Value) -> &[Value] { cell["outputs"].as_array().map(Vec::as_slice).unwrap_or_default() }

/// The first Markdown output of a prompt, before any history or display formatting.
pub fn saved_reply(cell: &Value) -> String { outputs(cell).iter().find_map(|o| o.get("data")?.get("text/markdown")).map(text_str).unwrap_or_default() }

/// A reply as the model's history holds it, as aidialog's `ai_fmt` gives it: trimmed, without the interruption line, and marked pending when empty
pub fn ai_fmt(s: &str) -> String {
    let s = s.trim();
    let s = s.strip_suffix(reply::INTERRUPTED).and_then(|t| t.strip_suffix('\n')).unwrap_or(s).trim();
    if s.is_empty() { r#"<output result="pending" reason="incomplete"/>"#.into() } else { s.into() }
}

/// A prompt as the model reads it: an instruction to answer, then the prompt with its message id
pub fn envelope(task: &str, sid: &str) -> String {
    let attrs = if sid.is_empty() { String::new() } else { xml_attr("sid", sid) };
    format!("<instructions>Respond to the request in the `prompt` below.</instructions>\n<prompt{attrs}>{task}</prompt>")
}

/// `m` as the XML a model reads: a prompt in its envelope, or a `<markdown>`, `<code>` or `<raw>` element with the cell's id, its nbdev metadata directives, and any output
pub fn xml(cell: &Value, m: &Msg) -> String {
    let id = cell["id"].as_str().unwrap_or_default();
    if m.typ == "prompt" { return envelope(&m.content, id); }
    let tag = if m.typ == "note" { "markdown" } else { m.typ };
    let mut attrs = if id.is_empty() { String::new() } else { xml_attr("id", id) };
    for (k, v) in cell["metadata"]["nbdev"].as_object().into_iter().flatten() {
        match v.as_str() { Some("true" | "") => attrs += &format!(" {k}"), Some(v) => attrs += &xml_attr(k, v), None => {} }
    }
    let out = if m.out.is_empty() { String::new() } else { format!("<out>{}</out>", m.out) };
    format!("<{tag}{attrs}>{}{out}</{tag}>", m.content)
}

fn source_media(nb: &Value, cell: &Value, source: &str, caps: &Caps, ctx: &media::Context<'_>) -> Vec<Value> {
    let refs: HashSet<&str> =
        ATT_REF.captures_iter(source).filter_map(|c| c.get(1).or_else(|| c.get(2))).map(|g| g.as_str().strip_suffix("#ai").unwrap_or(g.as_str())).collect();
    let mut res = vec![];
    for (id, a) in stored_atts(nb, cell).into_iter().flatten().filter(|(id, _)| refs.contains(id.as_str())) {
        let entry = a.as_object().and_then(|o| o.iter().next());
        let data = entry.map(|(_, v)| text_str(v)).ok_or_else(|| "media data unavailable".to_string()).and_then(|s| media::decode(&s));
        res.extend(media::item("content", id, data, entry.map(|(mime, _)| mime.as_str()), caps));
    }
    for reference in links(cell, source) { res.extend(media::item("content", &reference, media::load(&reference, ctx), None, caps)); }
    res
}

/// Referenced attachments, marked links, then code output images.
pub fn media(nb: &Value, cell: &Value, caps: &Caps, ctx: &media::Context<'_>) -> Vec<Value> {
    let mut res = source_media(nb, cell, &content(cell), caps, ctx);
    if cell["cell_type"] == "code" && !is_prompt(cell) { res.extend(output::stored_image_parts(outputs(cell), caps)); }
    res
}

/// Does the model see `cell`? Skipped cells, and raw cells that record a session (`rec_kind`), are hidden.
pub fn shown(cell: &Value) -> bool {
    let meta = &cell["metadata"];
    !truthy(&meta["skipped"]) && !(cell["cell_type"] == "raw" && truthy(&meta["rec_kind"]))
}

/// Cell `cell` of notebook `nb` as a model reads it: its media, then its XML.
pub fn parts(nb: &Value, cell: &Value, caps: &Caps, ctx: &media::Context<'_>) -> Vec<Value> { parts_with(nb, cell, &msg(cell), caps, ctx, false) }

pub(crate) fn parts_with(nb: &Value, cell: &Value, m: &Msg, caps: &Caps, ctx: &media::Context<'_>, plain: bool) -> Vec<Value> {
    let mut res = source_media(nb, cell, &m.content, caps, ctx);
    if m.typ == "code" { res.extend(output::stored_image_parts(outputs(cell), caps)); }
    res.push(text(if plain && m.typ == "prompt" { m.content.clone() } else { xml(cell, m) }));
    res
}
