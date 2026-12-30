//! One notebook cell as a dialog message, and as a model reads it. A cell is a note, code, a raw cell or a prompt, as aidialog's notebook format defines them.

use serde::Serialize;
use serde_json::{Map, Value};
use std::borrow::Cow;
#[cfg(feature = "full")] use {crate::{Caps, media::{self, text, xml_attr}}, regex::Regex, std::{collections::HashSet, sync::LazyLock}};

use crate::{output, reply};
use nbmini::text_str;

/// The sigil references in one notebook cell, in order of appearance.
#[derive(Debug, Default, Clone, PartialEq, Eq, Serialize)]
pub struct CellRefs {
    /// Each `expr` written as `` $`expr` ``
    pub vars: Vec<String>,
    /// Each `cmd` written as `` !`cmd` ``
    pub cmds: Vec<String>,
    /// Each name written as `` &`name` `` or `` &`[a, b]` ``
    pub tools: Vec<String>,
}

fn sigil_spans(mut text: &str, prefix: &str, valid: impl Fn(&str) -> bool) -> Vec<String> {
    let mut out = Vec::new();
    while let Some(i) = text.find(prefix) {
        let rest = &text[i + prefix.len()..];
        let Some(end) = rest.find('`') else { break };
        let body = &rest[..end];
        if !body.is_empty() && valid(body) {
            out.push(body.to_owned());
            text = &rest[end + 1..];
        } else { text = rest; }
    }
    out
}

fn is_word_or_dot(c: char) -> bool { c.is_alphanumeric() || matches!(c, '_' | '.') }

fn is_tool_body(s: &str) -> bool {
    if s.chars().all(is_word_or_dot) { return true; }
    s.strip_prefix('[').and_then(|s| s.strip_suffix(']'))
        .is_some_and(|inner| !inner.is_empty() && inner.chars().all(|c| is_word_or_dot(c) || c == ',' || c.is_whitespace()))
}

fn tool_names(text: &str) -> Vec<String> {
    sigil_spans(text, "&`", is_tool_body).iter().flat_map(|g| g.split(['[', ']', ','])).map(str::trim).filter(|s| !s.is_empty()).map(String::from).collect()
}

/// The sigil references in `cell`, an nbformat cell. `vars` and `cmds` come from a prompt cell's source. `tools` comes from the source of a prompt or Markdown cell, or from the `text/markdown` data of `display_data` and `execute_result` outputs on other cells. A prompt cell's outputs are never read.
pub fn refs(cell: &Value) -> CellRefs {
    let src = text_str(&cell["source"]);
    let prompt = is_prompt(cell);
    let mut res = CellRefs::default();
    if prompt { (res.vars, res.cmds) = (sigil_spans(&src, "$`", |_| true), sigil_spans(&src, "!`", |_| true)); }
    if prompt || cell["cell_type"] == "markdown" { res.tools = tool_names(&src); return res; }
    for o in outputs(cell) {
        if matches!(o["output_type"].as_str(), Some("display_data" | "execute_result")) {
            res.tools.extend(tool_names(&text_str(&o["data"]["text/markdown"])));
        }
    }
    res
}

/// A message and its image destinations, shared by prefetch and model input.
#[cfg(feature = "full")]
pub struct CellInput<'a> { cell: &'a Value, pub(crate) msg: Msg, attachments: HashSet<String>, pub links: Vec<String> }

#[cfg(feature = "full")]
impl<'a> CellInput<'a> {
    pub fn new(cell: &'a Value) -> Self { Self::with_msg(cell, msg(cell)) }

    pub(crate) fn with_msg(cell: &'a Value, msg: Msg) -> Self {
        static LAST_OUTPUT: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"<!-- last_output:([0-9a-f-]{36}) -->").unwrap());
        let mut attachments: HashSet<_> = LAST_OUTPUT.captures_iter(&msg.content).map(|c| c[1].to_string()).collect();
        let mut links = Vec::new();
        if matches!(msg.typ, "note" | "prompt") {
            for node in mdhtml::inlines(&msg.content, &Default::default()) {
                let mdhtml::InlineData::Image { url, .. } = node.data else { continue };
                let marked = url.strip_suffix("#ai");
                if let Some(id) = marked.unwrap_or(&url).strip_prefix("attachment:") {
                    attachments.insert(percent_encoding::percent_decode_str(id).decode_utf8_lossy().into_owned());
                } else if let Some(link) = marked { links.push(link.into()); }
            }
        }
        Self { cell, msg, attachments, links }
    }
}

/// External media links marked #ai, in source order, from a note or prompt's content.
#[cfg(feature = "full")]
pub fn media_refs(cell: &Value) -> Vec<String> { CellInput::new(cell).links }

/// A cell's attachments: its own, or for a code cell, the notebook's `metadata.attachments` entry for its id. nbformat allows attachments only on markdown and raw cells, so aidialog's notebook format keeps a code cell's there.
pub fn stored_atts<'a>(nb: &'a Value, cell: &'a Value) -> Option<&'a Map<String, Value>> {
    if let Some(m) = cell["attachments"].as_object() { return Some(m); }
    nb["metadata"]["attachments"][cell["id"].as_str()?].as_object()
}

fn cell_id(cell: &Map<String, Value>) -> Option<&str> { cell.get("id").and_then(Value::as_str).filter(|s| !s.is_empty()) }
fn has_nonempty_atts(v: &Value) -> bool { v.as_object().is_some_and(|o| !o.is_empty()) }
fn needs_home(c: &Value) -> bool {
    c["cell_type"] == "code" && c.as_object().is_some_and(|o| o.get("attachments").is_some_and(|a| !has_nonempty_atts(a) || cell_id(o).is_some()))
}
fn take_meta_atts(nb: &mut Value) -> Map<String, Value> {
    match nb.get_mut("metadata").and_then(Value::as_object_mut).and_then(|m| m.remove("attachments")) { Some(Value::Object(m)) => m, _ => Map::new() }
}

/// Relocate code-cell `attachments` into `metadata.attachments[id]` so serialized notebooks stay valid nbformat. Borrows `nb` without cloning when no code cell carries an `attachments` field that needs relocating or clearing.
pub fn home_atts(nb: &Value) -> Cow<'_, Value> {
    if !nb["cells"].as_array().is_some_and(|cs| cs.iter().any(needs_home)) { return Cow::Borrowed(nb); }
    let mut out = nb.clone();
    let mut home = take_meta_atts(&mut out);
    for obj in out["cells"].as_array_mut().unwrap().iter_mut().filter(|c| needs_home(c)).filter_map(Value::as_object_mut) {
        let atts = obj.remove("attachments").unwrap();
        if let Some(id) = cell_id(obj) { if has_nonempty_atts(&atts) { home.insert(id.to_owned(), atts); } else { home.remove(id); } }
    }
    if !home.is_empty() {
        if !out["metadata"].is_object() { out["metadata"] = serde_json::json!({}); }
        out["metadata"].as_object_mut().unwrap().insert("attachments".into(), Value::Object(home));
    }
    Cow::Owned(out)
}

/// Relocate on-disk code-cell attachments (`metadata.attachments[id]`) onto each cell's `attachments`, dropping null or empty `attachments` fields and any unmatched metadata entries.
pub fn unhome_atts(nb: &mut Value) {
    if !nb["cells"].is_array() { return; }
    let mut home = take_meta_atts(nb);
    for cell in nb["cells"].as_array_mut().unwrap() {
        let Some(obj) = cell.as_object_mut() else { continue };
        if let Some(id) = cell_id(obj).map(str::to_owned) && let Some(Value::Object(m)) = home.remove(&id) && !m.is_empty()
            && !obj.get("attachments").is_some_and(has_nonempty_atts) { obj.insert("attachments".into(), Value::Object(m)); }
        if obj.get("attachments").is_some_and(|a| a.is_null() || a.as_object().is_some_and(Map::is_empty)) { obj.remove("attachments"); }
    }
}

/// Python's truthiness, for metadata flags such as `skipped: 1`
pub use nbmini::is_truthy as truthy;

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

/// Does the model see `cell`? Skipped cells, and raw cells that record a session (`rec_kind`), are hidden.
pub fn shown(cell: &Value) -> bool {
    let meta = &cell["metadata"];
    !truthy(&meta["skipped"]) && !(cell["cell_type"] == "raw" && truthy(&meta["rec_kind"]))
}

/// A prompt as the model reads it: an instruction to answer, then the prompt with its message id
#[cfg(feature = "full")]
pub fn envelope(task: &str, sid: &str) -> String {
    let attrs = if sid.is_empty() { String::new() } else { xml_attr("sid", sid) };
    format!("<instructions>Respond to the request in the `prompt` below.</instructions>\n<prompt{attrs}>{task}</prompt>")
}

/// `m` as the XML a model reads: a prompt in its envelope, or a `<markdown>`, `<code>` or `<raw>` element with the cell's id, its nbdev metadata directives, and any output
#[cfg(feature = "full")]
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

#[cfg(feature = "full")]
impl CellInput<'_> {
    fn media(&self, nb: &Value, caps: &Caps, ctx: &media::Context<'_>) -> Vec<Value> {
        let mut res = vec![];
        for (id, a) in stored_atts(nb, self.cell).into_iter().flatten().filter(|(id, _)| self.attachments.contains(id.as_str())) {
            let entry = a.as_object().and_then(|o| o.iter().next());
            let data = entry.map(|(_, v)| text_str(v)).ok_or_else(|| "media data unavailable".to_string()).and_then(|s| media::decode(&s));
            res.extend(media::item("content", id, data, entry.map(|(mime, _)| mime.as_str()), caps));
        }
        for reference in &self.links { res.extend(media::item("content", reference, media::load(reference, ctx), None, caps)); }
        if self.msg.typ == "code" { res.extend(output::stored_image_parts(outputs(self.cell), caps)); }
        res
    }

    pub fn parts(&self, nb: &Value, caps: &Caps, ctx: &media::Context<'_>, plain: bool) -> Vec<Value> {
        let mut res = self.media(nb, caps, ctx);
        res.push(text(if plain && self.msg.typ == "prompt" { self.msg.content.clone() } else { xml(self.cell, &self.msg) }));
        res
    }
}

/// Referenced attachments, marked links, then code output images.
#[cfg(feature = "full")]
pub fn media(nb: &Value, cell: &Value, caps: &Caps, ctx: &media::Context<'_>) -> Vec<Value> { CellInput::new(cell).media(nb, caps, ctx) }

/// Cell `cell` of notebook `nb` as a model reads it: its media, then its XML.
#[cfg(feature = "full")]
pub fn parts(nb: &Value, cell: &Value, caps: &Caps, ctx: &media::Context<'_>) -> Vec<Value> { CellInput::new(cell).parts(nb, caps, ctx, false) }
