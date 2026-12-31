//! The stored reply format: a prompt's reply as Markdown, with each tool call in a fenced `json {.tool}` block holding its `id`, `name`, `args` and `result`, and usage in a `json {.usage}` block. `parse` reads a stored reply into blocks, `items` turns blocks into Responses input items for the model, and `Reply::finish` writes a turn as a stored reply.

use nbmini::output::{TEXT_MAX, fenced as fenced_ch, keep_ends};

use crate::output::ToolResult;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};

/// Fence info string of a tool block
pub const TOOL_INFO: &str = "json {.tool}";
/// Fence info string of a usage block
pub const USAGE_INFO: &str = "json {.usage}";
/// Markers around thinking that a reply shows
pub const THINK: (&str, &str) = ("<!--think_start-->", "<!--think_end-->");
/// The note that ends a reply cut off by an interrupt, as aidialog's `INTERRUPTED`
pub const INTERRUPTED: &str = "*[Response interrupted]*";

/// One tool call and its result, as a tool block stores them
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Tool {
    pub id: String, pub name: String, pub args: Value, pub result: Value, #[serde(default, skip_serializing_if = "std::ops::Not::not")] pub server: bool,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")] pub md: bool
}

/// A piece of a stored reply: prose, or a tool call with its result
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Block { Text(String), Tool(Tool) }

/// Top-level fenced blocks in `s` as `(info, body, start, end)`, where `start..end` spans the whole block. A fence closes only at a line of at least as many backticks, so shorter fences nest inside the body.
pub fn fenced_blocks(s: &str) -> Vec<(&str, &str, usize, usize)> {
    let (mut res, mut open, mut pos) = (vec![], None, 0);
    for line in s.split_inclusive('\n') {
        let t = line.strip_suffix('\n').unwrap_or(line);
        let run = t.len() - t.trim_start_matches('`').len();
        match open {
            None if run >= 3 && !t[run..].contains('`') => open = Some((run, t[run..].trim(), pos, pos + line.len())),
            Some((fence, info, start, body)) if run >= fence && t[run..].trim().is_empty() => {
                res.push((info, &s[body..pos], start, pos + line.len()));
                open = None;
            }
            _ => {}
        }
        pos += line.len();
    }
    res
}

/// `s` without its fenced blocks whose info string is in `infos`
pub fn strip_blocks(s: &str, infos: &[&str]) -> String {
    let (mut out, mut pos) = (String::new(), 0);
    for (i, _, start, end) in fenced_blocks(s) {
        if !infos.contains(&i) { continue; }
        out.push_str(&s[pos..start]);
        pos = end;
    }
    out + &s[pos..]
}

/// `s` without thinking between `THINK` markers, or the newline after it
fn strip_think(mut s: String) -> String {
    while let Some(a) = s.find(THINK.0) && let Some(b) = s[a..].find(THINK.1) {
        let end = a + b + THINK.1.len();
        s.replace_range(a..end + usize::from(s[end..].starts_with('\n')), "");
    }
    s
}

/// `s` split at its tool blocks: the text before each block, with the block's JSON, then the text after the last block, with `None`. A tool block that isn't valid JSON stays in the text.
pub fn segments(s: &str) -> Vec<(&str, Option<Value>)> {
    let (mut res, mut pos) = (vec![], 0);
    for (info, body, start, end) in fenced_blocks(s) {
        if info != TOOL_INFO { continue; }
        let Ok(d) = serde_json::from_str::<Value>(body) else { continue; };
        res.push((&s[pos..start], Some(d)));
        pos = end;
    }
    res.push((&s[pos..], None));
    res
}

/// `reply` with call `id`'s stored result replaced, subject to the tool-text ceiling. Every other byte stays as it was.
pub fn set_result(reply: &str, id: &str, result: &str) -> String {
    for (info, body, start, end) in fenced_blocks(reply) {
        if info != TOOL_INFO { continue; }
        let Ok(mut d) = serde_json::from_str::<Value>(body) else { continue; };
        if d["id"] != id { continue; }
        d["result"] = limit_text(result.into()).into();
        let nl = if reply[..end].ends_with('\n') { "\n" } else { "" };
        return format!("{}{}{nl}{}", &reply[..start], fenced(&serde_json::to_string_pretty(&d).expect("JSON serializes"), TOOL_INFO), &reply[end..]);
    }
    reply.into()
}

/// The tool call in a tool block's JSON. A block without a string `id` holds none.
fn tool(d: &Value) -> Option<Tool> {
    let flag = |k: &str| d[k].as_bool() == Some(true);
    Some(Tool { id: d["id"].as_str()?.into(), name: d["name"].as_str().unwrap_or_default().into(),
        args: if d["args"].is_object() { d["args"].clone() } else { json!({}) }, result: d["result"].clone(), server: flag("server"), md: flag("md") })
}

/// `t` as a `Text` block, unless it's only whitespace
fn push_text(res: &mut Vec<Block>, t: &str) { if !t.trim().is_empty() { res.push(Block::Text(t.trim().into())) } }

/// The prose and tool calls of stored reply `reply`. Usage and thinking are dropped, and so are tool blocks without an `id`. A tool block that isn't valid JSON stays in the prose.
pub fn parse(reply: &str) -> Vec<Block> {
    let s = strip_think(strip_blocks(reply, &[USAGE_INFO]));
    let mut res = vec![];
    for (text, d) in segments(s.trim()) {
        push_text(&mut res, text);
        res.extend(d.as_ref().and_then(tool).map(Block::Tool));
    }
    res
}

/// A Responses input item for assistant prose
fn assistant(text: &str) -> Value { json!({"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": text}]}) }

/// A saved reply's chat message in aidialog's canonical message shape.
#[derive(Debug, Clone, Serialize)]
pub struct HistoryMsg { pub role: &'static str, pub content: Vec<Part> }

/// Model replay groups parallel calls and ends with assistant text. Transcripts keep the original ending.
#[derive(Clone, Copy, PartialEq)]
pub enum Layout { Model, Grouped, Alternating }

/// Prose followed by calls in the same assistant message. Each tool retains its result.
pub fn rounds(blocks: &[Block], layout: Layout) -> Vec<(String, Vec<&Tool>)> {
    let mut rounds = vec![];
    for group in blocks.chunk_by(|a, b| !matches!(a, Block::Tool(_)) || (layout != Layout::Alternating && matches!(b, Block::Tool(_)))) {
        let (mut texts, mut calls) = (vec![], vec![]);
        for b in group { match b { Block::Text(s) => texts.push(s.as_str()), Block::Tool(t) => calls.push(t) } }
        rounds.push((texts.join("\n"), calls));
    }
    if layout == Layout::Model && !matches!(blocks.last(), Some(Block::Text(_))) { rounds.push((".".into(), vec![])); }
    rounds
}

/// Project completed tools as matched calls and results, including stored server evidence.
pub fn messages(blocks: &[Block], layout: Layout) -> Vec<HistoryMsg> {
    let mut res = vec![];
    for (text, calls) in rounds(blocks, layout) {
        let (mut asst, mut outs) = (vec![], vec![]);
        if !text.is_empty() { asst.push(Part::Text { text }); }
        for t in calls {
            let call = Call { id: Some(t.id.clone()), name: t.name.clone(), ..Default::default() };
            asst.push(Part::ToolUse(Call { arguments: t.args.as_object().cloned().unwrap_or_default(), ..call.clone() }));
            outs.push(Part::ToolResult(Call { text: Some(val_str(&t.result)), md: t.md, ..call }));
        }
        res.push(HistoryMsg { role: "assistant", content: asst });
        if !outs.is_empty() { res.push(HistoryMsg { role: "tool", content: outs }); }
    }
    res
}

/// Responses items for canonical reply messages, preserving their complete call IDs.
pub fn msg_items(msgs: Vec<HistoryMsg>) -> Vec<Value> {
    msgs.into_iter().flat_map(|m| m.content).map(|p| match p {
        Part::Text { text: t } => assistant(&t),
        Part::ToolUse(c) => json!({"type": "function_call", "call_id": c.id, "name": c.name, "arguments": Value::Object(c.arguments).to_string()}),
        Part::ToolResult(c) => json!({"type": "function_call_output", "call_id": c.id, "output": c.text.unwrap_or_default()}),
    }).collect()
}

/// Responses items for a saved reply, preserving its complete call IDs.
pub fn items(blocks: &[Block]) -> Vec<Value> { msg_items(messages(blocks, Layout::Model)) }

/// Longest tool result a tool block stores, in characters. String arguments can be five times as long.
const MX: usize = 5000;

fn limit_text(text: String) -> String { keep_ends(text, 0, TEXT_MAX) }

/// A saved reply's parts for replay as aidialog `msg2dict` messages.
#[derive(Debug, Clone, Serialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum Part { Text { text: String }, ToolUse(Call), ToolResult(Call) }

/// A tool call or its result. A server call carries its result in `text`, and a call whose arguments aren't a JSON object carries its error there.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct Call {
    pub id: Option<String>, pub name: String, pub arguments: Map<String, Value>, pub server: bool, pub text: Option<String>,
    /// The result is Markdown, as aidialog's `MdStr` marks it
    pub md: bool,
    /// Bypass saved-history shortening, not the tool-text ceiling
    pub full: bool,
}

/// Token use and billed cost of a turn's responses, as fastllm's `UsageStats` adds them up
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct Usage {
    pub model: String, pub prompt_tokens: u64, pub completion_tokens: u64, pub total_tokens: u64, pub cached_tokens: u64, pub cache_creation_tokens: u64,
    pub reasoning_tokens: u64, pub web_search_requests: u64, pub cost: f64,
    /// The user's balance after the latest response, which the stored block leaves out
    #[serde(skip)] pub balance: Option<f64>,
}

impl std::ops::AddAssign for Usage {
    fn add_assign(&mut self, o: Usage) {
        if !o.model.is_empty() { self.model = o.model }
        self.prompt_tokens += o.prompt_tokens;
        self.completion_tokens += o.completion_tokens;
        self.total_tokens += o.total_tokens;
        self.cached_tokens += o.cached_tokens;
        self.cache_creation_tokens += o.cache_creation_tokens;
        self.reasoning_tokens += o.reasoning_tokens;
        self.web_search_requests += o.web_search_requests;
        self.cost += o.cost;
        if o.balance.is_some() { self.balance = o.balance }
    }
}

impl Usage {
    /// The `json {.usage}` block that ends a stored reply: the fields that aren't zero or empty, and no block at all without tokens
    pub fn block(&self) -> String {
        if self.total_tokens == 0 { return String::new(); }
        let Value::Object(d) = json!(self) else { unreachable!() };
        let d: Map<String, Value> = d.into_iter().filter(|(_, v)| !(*v == "" || *v == 0.0)).collect();
        format!("\n\n{}\n", fenced(&serde_json::to_string(&d).expect("JSON serializes"), USAGE_INFO))
    }
    /// Responses API `usage` JSON object (the inverse of `response_usage`).
    pub fn to_json(&self) -> Value {
        let mut usage = json!({"input_tokens": self.prompt_tokens, "output_tokens": self.completion_tokens, "total_tokens": self.total_tokens,
            "input_tokens_details": {"cached_tokens": self.cached_tokens, "cache_write_tokens": self.cache_creation_tokens},
            "output_tokens_details": {"reasoning_tokens": self.reasoning_tokens}});
        if self.web_search_requests > 0 { usage["web_search_requests"] = json!(self.web_search_requests); }
        if self.cost > 0.0 { usage["cost"] = json!(self.cost); }
        if let Some(bal) = self.balance { usage["balance"] = json!(bal); }
        usage
    }
}

const CUT_OFF: &str = "Response was cut off at token limit.";
const FILTERED: &str = "AI server provider content filter was applied to this request.";

/// Outcome of applying one Responses API stream event to a `Reply`.
#[derive(Debug, Default)]
pub struct Event<'a> { pub shown: String, pub thinking: Option<&'a str>, pub call: Option<Call>, pub response: Option<&'a Value> }

fn response_call(item: &Value, server: bool) -> Call {
    let id = item[if server { "id" } else { "call_id" }].as_str().map(String::from);
    let name = item["name"].as_str().unwrap_or_default();
    let (arguments, text) = match serde_json::from_str(item["arguments"].as_str().unwrap_or_default()) {
        Ok(args) => (args, None), Err(_) if server => (Map::new(), None), Err(e) => (Map::new(), Some(format!("Invalid arguments for {name}: {e}")))
    };
    Call { id, name: name.into(), arguments, server, text, ..Default::default() }
}

fn response_usage(r: &Value) -> Usage {
    let (u, n) = (&r["usage"], |v: &Value| v.as_u64().unwrap_or(0));
    Usage { model: r["model"].as_str().unwrap_or_default().into(), prompt_tokens: n(&u["input_tokens"]), completion_tokens: n(&u["output_tokens"]),
        total_tokens: n(&u["total_tokens"]), cached_tokens: n(&u["input_tokens_details"]["cached_tokens"]),
        cache_creation_tokens: n(&u["input_tokens_details"]["cache_write_tokens"]), reasoning_tokens: n(&u["output_tokens_details"]["reasoning_tokens"]),
        web_search_requests: n(&u["web_search_requests"]), cost: u["cost"].as_f64().unwrap_or(0.0), balance: u["balance"].as_f64() }
}

#[derive(Debug)]
enum Row { Text(String), Pending(Call), Tool(String) }
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
enum StreamKind { #[default] Empty, Thinking, Text, Block }

impl StreamKind {
    /// A blank line between different stream items, and between blocks.
    fn sep(&mut self, next: Self) -> &'static str {
        if matches!((std::mem::replace(self, next), next), (Self::Empty, _) | (Self::Thinking, Self::Thinking) | (Self::Text, Self::Text)) { "" }
        else { "\n\n" }
    }
}

/// A turn's reply as it streams in. Each method returns the text to show on the stream, and `finish` gives the reply to store.
#[derive(Debug, Default)]
pub struct Reply { rows: Vec<Row>, pub usage: Usage, pub has_local_call: bool, last: StreamKind }

impl Reply {
    /// Add text the model wrote
    pub fn text(&mut self, delta: &str) -> String {
        if delta.is_empty() { return String::new(); }
        match self.rows.last_mut() { Some(Row::Text(t)) => t.push_str(delta), _ => self.rows.push(Row::Text(delta.into())) }
        format!("{}{delta}", self.last.sep(StreamKind::Text))
    }

    /// Show that the model is thinking. Thinking isn't stored.
    pub fn thinking(&mut self) -> String { format!("{}🧠", self.last.sep(StreamKind::Thinking)) }

    /// Reserve the call's position. Some providers repeat the start while a server call runs.
    pub fn begin(&mut self, c: Call) -> String {
        if c.server && self.rows.iter().any(|r| matches!(r, Row::Pending(p) if p.id == c.id)) { return String::new(); }
        self.has_local_call |= !c.server;
        let sep = self.last.sep(StreamKind::Block);
        if let Some(t) = &c.text {
            let block = tool_block(&c, t);
            let shown = format!("{sep}{block}");
            self.rows.push(Row::Tool(block));
            return shown;
        }
        let row = pending(&c);
        self.rows.push(Row::Pending(c));
        format!("{sep}{row}")
    }

    /// Fill the first unfinished call with this ID. Server results appear on the final redraw.
    pub fn complete(&mut self, id: Option<&str>, result: ToolResult) -> String { self.complete_with_args(id, result, None) }

    /// Complete a pending call with the arguments used at execution, or keep the original arguments when omitted.
    pub fn complete_with_args(&mut self, id: Option<&str>, result: ToolResult, args: Option<Map<String, Value>>) -> String {
        for row in &mut self.rows {
            if let Row::Pending(c) = row && c.id.as_deref() == id {
                if let Some(args) = args { c.arguments = args; }
                c.md = result.md;
                c.full = result.full;
                let block = tool_block(c, &result.text);
                let shown = if c.server { String::new() } else { format!("{}{block}", self.last.sep(StreamKind::Block)) };
                *row = Row::Tool(block);
                return shown;
            }
        }
        String::new()
    }

    /// The reply to store, with its usage block when `usage`. When `note` explains why the turn ended early, the reply so far and the note, without usage.
    pub fn finish(&self, note: Option<&str>, usage: bool) -> String {
        let mut text = self.rows.iter().filter_map(|r| match r {
            Row::Text(s) | Row::Tool(s) => Some(s.trim()), Row::Pending(_) => None
        }).filter(|s| !s.is_empty()).collect::<Vec<_>>().join("\n\n");
        if let Some(note) = note {
            if !text.is_empty() { text.push_str("\n\n"); }
            text.push_str(note);
        } else if usage { text.push_str(&self.usage.block()); }
        text
    }

    /// Append the `<warning>` block for an incomplete reply (`content_filter` or token limit).
    pub fn incomplete(&mut self, reason: &str) -> String {
        self.text(&format!("\n\n<warning>{}</warning>", if reason == "content_filter" { FILTERED } else { CUT_OFF }))
    }

    /// Apply one decoded Responses API stream event, returning text to display, any raw thinking delta, a finished client call, or the terminal `response` object.
    pub fn apply_event<'a>(&mut self, ev: &'a Value) -> Result<Event<'a>, String> {
        let (kind, item) = (ev["type"].as_str().unwrap_or_default(), &ev["item"]);
        let mut out = Event::default();
        match kind {
            "response.output_text.delta" => out.shown = self.text(ev["delta"].as_str().unwrap_or_default()),
            "response.output_item.added" if item["type"] == "reasoning" => out.shown = self.thinking(),
            "response.reasoning_summary_text.delta" | "response.reasoning_text.delta" => {
                out.thinking = ev["delta"].as_str();
                out.shown = self.thinking();
            }
            "response.output_item.done" if item["type"] == "function_call" => {
                let c = response_call(item, false);
                out.shown = self.begin(c.clone());
                out.call = Some(c);
            }
            "response.output_item.added" if item["type"] == "server_tool_call" => { out.shown = self.begin(response_call(item, true)); }
            "response.output_item.done" if item["type"] == "server_tool_call" => {
                self.complete(
                    item["id"].as_str(), ToolResult { text: item["output"].as_str().unwrap_or_default().into(), md: item["md"] == true, ..Default::default() });
            }
            "response.completed" | "response.incomplete" => {
                let r = &ev["response"];
                self.usage += response_usage(r);
                if kind == "response.incomplete" { out.shown = self.incomplete(r["incomplete_details"]["reason"].as_str().unwrap_or_default()); }
                out.response = Some(r);
            }
            "error" => return Err(format!("{}: {}", ev["code"].as_str().unwrap_or("error"), ev["message"].as_str().unwrap_or_default())),
            _ => {}
        }
        Ok(out)
    }
}

/// A prompt cell's outputs holding `reply`, as aidialog's `prompt_output` makes them: none for an empty reply
pub fn output(reply: &str) -> Vec<Value> {
    if reply.is_empty() { return vec![]; }
    vec![json!({"output_type": "display_data", "metadata": {}, "data": {"text/markdown": reply}})]
}

/// A completed call as a fenced tool block, as aidialog's `mk_tr_details` writes it
fn tool_block(c: &Call, text: &str) -> String {
    let text = if c.server && text.is_empty() { "Server tool call executed." } else { text };
    let args: Map<String, Value> = c.arguments.iter().map(|(k, v)| {
        (k.clone(), match v { Value::String(s) => limit_text(trunc_str(s, MX * 5, 10, true)).into(), v => v.clone() })
    }).collect();
    let text = if c.full { text.to_string() } else { trunc_str(text, MX, 10, true) };
    let mut d = json!({"id": c.id, "name": c.name, "args": args, "result": limit_text(text)});
    if c.server { d["server"] = true.into() }
    if c.md { d["md"] = true.into() }
    fenced(&serde_json::to_string_pretty(&d).expect("JSON serializes"), TOOL_INFO)
}

/// A pending tool call, with each argument cut to 40 characters
fn pending(c: &Call) -> String {
    let params: Vec<String> = c.arguments.iter().map(|(k, v)| format!("{k}={}", short(v))).collect();
    format!("- ⏳ {} ⏳", code_span(&format!("{}({})", c.name, params.join(", "))))
}

/// An argument as a pending row shows it: a string's text or the JSON of anything else, cut to 40 characters, as a JSON string
fn short(v: &Value) -> String { let s = val_str(v).replace('`', "\\`"); Value::String(trunc_str(&s, 40, 0, false)).to_string() }

/// `s` cut as aidialog's `trunc_str` cuts it. Trailing whitespace and any `𝍁` markers around `s` go, and with `tag` a marked string is never cut. A string over `mx` characters keeps characters `skip` to `mx - skip`, a final word over 150 characters keeps 5, and ellipses mark the cut: after it, and before it too when `skip` is set. With `tag`, the result goes inside a `<TRUNCATED>` tag.
fn trunc_str(s: &str, mx: usize, skip: usize, tag: bool) -> String {
    let mut cs: Vec<char> = s.trim_end().chars().collect();
    if cs.len() > 2 && cs[0] == '𝍁' && cs[cs.len() - 1] == '𝍁' { cs = cs[1..cs.len() - 1].to_vec(); if tag { return cs.into_iter().collect(); } }
    if cs.len() <= mx { return cs.into_iter().collect(); }
    let mut cut: String = cs[skip..mx - skip].iter().collect();
    let i = cut.rfind(' ').map_or(0, |i| i + 1);
    if cut[i..].chars().count() > 150 { cut = format!("{}{}", &cut[..i], cut[i..].chars().take(5).collect::<String>()) }
    let cut = format!("{}{cut}…", if skip > 0 { "…" } else { "" });
    if tag { format!("<TRUNCATED>{cut}</TRUNCATED>") } else { cut }
}

/// `text` in a fence of at least three backticks, as fastcore's `fenced` writes it
fn fenced(text: &str, info: &str) -> String { fenced_ch(text, info, '`') }

fn collapse_newlines(s: &str) -> String {
    let (mut out, mut i) = (String::with_capacity(s.len()), 0);
    while let Some(rel) = s[i..].find('\n') {
        out.push_str(&s[i..i + rel]);
        out.push('¶');
        i += rel + 1;
        while let Some(next) = s[i..].find('\n') && s[i..i + next].chars().all(char::is_whitespace) { i += next + 1; }
    }
    out.push_str(&s[i..]);
    out
}

fn fmt_param(v: &Value) -> String {
    let collapsed = collapse_newlines(&val_str(v));
    let mut cs = collapsed.chars();
    let head: String = cs.by_ref().take(40).collect();
    let s = if cs.next().is_some() { format!("{head}…") } else { head };
    serde_json::to_string(&s).unwrap_or_default()
}

fn code_span(txt: &str) -> String {
    let n = txt.split(|c| c != '`').map(|r| r.chars().count()).max().unwrap_or(0) + 1;
    let ticks: String = std::iter::repeat_n('`', n).collect();
    let pad = if txt.contains('`') { " " } else { "" };
    format!("{ticks}{pad}{txt}{pad}{ticks}")
}

fn fmt_int_commas(n: i64) -> String {
    let neg = n < 0;
    let s = n.unsigned_abs().to_string();
    let mut out = String::with_capacity(s.len() + s.len() / 3 + usize::from(neg));
    if neg { out.push('-'); }
    for (i, ch) in s.chars().enumerate() {
        if i > 0 && (s.len() - i) % 3 == 0 { out.push(','); }
        out.push(ch);
    }
    out
}

pub fn val_str(v: &Value) -> String { match v { Value::String(s) => s.clone(), other => other.to_string() } }

/// Display Markdown for one parsed `{.tool}` block: a folded details div labeled `func(params)→result`
pub fn tool_md(d: &Value) -> String {
    let args = d.get("args").and_then(Value::as_object);
    let params = args.map(|m| m.iter().map(|(k, v)| format!("{k}={}", fmt_param(v))).collect::<Vec<_>>().join(", ")).unwrap_or_default();
    let res = d.get("result");
    let tail = match res {
        None | Some(Value::Null) => String::new(), Some(Value::String(s)) if s.is_empty() => String::new(), Some(v) => format!("→{}", fmt_param(v))
    };
    let name = d.get("name").and_then(Value::as_str).unwrap_or("None");
    let label = code_span(&format!("{name}({params}){tail}"));
    let code_arg = match name { "py" | "python" => Some(("code", name)), "exec" => Some(("code", "")), "bash" => Some(("cmd", "bash")), _ => None };
    let code = code_arg.and_then(|(k, lang)| args.and_then(|m| m.get(k)).filter(|v| !v.is_null()).map(|v| (v, lang)));
    let res_text = res.filter(|v| !v.is_null()).map(val_str).filter(|s| !s.trim().is_empty());
    let mut body = if let Some((c, lang)) = code { format!("Code:\n{}", fenced(&val_str(c), lang)) } else {
        let pretty = serde_json::to_string_pretty(&args.cloned().map(Value::Object).unwrap_or_else(|| Value::Object(Map::new()))).unwrap_or_default();
        format!("Args:\n{}", fenced(&pretty, "json"))
    };
    if let Some(rs) = res_text { body.push_str(&format!("\n\nOutput:\n\n{}", fenced(&rs, ""))); }
    body = format!("## {label}\n\n{body}");
    fenced_ch(&body, " {.details .tool-usage-details}", ':')
}

/// Display Markdown for one parsed `{.usage}` block: a folded details div labeled with cost or tokens
pub fn usage_md(d: &Value) -> String {
    let summ = d.get("summary").and_then(Value::as_str).filter(|s| !s.is_empty()).map(str::to_owned).unwrap_or_else(|| {
        if let Some(cost) = d.get("cost").and_then(Value::as_f64).filter(|&c| c != 0.0) { format!("${cost:.4}") }
        else { format!("{} tokens", fmt_int_commas(d.get("total_tokens").and_then(Value::as_i64).unwrap_or(0))) }
    });
    let det = d.get("detail").and_then(Value::as_str).filter(|s| !s.is_empty()).map(str::to_owned).unwrap_or_else(|| {
        d.as_object().map(|m| {
            m.iter().filter(|(k, v)| *k != "model" && crate::cells::truthy(v)).map(|(k, v)| match v {
                Value::Number(n) if n.is_i64() => format!("{k}={}", fmt_int_commas(n.as_i64().unwrap())), Value::String(s) => format!("{k}={s}"),
                other => format!("{k}={other}")
            }).collect::<Vec<_>>().join(" | ")
        }).unwrap_or_default()
    });
    fenced_ch(&format!("## {summ}\n\n{}", code_span(&det)), " {.details .token-usage-details}", ':')
}

/// Rewrite fenced JSON tool and usage blocks in `s` into folded `::: details` display Markdown
pub fn fmt_tools(s: &str) -> String {
    let (mut out, mut pos) = (String::with_capacity(s.len()), 0);
    for (info, body, start, end) in fenced_blocks(s) {
        if info != TOOL_INFO && info != USAGE_INFO { continue; }
        let Ok(d) = serde_json::from_str::<Value>(body) else { continue; };
        out.push_str(&s[pos..start]);
        out.push_str(&if info == TOOL_INFO { tool_md(&d) } else { usage_md(&d) });
        out.push('\n');
        pos = end;
    }
    out.push_str(&s[pos..]);
    out
}
