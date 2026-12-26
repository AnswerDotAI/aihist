//! Kernel outputs as a model reads them: a code cell's outputs, and the result of a tool call that runs code.

use serde_json::{Map, Value};
use std::mem;
#[cfg(feature = "full")] use {crate::{Caps, media}, regex::Regex, serde_json::json, std::sync::LazyLock};

/// Text mimes in reading preference order; the first one present is the one counted
pub const TEXT_MIMES: [&str; 5] = ["text/markdown", "text/html", "application/javascript", "text/latex", "text/plain"];
/// Raster MIME types that vision APIs accept, in fastcore's `IMG_MIMES` order. `media::resize` limits them to `IM_MAX`.
pub const IMG_MIMES: [&str; 3] = ["image/jpeg", "image/png", "image/webp"];

/// Multiline nbformat text (a string, or a list of strings) as one string.
pub fn text_str(v: &Value) -> String {
    match v { Value::String(s) => s.clone(), Value::Array(a) => a.iter().filter_map(Value::as_str).collect(), _ => String::new() }
}

/// The first of `mimes` that `data` has a non-empty value for, with its value, as fastcore's `preferred_out` picks it
pub fn first_mime<'a>(data: &'a Map<String, Value>, mimes: &[&'static str]) -> Option<(&'static str, &'a Value)> {
    let full = |v: &&Value| match v { Value::String(s) => !s.is_empty(), Value::Array(a) => !a.is_empty(), Value::Null => false, _ => true };
    mimes.iter().find_map(|m| data.get(*m).filter(full).map(|v| (*m, v)))
}

/// `s` without ANSI escape sequences: CSI sequences such as colours, and OSC sequences ending in BEL or `ESC \`
pub fn strip_ansi(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut chars = s.chars().peekable();
    while let Some(c) = chars.next() {
        if c != '\x1b' { out.push(c); continue; }
        match chars.next() {
            Some('[') => { while let Some(x) = chars.next() { if ('@'..='~').contains(&x) { break; } } }
            Some(']') => {
                while let Some(x) = chars.next() { if x == '\x07' { break; } if x == '\x1b' && chars.next_if_eq(&'\\').is_some() { break; } }
            }
            Some(_) | None => {}
        }
    }
    out
}

const TB_MAXLEN: usize = 180;

/// One traceback line, capped at `TB_MAXLEN`. `None` drops it, because an over-long line of `~` and `^` markers means nothing once cut. `File ` and `Cell ` locations are never cut.
fn tb_line(l: &str) -> Option<String> {
    if l.chars().count() <= TB_MAXLEN { return Some(l.to_string()); }
    if !l.trim().is_empty() && l.chars().all(|c| "~^ ".contains(c)) { return None; }
    if l.trim_start().starts_with("File ") || l.trim_start().starts_with("Cell ") { return Some(l.to_string()); }
    Some(l.chars().take(TB_MAXLEN).collect::<String>() + "…")
}

/// Traceback chunks, ANSI-stripped and joined. With `cap`, over-long lines are capped in all but the final chunk, which is the exception message and survives whole, as fastcore's `render_text` caps them.
fn traceback(tb: &[Value], cap: bool) -> String {
    let chunks: Vec<String> = tb.iter().map(|c| strip_ansi(&text_str(c))).collect();
    if !cap { return chunks.join("\n"); }
    let Some((last, rest)) = chunks.split_last() else { return String::new(); };
    rest.iter().map(|c| c.split('\n').filter_map(tb_line).collect::<Vec<_>>().join("\n")).chain([last.clone()]).collect::<Vec<_>>().join("\n")
}

/// Text kept in one rendered reply. Longer text keeps its end, where results and exception messages are.
pub const TEXT_MAX: usize = 1 << 20;

/// `text` without its middle when it's longer than `head + tail` bytes: the first `head` and the last `tail` bytes, cut at character boundaries, around a line giving the number of bytes removed.
pub fn keep_ends(text: String, head: usize, tail: usize) -> String {
    if text.len() <= head.saturating_add(tail) { return text; }
    let (a, b) = (text.floor_char_boundary(head), text.ceil_char_boundary(text.len() - tail));
    let sep = if a > 0 { "\n" } else { "" };
    format!("{}{sep}[{} bytes of output removed]\n{}", &text[..a], b - a, &text[b..])
}

/// Outputs as a model reads them
pub struct Rendered {
    /// The text outputs, tagged as `render` describes, keeping the last `TEXT_MAX` bytes
    pub text: String,
    /// The MIME type and base64 data of each displayed image, one per output at most
    pub images: Vec<(&'static str, String)>,
    /// An output's `full` flag bypasses ordinary shortening, not the tool-text ceiling
    pub full: bool,
    /// The text is a single Markdown output
    pub md: bool,
}

/// A cell's stored outputs for `render`: each output's type and fields
pub fn stored(outs: &[Value]) -> impl Iterator<Item = (&str, &Value)> { outs.iter().map(|o| (o["output_type"].as_str().unwrap_or_default(), o)) }

/// A kernel call returns a string as text. Code and MCP executions can return its Python repr instead.
#[derive(PartialEq)]
pub enum RenderMode { Mcp, Code, Call }

/// Render kernel outputs as text and images. A single plain or Markdown result stands alone; otherwise tag each output with its kind and MIME type.
/// Code and MCP unwrap a Python string repr. Only MCP caps traceback lines and wraps each full output in `𝍁…𝍁`.
pub fn render<'a>(outs: impl Iterator<Item = (&'a str, &'a Value)>, mode: RenderMode) -> Rendered { render_with(outs, mode, true) }

#[cfg(feature = "full")]
pub(crate) fn render_code_text(outs: &[Value]) -> String { render_with(stored(outs), RenderMode::Code, false).text }

fn render_with<'a>(outs: impl Iterator<Item = (&'a str, &'a Value)>, mode: RenderMode, with_images: bool) -> Rendered {
    let mcp = mode == RenderMode::Mcp;
    let mut texts: Vec<(&str, Option<&str>, String)> = vec![];
    let (mut images, mut full) = (vec![], false);
    for (typ, o) in outs {
        match typ {
            "stream" => {
                let (tag, text) = (o["name"].as_str().unwrap_or("stdout"), text_str(&o["text"]));
                if let Some((last, None, body)) = texts.last_mut() && *last == tag { body.push_str(&text) } else { texts.push((tag, None, text)) }
            }
            "error" => {
                let text = o["traceback"].as_array().map(|v| traceback(v, mcp)).filter(|s| !s.is_empty())
                    .unwrap_or_else(|| format!("{}: {}", text_str(&o["ename"]), text_str(&o["evalue"])));
                texts.push((typ, None, text));
            }
            "display_data" | "execute_result" => {
                let Some(data) = o["data"].as_object() else { continue };
                let marked = o["metadata"]["full"] == true;
                full |= marked;
                if let Some((mime, value)) = first_mime(data, &TEXT_MIMES) {
                    let mut s = text_str(value);
                    let repr = mode != RenderMode::Call && typ == "execute_result" && mime == "text/plain" && data.len() == 1;
                    if repr && let Some(shown) = py_str(&s) { s = shown }
                    s = strip_ansi(&s);
                    if marked && mcp && !s.is_empty() { s = format!("𝍁{s}𝍁") }
                    texts.push((typ, Some(mime), s));
                }
                if with_images && let Some((mime, value)) = first_mime(data, &IMG_MIMES) { images.push((mime, text_str(value))) }
            }
            _ => {}
        }
    }
    for (_, mime, body) in &mut texts { if mime.is_none() { *body = strip_ansi(&clean_cli(body)) } }
    texts.retain(|(_, _, body)| !body.is_empty());
    let md = matches!(texts[..], [(_, Some("text/markdown"), _)]);
    let text = if let [(_, None | Some("text/plain" | "text/markdown"), body)] = &mut texts[..] { mem::take(body) } else {
        texts.iter().map(|(tag, mime, body)| {
            let attr = mime.filter(|&m| m != "text/plain").map(|m| format!(" mime=\"{m}\"")).unwrap_or_default();
            format!("<{tag}{attr}>\n{}\n</{tag}>", body.trim_end_matches('\n'))
        }).collect::<Vec<_>>().join("\n")
    };
    let clipped = text.len() > TEXT_MAX;
    let mut text = keep_ends(text, 0, TEXT_MAX);
    // A cut inside a marked result leaves the closing marker in the retained tail.
    if clipped && mcp && full && text.matches('𝍁').count() % 2 == 1 { text.insert(0, '𝍁'); }
    Rendered { text, images, full, md }
}

/// The string that `s`, the repr of a Python `str`, shows; `None` when `s` is anything else
fn py_str(s: &str) -> Option<String> {
    let q = s.chars().next().filter(|c| matches!(c, '\'' | '"'))?;
    let inner = s.strip_prefix(q)?.strip_suffix(q)?;
    if !inner.contains(['\\', q]) { return Some(inner.to_owned()); }
    let mut cs = inner.chars();
    let hex = |cs: &mut std::str::Chars<'_>, n: usize| (0..n).try_fold(0u32, |acc, _| Some(acc * 16 + cs.next()?.to_digit(16)?)).and_then(char::from_u32);
    let mut out = String::with_capacity(inner.len());
    while let Some(c) = cs.next() {
        if c == q { return None; }
        out.push(if c != '\\' { c } else {
            match cs.next()? {
                'n' => '\n', 't' => '\t', 'r' => '\r', e @ ('\\' | '\'' | '"') => e, 'x' => hex(&mut cs, 2)?, 'u' => hex(&mut cs, 4)?, 'U' => hex(&mut cs, 8)?,
                _ => return None
            }
        });
    }
    Some(out)
}

/// Terminal output as it appears on screen: the last alternate screen, `\r` overwrites and `\b` backspaces
fn clean_cli(s: &str) -> String {
    let s = if s.contains("\x1b[?1049h") { match s.rsplit_once("\x1b[?1049l") { Some((_, after)) => after, None => return String::new() } } else { s };
    s.replace("\r\n", "\n").split('\n').map(|l| {
        let l = l.trim_end_matches('\r');
        let mut cs: Vec<char> = l.rsplit('\r').next().unwrap_or(l).chars().collect();
        while let Some(i) = cs.iter().position(|&c| c == '\x08') { if i == cs.len() - 1 { cs.truncate(i) } else { cs.drain(i.saturating_sub(1)..=i); } }
        cs.into_iter().collect::<String>()
    }).collect::<Vec<_>>().join("\n")
}

/// The MIME type a `ToolResponse` displays as: its content as a list of Responses content parts, which a tool result passes to the model unchanged
#[cfg(feature = "full")] pub const TOOL_RESPONSE_MIME: &str = "application/vnd.aidialog.tool-response+json";

/// A tool call's result
#[cfg(feature = "full")]
#[derive(Default)]
pub struct ToolResult {
    /// For the model: the text alone, or Responses content parts when there is media
    pub output: Value,
    /// For the stored reply, with a compact `<media>` tag for each image
    pub text: String,
    /// Never cut the stored text
    pub full: bool,
    /// The stored text is Markdown
    pub md: bool,
}

#[cfg(feature = "full")]
impl From<String> for ToolResult { fn from(text: String) -> Self { Self { output: text.clone().into(), text, ..Self::default() } } }

/// Model-input parts for `images`, each a MIME type and its base64 data: an image's `<media>` tag and the image, or a `<media-unavailable>` note when a model with `caps` can't read it
#[cfg(feature = "full")]
pub fn image_parts(images: &[(&str, String)], caps: &Caps) -> Vec<Value> { images.iter().flat_map(|(mime, b64)| media::output_item(mime, b64, caps)).collect() }

/// Model-input parts for the images in stored notebook `outs`.
#[cfg(feature = "full")]
pub fn stored_image_parts(outs: &[Value], caps: &Caps) -> Vec<Value> {
    stored(outs).filter(|(t, _)| matches!(*t, "display_data" | "execute_result")).filter_map(|(_, o)| first_mime(o["data"].as_object()?, &IMG_MIMES))
        .flat_map(|(mime, v)| media::output_item(mime, &text_str(v), caps)).collect()
}

/// A tool result from rendered output `text` and its `image_parts`. When `parts` holds no media, the result is the text, then each note. Otherwise it's the parts, then the text. `full` and `md` are `Rendered`'s flags.
#[cfg(feature = "full")]
pub fn merge(text: String, mut parts: Vec<Value>, full: bool, md: bool) -> ToolResult {
    if !parts.iter().any(|p| p["type"] != "input_text") {
        let notes = parts.iter().filter_map(|p| p["text"].as_str().map(String::from));
        let text = std::iter::once(text).chain(notes).filter(|s| !s.is_empty()).collect::<Vec<_>>().join("\n\n");
        return ToolResult { full, md, ..text.into() };
    }
    if !text.is_empty() { parts.push(media::text(text)) }
    let text = parts.iter().map(media::ctext).collect::<Vec<_>>().join("\n");
    ToolResult { output: parts.into(), text, full, md: false }
}

/// The result of a tool call from its outputs, each output's type and fields. An output whose data has `TOOL_RESPONSE_MIME` gives its Responses content parts unchanged and in order. The other outputs give the images a model with `caps` can read, shrunk to fit, then the text. `code` is true when the tool ran code, false for a kernel's `call`.
#[cfg(feature = "full")]
pub fn tool_result<'a>(outs: impl Iterator<Item = (&'a str, &'a Value)>, caps: &Caps, code: bool) -> ToolResult {
    let (given, rest): (Vec<_>, Vec<_>) = outs.partition(|(_, o)| o["data"][TOOL_RESPONSE_MIME].is_array());
    let Rendered { text, images, full, md } = render(rest.into_iter(), if code { RenderMode::Code } else { RenderMode::Call });
    let mut parts = image_parts(&images, caps);
    parts.extend(given.iter().flat_map(|(_, o)| o["data"][TOOL_RESPONSE_MIME].as_array().into_iter().flatten().cloned()));
    merge(text, parts, full, md)
}

#[cfg(feature = "full")]
static DISPLAY_ENV: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"^\\begin\{(align|equation|gather|multline|eqnarray)").expect("valid regex"));

/// Canonicalize a `text/latex` payload to `\(...\)`/`\[...\]` delimiters, or `$...$`/`$$...$$` when `dollars`
#[cfg(feature = "full")]
pub fn normalize_text_latex(s: &str, dollars: bool) -> String {
    if s.is_empty() { return String::new(); }
    let (disp, tex) = if let Some(inner) = s.strip_prefix(r"\[").and_then(|t| t.strip_suffix(r"\]")) {
        (true, inner)
    } else if let Some(inner) = s.strip_prefix(r"\(").and_then(|t| t.strip_suffix(r"\)")) {
        (false, inner)
    } else if let Some(inner) = s.strip_prefix("$$").and_then(|t| t.strip_suffix("$$")) {
        (true, inner)
    } else if let Some(inner) = s.strip_prefix('$').and_then(|t| t.strip_suffix('$')) { (false, inner) }
    else { (DISPLAY_ENV.is_match(s), s) };
    match (dollars, disp) {
        (true, true) => format!("$${tex}$$"), (true, false) => format!("${tex}$"), (false, true) => format!(r"\[{tex}\]"),
        (false, false) => format!(r"\({tex}\)")
    }
}

/// Concatenate stdout, stderr and markdown streams, keeping `error` and `execute_result` outputs at the end
#[cfg(feature = "full")]
pub(crate) fn concat_streams(outputs: &[Value]) -> Vec<Value> {
    let mut streams = ["stdout", "stderr", "markdown"].map(|name| (name, String::new()));
    let (mut res, mut last) = (vec![], vec![]);
    for out in outputs {
        let typ = out["output_type"].as_str().unwrap_or("");
        if typ == "stream" && let Some((_, text)) = streams.iter_mut().find(|(name, _)| out["name"] == *name) {
            text.push_str(&text_str(&out["text"]))
        } else if matches!(typ, "error" | "execute_result") { last.push(out.clone()) }
        else { res.push(out.clone()) }
    }
    res.extend(streams.into_iter().filter(|(_, text)| !text.is_empty()).map(|(name, text)| match name {
        "markdown" => json!({"output_type": "display_data", "data": {"text/markdown": text}, "metadata": {}}),
        _ => json!({"output_type": "stream", "name": name, "text": clean_cli(&text)}),
    }));
    res.extend(last);
    res
}

/// Preferred MIME type and content for a Jupyter output dict
#[cfg(feature = "full")]
pub(crate) fn preferred_msg_out(out: &Value, html1st: bool, include_imgs: bool) -> (&'static str, String) {
    match out["output_type"].as_str().unwrap_or("") {
        "stream" => ("text/plain", text_str(&out["text"])),
        "error" => ("text/plain", out["traceback"].as_array().map(|a| a.iter().map(text_str).collect::<Vec<_>>().join("\n")).unwrap_or_default()),
        "execute_result" | "display_data" => {
            let Some(data) = out["data"].as_object() else { return ("text/plain", String::new()); };
            let mut order: Vec<&'static str> = if html1st { vec!["text/html", "text/markdown", "application/javascript", "text/latex"] }
            else { vec!["text/markdown", "text/html", "application/javascript", "text/latex"] };
            if include_imgs { order.extend(["image/jpeg", "image/png", "image/webp", "image/svg+xml"]); }
            order.push("text/plain");
            for mt in order { if let Some(v) = data.get(mt) { let s = text_str(v); if !s.is_empty() { return (mt, s); } } }
            ("text/plain", String::new())
        }
        _ => ("text/plain", format!("Error: Failed to parse unknown output - {out}")),
    }
}

/// Plain-text rendering of a Jupyter output list, as `aidialog.dialog.render_outputs_ai`
#[cfg(feature = "full")]
pub fn render_outputs_ai(outputs: &[Value], dollars: bool) -> String {
    concat_streams(outputs).iter().map(|o| {
        let (mime, d) = preferred_msg_out(o, false, false);
        match mime {
            "text/plain" => strip_ansi(&d), "text/html" | "text/markdown" => d, "text/latex" => normalize_text_latex(&d, dollars),
            "application/javascript" => format!("<script>{d}</script>"), _ => String::new()
        }
    }).collect::<Vec<_>>().join("\n")
}

/// Render notebook outputs as Markdown: text in `output` fences, HTML in `{=html}`, Markdown inlined, images as data URIs
#[cfg(feature = "full")]
pub fn render_md(outputs: &[Value], html1st: bool) -> String {
    let (mut parts, mut buf) = (Vec::new(), String::new());
    let flush = |buf: &mut String, parts: &mut Vec<String>| {
        let trimmed = buf.trim_end();
        if !trimmed.is_empty() { parts.push(crate::reply::fenced_ch(trimmed, "output", '`')); }
        buf.clear();
    };
    for o in concat_streams(outputs) {
        let (mime, d) = preferred_msg_out(&o, html1st, true);
        if d.is_empty() { continue; }
        match mime {
            "text/plain" => {
                let s = strip_ansi(&d);
                buf.push_str(&s);
                if !s.ends_with('\n') { buf.push('\n'); }
            }
            "text/html" | "image/svg+xml" => {
                flush(&mut buf, &mut parts);
                parts.push(crate::reply::fenced_ch(d.trim(), "{=html}", '`'));
            }
            "application/javascript" => {
                flush(&mut buf, &mut parts);
                parts.push(crate::reply::fenced_ch(&format!("<script>{d}</script>"), "{=html}", '`'));
            }
            "text/markdown" | "text/latex" => {
                flush(&mut buf, &mut parts);
                parts.push(d.trim().to_owned());
            }
            "image/jpeg" | "image/png" | "image/webp" => {
                flush(&mut buf, &mut parts);
                let b64: String = d.split_whitespace().collect();
                parts.push(format!("![](data:{mime};base64,{b64})"));
            }
            _ => {}
        }
    }
    flush(&mut buf, &mut parts);
    parts.join("\n\n")
}

/// Concise ANSI-stripped text for outputs, wrapped in XML-ish tags when multiple outputs appear
#[cfg(feature = "full")]
pub fn render_text(outputs: &[Value], html1st: bool, cap_tb: bool) -> String {
    let mut items: Vec<(String, String)> = Vec::new();
    for out in concat_streams(outputs) {
        let typ = out["output_type"].as_str().unwrap_or("");
        let (mime, raw) = if typ == "error" && cap_tb {
            ("text/plain", traceback(out["traceback"].as_array().map(Vec::as_slice).unwrap_or_default(), true))
        } else { preferred_msg_out(&out, html1st, false) };
        let d = strip_ansi(&raw);
        if d.is_empty() { continue; }
        let tag = if typ == "stream" { out["name"].as_str().unwrap_or("stream") } else { typ };
        let attr = if matches!(typ, "execute_result" | "display_data") && mime != "text/plain" { format!(r#" mime="{mime}""#) } else { String::new() };
        let body = if d.ends_with('\n') { format!("\n{d}") } else { format!("\n{d}\n") };
        items.push((d, format!("<{tag}{attr}>{body}</{tag}>")));
    }
    if items.is_empty() { return String::new(); }
    if items.len() == 1 { return items.remove(0).0; }
    items.into_iter().map(|(_, tagged)| tagged).collect::<Vec<_>>().join("\n")
}
