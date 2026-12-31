//! Approximate token counts for cells: a character-class estimate calibrated against o200k, plus fixed charges for images and PDF pages. Counts are derived on demand, never stored.

use regex::bytes::Regex;
use serde_json::{Map, Value, json};
use std::io::Read;
use std::sync::LazyLock;

use nbmini::{output::strip_ansi, text_str};

/// Tokens charged per raster image, whatever its size
pub const IMG_TOKENS: u64 = 1200;
/// Tokens charged per PDF page
pub const PDF_PAGE_TOKENS: u64 = 2663;
pub use nbmini::output::{TEXT_MIMES, first_mime};

/// Approximate tokens in `text`, within about 20% of o200k for most notebook cells. A run of ASCII alphanumerics counts one token up to 12 chars; longer runs count `len/1.7` with a digit in them (hex, base64, hashes) and `len/5` without; digit-only runs count `len/3`. Any other non-space character counts one, a run of the same character once.
pub fn count(text: &str) -> u64 {
    let mut n = 0.0f64;
    let mut it = text.chars().peekable();
    while let Some(c) = it.next() {
        if c.is_ascii_alphanumeric() || c == '_' {
            let (mut len, mut digits, mut has_digit) = (1.0f64, c.is_ascii_digit(), c.is_ascii_digit());
            while let Some(&d) = it.peek() && (d.is_ascii_alphanumeric() || d == '_') {
                it.next();
                len += 1.0;
                if d.is_ascii_digit() { has_digit = true } else { digits = false }
            }
            n += if digits { (len / 3.0).ceil() } else if len <= 12.0 { 1.0 } else if has_digit { len / 1.7 } else { len / 5.0 };
        } else if !c.is_whitespace() {
            while it.peek() == Some(&c) { it.next(); }
            n += 1.0;
        }
    }
    n.round() as u64
}

static PDF_COUNT: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?s)/Type\s*/Pages[^>]*?/Count\s+(\d+)|/Count\s+(\d+)[^>]*?/Type\s*/Pages").expect("a valid regex"));
static OBJ_STM: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"(?s)/Type\s*/ObjStm.*?stream\r?\n").expect("a valid regex"));

/// Maximum bytes inflated from one PDF `/ObjStm` stream when scanning for page counts.
const MAX_OBJ_STM: u64 = 16 * 1024 * 1024;

fn scan_pages(b: &[u8]) -> u64 {
    PDF_COUNT.captures_iter(b).filter_map(|c| c.get(1).or(c.get(2)).and_then(|m| std::str::from_utf8(m.as_bytes()).ok()?.parse::<u64>().ok())).max()
        .unwrap_or(0)
}

/// Page count of PDF `b`: the largest `/Count` on a `/Pages` node, in the clear or inside an inflated object stream.
pub fn pdf_pages(b: &[u8]) -> u64 {
    let (mut best, mut buf) = (scan_pages(b), Vec::new());
    for m in OBJ_STM.find_iter(b) {
        buf.clear();
        let _ = flate2::read::ZlibDecoder::new(&b[m.end()..]).take(MAX_OBJ_STM).read_to_end(&mut buf);
        best = best.max(scan_pages(&buf));
    }
    best
}

/// Tokens for a mime bundle, an output's `data` or one attachment: its preferred text as text, `IMG_TOKENS` per raster image, `PDF_PAGE_TOKENS` per page of a PDF.
pub fn bundle(data: &Map<String, Value>) -> u64 {
    let text = first_mime(data, &TEXT_MIMES).map_or(0, |(_, v)| count(&text_str(v)));
    let media: u64 = data.iter().map(|(mime, v)| match mime.as_str() {
        "application/pdf" => pdf_pages(&crate::media::decode(&text_str(v)).unwrap_or_default()) * PDF_PAGE_TOKENS,
        m if m.starts_with("image/") && m != "image/svg+xml" => IMG_TOKENS, _ => 0
    }).sum();
    text + media
}

/// Tokens for a code cell's outputs: stream text, ANSI-stripped tracebacks, and each rich output's bundle.
pub fn outputs(outs: &[Value]) -> u64 {
    outs.iter().map(|o| match o["output_type"].as_str() {
        Some("stream") => count(&text_str(&o["text"])),
        Some("error") => o["traceback"].as_array().map_or(0, |tb| tb.iter().map(|l| count(&strip_ansi(&text_str(l)))).sum()),
        _ => o["data"].as_object().map_or(0, bundle),
    }).sum()
}

fn att_tokens(atts: Option<&Map<String, Value>>) -> u64 { atts.into_iter().flat_map(|m| m.values()).filter_map(Value::as_object).map(bundle).sum() }

/// `tokens` for `cell`: `source` always, `outputs` when the cell has them, and `attachments` when `atts`, the cell's attachments as `cells::stored_atts` finds them, has any
pub fn cell(cell: &Value, atts: Option<&Map<String, Value>>) -> Value {
    let mut t = json!({"source": count(&text_str(&cell["source"]))});
    if let Some(outs) = cell["outputs"].as_array() { t["outputs"] = outputs(outs).into(); }
    if let Some(atts) = atts.filter(|m| !m.is_empty()) { t["attachments"] = att_tokens(Some(atts)).into(); }
    t
}

pub(crate) fn total_parts(cell: &Value, atts: Option<&Map<String, Value>>, include_outputs: bool) -> u64 {
    let outs = if include_outputs { cell["outputs"].as_array().map_or(0, |o| outputs(o)) } else { 0 };
    count(&text_str(&cell["source"])) + outs + att_tokens(atts)
}

/// The sum of `cell`'s token counts
pub fn total(cell: &Value, atts: Option<&Map<String, Value>>) -> u64 { total_parts(cell, atts, true) }
