//! The Python extension, `aihist._core`. JSON values cross as strings, which the `aihist` package encodes and decodes.

use aihist::{Caps, cells, export, input, media, output, reply, tokens};
use pyo3::{exceptions::PyValueError, prelude::*, types::PyDict};
use serde_json::Value;
use std::path::{Path, PathBuf};

fn de<T: serde::de::DeserializeOwned>(s: &str) -> PyResult<T> { serde_json::from_str(s).map_err(|e| PyValueError::new_err(e.to_string())) }
fn ser(v: impl serde::Serialize) -> String { serde_json::to_string(&v).expect("values serialize") }

fn fetch_urls(urls: &[String], fetch: Option<&Bound<'_, PyAny>>) -> PyResult<media::Fetched> {
    let Some(f) = fetch.filter(|_| !urls.is_empty()) else { return Ok(media::Fetched::new()) };
    let d: Bound<'_, PyDict> = f.call1((urls,))?.extract()?;
    let mut out = media::Fetched::with_capacity(d.len());
    for (k, v) in d.iter() {
        let val = if let Ok(b) = v.extract::<&[u8]>() { Ok(b.to_vec()) } else { Err(v.extract::<String>()?) };
        out.insert(k.extract()?, val);
    }
    Ok(out)
}

/// Responses input items for the prompt that `prompt`, an `input::Prompt` as JSON, describes
#[pyfunction]
#[pyo3(signature = (prompt, media_path=None, fetch=None))]
fn build(py: Python<'_>, prompt: &str, media_path: Option<PathBuf>, fetch: Option<&Bound<'_, PyAny>>) -> PyResult<String> {
    let p: input::Prompt = de(prompt)?;
    let path = media_path.as_deref().filter(|p| !p.as_os_str().is_empty()).unwrap_or_else(|| Path::new(&p.path));
    let plan = py.detach(|| input::plan(&p)).map_err(PyValueError::new_err)?;
    let fetched = fetch_urls(plan.remote_urls(), fetch)?;
    Ok(py.detach(|| ser(plan.finish(&media::Context { root: None, path, fetched: &fetched }))))
}

/// Model-input parts for one cell: its media followed by its XML.
#[pyfunction]
#[pyo3(signature = (cell, caps, media_path=None, fetch=None))]
fn cell_parts(py: Python<'_>, cell: &str, caps: &str, media_path: Option<PathBuf>, fetch: Option<&Bound<'_, PyAny>>) -> PyResult<String> {
    let (cell, caps): (Value, Caps) = (de(cell)?, de(caps)?);
    let input = cells::CellInput::new(&cell);
    let fetched = fetch_urls(&media::remote_urls(input.links.iter().cloned()), fetch)?;
    let path = media_path.as_deref().unwrap_or(Path::new(""));
    Ok(py.detach(|| ser(input.parts(None, &caps, &media::Context { root: None, path, fetched: &fetched }, false))))
}

/// Full transcript with prompt envelopes or bare prompts and a path per source cell.
#[pyfunction]
fn transcript(py: Python<'_>, nb: &str, caps: &str, paths: Vec<Option<PathBuf>>, plain: bool, chat: bool, fetch: &Bound<'_, PyAny>) -> PyResult<String> {
    let (nb, caps) = (de(nb)?, de(caps)?);
    let plan = py.detach(|| input::transcript(&nb, &caps, &paths)).map_err(PyValueError::new_err)?;
    let fetched = fetch_urls(plan.remote_urls(), Some(fetch))?;
    let ctx = media::Context { root: None, path: Path::new(""), fetched: &fetched };
    Ok(py.detach(|| if chat { ser(plan.chat(&ctx, plain)) } else { ser(plan.turns(&ctx, plain)) }))
}

/// Sorted unique references from a prompt's prefit context.
#[pyfunction]
#[pyo3(signature = (nb, prompt, crafts="[]"))]
fn references(nb: &str, prompt: &str, crafts: &str) -> PyResult<String> {
    Ok(ser(input::references(&de(nb)?, prompt, &de::<Vec<input::Craft>>(crafts)?).map_err(PyValueError::new_err)?))
}

/// Cell `cell` as the XML a model reads
#[pyfunction]
fn cell_xml(cell: &str) -> PyResult<String> { let cell = de(cell)?; Ok(cells::xml(&cell, &cells::msg(&cell))) }

/// `data` with its area limited to `max` pixels; non-image bytes are unchanged
#[pyfunction]
fn resize(data: Vec<u8>, max: u32) -> PyResult<Vec<u8>> {
    if max == 0 { return Err(PyValueError::new_err("max pixels must be > 0")); }
    if media::detect_mime(&data).is_none_or(|m| !media::IMG_MIMES.contains(&m)) { return Ok(data); }
    media::resize(data, max).map(|(b, _)| b).map_err(PyValueError::new_err)
}

/// The MIME type of `data` from its leading bytes
#[pyfunction]
fn detect_mime(data: &[u8]) -> Option<&'static str> { media::detect_mime(data) }

/// Page count of PDF `data`
#[pyfunction]
fn pdf_pages(data: &[u8]) -> u64 { tokens::pdf_pages(data) }

/// Approximate tokens in `text`
#[pyfunction]
fn count_tokens(text: &str) -> u64 { tokens::count(text) }

/// The result of a tool call from its notebook `outputs`, as `{output, text, full, md}`. `code` is true when the tool ran code, so a lone `str` repr reads as the string.
#[pyfunction]
#[pyo3(signature = (outputs, caps, code=false))]
fn tool_result(outputs: &str, caps: &str, code: bool) -> PyResult<String> {
    let outs: Vec<Value> = de(outputs)?;
    Ok(ser(output::tool_result(output::stored(&outs), &de(caps)?, code)))
}

/// The prose and tool calls of saved reply `text`, as blocks
#[pyfunction]
fn parse_reply(text: &str) -> String { ser(reply::parse(text)) }

/// Saved reply as canonical aidialog messages. Split parallel calls for transcript editors.
#[pyfunction]
fn reply_messages(text: &str, alternating: bool) -> String {
    ser(reply::messages(&reply::parse(text), if alternating { reply::Layout::Alternating } else { reply::Layout::Grouped }))
}

/// `text` split at its tool blocks, as `(text before, block JSON)` pairs, with `None` for the text after the last
#[pyfunction]
fn tool_segments(text: &str) -> String { ser(reply::segments(text)) }

/// `text` with the stored result of call `id` replaced by `result`, kept whole. Every other byte stays as it was.
#[pyfunction]
fn set_result(text: &str, id: &str, result: &str) -> String { reply::set_result(text, id, result) }

/// `text` without its fenced blocks whose info string is in `infos`
#[pyfunction]
fn strip_blocks(text: &str, infos: Vec<String>) -> String { reply::strip_blocks(text, &infos.iter().map(String::as_str).collect::<Vec<_>>()) }

/// Display Markdown for one parsed `{.tool}` block JSON string
#[pyfunction]
fn tool_md(block: &str) -> PyResult<String> { Ok(reply::tool_md(&de(block)?)) }

/// Display Markdown for one parsed `{.usage}` block JSON string
#[pyfunction]
fn usage_md(block: &str) -> PyResult<String> { Ok(reply::usage_md(&de(block)?)) }

/// Rewrite fenced JSON tool and usage blocks in `text` into folded `::: details` display Markdown
#[pyfunction]
fn fmt_tools(text: &str) -> String { reply::fmt_tools(text) }

/// One cell from notebook JSON `nb` as Markdown; `None` for empty code
#[pyfunction]
#[pyo3(signature = (nb, language="python", weave=false))]
fn msg2md(nb: &str, language: &str, weave: bool) -> PyResult<Option<String>> {
    let nb: Value = de(nb)?;
    let cell = nb["cells"].as_array().and_then(|c| c.first()).ok_or_else(|| PyValueError::new_err("missing cell"))?;
    Ok(export::msg2md_in(Some(&nb), cell, language, weave))
}

/// A notebook JSON as one Markdown document
#[pyfunction]
#[pyo3(signature = (nb, language="python", exportfilter=false, weave=false))]
fn dlg2md(nb: &str, language: &str, exportfilter: bool, weave: bool) -> PyResult<String> { Ok(export::dlg2md_nb(&de(nb)?, language, exportfilter, weave)) }

/// Input source or plain-text output for one cell JSON
#[pyfunction]
#[pyo3(signature = (cell, part="input"))]
fn msg2text(cell: &str, part: &str) -> PyResult<String> { export::msg2text(&de(cell)?, part).map_err(PyValueError::new_err) }

/// Marked exported Python code, or a full commented Python transcript when `full`
#[pyfunction]
#[pyo3(signature = (cells, full=false))]
fn msgs2py(cells: &str, full: bool) -> PyResult<String> { Ok(export::msgs2py(&de::<Vec<Value>>(cells)?, full)) }

/// A turn's reply as it streams in
#[pyclass]
struct Reply(reply::Reply);

#[pymethods]
impl Reply {
    #[new]
    fn new() -> Self { Self(reply::Reply::default()) }
    /// Add text the model wrote, returning the text to show
    fn text(&mut self, delta: &str) -> String { self.0.text(delta) }
    /// Show that the model is thinking
    fn thinking(&mut self) -> String { self.0.thinking() }
    fn begin(&mut self, call: &str) -> PyResult<String> { Ok(self.0.begin(de(call)?)) }
    #[pyo3(signature = (id, text, md, full))]
    fn complete(&mut self, id: Option<&str>, text: String, md: bool, full: bool) -> String {
        self.0.complete(id, output::ToolResult { text, md, full, ..Default::default() })
    }
    /// The reply to store. A `note` ends a reply cut short.
    #[pyo3(signature = (note=None))]
    fn finish(&self, note: Option<&str>) -> String { self.0.finish(note, false) }
}

#[pymodule]
mod _core {
    #[pymodule_export]
    use super::{
        Reply, build, cell_parts, cell_xml, count_tokens, detect_mime, dlg2md, fmt_tools, msg2md, msg2text, msgs2py, parse_reply, pdf_pages, references,
        reply_messages, resize, set_result, strip_blocks, tool_md, tool_result, tool_segments, transcript, usage_md,
    };
    #[allow(non_upper_case_globals)] #[pymodule_export] const __version__: &str = env!("CARGO_PKG_VERSION");
    #[pymodule_export] const IM_MAX: u32 = aihist::media::IM_MAX;
    #[pymodule_export] const IMG_TOKENS: u64 = aihist::tokens::IMG_TOKENS;
    #[pymodule_export] const UNSUPPORTED: &str = aihist::media::UNSUPPORTED;
    #[pymodule_export] const USAGE_INFO: &str = aihist::reply::USAGE_INFO;
}
