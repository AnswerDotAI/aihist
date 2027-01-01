//! Kernel outputs as a model reads them: a code cell's outputs, and the result of a tool call that runs code.

use nbmini::output::{RenderMode, render_with};
#[cfg(feature = "full")] use nbmini::output::{Rendered, image_payload, render};
pub use nbmini::output::{normalize_text_latex, stored};

#[cfg(feature = "full")] use crate::{Caps, media};
use serde::Serialize;
use serde_json::Value;

pub(crate) fn render_code_text(outs: &[Value]) -> String { render_with(stored(outs), RenderMode::Code, false).text }

/// The MIME type a `ToolResponse` displays as: its content as a list of Responses content parts, which a tool result passes to the model unchanged
#[cfg(feature = "full")] pub const TOOL_RESPONSE_MIME: &str = "application/vnd.aidialog.tool-response+json";

/// A tool call's result
#[derive(Default, Serialize)]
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

impl From<String> for ToolResult { fn from(text: String) -> Self { Self { output: text.clone().into(), text, ..Self::default() } } }

/// Model-input parts for `images`, each a MIME type and its base64 data: an image's `<media>` tag and the image, or a `<media-unavailable>` note when a model with `caps` can't read it
#[cfg(feature = "full")]
pub fn image_parts(images: &[(&str, String)], caps: &Caps) -> Vec<Value> { images.iter().flat_map(|(mime, b64)| media::output_item(mime, b64, caps)).collect() }

#[cfg(feature = "full")]
pub(crate) fn stored_image_raw(outs: &[Value], caps: &Caps) -> Vec<media::Part> {
    stored(outs).filter(|(t, _)| matches!(*t, "display_data" | "execute_result")).filter_map(|(_, o)| image_payload(o))
        .flat_map(|(mime, b64)| media::output_item_parts(mime, &b64, caps)).collect()
}

/// Model-input parts for the images in stored notebook `outs`.
#[cfg(feature = "full")]
pub fn stored_image_parts(outs: &[Value], caps: &Caps) -> Vec<Value> { media::Part::into_responses(stored_image_raw(outs, caps)) }

/// A tool result from rendered output `text` and its `image_parts`. When `parts` holds no media, the result is the text, then each note. Otherwise it's the parts, then the text. `full` and `md` are `nbmini::output::Rendered`'s flags.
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
