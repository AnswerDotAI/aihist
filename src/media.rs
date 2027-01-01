//! Files in model input: MIME detection, text documents, media tags, resizing images, and Responses content parts.

use base64::Engine;
use serde_json::{Value, json};
use std::{borrow::Cow, collections::{HashMap, HashSet}, path::{Path, PathBuf}};

pub use crate::img::resize;
use crate::{Caps, img};

/// Prefetched remote `http(s)://` media payloads (bytes or fetch error) keyed by URL.
pub type Fetched = HashMap<String, Result<Vec<u8>, String>>;

/// Notebook filename, optional gateway served root, and prefetched remote media used to read linked `#ai` media.
#[derive(Copy, Clone)]
pub struct Context<'a> { pub root: Option<&'a Path>, pub path: &'a Path, pub fetched: &'a Fetched }

/// Whether `reference` is an `http://` or `https://` URL.
pub fn is_remote(reference: &str) -> bool { reference.starts_with("http://") || reference.starts_with("https://") }

/// Deduplicated `http(s)://` URLs from `refs`, in first-seen order.
pub fn remote_urls(refs: impl IntoIterator<Item = String>) -> Vec<String> {
    let mut seen = HashSet::new();
    refs.into_iter().filter(|u| is_remote(u) && seen.insert(u.clone())).collect()
}

fn realpath(root: &Path, rel: &str) -> Result<PathBuf, String> {
    use std::path::Component::{CurDir, ParentDir, RootDir};
    let root = root.canonicalize().map_err(|e| e.to_string())?;
    let mut path = root.clone();
    for part in Path::new(rel).components() {
        match part {
            RootDir | CurDir => (),
            ParentDir => { path.pop(); }
            part => {
                path.push(part);
                match path.canonicalize() {
                    Ok(real) => path = real, Err(e) if e.kind() == std::io::ErrorKind::NotFound && !path.is_symlink() => (), Err(e) => return Err(e.to_string())
                }
            }
        }
        if !path.starts_with(&root) { return Err("path escapes the served root".into()); }
    }
    Ok(path)
}

/// Split a `data:[<mime>][;...],<payload>` URL into `(mime, is_base64, payload)`.
fn split_data_url(url: &str) -> Option<(Option<&str>, bool, &str)> {
    let (header, data) = url.strip_prefix("data:")?.split_once(',')?;
    let mut params = header.split(';');
    let mime = params.next().map(str::trim).filter(|m| !m.is_empty());
    let b64 = params.any(|p| p.trim().eq_ignore_ascii_case("base64"));
    Some((mime, b64, data))
}

/// Read a base64 data URL, prefetched HTTP(S) URL or notebook-relative file. A gateway root enables its `/static/` namespace and checked filesystem access; without one, ordinary absolute paths retain their meaning.
pub fn load(reference: &str, ctx: &Context<'_>) -> Result<Vec<u8>, String> {
    if reference.starts_with("data:") {
        let (_, b64, data) = split_data_url(reference).ok_or("invalid data URL")?;
        if !b64 { return Err("media data URL must be base64".into()); }
        return decode(data);
    }
    if is_remote(reference) { return ctx.fetched.get(reference).cloned().unwrap_or_else(|| Err(format!("remote media not fetched: {reference}"))); }
    let raw = reference.split('?').next().unwrap_or(reference);
    let local = percent_encoding::percent_decode_str(raw).decode_utf8().map_err(|e| e.to_string())?;
    let path = match ctx.root {
        Some(root) => {
            let path = if let Some(p) = local.strip_prefix("/static/") { p.into() } else {
                if Path::new(local.as_ref()).is_absolute() { return Err("use /static/ or a dialog-relative media path".into()); }
                ctx.path.parent().unwrap_or(Path::new("")).join(local.as_ref())
            };
            realpath(root, &path.to_string_lossy())?
        }
        None => ctx.path.parent().unwrap_or(Path::new("")).join(local.as_ref()),
    };
    std::fs::read(path).map_err(|e| e.to_string())
}

/// Largest image area, in pixels, sent to a model: four OpenAI high-detail tiles
pub const IM_MAX: u32 = 768 * 768;
pub use nbmini::output::IMG_MIMES;
/// The note for media of a type the model can't read, with `{mime}` standing for the type
pub const UNSUPPORTED: &str =
    "An unsupported media type was included in the context: {mime}. Please instruct the user to switch to a model that supports this media type.";

fn modality(mime: &str) -> Option<&'static str> {
    if IMG_MIMES.contains(&mime) { Some("image") }
    else if mime == "application/pdf" { Some("pdf") }
    else if mime.starts_with("audio/") { Some("audio") }
    else if mime.starts_with("video/") { Some("video") }
    else { None }
}

/// Whether media of type `mime` can go into model input: the raster images in `IMG_MIMES`, PDF, audio and video
pub fn readable(mime: &str) -> bool { modality(mime).is_some() }

/// Text document MIME types; unknown binary formats are not decoded as text.
pub fn text_file(mime: &str) -> bool {
    mime.starts_with("text/") || matches!(
        mime, "application/json" | "application/toml" | "application/yaml" | "application/x-yaml" | "application/xml" | "application/javascript"
            | "application/sql"
    ) || mime.ends_with("+json") || mime.ends_with("+xml")
}

fn file_mime(reference: &str) -> Option<&str> {
    if reference.starts_with("data:") { return split_data_url(reference).and_then(|(m, _, _)| m); }
    let path = reference.split('?').next().unwrap_or(reference);
    if Path::new(path).extension().and_then(|ext| ext.to_str()).is_some_and(|ext| ext.eq_ignore_ascii_case("qmd")) { Some("text/markdown") }
    else { mime_guess::from_path(path).first_raw() }
}

/// The leading bytes of PDF, common audio and video formats, and images. `?` stands for any byte. The first match wins.
const SIGNATURES: &[(&[u8], &str)] = &[
    (b"%PDF", "application/pdf"), (b"RIFF????WAVE", "audio/wav"), (b"RIFF????AVI ", "video/avi"), (b"RIFF????WEBP", "image/webp"), (b"ID3", "audio/mp3"),
    (b"\xff\xfb", "audio/mp3"), (b"\xff\xf3", "audio/mp3"), (b"FORM????AIFF", "audio/aiff"), (b"OggS", "audio/ogg"), (b"fLaC", "audio/flac"),
    (b"????ftyp3gp", "video/3gpp"), (b"????ftyp", "video/mp4"), (b"\x1a\x45\xdf", "video/webm"), (b"FLV", "video/x-flv"), (b"\x30\x26\xb2\x75", "video/wmv"),
    (b"\x00\x00\x01\xb3", "video/mpeg"), (b"\x89PNG\r\n\x1a\n", "image/png"), (b"\xff\xd8\xff", "image/jpeg"), (b"GIF87a", "image/gif"),
    (b"GIF89a", "image/gif"), (b"BM", "image/bmp"), (b"II*\0", "image/tiff"), (b"MM\0*", "image/tiff"),
];

/// The MIME type of `d` from its leading bytes
pub fn detect_mime(d: &[u8]) -> Option<&'static str> {
    let starts = |sig: &[u8]| d.len() >= sig.len() && sig.iter().zip(d).all(|(s, b)| *s == b'?' || s == b);
    SIGNATURES.iter().find(|(sig, _)| starts(sig)).map(|(_, mime)| *mime)
}

/// Can a model with `caps` read media of type `mime`? `caps.input_modalities` lists the kinds it reads besides text:
/// `image`, `pdf`, `audio` or `video`. Raster images are limited to `IMG_MIMES`.
pub fn supported(mime: &str, caps: &Caps) -> bool { modality(mime).is_some_and(|kind| caps.input_modalities.iter().any(|k| k == kind)) }

/// One content part of a user turn: text, or raw media bytes with their MIME type.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Part { Text(String), Media { mime: String, data: Vec<u8> } }

impl Part {
    /// Encode as a Responses API content part (`input_text`, `input_image`, `input_video`, `input_audio`, or `input_file`).
    pub fn into_response(self) -> Value { match self { Self::Text(s) => text(s), Self::Media { mime, data } => part(&mime, &data) } }
    pub(crate) fn into_responses(parts: Vec<Self>) -> Vec<Value> { parts.into_iter().map(Self::into_response).collect() }
}

/// `s` with `&`, `<` and `>` escaped for XML
pub fn escape(s: &str) -> String { s.replace('&', "&amp;").replace('<', "&lt;").replace('>', "&gt;") }

/// ` name="value"`, quoted and escaped as fastcore's `to_xml` does: single quotes when `value` has a `"`
pub fn xml_attr(name: &str, value: &str) -> String {
    let v = escape(value);
    if v.contains('"') { format!(" {name}='{}'", v.replace('\'', "&#39;")) } else { format!(" {name}=\"{v}\"") }
}

/// The `<media>` tag that names the media part after it
pub fn tag(typ: &str, id: &str, mime: &str) -> String { format!("<media{}{}{}></media>", xml_attr("id", id), xml_attr("type", typ), xml_attr("mime", mime)) }

/// A `<media-unavailable>` tag, telling the model it can't see this media
pub fn unavailable(typ: &str, id: &str, reason: &str, mime: Option<&str>) -> String {
    let mime = mime.map(|m| xml_attr("mime", m)).unwrap_or_default();
    format!(
        "<media-unavailable{}{}{}{mime}>The user included this media, but it was not available to the AI. Tell the user that you cannot see it.</media-unavailable>",
        xml_attr("id", id), xml_attr("type", typ), xml_attr("reason", reason)
    )
}

/// A short id for output image `data`: the first 8 characters of its base32 MD5
pub fn img_id(data: &[u8]) -> String { use md5::{Digest, Md5}; data_encoding::BASE32.encode(&Md5::digest(data))[..8].into() }

pub(crate) fn output_item_parts(mime: &str, b64: &str, caps: &Caps) -> Vec<Part> {
    let data = decode(b64);
    let id = data.as_deref().map_or_else(|_| "unknown".into(), img_id);
    item_parts("output", &id, data, Some(mime), caps)
}

/// Model-input parts for an output image given as notebook base64. The image's id is its `img_id`, or "unknown" when the base64 doesn't decode.
pub fn output_item(mime: &str, b64: &str, caps: &Caps) -> Vec<Value> { Part::into_responses(output_item_parts(mime, b64, caps)) }

/// A Responses `input_text` part
pub fn text(s: impl Into<String>) -> Value { json!({"type": "input_text", "text": s.into()}) }

/// Parse a base64 `data:<mime>[;...];base64,<payload>` URL into `(mime, b64)`.
pub fn parse_data_url(url: &str) -> Option<(&str, &str)> { let (Some(mime), true, data) = split_data_url(url)? else { return None }; Some((mime, data)) }

/// The text that stands for Responses content part `p` in a stored tool result, as aidialog's `ctext` writes it:
/// a text part's text, or a compact tag such as `<media input_image image/png>`
pub fn ctext(p: &Value) -> String {
    let typ = p["type"].as_str().unwrap_or_default();
    if matches!(typ, "input_text" | "output_text") { return p["text"].as_str().unwrap_or_default().into(); }
    if let Some(mime) = p["mime"].as_str() { return format!("<media {typ} {mime}>"); }
    let url = ["image_url", "video_url", "file_data"].iter().find_map(|k| p[*k].as_str()).unwrap_or_default();
    match split_data_url(url).and_then(|(m, _, _)| m) { Some(mime) => format!("<media {typ} {mime}>"), None => format!("<media {typ}>") }
}

/// The Responses content part holding media `data` of type `mime`
pub fn part(mime: &str, data: &[u8]) -> Value {
    let url = format!("data:{mime};base64,{}", base64::engine::general_purpose::STANDARD.encode(data));
    let (kind, format) = mime.split_once('/').unwrap_or_default();
    match kind {
        "image" => json!({"type": "input_image", "image_url": url}), "video" => json!({"type": "input_video", "video_url": url}),
        "audio" => json!({"type": "input_audio", "text": url, "mime": mime}),
        _ => json!({"type": "input_file", "file_data": url, "filename": format!("upload.{format}")})
    }
}

/// Bytes from notebook base64 text, which may be wrapped across lines
pub fn decode(s: &str) -> Result<Vec<u8>, String> {
    let clean = if s.bytes().any(|b| b.is_ascii_whitespace() || b == 0x0b || b >= 0x80) { Cow::Owned(s.split_whitespace().collect::<String>()) }
    else { Cow::Borrowed(s) };
    base64::engine::general_purpose::STANDARD.decode(clean.as_bytes()).map_err(|e| e.to_string())
}

pub(crate) fn item_parts(typ: &str, id: &str, data: Result<Vec<u8>, String>, mime: Option<&str>, caps: &Caps) -> Vec<Part> {
    let mut known = mime;
    let res = data.and_then(|data| {
        let mime = mime.or_else(|| detect_mime(&data)).or_else(|| file_mime(id)).ok_or("unsupported or unknown media type")?;
        known = Some(mime);
        if text_file(mime) {
            let source = std::str::from_utf8(&data).map_err(|_| "text file is not valid UTF-8")?;
            if source.len() > nbmini::output::TEXT_MAX { return Err("text file exceeds the input text limit; read selected sections with a tool".into()); }
            return Ok(vec![Part::Text(format!("<file{}{}>{}</file>", xml_attr("name", id), xml_attr("mime", mime), escape(source)))]);
        }
        if !supported(mime, caps) { return Err(UNSUPPORTED.replace("{mime}", mime)); }
        let (data, mime) = if IMG_MIMES.contains(&mime) { img::resize(data, IM_MAX)? } else { (data, mime) };
        Ok(vec![Part::Text(tag(typ, id, mime)), Part::Media { mime: mime.into(), data }])
    });
    res.unwrap_or_else(|e| vec![Part::Text(unavailable(typ, id, &e, known))])
}

/// Model-input parts for one media item: the item's tag, then its data. Missing, unrecognised or unsupported data gives one `<media-unavailable>` tag instead. `mime` overrides detection.
pub fn item(typ: &str, id: &str, data: Result<Vec<u8>, String>, mime: Option<&str>, caps: &Caps) -> Vec<Value> {
    Part::into_responses(item_parts(typ, id, data, mime, caps))
}
