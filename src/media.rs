//! Files in model input: MIME detection, text documents, media tags, resizing images, and Responses content parts.

use base64::Engine;
use serde_json::{Value, json};
use std::path::Path;

use crate::Caps;

/// The HTTP client, notebook filename and optional gateway root used to read linked media.
pub struct Context<'a> { pub http: &'a reqwest::Client, pub root: Option<&'a Path>, pub path: &'a Path }

/// Read a base64 data URL, HTTP(S) URL or notebook-relative file. A gateway root enables its `/static/` namespace and checked filesystem access; without one, ordinary absolute paths retain their meaning.
pub async fn load(reference: &str, ctx: &Context<'_>) -> Result<Vec<u8>, String> {
    if reference.starts_with("data:") {
        let (header, data) = reference.split_once(',').ok_or("invalid data URL")?;
        if !header.split(';').any(|p| p == "base64") { return Err("media data URL must be base64".into()); }
        return decode(data);
    }
    if reference.starts_with("http://") || reference.starts_with("https://") {
        let res = ctx.http.get(reference).send().await.map_err(|e| e.to_string())?.error_for_status().map_err(|e| e.to_string())?;
        return res.bytes().await.map(|b| b.to_vec()).map_err(|e| e.to_string());
    }
    let raw = reference.split('?').next().unwrap_or(reference);
    let local = percent_encoding::percent_decode_str(raw).decode_utf8().map_err(|e| e.to_string())?;
    let path = match ctx.root {
        Some(root) => {
            let path = if let Some(p) = local.strip_prefix("/static/") { p.into() } else {
                if Path::new(local.as_ref()).is_absolute() { return Err("use /static/ or a dialog-relative media path".into()); }
                ctx.path.parent().unwrap_or(Path::new("")).join(local.as_ref())
            };
            crate::paths::realpath(root, &path.to_string_lossy())?
        }
        None => ctx.path.parent().unwrap_or(Path::new("")).join(local.as_ref()),
    };
    std::fs::read(path).map_err(|e| e.to_string())
}

/// Largest image area, in pixels, sent to a model: four OpenAI high-detail tiles
pub const IM_MAX: u32 = 768 * 768;
pub use crate::output::IMG_MIMES;
/// The note for media of a type the model can't read, with `{mime}` standing for the type
pub const UNSUPPORTED: &str =
    "An unsupported media type was included in the context: {mime}. Please instruct the user to switch to a model that supports this media type.";

/// Whether media of type `mime` can go into model input: the raster images in `IMG_MIMES`, PDF, audio and video
pub fn readable(mime: &str) -> bool { IMG_MIMES.contains(&mime) || mime == "application/pdf" || mime.starts_with("audio/") || mime.starts_with("video/") }

/// Text document MIME types; unknown binary formats are not decoded as text.
pub fn text_file(mime: &str) -> bool {
    mime.starts_with("text/") || matches!(
        mime, "application/json" | "application/toml" | "application/yaml" | "application/x-yaml" | "application/xml" | "application/javascript"
            | "application/sql"
    ) || mime.ends_with("+json") || mime.ends_with("+xml")
}

fn file_mime(reference: &str) -> Option<&str> {
    if let Some(data) = reference.strip_prefix("data:") { return data.split_once(';').map(|(mime, _)| mime); }
    let path = reference.split('?').next().unwrap_or(reference);
    if Path::new(path).extension().and_then(|ext| ext.to_str()).is_some_and(|ext| ext.eq_ignore_ascii_case("qmd")) { Some("text/markdown") }
    else { mime_guess::from_path(path).first_raw() }
}

/// The MIME type of `d` from its leading bytes: PDF, common audio and video formats, and images.
pub fn detect_mime(d: &[u8]) -> Option<&'static str> {
    let at = |pos: usize, sig: &[u8]| d.get(pos..pos + sig.len()) == Some(sig);
    let sub = |sig: &[u8]| d.get(8..8 + sig.len()) == Some(sig);
    Some(if at(0, b"%PDF") { "application/pdf" }
    else if at(0, b"RIFF") {
        if sub(b"WAVE") { "audio/wav" } else if sub(b"AVI ") { "video/avi" } else if sub(b"WEBP") { "image/webp" } else { return None; }
    } else if at(0, b"ID3") || at(0, b"\xff\xfb") || at(0, b"\xff\xf3") { "audio/mp3" }
    else if at(0, b"FORM") {
        if sub(b"AIFF") { "audio/aiff" } else { return None; }
    } else if at(0, b"OggS") { "audio/ogg" }
    else if at(0, b"fLaC") { "audio/flac" }
    else if at(4, b"ftyp") { if sub(b"3gp") { "video/3gpp" }
    else { "video/mp4" } }
    else if at(0, b"\x1a\x45\xdf") { "video/webm" }
    else if at(0, b"FLV") { "video/x-flv" }
    else if at(0, b"\x30\x26\xb2\x75") { "video/wmv" }
    else if at(0, b"\x00\x00\x01\xb3") { "video/mpeg" }
    else if at(0, b"\x89PNG\r\n\x1a\n") { "image/png" }
    else if at(0, b"\xff\xd8\xff") { "image/jpeg" }
    else if at(0, b"GIF87a") || at(0, b"GIF89a") { "image/gif" }
    else if at(0, b"BM") { "image/bmp" }
    else if at(0, b"II*\0") || at(0, b"MM\0*") { "image/tiff" }
    else { return None; })
}

/// Can a model with `caps` read media of type `mime`? `caps.input_modalities` lists the kinds it reads besides text:
/// `image`, `pdf`, `audio` or `video`.
pub fn supported(mime: &str, caps: &Caps) -> bool {
    let kind = match mime.split('/').next() { _ if mime == "application/pdf" => "pdf", Some(k @ ("image" | "audio" | "video")) => k, _ => return false };
    caps.input_modalities.iter().any(|k| k == kind)
}

fn lanczos3(x: f64) -> f64 {
    let ax = x.abs();
    if ax == 0.0 { return 1.0; }
    if ax >= 3.0 { return 0.0; }
    let px = std::f64::consts::PI * ax;
    (px.sin() / px) * ((px / 3.0).sin() / (px / 3.0))
}

fn lanczos_weights(old_len: usize, new_len: usize) -> Vec<(usize, Vec<f32>)> {
    let ratio = old_len as f64 / new_len as f64;
    let scale = ratio.max(1.0);
    let radius = 3.0 * scale;
    (0..new_len).map(|i| {
        let center = (i as f64 + 0.5) * ratio - 0.5;
        let left = (center - radius).floor().max(0.0) as usize;
        let right = (center + radius).ceil().min((old_len - 1) as f64) as usize;
        let mut ws: Vec<f64> = (left..=right).map(|j| lanczos3((j as f64 - center) / scale)).collect();
        let sum: f64 = ws.iter().sum();
        if sum.abs() > 1e-12 {
            for w in &mut ws { *w /= sum; }
            (left, ws.into_iter().map(|w| w as f32).collect())
        } else {
            (center.round().clamp(0.0, (old_len - 1) as f64) as usize, vec![1.0])
        }
    }).collect()
}

fn resample(src: &[u8], w: usize, h: usize, nw: usize, nh: usize, ch: usize) -> Vec<u8> {
    let xw = lanczos_weights(w, nw);
    let mut tmp = vec![0f32; nw * h * ch];
    for y in 0..h {
        let srow = &src[y * w * ch..(y + 1) * w * ch];
        let trow = &mut tmp[y * nw * ch..(y + 1) * nw * ch];
        for (x, (left, ws)) in xw.iter().enumerate() {
            let mut acc = [0f32; 4];
            for (k, &wt) in ws.iter().enumerate() {
                let p = &srow[(*left + k) * ch..];
                for c in 0..ch { acc[c] += p[c] as f32 * wt; }
            }
            trow[x * ch..(x + 1) * ch].copy_from_slice(&acc[..ch]);
        }
    }
    let yw = lanczos_weights(h, nh);
    let mut dst = vec![0u8; nw * nh * ch];
    for (y, (top, ws)) in yw.iter().enumerate() {
        let drow = &mut dst[y * nw * ch..(y + 1) * nw * ch];
        for x in 0..nw {
            let mut acc = [0f32; 4];
            for (k, &wt) in ws.iter().enumerate() {
                let p = &tmp[((*top + k) * nw + x) * ch..];
                for c in 0..ch { acc[c] += p[c] * wt; }
            }
            for c in 0..ch { drow[x * ch + c] = acc[c].round().clamp(0.0, 255.0) as u8; }
        }
    }
    dst
}

/// `data` with its area limited to `max` pixels, in the same format. Other media are unchanged.
pub fn resize(data: Vec<u8>, mime: &str, max: u32) -> Result<Vec<u8>, String> {
    if !IMG_MIMES.contains(&mime) { return Ok(data); }
    let src_mime = detect_mime(&data).unwrap_or(mime);
    let (buf, w, h, ch) = match src_mime {
        "image/png" => {
            let mut dec = png::Decoder::new(std::io::Cursor::new(&data));
            dec.set_transformations(png::Transformations::EXPAND | png::Transformations::STRIP_16);
            let mut reader = dec.read_info().map_err(|e| e.to_string())?;
            let (w, h) = (reader.info().width, reader.info().height);
            if (w as f64) * (h as f64) <= max as f64 { return Ok(data); }
            let mut buf = vec![0u8; reader.output_buffer_size().ok_or("png image too large")?];
            let info = reader.next_frame(&mut buf).map_err(|e| e.to_string())?;
            buf.truncate(info.buffer_size());
            let ch = match info.color_type {
                png::ColorType::Grayscale => 1,
                png::ColorType::GrayscaleAlpha => 2,
                png::ColorType::Rgb => 3,
                png::ColorType::Rgba => 4,
                other => return Err(format!("unsupported png color type {other:?}")),
            };
            (buf, w, h, ch)
        }
        "image/jpeg" => {
            use zune_jpeg::zune_core::{bytestream::ZCursor, colorspace::ColorSpace, options::DecoderOptions};
            let mut dec = zune_jpeg::JpegDecoder::new_with_options(ZCursor::new(data.as_slice()), DecoderOptions::default().set_strict_mode(false));
            dec.decode_headers().map_err(|e| e.to_string())?;
            let (w, h) = dec.dimensions().ok_or("missing jpeg dimensions")?;
            let (w, h) = (w as u32, h as u32);
            if (w as f64) * (h as f64) <= max as f64 { return Ok(data); }
            let out_cs = if dec.input_colorspace() == Some(ColorSpace::Luma) { ColorSpace::Luma } else { ColorSpace::RGB };
            dec.set_options(dec.options().jpeg_set_out_colorspace(out_cs));
            let buf = dec.decode().map_err(|e| e.to_string())?;
            (buf, w, h, if out_cs == ColorSpace::Luma { 1 } else { 3 })
        }
        "image/webp" => {
            let mut dec = image_webp::WebPDecoder::new(std::io::Cursor::new(&data)).map_err(|e| e.to_string())?;
            let (w, h) = dec.dimensions();
            if (w as f64) * (h as f64) <= max as f64 { return Ok(data); }
            let ch = if dec.has_alpha() { 4 } else { 3 };
            let mut buf = vec![0u8; dec.output_buffer_size().ok_or("webp image too large")?];
            dec.read_image(&mut buf).map_err(|e| e.to_string())?;
            (buf, w, h, ch)
        }
        other => return Err(format!("unsupported image format {other}")),
    };
    let s = (max as f64 / (w as f64 * h as f64)).sqrt();
    let (nw, nh) = (((w as f64 * s) as u32).max(1), ((h as f64 * s) as u32).max(1));
    let resized = resample(&buf, w as usize, h as usize, nw as usize, nh as usize, ch);
    let mut out = Vec::new();
    match mime {
        "image/png" => {
            let mut enc = png::Encoder::new(&mut out, nw, nh);
            enc.set_color(match ch { 1 => png::ColorType::Grayscale, 2 => png::ColorType::GrayscaleAlpha, 3 => png::ColorType::Rgb, _ => png::ColorType::Rgba });
            enc.set_depth(png::BitDepth::Eight);
            let mut writer = enc.write_header().map_err(|e| e.to_string())?;
            writer.write_image_data(&resized).map_err(|e| e.to_string())?;
        }
        "image/jpeg" => {
            let jw = u16::try_from(nw).map_err(|_| "jpeg width exceeds 65535")?;
            let jh = u16::try_from(nh).map_err(|_| "jpeg height exceeds 65535")?;
            let enc = jpeg_encoder::Encoder::new(&mut out, 75);
            match ch {
                1 => enc.encode(&resized, jw, jh, jpeg_encoder::ColorType::Luma),
                2 => {
                    let luma: Vec<u8> = resized.chunks_exact(2).map(|p| p[0]).collect();
                    enc.encode(&luma, jw, jh, jpeg_encoder::ColorType::Luma)
                }
                3 => enc.encode(&resized, jw, jh, jpeg_encoder::ColorType::Rgb),
                _ => enc.encode(&resized, jw, jh, jpeg_encoder::ColorType::Rgba),
            }.map_err(|e| e.to_string())?;
        }
        "image/webp" => {
            let enc = image_webp::WebPEncoder::new(&mut out);
            match ch {
                1 => {
                    let rgb: Vec<u8> = resized.iter().flat_map(|&g| [g, g, g]).collect();
                    enc.encode(&rgb, nw, nh, image_webp::ColorType::Rgb8)
                }
                2 => {
                    let rgba: Vec<u8> = resized.chunks_exact(2).flat_map(|p| [p[0], p[0], p[0], p[1]]).collect();
                    enc.encode(&rgba, nw, nh, image_webp::ColorType::Rgba8)
                }
                3 => enc.encode(&resized, nw, nh, image_webp::ColorType::Rgb8),
                _ => enc.encode(&resized, nw, nh, image_webp::ColorType::Rgba8),
            }.map_err(|e| e.to_string())?;
        }
        other => return Err(format!("unknown image format {other}")),
    }
    Ok(out)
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

/// Model-input parts for an output image given as notebook base64. The image's id is its `img_id`, or "unknown" when the base64 doesn't decode.
pub fn output_item(mime: &str, b64: &str, caps: &Caps) -> Vec<Value> {
    let data = decode(b64);
    let id = data.as_deref().map_or_else(|_| "unknown".into(), img_id);
    item("output", &id, data, Some(mime), caps)
}

/// A Responses `input_text` part
pub fn text(s: impl Into<String>) -> Value { json!({"type": "input_text", "text": s.into()}) }

/// The text that stands for Responses content part `p` in a stored tool result, as aidialog's `ctext` writes it:
/// a text part's text, or a compact tag such as `<media input_image image/png>`
pub fn ctext(p: &Value) -> String {
    let typ = p["type"].as_str().unwrap_or_default();
    if typ == "input_text" { return p["text"].as_str().unwrap_or_default().into(); }
    if let Some(mime) = p["mime"].as_str() { return format!("<media {typ} {mime}>"); }
    let url = ["image_url", "video_url", "file_data"].iter().find_map(|k| p[*k].as_str()).unwrap_or_default();
    match url.strip_prefix("data:").and_then(|u| u.split_once(';')) { Some((mime, _)) => format!("<media {typ} {mime}>"), None => format!("<media {typ}>") }
}

/// The Responses content part holding media `data` of type `mime`
pub fn part(mime: &str, data: &[u8]) -> Value {
    let url = format!("data:{mime};base64,{}", base64::engine::general_purpose::STANDARD.encode(data));
    match mime.split('/').next() {
        Some("image") => json!({"type": "input_image", "image_url": url}),
        Some("video") => json!({"type": "input_video", "video_url": url}),
        Some("audio") => json!({"type": "input_audio", "text": url, "mime": mime}),
        _ => {
            json!({"type": "input_file", "file_data": url, "filename": format!("upload.{}", mime.rsplit('/').next().unwrap_or_default())})
        }
    }
}

/// Bytes from notebook base64 text, which may be wrapped across lines
pub fn decode(s: &str) -> Result<Vec<u8>, String> {
    let s: String = s.split_whitespace().collect();
    base64::engine::general_purpose::STANDARD.decode(s).map_err(|e| e.to_string())
}

/// Model-input parts for one media item: the item's tag, then its data. Missing, unrecognised or unsupported data gives one `<media-unavailable>` tag instead. `mime` overrides detection.
pub fn item(typ: &str, id: &str, data: Result<Vec<u8>, String>, mime: Option<&str>, caps: &Caps) -> Vec<Value> {
    let mut known = mime;
    let res = data.and_then(|data| {
        let mime = mime.or_else(|| detect_mime(&data)).or_else(|| file_mime(id)).ok_or("unsupported or unknown media type")?;
        known = Some(mime);
        if text_file(mime) {
            let source = std::str::from_utf8(&data).map_err(|_| "text file is not valid UTF-8")?;
            if source.len() > crate::output::TEXT_MAX { return Err("text file exceeds the input text limit; read selected sections with a tool".into()); }
            return Ok(vec![text(format!("<file{}{}>{}</file>", xml_attr("name", id), xml_attr("mime", mime), escape(source)))]);
        }
        if !supported(mime, caps) { return Err(UNSUPPORTED.replace("{mime}", mime)); }
        let data = resize(data, mime, IM_MAX)?;
        Ok(vec![text(tag(typ, id, mime)), part(mime, &data)])
    });
    res.unwrap_or_else(|e| vec![text(unavailable(typ, id, &e, known))])
}
