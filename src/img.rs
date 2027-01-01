//! Raster image decoding, area-bounded premultiplied Lanczos-3 resampling, and encoding.
//!
//! Direct codecs + handwritten streaming Lanczos-3 are deliberate (measured on 12 MP 4000x3000 -> 887x665,
//! `dist` LTO+stripped arm64):
//! - `image` 0.25: unconditionally pulls `moxcms` + `pxfm` (+185k LoC), copies JPEG buffers, widens 1-3ch to `Rgba32F`.
//! - `fast_image_resize` 6.2: +7 crates, 26k LoC / 726 `unsafe`, +513 KB arm64 (~750-900 KB x86_64) via `resize_typed`
//!   (+2.10 MB via `Resizer::resize` / 512 KiB `RECIP_ALPHA16`); 14 ms RGB8 / 17 ms RGBA8 vs 21 ms / 49 ms here.
//! - `resize`: lacks native 2-channel `LA8`.
//!
//! This vertical-first streaming resampler is ~65 LoC, +17 KB, 48 KB scratch, `f32` premultiplied alpha, 0 extra deps, 0 `unsafe`.

use std::io::Cursor;

use crate::media::detect_mime;

fn fits(w: u32, h: u32, max: u32) -> Result<bool, String> {
    if w == 0 || h == 0 { Err("empty image".into()) } else { Ok(u64::from(w) * u64::from(h) <= u64::from(max)) }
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
    let (scale, radius) = (ratio.max(1.0), 3.0 * ratio.max(1.0));
    (0..new_len).map(|i| {
        let center = (i as f64 + 0.5) * ratio - 0.5;
        let (left, right) = ((center - radius).floor().max(0.0) as usize, (center + radius).ceil().min((old_len - 1) as f64) as usize);
        let ws: Vec<f64> = (left..=right).map(|j| lanczos3((j as f64 - center) / scale)).collect();
        let inv = 1.0 / ws.iter().sum::<f64>();
        (left, ws.into_iter().map(|w| (w * inv) as f32).collect())
    }).collect()
}

fn resample_ch<const CH: usize>(src: &[u8], w: usize, h: usize, nw: usize, nh: usize) -> Vec<u8> {
    let (yw, xw) = (lanczos_weights(h, nh), lanczos_weights(w, nw));
    let (mut row, mut dst) = (vec![0f32; w * CH], vec![0u8; nw * nh * CH]);
    for (y, (top, ws)) in yw.iter().enumerate() {
        row.fill(0.0);
        for (k, &wt) in ws.iter().enumerate() {
            let srow = &src[(*top + k) * w * CH..(*top + k + 1) * w * CH];
            if CH.is_multiple_of(2) {
                for (r, s) in row.as_chunks_mut::<CH>().0.iter_mut().zip(srow.as_chunks::<CH>().0) {
                    let a = s[CH - 1] as f32;
                    let af = (a / 255.0) * wt;
                    for c in 0..CH - 1 { r[c] += s[c] as f32 * af; }
                    r[CH - 1] += a * wt;
                }
            } else { for (r, &s) in row.iter_mut().zip(srow) { *r += s as f32 * wt; } }
        }
        let drow = &mut dst[y * nw * CH..(y + 1) * nw * CH];
        for (x, (left, xws)) in xw.iter().enumerate() {
            let mut acc = [0f32; CH];
            for (k, &wt) in xws.iter().enumerate() { let p = &row[(*left + k) * CH..]; for c in 0..CH { acc[c] += p[c] * wt; } }
            let d = &mut drow[x * CH..];
            let (n, inv) = if CH.is_multiple_of(2) {
                let a = acc[CH - 1].clamp(0.0, 255.0);
                d[CH - 1] = a.round() as u8;
                if d[CH - 1] == 0 { continue; }
                (CH - 1, 255.0 / a)
            } else { (CH, 1.0) };
            for c in 0..n { d[c] = (acc[c] * inv).round().clamp(0.0, 255.0) as u8; }
        }
    }
    dst
}

/// `data` with its area limited to `max` pixels, returning `(bytes, mime)`. Keeps the detected format
/// except resized opaque lossy WebPs, which re-encode as JPEG (avoiding lossless VP8L bloat).
pub fn resize(data: Vec<u8>, max: u32) -> Result<(Vec<u8>, &'static str), String> {
    if max == 0 { return Err("max pixels must be > 0".into()); }
    let src_mime = detect_mime(&data).ok_or("unsupported or unknown image format")?;
    let (buf, w, h, ch, dst_mime) = match src_mime {
        "image/png" => {
            let mut dec = png::Decoder::new(Cursor::new(&data));
            dec.set_transformations(png::Transformations::EXPAND | png::Transformations::STRIP_16);
            let mut reader = dec.read_info().map_err(|e| e.to_string())?;
            let (w, h) = (reader.info().width, reader.info().height);
            if fits(w, h, max)? { return Ok((data, src_mime)); }
            let ch = match reader.output_color_type().0 {
                png::ColorType::Grayscale => 1, png::ColorType::GrayscaleAlpha => 2, png::ColorType::Rgb => 3, png::ColorType::Rgba => 4,
                other => return Err(format!("unsupported png color type {other:?}"))
            };
            let mut buf = vec![0u8; reader.output_buffer_size().ok_or("png image too large")?];
            let info = reader.next_frame(&mut buf).map_err(|e| e.to_string())?;
            buf.truncate(info.buffer_size());
            (buf, info.width, info.height, ch, "image/png")
        }
        "image/jpeg" => {
            use zune_jpeg::zune_core::{bytestream::ZCursor, colorspace::ColorSpace, options::DecoderOptions};
            let mut dec = zune_jpeg::JpegDecoder::new_with_options(ZCursor::new(data.as_slice()), DecoderOptions::default().set_strict_mode(false));
            dec.decode_headers().map_err(|e| e.to_string())?;
            let (w, h) = dec.dimensions().map(|(w, h)| (w as u32, h as u32)).ok_or("missing jpeg dimensions")?;
            if fits(w, h, max)? { return Ok((data, src_mime)); }
            let luma = dec.input_colorspace() == Some(ColorSpace::Luma);
            let ch = if luma { 1 } else { 3 };
            dec.set_options(dec.options().jpeg_set_out_colorspace(if luma { ColorSpace::Luma } else { ColorSpace::RGB }));
            (dec.decode().map_err(|e| e.to_string())?, w, h, ch, "image/jpeg")
        }
        "image/webp" => {
            let mut dec = image_webp::WebPDecoder::new(Cursor::new(&data)).map_err(|e| e.to_string())?;
            let (w, h) = dec.dimensions();
            if fits(w, h, max)? { return Ok((data, src_mime)); }
            let ch = if dec.has_alpha() { 4 } else { 3 };
            let dst = if dec.is_lossy() && ch == 3 { "image/jpeg" } else { "image/webp" };
            let mut buf = vec![0u8; dec.output_buffer_size().ok_or("webp image too large")?];
            dec.read_image(&mut buf).map_err(|e| e.to_string())?;
            (buf, w, h, ch, dst)
        }
        other => return Err(format!("unsupported image format {other}")),
    };
    let s = (max as f64 / (w as f64 * h as f64)).sqrt();
    let (nw, nh) = (((w as f64 * s) as u32).clamp(1, max), ((h as f64 * s) as u32).clamp(1, max));
    let (wu, hu, nwu, nhu) = (w as usize, h as usize, nw as usize, nh as usize);
    let pixels = match ch {
        1 => resample_ch::<1>(&buf, wu, hu, nwu, nhu), 2 => resample_ch::<2>(&buf, wu, hu, nwu, nhu), 3 => resample_ch::<3>(&buf, wu, hu, nwu, nhu),
        _ => resample_ch::<4>(&buf, wu, hu, nwu, nhu)
    };
    let mut out = Vec::new();
    match dst_mime {
        "image/png" => {
            let mut enc = png::Encoder::new(&mut out, nw, nh);
            enc.set_color(match ch {
                1 => png::ColorType::Grayscale, 2 => png::ColorType::GrayscaleAlpha, 3 => png::ColorType::Rgb, _ => png::ColorType::Rgba
            });
            enc.set_depth(png::BitDepth::Eight);
            enc.write_header().map_err(|e| e.to_string())?.write_image_data(&pixels).map_err(|e| e.to_string())?;
        }
        "image/jpeg" => {
            let (jw, jh) = (u16::try_from(nw).map_err(|_| "jpeg width exceeds 65535")?, u16::try_from(nh).map_err(|_| "jpeg height exceeds 65535")?);
            let color = if ch == 1 { jpeg_encoder::ColorType::Luma } else { jpeg_encoder::ColorType::Rgb };
            jpeg_encoder::Encoder::new(&mut out, 75).encode(&pixels, jw, jh, color).map_err(|e| e.to_string())?;
        }
        _ => {
            let color = if ch == 4 { image_webp::ColorType::Rgba8 } else { image_webp::ColorType::Rgb8 };
            image_webp::WebPEncoder::new(&mut out).encode(&pixels, nw, nh, color).map_err(|e| e.to_string())?;
        }
    }
    Ok((out, dst_mime))
}
