#[cfg(feature = "full")] use base64::{Engine, engine::general_purpose::STANDARD};
#[cfg(feature = "full")] use serde_json::{Map, Value, json};
#[cfg(feature = "full")] use std::io::Write;

use aihist::output::keep_ends;
#[cfg(feature = "full")] use aihist::tokens::{IMG_TOKENS, PDF_PAGE_TOKENS, bundle, cell, count, pdf_pages};
#[cfg(feature = "full")] use aihist::{dlg2md_nb, msg2md_in, msg2text, msgs2py};

#[test]
fn keep_ends_cuts_the_middle_at_char_boundaries() {
    assert_eq!(keep_ends("short".into(), 5, 5), "short");
    let kept = keep_ends("€ab€cd€".into(), 4, 5);
    assert_eq!(kept, "€a\n[4 bytes of output removed]\ncd€");
}

#[cfg(feature = "full")]
#[test]
fn counts_by_character_class() {
    assert_eq!(count("def fetch_daily(lat, lon): pass"), 9);
    assert_eq!(count("**======turn: 8======**"), 7);
    assert_eq!(count("2024-01-01"), 6);
    assert_eq!(count("iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAAAAAA6fptVAAAACklEQVR4nG"), 34);
    assert_eq!(count("  \n\t"), 0);
}

#[cfg(feature = "full")]
#[test]
fn pdf_pages_reads_clear_and_object_streams() {
    assert_eq!(pdf_pages(b"%PDF-1.4\n1 0 obj << /Type /Pages /Kids [] /Count 3 >> endobj"), 3);
    let mut z = flate2::write::ZlibEncoder::new(vec![], flate2::Compression::default());
    z.write_all(b"1 0 << /Type /Pages /Count 7 >>").unwrap();
    let mut pdf = b"%PDF-1.5\n2 0 obj << /Type /ObjStm /N 1 /First 4 >> stream\n".to_vec();
    pdf.extend(z.finish().unwrap());
    pdf.extend(b"\nendstream endobj");
    assert_eq!(pdf_pages(&pdf), 7);
    assert_eq!(pdf_pages(b"not a pdf"), 0);
}

#[cfg(feature = "full")]
#[test]
fn media_charge_by_constant() {
    let data: Map<String, Value> = serde_json::from_value(json!({"text/plain": "<Figure>", "image/png": "aGk="})).unwrap();
    assert_eq!(bundle(&data), IMG_TOKENS + count("<Figure>"));
    let pdf = STANDARD.encode(b"%PDF-1.4 << /Type /Pages /Count 2 >>");
    let data: Map<String, Value> = serde_json::from_value(json!({"application/pdf": pdf})).unwrap();
    assert_eq!(bundle(&data), 2 * PDF_PAGE_TOKENS);
    let cell_v = json!({"id": "c", "cell_type": "markdown", "source": "# hi"});
    assert_eq!(cell(&cell_v, None), json!({"source": 2}));
}

#[cfg(feature = "full")]
#[test]
fn markdown_text_and_python_exports() {
    let reply = "Before.\n\n```json {.tool}\n{\"id\":\"t1\",\"name\":\"py\",\"args\":{\"code\":\"1+1\"},\"result\":\"2\"}\n```\n\nDone. ![](attachment:reply%20plot.png)";
    let nb = json!({
        "cells": [
            {
                "id": "n1", "cell_type": "markdown", "metadata": {},
                "source": "# Results ![p](attachment:a.png)",
                "attachments": {"a.png": {"image/png": "AAAA"}}
            }, {
                "id": "c1", "cell_type": "code", "metadata": {"nbdev": {"export": "true"}},
                "source": "x = 1",
                "outputs": [{"output_type": "stream", "name": "stdout", "text": "ok\n"}]
            }, {
                "id": "p1", "cell_type": "code", "metadata": {"solveit_ai": true, "pinned": true},
                "source": "%%prompt\nCheck",
                "outputs": [{"output_type": "display_data", "metadata": {}, "data": {"text/markdown": reply}}]
            }
        ],
        "metadata": {"attachments": {"p1": {"reply plot.png": {"image/png": "BBBB"}}}}
    });
    let doc = dlg2md_nb(&nb, "python", false, false);
    assert!(doc.contains("data:image/png;base64,AAAA"));
    assert!(doc.contains("data:image/png;base64,BBBB"));
    assert!(doc.contains("::: {.details .tool-usage-details}"));
    assert!(doc.contains("```python\nx = 1\n```"));
    assert!(!dlg2md_nb(&nb, "python", true, false).contains("::: prompt"));
    assert_eq!(msg2md_in(Some(&nb), &nb["cells"][1], "python", true).as_deref(), Some("ok\n"));
    assert_eq!(msg2text(&nb["cells"][1], "output").unwrap(), "ok\n");
    assert_eq!(msg2text(&nb["cells"][2], "output").unwrap(), "Before.\n\n\nDone. ![](attachment:reply%20plot.png)");
    assert!(msg2text(&nb["cells"][1], "bad").is_err());
    let cells = nb["cells"].as_array().unwrap();
    assert_eq!(msgs2py(cells, false), "x = 1");
    let full = msgs2py(cells, true);
    assert!(full.contains("# --- Cell: p1 (prompt) ---") && full.contains("#> ok") && full.contains("# --- Assistant Response ---"));
}

#[cfg(feature = "full")]
#[test]
fn resize_scales_png_jpeg_and_webp_and_keeps_small_images() {
    let px_rgba: Vec<u8> = (0..16 * 12).flat_map(|i| [(i % 256) as u8, 80, 160, 200]).collect();
    let px_rgb: Vec<u8> = (0..16 * 12).flat_map(|i| [(i % 256) as u8, 80, 160]).collect();
    let px_luma: Vec<u8> = (0..16 * 12).map(|i| (i % 256) as u8).collect();
    let mut png_bytes = Vec::new();
    let mut pe = png::Encoder::new(&mut png_bytes, 16, 12);
    pe.set_color(png::ColorType::Rgba);
    pe.set_depth(png::BitDepth::Eight);
    pe.write_header().unwrap().write_image_data(&px_rgba).unwrap();
    let mut png_gray = Vec::new();
    let mut pg = png::Encoder::new(&mut png_gray, 16, 12);
    pg.set_color(png::ColorType::Grayscale);
    pg.set_depth(png::BitDepth::Eight);
    pg.write_header().unwrap().write_image_data(&px_luma).unwrap();
    let mut jpg_bytes = Vec::new();
    jpeg_encoder::Encoder::new(&mut jpg_bytes, 85).encode(&px_rgb, 16, 12, jpeg_encoder::ColorType::Rgb).unwrap();
    let mut webp_bytes = Vec::new();
    image_webp::WebPEncoder::new(&mut webp_bytes).encode(&px_rgba, 16, 12, image_webp::ColorType::Rgba8).unwrap();

    for (raw, mime) in [(&png_bytes, "image/png"), (&png_gray, "image/png"), (&jpg_bytes, "image/jpeg"), (&webp_bytes, "image/webp")] {
        assert_eq!(aihist::media::resize(raw.clone(), mime, 16 * 12).unwrap(), *raw);
        let out = aihist::media::resize(raw.clone(), mime, 48).unwrap();
        assert_eq!(aihist::media::detect_mime(&out), Some(mime));
        let (w, h) = match mime {
            "image/png" => { let r = png::Decoder::new(std::io::Cursor::new(&out)).read_info().unwrap(); (r.info().width, r.info().height) }
            "image/jpeg" => {
                let mut d = zune_jpeg::JpegDecoder::new(zune_jpeg::zune_core::bytestream::ZCursor::new(out.as_slice()));
                d.decode_headers().unwrap();
                let (w, h) = d.dimensions().unwrap();
                (w as u32, h as u32)
            }
            _ => image_webp::WebPDecoder::new(std::io::Cursor::new(&out)).unwrap().dimensions(),
        };
        assert_eq!((w, h), (8, 6));
    }
    assert!(aihist::media::resize(b"not an image".to_vec(), "image/png", 48).is_err());
}
