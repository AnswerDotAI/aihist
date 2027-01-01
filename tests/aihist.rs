#[cfg(feature = "full")] use base64::{Engine, engine::general_purpose::STANDARD};
#[cfg(feature = "full")] use serde_json::Map;
use serde_json::{Value, json};
use std::borrow::Cow;
#[cfg(feature = "full")] use std::io::Write;

use aihist::cells::{CellRefs, att_entry, home_atts, refs, stored_atts, unhome_atts};
#[cfg(feature = "full")] use aihist::tokens::{IMG_TOKENS, PDF_PAGE_TOKENS, bundle, cell, count, pdf_pages};
use aihist::{dlg2md_nb, msg2md_in, msg2text, msgs2py, tool_md};

#[test]
fn cell_refs_and_attachment_homing() {
    let prompt = json!({
        "cell_type": "code", "metadata": {"solveit_ai": true},
        "source": "%%prompt\n$`x` $``$`y` !`ls` &`bad &`good` &`[a, b.c]` &`[]` &`[ , ]` $`unclosed",
        "outputs": [{"output_type": "display_data", "data": {"text/markdown": "&`ignored_prompt_out`"}}]
    });
    assert_eq!(refs(&prompt), CellRefs { vars: vec!["x".into(), "y".into()], cmds: vec!["ls".into()], tools: vec!["good".into(), "a".into(), "b.c".into()] });
    let md = json!({"cell_type": "markdown", "source": "$`v` !`c` &`m.tool`"});
    assert_eq!(refs(&md), CellRefs { vars: vec![], cmds: vec![], tools: vec!["m.tool".into()] });
    let code = json!({
        "cell_type": "code", "source": "&`src_ignored`",
        "outputs": [
            {"output_type": "stream", "name": "stdout", "text": "&`stream_ignored`"},
            {"output_type": "display_data", "data": {"text/plain": "&`plain_ignored`"}},
            {"output_type": "execute_result", "data": {"text/markdown": "&`out_tool`"}}
        ]
    });
    assert_eq!(refs(&code), CellRefs { vars: vec![], cmds: vec![], tools: vec!["out_tool".into()] });

    let md_only = json!({"cells": [{"id": "n1", "cell_type": "markdown", "attachments": {"a.png": {"image/png": "AA"}}}], "metadata": {}});
    assert!(matches!(home_atts(&md_only), Cow::Borrowed(_)));

    let no_id = json!({"cells": [{"cell_type": "code", "attachments": {"x.png": {"image/png": "XX"}}}, {"id": "", "cell_type": "code", "attachments": {"y.png": {"image/png": "YY"}}}], "metadata": {}});
    assert!(matches!(home_atts(&no_id), Cow::Borrowed(_)));

    let nb = json!({
        "cells": [
            {"id": "n1", "cell_type": "markdown", "attachments": {"a.png": {"image/png": "AA"}}},
            {"id": "c1", "cell_type": "code", "attachments": {"p.png": {"image/png": "BB"}}}, {"id": "c2", "cell_type": "code", "attachments": {}},
            {"id": "c3", "cell_type": "code", "attachments": null}, {"cell_type": "code", "attachments": {"no_id.png": {"image/png": "DD"}}},
            {"id": "", "cell_type": "code", "attachments": {"empty_id.png": {"image/png": "EE"}}}
        ],
        "metadata": {"attachments": {"c0": {"old.png": {"image/png": "CC"}}, "c2": {"stale2.png": {"image/png": "S2"}}, "c3": {"stale3.png": {"image/png": "S3"}}}}
    });
    let homed = home_atts(&nb);
    assert!(matches!(homed, Cow::Owned(_)));
    assert!(homed["cells"][1].get("attachments").is_none() && homed["cells"][2].get("attachments").is_none() && homed["cells"][3].get("attachments").is_none());
    assert_eq!(homed["cells"][0]["attachments"]["a.png"]["image/png"], "AA");
    assert_eq!(homed["cells"][4]["attachments"]["no_id.png"]["image/png"], "DD");
    assert_eq!(homed["cells"][5]["attachments"]["empty_id.png"]["image/png"], "EE");
    assert_eq!(homed["metadata"]["attachments"]["c0"]["old.png"]["image/png"], "CC");
    assert_eq!(homed["metadata"]["attachments"]["c1"]["p.png"]["image/png"], "BB");
    assert!(
        homed["metadata"]["attachments"].get("c2").is_none()
            && homed["metadata"]["attachments"].get("c3").is_none()
            && homed["metadata"]["attachments"].get("").is_none()
    );

    let mut restored = homed.into_owned();
    restored["cells"][2]["attachments"] = json!({});
    unhome_atts(&mut restored);
    assert!(restored["metadata"].get("attachments").is_none());
    assert_eq!(restored["cells"][1]["attachments"]["p.png"]["image/png"], "BB");
    assert!(restored["cells"][2].get("attachments").is_none() && restored["cells"][3].get("attachments").is_none());

    let mut malformed = json!({"cells": null, "metadata": {"attachments": {"c1": {"p.png": {"image/png": "BB"}}}}});
    unhome_atts(&mut malformed);
    assert_eq!(malformed["metadata"]["attachments"]["c1"]["p.png"]["image/png"], "BB");

    let nb = json!({"cells": [{"id": "c", "cell_type": "code", "attachments": {}}], "metadata": {"attachments": {"c": {"a": {"image/png": "BB"}}}}});
    assert_eq!(att_entry(&stored_atts(Some(&nb), &nb["cells"][0]).unwrap()["a"]), Some(("image/png", &json!("BB"))));
}

#[test]
fn tool_md_collapses_newline_runs() {
    let md = tool_md(&json!({"name": "f", "args": {"a": "x\n  \n  y\n  ", "b": "\n\n\n", "c": "p\r\nq"}, "result": ""}));
    assert!(md.contains(r#"a="x¶  y¶  ""#) && md.contains(r#"b="¶""#) && md.contains(r#"c="p\r¶q""#));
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
    let objstm = |id, body: &[u8]| {
        let mut z = flate2::write::ZlibEncoder::new(vec![], flate2::Compression::default());
        z.write_all(body).unwrap();
        [format!("{id} 0 obj << /Type /ObjStm /N 1 /First 4 >> stream\n").into_bytes(), z.finish().unwrap(), b"\nendstream endobj\n".to_vec()].concat()
    };
    assert_eq!(pdf_pages(b"%PDF-1.4\n1 0 obj << /Type /Pages /Kids [] /Count 3 >> endobj"), 3);
    let pdf = [b"%PDF-1.5\n".as_slice(), &objstm(2, b"1 0 << /Type /Pages /Count 7 >>"), &objstm(3, b"2 0 << /Type /Pages /Count 12 >>")].concat();
    assert_eq!(pdf_pages(&pdf), 12);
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
    let wrapped = format!("{}\n{}", &pdf[..8], &pdf[8..]);
    let data: Map<String, Value> = serde_json::from_value(json!({"application/pdf": wrapped})).unwrap();
    assert_eq!(bundle(&data), 2 * PDF_PAGE_TOKENS);
    let cell_v = json!({"id": "c", "cell_type": "markdown", "source": "# hi"});
    assert_eq!(cell(&cell_v, None), json!({"source": 2}));
    let vars = Map::from_iter([("clip".into(), json!({"status": "ok", "data": {"audio/flac": STANDARD.encode(vec![b'a'; 8000])}}))]);
    let prompt = aihist::input::Prompt { nb: json!({"cells": [{"id": "n1", "cell_type": "markdown", "source": "keep me"}, aihist::cells::prompt("p1", "hi")]}),
        prompt: "p1".into(), vars, caps: aihist::Caps { input_modalities: vec!["audio".into()], max_input_tokens: Some(3000) }, ..Default::default() };
    let ctx = aihist::media::Context { root: None, path: std::path::Path::new(""), fetched: &Default::default() };
    assert!(serde_json::to_string(&aihist::input::plan(&prompt).unwrap().finish(&ctx)).unwrap().contains("keep me"));
}

#[test]
fn markdown_text_and_python_exports() {
    let reply = "Before.\n\n```json {.tool}\n{\"id\":\"t1\",\"name\":\"py\",\"args\":{\"code\":\"1+1\"},\"result\":\"2\"}\n```\n\nDone. ![](attachment:reply%20plot.png)";
    let nb = json!({
        "cells": [
            {
                "id": "n1", "cell_type": "markdown", "metadata": {},
                "source": "# Results ![p](attachment:a.png)",
                "attachments": {"a.png": {"image/png": "AA\nAA"}}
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
    assert_eq!(aihist::cells::prompt("p1", "Check").get("execution_count"), Some(&Value::Null));
    assert!(msg2text(&nb["cells"][1], "bad").is_err());
    let cells = nb["cells"].as_array().unwrap();
    assert_eq!(msgs2py(cells, false), "x = 1");
    let full = msgs2py(cells, true);
    assert!(full.contains("# --- Cell: p1 (prompt) ---") && full.contains("#> ok") && full.contains("# --- Assistant Response ---"));

    let unanswered = aihist::cells::prompt("p2", "Pending");
    let tool_only = json!({"id": "p3", "cell_type": "code", "metadata": {"solveit_ai": true}, "source": "%%prompt\nRun",
        "outputs": [{"output_type": "display_data", "data": {"text/markdown": "```json {.tool}\n{\"id\":\"t1\",\"name\":\"py\",\"args\":{},\"result\":\"2\"}\n```"}}]});
    let interrupted = json!({"id": "p4", "cell_type": "code", "metadata": {"solveit_ai": true}, "source": "%%prompt\nStop",
        "outputs": [{"output_type": "display_data", "data": {"text/markdown": "Half\n*[Response interrupted]*"}}]});
    let multi_code = json!({"id": "c2", "cell_type": "code", "source": "plot()", "outputs": [
        {"output_type": "stream", "name": "stdout", "text": "one\n"}, {"output_type": "display_data", "data": {"image/png": "AAAA"}},
        {"output_type": "execute_result", "data": {"text/plain": "2"}}
    ]});
    assert_eq!((msg2text(&unanswered, "output").unwrap(), msg2text(&tool_only, "output").unwrap()), (String::new(), String::new()));
    assert!(!msgs2py(&[unanswered, tool_only], true).contains("# --- Assistant Response ---"));
    assert_eq!(msg2text(&interrupted, "output").unwrap(), "Half\n*[Response interrupted]*");
    assert_eq!(msg2text(&multi_code, "output").unwrap(), "<stdout>\none\n</stdout>\n<execute_result>\n2\n</execute_result>");
}

#[cfg(feature = "full")]
#[test]
fn resize_scales_png_jpeg_and_webp_and_keeps_small_images() {
    let px_rgba: Vec<u8> = (0..16 * 12).flat_map(|i| [(i % 256) as u8, 80, 160, 200]).collect();
    let px_rgb: Vec<u8> = (0..16 * 12).flat_map(|i| [(i % 256) as u8, 80, 160]).collect();
    let px_luma: Vec<u8> = (0..16 * 12).map(|i| (i % 256) as u8).collect();
    let px_ga: Vec<u8> = px_luma.iter().flat_map(|&g| [g, 200]).collect();
    let mk_png = |w, h, color, px: &[u8]| {
        let mut out = Vec::new();
        let mut enc = png::Encoder::new(&mut out, w, h);
        enc.set_color(color);
        enc.set_depth(png::BitDepth::Eight);
        enc.write_header().unwrap().write_image_data(px).unwrap();
        out
    };
    let dims = |mime, out: &[u8]| match mime {
        "image/png" => { let r = png::Decoder::new(std::io::Cursor::new(out)).read_info().unwrap(); (r.info().width, r.info().height) }
        "image/jpeg" => {
            let mut d = zune_jpeg::JpegDecoder::new(zune_jpeg::zune_core::bytestream::ZCursor::new(out));
            d.decode_headers().unwrap();
            let (w, h) = d.dimensions().unwrap();
            (w as u32, h as u32)
        }
        _ => image_webp::WebPDecoder::new(std::io::Cursor::new(out)).unwrap().dimensions(),
    };
    let decode_png = |b: &[u8]| {
        let mut r = png::Decoder::new(std::io::Cursor::new(b)).read_info().unwrap();
        let mut out = vec![0u8; r.output_buffer_size().unwrap()];
        let n = r.next_frame(&mut out).unwrap().buffer_size();
        out.truncate(n);
        out
    };
    let (png_bytes, png_gray, png_ga) = (mk_png(16, 12, png::ColorType::Rgba, &px_rgba), mk_png(16, 12, png::ColorType::Grayscale, &px_luma),
        mk_png(16, 12, png::ColorType::GrayscaleAlpha, &px_ga));
    let mut jpg_bytes = Vec::new();
    jpeg_encoder::Encoder::new(&mut jpg_bytes, 85).encode(&px_rgb, 16, 12, jpeg_encoder::ColorType::Rgb).unwrap();
    let mut webp_bytes = Vec::new();
    image_webp::WebPEncoder::new(&mut webp_bytes).encode(&px_rgba, 16, 12, image_webp::ColorType::Rgba8).unwrap();

    for (raw, mime) in [(&png_bytes, "image/png"), (&png_gray, "image/png"), (&png_ga, "image/png"), (&jpg_bytes, "image/jpeg"), (&webp_bytes, "image/webp")] {
        assert_eq!(aihist::media::resize(raw.clone(), 16 * 12).unwrap(), (raw.clone(), mime));
        let (out, out_mime) = aihist::media::resize(raw.clone(), 48).unwrap();
        assert_eq!((out_mime, aihist::media::detect_mime(&out), dims(out_mime, &out)), (mime, Some(mime), (8, 6)));
    }
    assert!(aihist::media::resize(b"not an image".to_vec(), 48).is_err() && aihist::media::resize(png_bytes.clone(), 0).is_err());
    let wide = mk_png(160, 1, png::ColorType::Grayscale, &[0u8; 160]);
    assert_eq!(dims("image/png", &aihist::media::resize(wide, 48).unwrap().0), (48, 1));

    // Premultiplied alpha: no dark halo and no hidden RGB/L leak from alpha == 0 pixels.
    let split = |a: &[u8], b: &[u8]| (0..12).flat_map(|_| (0..16).flat_map(|x| if x < 8 { a } else { b })).copied().collect::<Vec<_>>();
    let out_rgba = decode_png(&aihist::media::resize(mk_png(16, 12, png::ColorType::Rgba, &split(&[0, 200, 0, 255], &[255, 0, 255, 0])), 48).unwrap().0);
    assert!(out_rgba.as_chunks::<4>().0.iter().all(|p| if p[3] == 0 { p[..3] == [0, 0, 0] } else { p[0] == 0 && p[1] >= 199 && p[2] == 0 }));
    let out_la = decode_png(&aihist::media::resize(mk_png(16, 12, png::ColorType::GrayscaleAlpha, &split(&[200, 255], &[255, 0])), 48).unwrap().0);
    assert!(out_la.as_chunks::<2>().0.iter().all(|p| if p[1] == 0 { p[0] == 0 } else { p[0] >= 199 }));

    // Resized opaque lossy WebP re-encodes as JPEG instead of lossless VP8L.
    const LOSSY_WEBP: &[u8] = &[
        82, 73, 70, 70, 54, 0, 0, 0, 87, 69, 66, 80, 86, 80, 56, 32, 42, 0, 0, 0, 144, 1, 0, 157, 1, 42, 16, 0, 12, 0, 2, 192, 76, 37, 160, 2, 116, 186, 0, 3,
        152, 0, 254, 228, 1, 127, 240, 65, 113, 79, 181, 28, 240, 255, 224, 55, 95, 22, 203, 224, 0, 0,
    ];
    let (lw_out, lw_mime) = aihist::media::resize(LOSSY_WEBP.to_vec(), 48).unwrap();
    assert_eq!((lw_mime, aihist::media::detect_mime(&lw_out), dims("image/jpeg", &lw_out)), ("image/jpeg", Some("image/jpeg"), (8, 6)));
}

#[cfg(feature = "full")]
#[test]
fn media_data_urls_and_ctext() {
    use aihist::media::{Context, ctext, load, parse_data_url, part, supported};
    assert_eq!(ctext(&json!({"type": "output_text", "text": "ok"})), "ok");
    assert_eq!(ctext(&part("audio/flac", b"fLaC")), "<media input_audio audio/flac>");
    assert_eq!(parse_data_url("data:image/png;charset=utf-8;base64,AA"), Some(("image/png", "AA")));
    assert_eq!((parse_data_url("data:text/plain,hi"), parse_data_url("data:;base64,AA")), (None, None));
    assert_eq!(load("data:;base64,aGk=", &Context { root: None, path: std::path::Path::new(""), fetched: &Default::default() }).unwrap(), b"hi");
    let img_caps = aihist::Caps { input_modalities: vec!["image".into()], ..Default::default() };
    assert!(supported("image/png", &img_caps) && !supported("image/gif", &img_caps) && !supported("image/bmp", &img_caps));
}

#[test]
fn apply_event_updates_reply_and_usage() {
    let mut r = aihist::reply::Reply::default();
    let ev = json!({"type": "response.reasoning_text.delta", "delta": "plan"});
    let s = r.apply_event(&ev).unwrap();
    assert_eq!((s.thinking, s.shown.as_str()), (Some("plan"), "🧠"));
    assert_eq!(r.apply_event(&json!({"type": "response.output_text.delta", "delta": "hi"})).unwrap().shown, "\n\nhi");
    let call = |args: &str| json!({"type": "response.output_item.done", "item": {"type": "function_call", "call_id": "c1", "name": "exec", "arguments": args}});
    let ev = call("[]");
    let bad = r.apply_event(&ev).unwrap();
    assert_eq!((bad.shown.contains("json {.tool}"), bad.call.unwrap().text.is_some()), (true, true));
    let c = r.apply_event(&call(r#"{"code":"1+1"}"#)).unwrap().call.unwrap();
    assert_eq!((c.id.as_deref(), c.name.as_str(), c.arguments["code"].as_str()), (Some("c1"), "exec", Some("1+1")));
    let item = json!({"type": "server_tool_call", "id": "s1", "name": "search", "arguments": "{}"});
    assert!(r.apply_event(&json!({"type":"response.output_item.added", "item":item})).unwrap().shown.contains("⏳"));
    r.apply_event(&json!({"type":"response.output_text.delta", "delta":"answer"})).unwrap();
    let ev = json!({"type":"response.output_item.done", "item":{"type":"server_tool_call", "id":"s1", "output":"ok", "md":true}});
    assert!(r.apply_event(&ev).unwrap().call.is_none());
    let saved = r.finish(None, false);
    use aihist::reply::Block::{Text, Tool};
    assert!(
        matches!(&aihist::reply::parse(&saved)[..], [Text(_), Tool(bad), Tool(t), Text(s)] if bad.result.as_str().unwrap().starts_with("Invalid arguments for exec: ") && t.server && t.result == "ok" && t.md && s == "answer")
    );
    assert!(r.apply_event(&json!({"type": "response.created"})).unwrap().shown.is_empty());
    let done = json!({"type": "response.completed", "response": {"model": "m", "messages": [], "usage": {"input_tokens": 3, "output_tokens": 2, "total_tokens": 5, "input_tokens_details": {"cached_tokens": 1, "cache_write_tokens": 4}, "output_tokens_details": {"reasoning_tokens": 6}, "web_search_requests": 1, "cost": 0.25, "balance": 9.5}}});
    assert_eq!(r.apply_event(&done).unwrap().response, Some(&done["response"]));
    assert_eq!(
        (
            r.usage.model.as_str(), r.usage.prompt_tokens, r.usage.completion_tokens, r.usage.total_tokens, r.usage.cached_tokens,
            r.usage.cache_creation_tokens, r.usage.reasoning_tokens, r.usage.web_search_requests, r.usage.cost, r.usage.balance
        ), ("m", 3, 2, 5, 1, 4, 6, 1, 0.25, Some(9.5))
    );
    assert_eq!(r.usage.to_json(), done["response"]["usage"]);
    let ev = json!({"type": "response.incomplete", "response": {"incomplete_details": {"reason": "content_filter"}}});
    let inc = r.apply_event(&ev).unwrap();
    assert!(inc.response.is_some() && inc.shown.contains("content filter"));
    assert!(r.apply_event(&json!({"type": "response.incomplete", "response": {}})).unwrap().shown.contains("token limit"));
    assert_eq!(r.apply_event(&json!({"type": "error", "code": "rate_limit", "message": "slow"})).unwrap_err(), "rate_limit: slow");
}

#[test]
fn reply_stream_spacing() {
    use aihist::{output::ToolResult, reply::{Call, Reply}};
    let call = |id: &str, server| Call { id: Some(id.into()), name: "py".into(), server, ..Default::default() };
    let res = |s: &str| ToolResult::from(s.to_owned());
    let mut r = Reply::default();
    let p = r.begin(call("c1", false));
    assert!(!p.starts_with('\n') && !p.ends_with('\n'));
    assert_eq!((r.thinking(), r.text(""), r.thinking()), ("\n\n🧠".into(), String::new(), "🧠".into()));
    let d = r.complete(Some("c1"), res("2"));
    assert!(d.starts_with("\n\n```json {.tool}\n") && d.ends_with("```") && r.thinking() == "\n\n🧠");
    assert!(r.begin(call("c2", false)).starts_with("\n\n- ⏳") && r.complete(Some("c2"), res("3")).starts_with("\n\n```json {.tool}\n"));
    assert_eq!(r.text("ok"), "\n\nok");
    assert!(r.begin(call("s1", true)).starts_with("\n\n- ⏳") && r.text("hi") == "\n\nhi");
    assert_eq!((r.complete(Some("s1"), res("x")), r.text("!")), (String::new(), "!".into()));
}

#[test]
fn inline_triple_backticks_do_not_swallow_tool_blocks() {
    let reply = "```foo```\n\n<!--think_start-->secret<!--think_end-->\n```json {.tool}\n{\"id\":\"t1\",\"name\":\"py\",\"args\":{},\"result\":\"<!--think_start-->keep<!--think_end-->\"}\n```\n";
    assert!(
        matches!(&aihist::reply::parse(reply)[..], [aihist::reply::Block::Text(t), aihist::reply::Block::Tool(c)] if t == "```foo```" && c.id == "t1" && c.result == "<!--think_start-->keep<!--think_end-->")
    );
    let blk = "```json {.tool}\n{\"id\":\"t1\",\"name\":\"py\",\"args\":{},\"result\":\"2\"}\n```";
    assert!(!aihist::fmt_tools(blk).ends_with('\n') && aihist::fmt_tools(&format!("{blk}\n")).ends_with('\n'));
}

#[cfg(feature = "full")]
#[test]
fn prepare_and_append_turn_normalize_ids() {
    use aihist::{input::{Exchange, Prepared}, media::Part, reply};
    let tid = format!("call_{}", "x".repeat(70));
    let used = &tid[..64];
    let call = |id: &str| format!("```json {{.tool}}\n{{\"id\":\"{id}\",\"name\":\"exec\",\"args\":{{}},\"result\":\"ok\"}}\n```");
    let mut prep = Prepared { system: Some("sys".into()), exchanges: vec![
        Exchange {
            parts: vec![Part::Text("a".into()), Part::Media { mime: "image/png".into(), data: vec![1, 2] }],
            reply: Some(reply::parse(&call(used))),
            cache: false,
        }, Exchange { parts: vec![Part::Text("b".into())], ..Default::default() },
    ] };
    prep.append_turn(&call(&tid), vec![Part::Text("subtask".into())]);
    let items = prep.into_responses();
    assert_eq!(items[1]["content"][1]["image_url"], "data:image/png;base64,AQI=");
    let want = format!("{}_2", &tid[..62]);
    let ids = |t: &str| items.iter().filter(|i| i["type"] == t).filter_map(|i| i["call_id"].as_str()).collect::<Vec<_>>();
    assert_eq!((ids("function_call"), ids("function_call_output")), (vec![used, want.as_str()], vec![used, want.as_str()]));
}
