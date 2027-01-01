# Development

## Commands

```bash
cargo develop && cargo test && pytest -q
ship-rs-build
```

`cargo develop` builds the Python extension with the `dev` profile and puts it in `python/aihist/`, where the editable install finds it.

## Layout

The root package is a pure Rust crate, published to crates.io. Rust users who depend on it never build PyO3. Generic nbformat/output/directive helpers come from `nbmini`. `default = ["full"]` enables all modules; `default-features = false` is WASM-safe (only `nbmini`, `percent-encoding`, `serde`, `serde_json`, with no `regex` or image codecs) and exposes `cells`, `export`, `output` (`ToolResult`, plus `normalize_text_latex` and `stored`), and `reply`, plus root re-exports `dlg2md`, `dlg2md_nb`, `msg2md`, `msg2md_in`, `msg2text`, `msgs2py`, `fmt_tools`, `tool_md`, and `usage_md`. Its modules are:

- `cells`: one notebook cell as a dialog message (`CellKind`, `kind`, `set_content`), sigil `refs`/`CellRefs`, attachment homing (`stored_atts`, `att_entry`, `home_atts`, `unhome_atts`), and (with `full`) model XML/media parts
- `export`: Markdown documents (`msg2md`, `dlg2md`), plain-text message parts (`msg2text`), and Python scripts (`msgs2py`)
- `input` (`full`): a prompt's model input, with the examples, CRAFTs, `$` values and warnings that a host supplies
- `output`: `ToolResult`, `normalize_text_latex`/`stored` re-exports, and (with `full`) tool-response media merging
- `media` (`full`): linked-media loading (with checked root path resolution), MIME detection, resizing images (backed by crate-private `img`), and media tags. `img` deliberately uses direct codecs plus a ~65-line vertical-first streaming premultiplied Lanczos-3 resampler (+17 KB, 48 KB scratch, 0 extra deps, 0 `unsafe`): measured on 12 MP (`4000×3000 → 887×665`, `dist` arm64), `image` 0.25 adds +185k LoC of unconditional `moxcms`/`pxfm` and widens 1–3ch images to `Rgba32F`, `fast_image_resize` 6.2 adds +7 crates / 26k LoC / 726 `unsafe` and +513 KB arm64 (~750–900 KB x86_64) via `resize_typed` (+2.10 MB dynamic via `RECIP_ALPHA16`) for 14/17 ms vs 21/49 ms here, and `resize` lacks native 2-channel `LA8`.
- `tokens` (`full`): approximate token counts
- `reply`: reading, writing and formatting saved replies (`fmt_tools`, `tool_md`, `usage_md`)

`nbmini::output::render` distinguishes `RenderMode::Code` (cell and tool executions), `Call` (named tool calls) and `Mcp` (Jupygate's MCP endpoint). Only MCP encloses the text of individual `metadata.full` outputs in `𝍁…𝍁`. Notebook tools keep the text and the result's `full` flag separate.

The Python extension is the `py` package. It depends on the root crate, is never published, and maturin builds it through `[tool.maturin].manifest-path`. Its functions take and return JSON as strings. The `aihist` Python package in `python/` converts aidialog objects to that JSON and back, in `aihist.reply` and `aihist.hist`. `tests/*.py` tests the Python API, and `cargo test` runs the crate's unit tests.

The core crate is synchronous with no async runtime or HTTP client. `input::plan` fits a prompt to its context window. `input::transcript` keeps all visible turns. Both return a `Plan` listing the remote `#ai` URLs to fetch. Hosts fetch them (`fastcore.net` in Python, the caller's HTTP client in Rust) and pass them in `media::Context`. Python releases the GIL via `py.detach` during Rust work.

`Exchange.parts` holds typed `media::Part` values (`Text` or raw `Media { mime, data }`), formatting Responses JSON/base64 only in `Prepared::into_responses()`. `Exchange.reply` holds ordered text and completed tool blocks. `None` means an unanswered prompt. `Plan::prepare` assigns each tool one unique ID of at most 64 characters for model input. `Plan::finish` renders that input as Responses items. Transcripts keep the full IDs. Only `reply::Layout::Model` adds a final period for an empty reply or a reply ending in a tool result.

aihist keeps aidialog's notebook and saved-reply formats. aidialog writes saved replies for fastllm, so a saved reply has two writers, aidialog's `hist2fmt` and this crate's `reply::Reply::finish`. `tests/test_basic.py` checks that they write the same blocks.

## Versioning

The canonical version lives in `[workspace.package]` in `Cargo.toml`, which both crates inherit. `pyproject.toml` gets the Python package version from Cargo via `dynamic = ["version"]`.

## Build profiles

Local `cargo develop` and `cargo test` runs use the `dev` profile (`[tool.fastws] dev-profile = "dev"` in `pyproject.toml`), with incremental compilation enabled for `aihist` and `aihist-py` and disabled for dependencies so `sccache` caches patched siblings. CI builds distributed wheels with `dist`, which enables thin LTO, disables incremental compilation, and strips the result.

## Release

1. Run `cargo develop && cargo test && pytest -q`.
2. Confirm the release version in `Cargo.toml` (`[workspace.package].version`).
3. Run `ship-release`.

`ship-release` pushes a `v<version>` tag, which starts the release workflow in GitHub Actions, then bumps the version. On a version tag, the workflow builds the wheels and sdist, then publishes the crate to crates.io and the wheels and sdist to GitHub and PyPI. For the first release, publish the crate manually with a token (`cargo publish`), then add this repo's `ci.yml` as a trusted publisher in the crate's crates.io settings. Later tags publish through CI without a token.
