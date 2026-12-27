# aihist

aihist turns dialog notebooks into input for a language model, and saved replies back into messages. A dialog is a Jupyter notebook in [aidialog](https://github.com/AnswerDotAI/aidialog)'s format: notes, code, raw cells, and prompts whose replies are saved in the prompt cell's output. Solveit uses aihist through its gateway, rustygate, and Python programs use it directly.

aihist is a Rust crate with Python bindings. The crate needs no Python. The `aihist` Python package works with aidialog's `Dialog`, `Message` and `Msg` objects.

## Install

```bash
pip install aihist
```

## Model input

`build` gives a prompt's model input as Responses input items: the dialog messages above the prompt, each as a model reads it, then the prompt. Each earlier prompt is followed by its saved reply, read back into text, tool calls and tool results. A host can add example notebooks, CRAFT dialogs, `$` values and warnings. The input fits 80% of the model's input window. Pinned messages always stay. Other messages are dropped oldest first, with cutoffs every ten messages in the original dialog and before and after any message whose input and text output exceed 20,000 characters combined. Pinned and skipped messages count toward those positions.

```python
from aidialog.dialog import Dialog
from aihist import build

dlg = Dialog(name='demo')
dlg.mk_message('Distances are in metres.', msg_type='note')
p = dlg.mk_message('How far is 3 km?', msg_type='prompt')
items = build(dlg, p.id, dict(input_modalities=['text', 'image'], max_input_tokens=200_000))
```

The third argument says what the model reads, as fastllm's `get_model_info` or a model catalog entry gives it. fastllm's `response_input` turns the items into fastllm messages.


Markdown embeds such as `![chart](chart.png#ai)` in notes and prompts include linked images, PDFs, audio or video when the model supports them. Known text files, including Markdown, Quarto, plain text, JSON and TOML, supply UTF-8 text context instead of media parts. Text files exceeding the existing 1MiB text limit produce an unavailable notice; originals remain accessible to tools. Unmarked external embeds and saved replies are not expanded. Notebook attachments and code outputs retain their normal media handling. Python loads HTTP(S) URLs, base64 data URLs and ordinary filesystem paths relative to the dialog; absolute paths keep their normal meaning. Rustygate maps `/static/` to its served root and applies its file restrictions. Linked files are not included in the token estimate.

The Rust core is synchronous: `input::plan` fits the context and collects retained remote `#ai` URLs, the host fetches those URLs, and `Plan::finish` loads local and prefetched media using `media::Context { root, path, fetched }`. `path` is the notebook filename; `root` is the gateway's served root, or `None` for ordinary filesystem paths. Python fetches remote URLs with `fastcore.net` while releasing the GIL for Rust planning and media work. Media paths accept strings or PathLike objects. Neither path changes the notebook.

`references` returns sorted unique vars, commands and tools from the prompt's prefit context. An explicitly addressed prompt contributes even when skipped. The host evaluates variables and supplies tool schemas.

For a full transcript, use `input::transcript` in Rust. As with `input::plan`, fetch the URLs in `Plan::remote_urls` before rendering. `Plan::turns` groups the visible cells through each saved reply, including the last one. `Plan::chat` splits each tool call and its result into consecutive chat messages with the original ID. Both accept plain prompts or prompts with the instruction envelope. Python exposes these conversions as `dlg2hist` and `dlg2chat`. For individual cells, use `cell_turn` and `input::group_turns`.

`build` estimates tokens by character class, calibrated against OpenAI's o200k tokenizer, and adds a margin for other providers' tokenizers. `count_tokens` gives the estimate for any text: `count_tokens('def fetch_daily(lat, lon): pass')` is 9.

## Saved replies

A saved reply is Markdown, with each tool call and its result in a fenced `json {.tool}` block, and the turn's token use in a `json {.usage}` block. `fmt2hist` reads a reply into chat messages, `parse_tools` splits it at its tool blocks, and `strip_tools` removes them. `set_result` replaces one call's stored result and leaves the rest of the reply unchanged. `Reply` builds a reply as a model's stream arrives, and shows the text to display at each step.

`Reply.add` appends completed tool blocks after their pending rows. `write_reply` formats a completed turn's canonical assistant and tool messages through the same Rust writer. Saved history normally shortens tool results to 5,000 characters and string arguments to 25,000. Full or marked text bypasses this shortening, but not the practical 1MiB text ceiling, which also applies to `set_result`.

`fmt_tools` rewrites each tool and usage block in a reply as a folded `::: details` div for display, using `tool_md` and `usage_md`.

## Dialogs and chats

`dlg2chat` turns a dialog into chat messages, with each reply's tool calls as real parts, and `chat2dlg` turns chat messages back into a dialog. `reply2dlg` turns one reply into a dialog of notes and code that calls the tools, which `dlg2reply` turns back into the reply. `hist_xml`, `to_media` and `to_parts` give one message as a model reads it.

`dlg2md` writes a dialog as one Markdown document: notes as they are, code in language fences with its outputs in `::: output` divs, and each prompt and its reply in `::: prompt` and `::: reply` divs. `msg2md` writes one message. Both accept `language='python'` and inline stored attachments referenced by notes, prompts and replies; ordinary file links remain links.

`msg2text(m, part='input')` gives the source, or `part='output'` gives text output with prompt tools removed. `msgs2py(msgs)` writes nbdev-marked code; `full=True` includes all code, commenting notes, prompts, replies and outputs. These conversions read saved messages without fetching linked files or changing the dialog.

`reply2dlg` and `dlg2reply` retain Python code-cell editing and use the native reply parser, output renderer and writer. `dlg2reply` applies the same saved-history shortening and text ceiling as `write_reply`.

