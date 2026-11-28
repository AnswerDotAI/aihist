---
title: Saved and streaming replies
description: Stream model replies, parse and edit tool blocks, and render folded Markdown displays
order: 2
module: aihist.reply
---

`aihist.reply` reads and writes Solveit's saved reply format. A saved reply is Markdown with fenced `json {.tool}` blocks for tool calls and results and a fenced `json {.usage}` block for token usage.

## Streaming and writing replies

`Reply` accumulates streamed items as a turn runs and returns the text to display after each chunk. Call `finish` when a turn stops early. Use `write_reply` to serialize completed assistant and tool messages, and `fmt2hist` to parse a saved reply back into chat messages.

```python
reply = Reply()
shown = reply.add(chunk)
saved = reply.finish()
msgs = fmt2hist(saved)
```

{{< doc Reply >}}

{{< doc Reply.add >}}

{{< doc Reply.finish >}}

{{< doc write_reply >}}

{{< doc fmt2hist >}}

## Parsing and editing tool blocks

Use `parse_tools` to walk text and parsed `{.tool}` dictionaries in order, `set_result` to update one call's stored result in place without altering the rest of the reply, and `strip_tools` to remove tool and usage blocks.

{{< doc parse_tools >}}

{{< doc set_result >}}

{{< doc strip_tools >}}

{{< doc conv_tools >}}

## Display Markdown

`fmt_tools` rewrites wire-format `{.tool}` and `{.usage}` blocks into folded `::: details` divs for rendering.

{{< doc fmt_tools >}}

{{< doc tool_md >}}

{{< doc usage_md >}}
