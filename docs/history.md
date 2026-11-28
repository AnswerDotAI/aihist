---
title: Model input and dialog conversion
description: Build Responses input items from aidialog notebooks and convert between dialogs, chats, and Markdown
order: 1
module: aihist.hist
---

`aihist.hist` turns [aidialog](https://github.com/AnswerDotAI/aidialog) notebooks into model input items, canonical chat messages, and Markdown documents, and turns chat messages back into dialogs.

The examples below construct an in-memory notebook with `aidialog.dialog.Dialog`:

```python
from aidialog.dialog import Dialog
```

## Building model input

`build` prepares the Responses input items for a prompt cell. It includes the messages above the prompt and each earlier prompt's saved reply, fitting the result to 80% of the model's input window. Pinned messages stay, and older unpinned messages drop first at ten-message boundaries and around messages larger than 20,000 characters.

```python
dlg = Dialog(name='demo')
dlg.mk_message('Distances are in metres.', msg_type='note')
p = dlg.mk_message('How far is 3 km?', msg_type='prompt')
items = build(dlg, p.id, dict(input_modalities=['text', 'image'], max_input_tokens=200_000))
```

{{< doc build >}}

{{< doc references >}}

{{< doc count_tokens >}}

{{< doc dlg2hist >}}

## Dialogs, chats, and Markdown

Use `dlg2chat` and `chat2dlg` to round-trip between an `aidialog.Dialog` and canonical chat messages whose tool calls are structured parts. Use `reply2dlg` and `dlg2reply` to explode a single AI reply into editable note and code cells and collapse it back.

```python
msgs = dlg2chat(dlg)
roundtrip = chat2dlg(msgs, name='demo')
md = dlg2md(dlg)
```

{{< doc dlg2chat >}}

{{< doc chat2dlg >}}

{{< doc reply2chat >}}

{{< doc reply2dlg >}}

{{< doc dlg2reply >}}

{{< doc dlg2md >}}

{{< doc msg2md >}}

{{< doc msg2text >}}

{{< doc msgs2py >}}

## Message parts and media

These functions convert individual messages and cell outputs into the XML and media parts that a model reads, resizing raster images when needed and substituting unavailable-media tags when the target model does not support a modality.

{{< doc cell_turn >}}

{{< doc cell_media >}}

{{< doc cell_reply >}}

{{< doc hist_xml >}}

{{< doc to_parts >}}

{{< doc to_media >}}

{{< doc tool_result >}}

{{< doc output_parts >}}

{{< doc merge_media >}}

{{< doc media_item >}}

{{< doc resize_img >}}

{{< doc prep_img >}}

{{< doc pdf_pages >}}

## Prompt variables and tags

Hosts evaluate `$` expressions and `&` references discovered by `references`, then pass the records to `vars_tag` or `vars_hist` to inject variable values and media into the prompt context.

{{< doc vars_tag >}}

{{< doc vars_hist >}}

{{< doc get_refs >}}

{{< doc get_exprs >}}

{{< doc task_tags >}}

{{< doc warning_tag >}}

## Helpers

{{< doc tool_call >}}

{{< doc is_shown >}}

{{< doc is_nameerr >}}

{{< doc jwrap >}}
