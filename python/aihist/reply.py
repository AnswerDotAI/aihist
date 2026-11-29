"""Stream model replies, parse and edit tool blocks, and render folded Markdown displays.

`aihist.reply` reads and writes Solveit's saved reply format: Markdown with fenced `json {.tool}` blocks for tool calls and results and a fenced `json {.usage}` block for token usage.

```{python}
from aidialog.msg_parts import Text

r = Reply()
assert r.add(Text('Hello')) == 'Hello'
saved = r.finish()
assert fmt2hist(saved)[0].content[0].text == 'Hello'
```
"""
# - order: 2
# - title: Saved and streaming replies

import json, re
from fastcore.xtras import fenced
from aidialog.msg_parts import (Msg, Text, Thinking, ToolUse, ToolResult, MdStr, FullResponse, split_fence_msgs, think_start, think_end,
    tool_info, tool_text, dict2msg)
from . import _core

__all__ = [
    'usage_info', 're_think',
    'Reply', 'write_reply', 'fmt2hist',
    'parse_tools', 'set_result', 'strip_tools', 'conv_tools',
    'fmt_tools', 'tool_md', 'usage_md',
]

usage_info = _core.USAGE_INFO   # fence info string of a usage block: a turn's token counts and cost
re_think = re.compile(rf'{re.escape(think_start)}.*?{re.escape(think_end)}\n?', re.DOTALL)

# Frozen legacy envelope recognition, used only by `conv_tools`: the `<details>` envelopes fastllm shipped, with and without `markdown='1'`.
_lg_tool_tag = "<details class='tool-usage-details'(?: markdown='1')?>"
_lg_token_tag = "<details class='token-usage-details'(?: markdown='1')?>"
_lg_tools = re.compile(fr"^{_lg_tool_tag}\n*(?:<summary>.*?</summary>\n*)?\n*```json\n+(?P<json>.*?)\n+```\n+</details>", flags=re.DOTALL|re.MULTILINE)
_lg_token = re.compile(fr"^{_lg_token_tag}\n*<summary>(?P<summ>.*?)</summary>\n*\n*`(?P<det>.*?)`\n*\n*</details>\n?", flags=re.DOTALL|re.MULTILINE)


def _part(p):
    "Part `p` for the reply writer, preserving tool text's `md` and `full` flags"
    if isinstance(p, Thinking): return dict(type=p.type)
    text = getattr(p, 'text', None)
    if not isinstance(p, (ToolUse, ToolResult)): return dict(type='text', text=text)
    return dict(type=p.type, id=p.id, name=p.name or '', arguments=p.arguments or {}, server=p.server,
        text=tool_text(text) if text is not None else None, md=p.md or isinstance(text, MdStr), full=p.full or isinstance(text, FullResponse))


"""## Streaming and writing replies

`Reply` accumulates streamed items as a turn runs and returns the text to display after each chunk. Call `finish` when a turn stops early. Use `write_reply` to serialize completed assistant and tool messages, and `fmt2hist` to parse a saved reply back into chat messages.
"""


class Reply:
    "Accumulate streamed turn items (`Thinking`, `Text`, `ToolUse`, `ToolResult`) into Solveit's saved reply format."
    def __init__(self): self.r = _core.Reply()

    def add(
        self,
        o, # Streamed item (`Thinking`, `Text`, `ToolUse`, or `ToolResult`)
    ) -> str: # Display text, thinking glyph, pending row, or completed tool block
        "Add a stream item and return the incremental text to display."
        if isinstance(o, Thinking): return self.r.thinking()
        if isinstance(o, Text): return self.r.text(o.text or '')
        if isinstance(o, ToolUse): return self.r.call(json.dumps(_part(o)))
        if isinstance(o, ToolResult): return self.r.result(json.dumps(_part(o)))
        return ''

    def finish(
        self,
        note: str = None, # Optional trailing note appended when a turn stops early
    ) -> str:
        "Finalize and return the saved reply text, optionally appending `note`."
        return self.r.finish(note)


def write_reply(
    msgs: list[Msg], # Completed assistant and tool `Msg` objects for one turn
) -> str:
    "Serialize a completed turn's assistant and tool messages as a saved reply."
    return _core.write_reply(json.dumps([_part(p) for m in msgs for p in m.content]))


def fmt2hist(
    outp: str, # Saved reply Markdown containing optional `{.tool}` / `{.usage}` blocks
) -> list[Msg]:
    "Parse saved reply `outp` into assistant and tool `Msg` objects."
    hist = [dict2msg(m) for m in json.loads(_core.reply_messages(outp))]
    for m in hist:
        for p in m.content:
            if isinstance(p, ToolResult) and p.md: p.text, p.md = MdStr(p.text), False
    return split_fence_msgs(hist)


"""## Parsing and editing tool blocks

Use `parse_tools` to walk text and parsed `{.tool}` dictionaries in order, `set_result` to update one call's stored result in place without altering the rest of the reply, and `strip_tools` to remove tool and usage blocks.
"""


def parse_tools(
    s: str, # Saved reply Markdown
) -> list[tuple[str, dict | None]]: # `(text, data)` segments (`data` is `None` for the trailing segment)
    "Split `s` into `(text, data)` segments where `data` is each parsed `{.tool}` block dict."
    return [tuple(o) for o in json.loads(_core.tool_segments(s))]


from ._core import set_result


def strip_tools(
    s: str,            # Saved reply Markdown
    tools: bool = True,# Remove `{.tool}` blocks?
    usage: bool = True,# Remove `{.usage}` blocks?
) -> str:
    "Remove `{.tool}` and/or `{.usage}` fenced blocks from `s`."
    return _core.strip_blocks(s, [i for i, keep in ((tool_info, tools), (usage_info, usage)) if keep])


def conv_tools(
    s: str, # Reply text possibly containing legacy `<details>` tool/usage envelopes
) -> str:
    "Convert legacy `<details>` tool and usage envelopes in `s` to the fenced JSON wire format (idempotent)."
    def _tool(m):
        try: d = json.loads(m['json'].strip())
        except Exception: return m[0]
        call = d.get('call') or {}
        res = dict(id=d.get('id'), name=call.get('function'), args=call.get('arguments') or {}, result=d.get('result'))
        if d.get('server'): res['server'] = True
        return fenced(json.dumps(res, indent=2, ensure_ascii=False), tool_info)
    def _tok(m): return fenced(json.dumps(dict(summary=m['summ'], detail=m['det']), ensure_ascii=False), usage_info)
    return _lg_token.sub(_tok, _lg_tools.sub(_tool, s))


"""## Display Markdown

`fmt_tools` rewrites wire-format `{.tool}` and `{.usage}` blocks into folded `::: details` divs for rendering.
"""


def fmt_tools(
    s: str, # Saved reply Markdown with wire-format `{.tool}` / `{.usage}` blocks
) -> str:
    "Rewrite fenced JSON tool and usage blocks in `s` into folded `::: details` display Markdown."
    return _core.fmt_tools(s)


def tool_md(
    d: dict, # Parsed `{.tool}` block dictionary
) -> str:
    "Render one parsed `{.tool}` block as a folded `::: details` div labeled `func(params)→result`."
    return _core.tool_md(json.dumps(d, ensure_ascii=False))


def usage_md(
    d: dict, # Parsed `{.usage}` block dictionary
) -> str:
    "Render one parsed `{.usage}` block as a folded `::: details` div labeled with cost or tokens."
    return _core.usage_md(json.dumps(d, ensure_ascii=False))
