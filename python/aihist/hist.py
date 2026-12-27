"""Build Responses input items from `aidialog` notebooks and convert between dialogs, chats, and Markdown.

`aihist.hist` turns `aidialog.dialog.Dialog` notebooks into model input items, canonical chat messages, and Markdown documents, and converts chat messages or sub-dialogs back. Invalid histories (such as a dialog not ending in a prompt, duplicate tool call IDs, unsupported user part types, or non-keyword tool calls) raise `ValueError`.

```{python}
from aidialog.dialog import Dialog

dlg = Dialog(name='demo')
dlg.mk_message('Distances are in metres.', msg_type='note')
p = dlg.mk_message('How far is 3 km?', msg_type='prompt')
assert build(dlg, p.id, dict(input_modalities=['text', 'image'], max_input_tokens=200_000))
assert len(chat2dlg(dlg2chat(dlg), name='demo').messages) == 1
assert '3 km' in dlg2md(dlg)
```
"""
# - order: 1
# - title: Model input and dialog conversion

import ast, binascii, hashlib, json, re
from ast import literal_eval
from fastcore.net import urlopener, urlwrap
from collections import Counter
from fastcore.utils import first, from_data_url, listify, rtoken_hex
from aidialog.dialog import Dialog, Message, Attachment, code_output, sprompt, scode, snote
from aidialog.ipynb import get_ipynb, msgs2ipynb
from aidialog.msg_parts import Msg, Text, ToolUse, ToolResult, hist2fmt, from_resp_parts, mk_part, resp_part
from . import _core
from .reply import fmt2hist, _messages

__all__ = [
    'UNSUPPORTED_MSG', 'im_max', 'IMG_TOKS',
    'build', 'references', 'count_tokens', 'dlg2hist',
    'dlg2chat', 'chat2dlg', 'reply2chat', 'reply2dlg', 'dlg2reply', 'dlg2md', 'msg2md', 'msg2text', 'msgs2py',
    'cell_turn', 'cell_media', 'cell_reply', 'hist_xml', 'to_parts', 'to_media', 'tool_result', 'output_parts',
    'merge_media', 'media_item', 'resize_img', 'prep_img', 'pdf_pages',
    'vars_tag', 'vars_hist', 'get_refs', 'get_exprs', 'task_tags', 'warning_tag',
    'tool_call', 'is_shown', 'is_nameerr', 'jwrap',
]

UNSUPPORTED_MSG, im_max, IMG_TOKS = _core.UNSUPPORTED, _core.IM_MAX, _core.IMG_TOKENS
_env_pat = re.compile(r'<instructions>.*?</instructions>\n<prompt(?: sid="(?P<sid>[^"]*)")?>(?P<task>.*)</prompt>$', re.S)


def _cdict(aim_info):
    "What a model can read, from fastllm model info or a model catalog entry; every kind of media when `aim_info` is None"
    return dict(input_modalities=['text', 'image', 'pdf', 'audio', 'video']) if aim_info is None else aim_info

def _caps(aim_info): return json.dumps(_cdict(aim_info), default=str)

def _data(p):
    "The bytes in Responses media part `p`'s data URL"
    return from_data_url(p.get('image_url') or p.get('video_url') or p['file_data'])[0]

def _content(parts):
    "Core parts as `mk_msgs` content: text, media bytes, or canonical audio parts"
    return [mk_part(**p) if p['type'] == 'input_audio' else p['text'] if p['type'] == 'input_text' else _data(p) for p in parts]

def _vars(aim_info, recs):
    "The content of the variables turn for `eval` records `recs`, with media as bytes"
    parts, _ = json.loads(_core.vars(json.dumps(recs or {}, default=str), _caps(aim_info)))
    return _content(parts)

def _cell(m): return json.dumps(m.to_cell())
def _path(m): return getattr(m.dlg, 'path_', None)

_FETCH_MAX = 50 * 1024 * 1024

def _fetch(urls):
    opener = urlopener()
    opener.addheaders = [('Accept', '*/*'), ('User-Agent', dict(opener.addheaders)['User-Agent'])]
    out = {}
    for u in urls:
        try:
            with opener.open(urlwrap(u), timeout=30) as r:
                data = r.read(_FETCH_MAX + 1)
                out[u] = f"response exceeds {_FETCH_MAX // (1024 * 1024)} MiB limit" if len(data) > _FETCH_MAX else data
        except Exception as e: out[u] = str(e) or type(e).__name__
    return out

def _dotted_name(s): return bool(s) and all(p.isidentifier() for p in s.split('.'))

def _parse_call(src):
    "`(name, arguments)` parsed from literal call source `src`, or None if it isn't one"
    try: call = ast.parse(src.strip(), mode='eval').body
    except SyntaxError: return None
    if not (isinstance(call, ast.Call) and not call.args and all(kw.arg for kw in call.keywords)): return None
    name = ast.unparse(call.func)
    if not _dotted_name(name): return None
    return name, {kw.arg: literal_eval(kw.value) for kw in call.keywords}

def _completed_call(m):
    "Completed call recovered from code message `m`, whose source is the literal call"
    if (p := _parse_call(m.content)) is None: raise ValueError(f"not a keyword-only tool call: {m.content!r}")
    tid = m.meta.setdefault('tool_id', 'call_' + rtoken_hex(8))
    r = json.loads(_core.tool_result(json.dumps(m.output or []), _caps(None), True))
    return dict(id=tid, name=p[0], arguments=p[1], text=r['text'], md=r['md'], full=r['full'])

def _nb(d): return get_ipynb(d) if isinstance(d, Dialog) else msgs2ipynb(list(d))


"""## Building model input

`build` prepares the Responses input items for a prompt cell, including messages above the prompt and each earlier prompt's saved reply fitted to 80% of the model's input window. Pinned messages stay, and older unpinned messages drop first at ten-message boundaries and around messages larger than 20,000 characters.
"""


def build(
    nb,             # `Dialog` or ipynb notebook dict
    prompt: str,    # ID of the prompt cell to build input for
    aim_info: dict = None, # Model capabilities dict (every media modality enabled when `None`)
    **kw,           # Extra context fields accepted by `aihist::input::Prompt` (e.g. `path`, `vars`, `crafts`)
) -> list[dict]:
    "Build Responses API input items for prompt cell `prompt` of `nb`."
    path = kw.get('path', getattr(nb, 'path_', None))
    if isinstance(nb, Dialog): nb = get_ipynb(nb)
    return json.loads(_core.build(json.dumps(dict(nb=nb, prompt=prompt, caps=_cdict(aim_info), **kw), default=str), path, _fetch))


def references(
    nb,          # `Dialog` or ipynb notebook dict
    prompt: str, # ID of the target prompt cell
    crafts=(),   # Craft/system prompt texts to scan alongside dialog cells
) -> dict: # Dict of sorted unique `'vars'`, `'cmds'`, and `'tools'` references
    "Return sorted unique `$` vars, commands, and `&` tool references from the prompt's prefit context."
    if isinstance(nb, Dialog): nb = get_ipynb(nb)
    return json.loads(_core.references(json.dumps(nb), prompt, json.dumps(crafts)))


def count_tokens(text: str) -> int:
    "Return an approximate token count for `text` calibrated against OpenAI's o200k tokenizer."
    return _core.count_tokens(text)


def _turns(dlg, aim_info, plain, chat=False):
    msgs = list(dlg)
    nb = dict(cells=[m.to_cell() for m in msgs])
    return json.loads(_core.transcript(json.dumps(nb), _caps(aim_info), [_path(m) for m in msgs], plain, chat, _fetch))


def dlg2hist(
    dlg,                 # `Dialog` or iterable of messages ending with a prompt
    aim_info: dict,      # Model capabilities dict (such as `fastllm` model info)
    plain: bool = False, # Render prompts as bare content without the serving envelope?
) -> list: # Alternating `[user_parts, reply_str, ...]` turns
    "Convert `dlg` into alternating user parts and saved reply strings."
    return [t for e in _turns(dlg, aim_info, plain) for t in (_content(e['parts']), e['reply'])]


"""## Dialogs, chats, and Markdown

Use `dlg2chat` and `chat2dlg` to round-trip between an `aidialog.dialog.Dialog` and canonical chat messages whose tool calls are structured parts. Use `reply2dlg` and `dlg2reply` to explode a single AI reply into editable note and code cells and collapse it back.
"""


def dlg2chat(
    dlg,                   # `Dialog` or iterable of messages ending with a prompt
    aim_info: dict = None, # Model capabilities dict (every media modality when `None`)
    plain: bool = False,   # Render prompts as bare content without the serving envelope?
) -> list[Msg]:
    "Convert `dlg` into canonical chat `Msg` objects with each reply's tool calls recovered as structured parts."
    msgs = []
    for parts,reply in _turns(dlg, aim_info, plain, chat=True):
        msgs.append(Msg('user', from_resp_parts(parts)))
        msgs.extend(_messages(reply))
    ids = Counter(p.id for m in msgs for p in m.content if isinstance(p, ToolUse))
    if dups := [i for i,n in ids.items() if n>1]: raise ValueError(f"duplicate tool call id(s): {', '.join(sorted(dups))}")
    return msgs


def chat2dlg(
    msgs: list[Msg|Message], # Chat entries interleaved with raw dialog cells
    name: str,       # Dialog name
    cls=Dialog,      # `Dialog` class to instantiate
    mx: int = 2000,  # Max characters per rendered tool input/output string (`None` disables truncation)
) -> Dialog:
    "Convert canonical chat messages into a `Dialog` with one prompt message per user turn."
    dlg, turns, replies = cls(name=name), [], None
    for m in msgs:
        if isinstance(m, Message):
            turns.append(m)
            replies = None
            continue
        if m.role=='user' or replies is None:
            replies = []
            turns.append((m if m.role=='user' else Msg('user', []), replies))
        if m.role!='user': replies.append(m)
    i = 0
    for turn in turns:
        if isinstance(turn, Message):
            dlg.mk_message(turn)
            continue
        u, replies = turn
        segs, atts = [], []
        for p in u.content:
            if isinstance(p, Text): segs.append(p.text)
            elif p.type == 'input_image':
                atts.append(Attachment(*from_data_url(p.text)))
                segs.append(f'![](attachment:{atts[-1].id})')
            else: raise ValueError(f'unsupported user part: {p.type}')
        meta = getattr(u, 'meta', None) or {}
        uid = meta.get('uid') or f'{name}\x1f{i}'
        mid = hashlib.md5(uid.encode()).hexdigest()[:8]
        if segs and (mt := _env_pat.search(segs[-1])):
            segs[-1] = segs[-1][:mt.start()] + mt['task']
            mid = mt['sid'] or mid
        dlg.mk_message('\n\n'.join(segs), msg_type=sprompt, output=hist2fmt(replies, mx=mx), attachments=atts, id=mid, meta=meta)
        i += 1
    return dlg


def reply2chat(outp: str) -> list[Msg]:
    "Parse stored reply `outp` into canonical chat `Msg` objects in strict call/result alternation."
    return fmt2hist(outp, alternating=True)


def reply2dlg(pmsg) -> Dialog:
    "Explode `pmsg`'s AI reply into a `Dialog` of editable note and code messages."
    sub = Dialog(name=pmsg.id)
    sub.msg_cls = type(pmsg)
    for block in json.loads(_core.parse_reply(pmsg.ai_res)):
        if 'text' in block:
            sub.mk_message(block['text'], msg_type=snote)
            continue
        t = block['tool']
        name, args = t['name'], t['args']
        if not _dotted_name(name): raise ValueError(f"not a dotted Python identifier: {name}")
        if bad := first(k for k in args if not k.isidentifier()): raise ValueError(f"not a Python identifier: {bad}")
        kwargs = ', '.join(f'{k}={v!r}' for k,v in args.items())
        text = t['result'] if isinstance(t['result'], str) else json.dumps(t['result'], ensure_ascii=False, separators=(',', ':'))
        sub.mk_message(f"{name}({kwargs})", output=code_output(text), meta=dict(tool_id=t['id']))
    return sub


def dlg2reply(sub: Dialog) -> str:
    "Implode a sub-dialog of note and code messages back into saved reply Markdown."
    reply = _core.Reply()
    for m in sub.messages:
        if m.msg_type == scode: reply.begin(json.dumps(_completed_call(m)))
        elif t := m.content.strip(): reply.text('\n\n'+t)
    return reply.finish()


def dlg2md(
    d,                        # `Dialog` or iterable of messages
    exportfilter: bool = False, # Keep only messages selected by `export_filter`?
    weave: bool = False,      # Code messages contribute only `render_text` over their outputs as prose?
    *,
    language: str = 'python', # Kernel language for code fences
) -> str:
    "Render dialog `d` as one Markdown document."
    return _core.dlg2md(json.dumps(_nb(d)), language, exportfilter, weave)


def msg2md(
    m,                        # Single `Message`
    weave: bool = False,      # Code messages contribute only `render_text` over their outputs as prose?
    *,
    language: str = 'python', # Kernel language for code fences
) -> str | None: # Markdown string, or `None` for empty code
    "Render one message as Markdown with stored attachments inlined, language fences, and output/prompt divs."
    return _core.msg2md(json.dumps(msgs2ipynb([m])), language, weave)


def msg2text(m, part: str = 'input') -> str:
    "Extract `'input'` source or plain-text `'output'` for copying one message part."
    return _core.msg2text(_cell(m), part)


def msgs2py(
    msgs,               # `Dialog` or iterable of messages
    full: bool = False, # Include commented non-code cells and outputs?
) -> str:
    "Export marked code cells, or a full Python transcript with non-code cells and outputs commented."
    return _core.msgs2py(json.dumps(_nb(msgs)['cells']), full)


"""## Message parts and media

Convert individual messages and cell outputs into the XML and media parts that a model reads, resizing raster images when needed and substituting unavailable-media tags when the target model does not support a modality.
"""


def cell_turn(m, aim_info: dict = None) -> dict:
    "Return canonical model parts and normalized saved reply for one message without fitting or shortening call IDs."
    return json.loads(_core.cell_turn(_cell(m), _caps(aim_info), _path(m), _fetch))


def cell_media(m, aim_info: dict = None) -> list[dict]:
    "Return canonical Responses media parts for one message."
    return json.loads(_core.cell_media(_cell(m), _caps(aim_info), _path(m), _fetch))


def cell_reply(m) -> str | None:
    "Return a prompt message's normalized saved reply, or `None` for other message types."
    return _core.cell_reply(_cell(m))


def hist_xml(m) -> str:
    "Render message `m` as the XML string a model reads."
    return _core.cell_xml(_cell(m))


def to_parts(m, aim_info: dict = None) -> list:
    "Convert message `m` to history parts: its media followed by its XML."
    return _content(cell_turn(m, aim_info)['parts'])


def to_media(m, aim_info: dict = None) -> list:
    "Return the media message `m` shows a model: referenced attachments, marked links, then code output images."
    return _content(cell_media(m, aim_info))


def tool_result(
    outputs: list,         # Jupyter-style cell output dicts
    aim_info: dict = None, # Model capabilities dict
    code: bool = False,    # `True` when the tool ran code
) -> ToolResult:
    "Build a canonical `ToolResult` from notebook `outputs`, retaining Markdown and full-output flags."
    r = json.loads(_core.tool_result(json.dumps(outputs), _caps(aim_info), code))
    text = r['output']
    return ToolResult(text=text if isinstance(text, str) else from_resp_parts(text), md=r['md'], full=r['full'])


def output_parts(m, aim_info: dict = None) -> list:
    "Return message `m`'s output images as `Part`s (each `<media>` tag and image, or an unavailable note)."
    return from_resp_parts(json.loads(_core.image_parts(json.dumps(m.output or []), _caps(aim_info))))


def merge_media(text: str, parts: list):
    "Combine output `text` and media `parts` into one tool result: a string when no media remains, else parts then text."
    out = json.loads(_core.merge(text, json.dumps([resp_part(p) for p in parts])))['output']
    return out if isinstance(out, str) else from_resp_parts(out)


def media_item(
    media_type: str,      # Source label in the media tag, e.g. `'variable'` or `'content'`
    media_id,             # Identifier string or callable `media_id(bytes) -> str`
    data,                 # Media bytes or zero-arg loader callable
    aim_info: dict,       # Model capabilities dict
    mime: str = None,     # Optional MIME type override
) -> list:
    "Return a tag and bytes (an `input_audio` part for audio), or one `<media-unavailable>` tag when the model cannot read the media."
    if callable(data):
        try: data = data()
        except (OSError, binascii.Error): data = None
    if not isinstance(data, bytes): data = None
    if callable(media_id): media_id = media_id(data) if data is not None else 'unknown'
    return _content(json.loads(_core.media_item(media_type, media_id, data, _caps(aim_info), mime)))


def resize_img(
    data: bytes,             # Raw bytes (raster image or arbitrary data)
    max_im_sz: int = im_max, # Maximum pixel area (`width * height`)
) -> bytes:
    "Limit raster image area in `data` to `max_im_sz` pixels in the same format; non-image bytes are unchanged."
    mime = _core.detect_mime(data)
    return _core.resize(data, mime, max_im_sz) if mime else data


def prep_img(
    data: bytes,           # Raw raster image bytes
    mime: str,             # Image MIME type
    max_im_sz: int = None, # Maximum pixel area (defaults to `im_max`)
) -> bytes:
    "Limit raster image area before adding it to LLM context."
    return _core.resize(data, mime, max_im_sz or im_max)


def pdf_pages(b: bytes) -> int:
    "Return the page count of PDF `b` (largest `/Count` on a `/Pages` node, in clear text or inflated object streams)."
    return _core.pdf_pages(b)


"""## Prompt variables and tags

Hosts evaluate `$` expressions and `&` references discovered by `references`, then pass the records to `vars_tag` or `vars_hist` to inject variable values and media into the prompt context.
"""


def vars_tag(
    aim_info: dict,    # Model capabilities dict
    recs: dict = None, # Evaluated variable records mapping names to values/media
) -> dict:
    "Build `dict(vars_tag=..., vars_bytes=...)` for evaluated `recs`, or `{}` when all names are undefined."
    if not (c := _vars(aim_info, recs)): return {}
    tag = c[0] if c[0].startswith('<variables>') else None
    return dict(vars_tag=tag, vars_bytes=c[1:] if tag else c)


def vars_hist(
    aim_info: dict,    # Model capabilities dict
    recs: dict = None, # Evaluated variable records mapping names to values/media
) -> list:
    "Build `[vars_turn, ack]` holding evaluated `recs`, or `[]` when all names are undefined."
    return [c, _core.VARS_REPLY] if (c := _vars(aim_info, recs)) else []


def get_refs(cts: str) -> list[str] | None:
    "Return sorted unique names referenced as `` &`name` `` or `` &`[a, b]` `` in `cts`, or `None` when none match."
    return sorted(set(json.loads(_core.cell_refs(json.dumps(dict(cell_type='markdown', source=cts, metadata={}))))['tools'])) or None


def get_exprs(msgs: list) -> list[str]:
    "Return sorted unique `$` expressions across the prompt messages of `msgs`."
    cells = [dict(cell_type='code', source=m.content or '', metadata=dict(solveit_ai=True)) for m in msgs if m.msg_type == sprompt]
    return sorted({o for c in cells for o in json.loads(_core.cell_refs(json.dumps(c)))['vars']})


def task_tags(
    task: str,       # Prompt text
    sid: str = None, # Optional message ID placed on `<prompt sid="...">`
) -> str:
    "Wrap `task` in the `<instructions>` and `<prompt>` envelope that a model reads."
    return _core.envelope(task, sid or '')


def warning_tag(warning: str) -> str | None:
    "Wrap non-empty `warning` in a `<system-reminder>` tag, or return `None` when empty."
    return _core.reminder(warning) if warning else None


"""## Helpers"""


def tool_call(m) -> dict | None:
    "Parse `dict(name=..., arguments=...)` when code message `m`'s source is a literal keyword-only call."
    if m.msg_type != scode or (p := _parse_call(m.content)) is None: return None
    return dict(name=p[0], arguments=p[1])


def is_shown(m) -> bool:
    "Return whether dialog context includes message `m` (apart from an explicitly addressed prompt)."
    return _core.shown(_cell(m))


def is_nameerr(r) -> bool:
    "Return whether evaluated record `r` represents an undefined name error."
    return _core.is_nameerr(json.dumps(r, default=str))


def jwrap(txts: list = ['']) -> list[dict]:
    "Wrap plain text `txts` as minimal Jupyter stdout stream output dicts."
    return [dict(output_type='stream', name='stdout', text=txt) for txt in listify(txts)]
