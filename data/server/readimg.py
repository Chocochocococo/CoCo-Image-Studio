# -*- coding: utf-8 -*-
"""讀取圖片（使用者 2026-11-30）：電腦裡的圖（不存進圖庫）或圖庫的圖 → 圖片內的生成參數；
用打標台的模型分析這一張（WD14 標籤、JoyCaption 描述），結果在網頁加進提示詞（web/js/readimg.js）。

- 電腦裡的圖只讀、不存進圖庫：暫存在系統暫存資料夾的 coco-readimg（照內容的雜湊命名，同一張不重複存），
  留最近 KEEP 張，多的刪掉；分析時工作行程讀這份。
- 參數照圖庫的讀法（core/gallery_index.read_meta：A1111、ComfyUI、NovelAI、TensorArt、SwarmUI），
  整理成跟 /api/detail 一樣的欄位，網頁直接交給看大圖的「送至生成台」（viewer.js 的 sendToGen）。
- 分析照打標台的設定（門檻、清理規則、描述的提示詞與長度：dataset.get_opts），模型也是打標台設定的那個。
"""

import hashlib
import os
import re
import tempfile
from pathlib import Path

from . import dataset, imports

from i18n import tr

KEEP = 8                                   # 暫存資料夾留最近幾張
KEY_RE = re.compile(r"[0-9a-f]{20}")
MODES = ("tags", "caption")


def tmp_dir():
    return Path(tempfile.gettempdir()) / "coco-readimg"


def _gi():
    try:
        import gallery_index as GI
    except ImportError:                    # 測試直接從 data 資料夾跑
        from core import gallery_index as GI
    return GI


def store(data_url):
    """上傳的圖（data URL）→ 暫存，回傳 {key, path} 或 {error}。格式、大小的檢查跟「從電腦開啟」一樣（imports._decode）"""
    got = imports._decode(data_url)
    if isinstance(got, dict):
        return got
    raw, ext, _ = got
    key = hashlib.sha1(raw).hexdigest()[:20]
    d = tmp_dir()
    d.mkdir(parents=True, exist_ok=True)
    f = d / f"{key}{ext}"
    if f.is_file():
        os.utime(f)                        # 又開了一次：算最近的
    else:
        f.write_bytes(raw)
    _prune(d, f)
    return {"key": key, "path": f}


def _prune(d, keep):
    try:
        files = sorted((x for x in d.iterdir() if x.is_file()), key=lambda x: x.stat().st_mtime, reverse=True)
    except OSError:
        return
    for x in [x for x in files if x != keep][KEEP - 1:]:
        x.unlink(missing_ok=True)


def find(key):
    """暫存的那張（key 是 store 回的）；不對或已經被清掉回 None"""
    if not isinstance(key, str) or not KEY_RE.fullmatch(key):
        return None
    try:
        return next((x for x in tmp_dir().glob(f"{key}.*") if x.is_file()), None)
    except OSError:
        return None


def meta(path):
    """圖片內的生成參數，欄位跟 /api/detail 一樣（prompt、negative、width、height、steps、cfg、seed、sampler、scheduler、
    model、clip_skip、loras、extra）；has：有沒有生成參數。讀不了回 {error}"""
    GI = _gi()
    m = GI.read_meta(Path(path))
    if "error" in m:
        return {"error": tr("srv.imgUnreadable2")}
    out = {"prompt": m.get("prompt") or "", "negative": m.get("negative") or "",
           "width": m.get("width"), "height": m.get("height"),
           "steps": GI._sql_int(m.get("steps")), "cfg": m.get("cfg"), "seed": GI._sql_int(m.get("seed")),
           "sampler": m.get("sampler") or "", "scheduler": m.get("scheduler") or "",
           "model": GI.normalize_model(m.get("model")) or "", "clip_skip": m.get("clip_skip"),
           "loras": m.get("loras") if isinstance(m.get("loras"), list) else [],
           "extra": m.get("extra") if isinstance(m.get("extra"), dict) else {}}
    out["has"] = bool(out["prompt"] or out["negative"] or out["model"] or out["seed"] is not None or out["steps"])
    return out


def analyze(path, mode, ask_tag, ask_caption, tags=""):
    """用打標台的模型分析一張：tags＝WD14 標籤（照打標台的門檻與清理規則），caption＝JoyCaption 描述
    （照打標台的提示詞與長度；tags 給了而且打標台開著「把標籤當參考」就一起給模型看）。回傳 {text} 或 {error}；
    need：缺哪個模型（tagger／jc），網頁提示去設定"""
    opts = dataset.get_opts()
    if mode == "tags":
        model = dataset.model_dir()
        if not model:
            return {"error": tr("srv.ds.noTagger"), "need": "tagger"}
        got = ask_tag(model, [str(path)])
        if not got.get("ready"):
            return {"error": got.get("why") or tr("srv.ds.noReply")}
        preds = got.get("tags") or [None]
        if preds[0] is None:
            return {"error": tr("srv.imgUnreadable2")}
        return {"text": dataset.clean_tags(dataset.pick(preds[0], opts), opts)}
    files = dataset.joycaption_files()
    if not files.get("main") or not files.get("mmproj"):
        return {"error": files.get("error") or tr("srv.ds.noJc"), "need": "jc"}
    ref = [x.strip() for x in str(tags or "").split(",") if x.strip()]
    max_new = dataset.LENGTHS.get(opts.get("nl_length"), dataset.LENGTHS["medium"])[1]
    got = ask_caption(files["main"], files["mmproj"], [str(path)], [dataset.nl_prompt(opts, ref)], max_new)
    if not got.get("ready"):
        return {"error": got.get("why") or tr("srv.ds.noReply")}
    texts = got.get("texts") or [None]
    if texts[0] is None:
        return {"error": tr("srv.imgUnreadable2")}
    return {"text": " ".join(str(texts[0]).split())}
