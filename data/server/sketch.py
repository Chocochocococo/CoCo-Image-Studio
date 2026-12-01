# -*- coding: utf-8 -*-
"""精修的「手稿」（使用者的點子 2026-10-10，2026-11-16 做）：在空白畫布或任一張圖上畫線稿、色塊，照著構圖整張重畫（img2img）。

- 空白畫布（canvas）：照選的大小與底色做一張純色 PNG，存進圖庫的 imports（server/imports.store），coco JSON 記 canvas＝1。
  同樣大小、同樣底色、還沒用過的空白畫布就用那一張（不會一直多出空白的圖）；用過的（畫過、或拿它生成過）另外開一張。
- 手稿（bake）：按「生成」時，把精修頁塗的顏色（透明底的 PNG）蓋在底圖上，存成圖再拿去 img2img。
  使用者決定（2026-11-16）存成圖庫裡的一張圖：重新整理也不會不見，生成的圖接在手稿後面，前後對照比的是手稿和成品。
  - 底圖是還沒拿它生成過的空白畫布：直接存回那張（2026-11-17 使用者要求：以前空白畫布一張、手稿又一張，空白的那張留著沒用）。
    圖庫裡是同一筆（id 不變），換掉的是內容；拿它生成過之後再畫，就照下面另外存（前面生成的圖對照的還是當時的手稿）。
  - 其他：跟去背的結果一樣（server/rembg.save_result）存在輸出資料夾的當天資料夾、帶著底圖的生成參數，coco JSON 改記
    init＝底圖、sketch＝1：手稿是底圖的一個版本（精修頁的版本列標「手稿」、「上一版」回得去），重開手稿也照底圖的模型與提示詞。
引擎不用改：生成時就是一般的 img2img，底圖是存下來的手稿。
"""

import io
import json
import re
import time
from pathlib import Path

from i18n import tr

from . import imports, refine
from .state import C

_COLOR = re.compile(r"^#([0-9a-fA-F]{6})$")
# 2026-11-17 以前做的空白畫布沒有 canvas 記號：照檔名認（還要整張是同一個顏色、在 imports 裡）
_CANVAS_NAME = re.compile(r"^canvas-\d+x\d+-[0-9a-f]{6}(_\d+)?\.png$")
# 底圖的 coco JSON 裡、說的是「那一張怎麼來的」的欄位：手稿不是那樣來的，不帶過去（版本列才不會標成去背、擴圖…）。
# canvas 也不帶：另外存的手稿不是空白畫布，之後畫在它上面要另外存
_NOT_MINE = ("init", "strength", "inpaint", "faces", "edit_of", "edit", "edit_refs", "rembg", "outpaint", "upscale", "sketch",
             "canvas")


def _png(im, params="", coco=None):
    """PIL 圖 → PNG 的位元組；params、coco 是要寫進去的生成參數與 coco JSON（圖庫讀得到）"""
    from PIL import PngImagePlugin
    buf = io.BytesIO()
    info = PngImagePlugin.PngInfo()
    if params:
        info.add_text("parameters", params)
    if coco:
        info.add_text("coco", json.dumps(coco, ensure_ascii=False))
    im.save(buf, "PNG", pnginfo=info)
    return buf.getvalue()


def _used(con, path):
    """有沒有圖是拿這張當底圖做出來的（精修的版本：生成的圖、另外存的手稿）"""
    return con.execute("SELECT 1 FROM images WHERE lower(json_extract(extra, '$.init')) = lower(?) LIMIT 1",
                       (str(path),)).fetchone() is not None


def canvas(con, data):
    """data：{width, height, color（#rrggbb，預設白）}。寬高對齊 16、限制在 256～4096（跟生成一樣，refine.snap）。
    回傳 {id, filename, existed} 或 {error}。呼叫的地方要拿著 DB_WRITE_LOCK"""
    from PIL import Image
    try:
        w, h = refine.snap(data.get("width")), refine.snap(data.get("height"))
    except (TypeError, ValueError):
        return {"error": tr("srv.sk.badSize")}
    m = _COLOR.match(str(data.get("color") or "#ffffff").strip())
    if not m:
        return {"error": tr("srv.sk.badColor")}
    hexs = m.group(1).lower()
    raw = _png(Image.new("RGB", (w, h), tuple(int(hexs[i:i + 2], 16) for i in (0, 2, 4))), coco={"canvas": 1})
    # 同樣大小與底色、內容還是空白、還沒拿它生成過的就用那一張；畫過（內容換了）、用過的另外開一張（_2、_3…）
    stem, folder, n = f"canvas-{w}x{h}-{hexs}", imports.import_dir(), 1
    while True:
        name = stem if n == 1 else f"{stem}_{n}"
        f = folder / f"{name}.png"
        if not f.exists() or (f.is_file() and f.read_bytes() == raw and not _used(con, f)):
            break
        n += 1
    return imports.store(con, raw, ".png", name)


def _fresh_canvas(con, path):
    """這張是還沒拿它生成過的空白畫布嗎？是的話手稿直接存回這張。
    空白畫布：canvas() 做的（coco JSON 記 canvas＝1；存回去之後也留著，生成之前再畫也存回同一張）；
    更早做的沒有記號，要在 imports 裡、照畫布的檔名、整張還是同一個顏色才算"""
    p = Path(path)
    if _used(con, p):
        return False
    from PIL import Image
    try:
        with Image.open(p) as im:
            coco = im.info.get("coco")
            if coco:
                try:
                    c = json.loads(coco)
                except ValueError:
                    return False
                return isinstance(c, dict) and bool(c.get("canvas"))
            if p.parent.resolve() != imports.import_dir().resolve() or not _CANVAS_NAME.match(p.name):
                return False
            return all(lo == hi for lo, hi in im.convert("RGB").getextrema())
    except OSError:
        return False


def _overwrite(con, path, raw):
    """手稿存回空白畫布那個檔（先寫暫存檔再換掉，寫到一半不會壞掉），重新索引：圖庫裡是同一筆（id 不變）、縮圖跟著換。
    回傳 None 或 {error}"""
    try:
        import gallery_index as GI
    except ImportError:
        from core import gallery_index as GI
    p = Path(path)
    tmp = p.with_name(p.name + ".tmp")
    try:
        tmp.write_bytes(raw)
        tmp.replace(p)
    except OSError:
        tmp.unlink(missing_ok=True)
        return {"error": tr("srv.sk.saveFail", file=p.name)}
    if not GI.index_file(con, p):
        return {"error": tr("srv.sk.saveFail", file=p.name)}
    con.commit()
    return None


def _base(path, size):
    """底圖 → (RGB 圖, parameters 文字, coco JSON 字串)。透明的地方鋪白底（同 core/pipeline.load_init_image：重畫要的是不透明的圖）"""
    from PIL import Image
    with Image.open(path) as im:
        im.load()
        params, coco = str(im.info.get("parameters") or ""), str(im.info.get("coco") or "")
        if im.mode in ("RGBA", "LA") or (im.mode == "P" and "transparency" in im.info):
            im = im.convert("RGBA")
            bg = Image.new("RGBA", im.size, (255, 255, 255, 255))
            im = Image.alpha_composite(bg, im)
        im = im.convert("RGB")
    if im.size != tuple(size):
        im = im.resize(tuple(size), Image.LANCZOS)
    return im, params, coco


def bake(con, data, now=None):
    """data：{id（底圖的圖庫 id）, sketch（塗的顏色，透明底的 PNG data URL）}。
    顏色照透明度蓋在底圖上（筆畫邊緣的半透明照樣混合）。底圖是還沒拿它生成過的空白畫布：存回那張，回傳 {id: 底圖, filename, inplace: True}；
    其他存成輸出資料夾／當天／<底圖>_sketch.png（有了就 _2、_3…），回傳 {id, filename}。
    沒塗任何東西回 {id: 底圖, same: True}；不對回 {error}。呼叫的地方要拿著 DB_WRITE_LOCK"""
    src = refine.init_source(con, data.get("id"))
    if "error" in src:
        return src
    size = (int(src["width"]), int(src["height"]))
    strokes = refine.read_sketch(data.get("sketch"), size)
    if isinstance(strokes, dict):
        return strokes
    alpha = strokes.getchannel("A")
    if not alpha.getbbox():
        return {"id": int(data["id"]), "same": True}
    try:
        out, params, coco = _base(src["path"], size)
    except Exception:                           # 讀不了（壞掉、被別的程式鎖住）：跟找不到底圖一樣說
        return {"error": tr("srv.rf.baseGone", file=Path(src["path"]).name)}
    out.paste(strokes.convert("RGB"), (0, 0), alpha)
    try:
        c = json.loads(coco) if coco else {}
    except ValueError:
        c = {}
    c = c if isinstance(c, dict) else {}
    if _fresh_canvas(con, src["path"]):
        err = _overwrite(con, src["path"], _png(out, params, {**c, "canvas": 1, "sketch": 1}))
        return err or {"id": int(data["id"]), "filename": Path(src["path"]).name, "inplace": True}
    c = {k: v for k, v in c.items() if k not in _NOT_MINE}
    c.update(init=src["path"], sketch=1)
    # 手稿上面再畫的那張不要變成 xxx_sketch_sketch：接著編號
    stem = re.sub(r"_sketch(_\d+)?$", "", Path(src["path"]).stem) + "_sketch"
    folder = Path(C.OUTPUT_DIR) / time.strftime("%Y-%m-%d", time.localtime(now))
    r = imports.store(con, _png(out, params, c), ".png", stem, folder=folder)
    return r if "error" in r else {"id": r["id"], "filename": r["filename"]}
