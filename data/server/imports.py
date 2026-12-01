# -*- coding: utf-8 -*-
"""從電腦開啟圖庫外的圖（精修、輸出的「從電腦開啟…」，或把圖拖進來）：複製一份進圖庫的 imports 資料夾，回傳圖庫的 id。

伺服器只收圖片的內容（data URL），不收路徑：精修的底圖、編輯器的工作檔都只認圖庫的 id
（server/refine.init_source），不讓請求指定任意路徑去讀檔。原檔不動。
存的是原檔的位元組、不重新編碼：生成參數（A1111、ComfyUI 的文字區塊、EXIF）與色彩描述檔都留著，精修照樣能預填提示詞。
同一個檔再開一次用同一份（同名而且內容一樣就不再複製），精修的版本、編輯到一半的工作檔都接得上；
同名但內容不同的存成「名稱_2」。
"""

import base64
import binascii
import hashlib
import io
import re
from pathlib import Path

from i18n import tr

from .state import C

MAX_BYTES = 128 * 1024 * 1024         # 原檔最多這麼大（8K 的 PNG 放得下）
MAX_SIDE = 8192                       # 同 server/edit.MAX_SIDE：開進編輯器的工作檔存得下
_HEAD = re.compile(r"^data:image/(png|jpeg|webp);base64$")
_EXT = {"PNG": ".png", "JPEG": ".jpg", "WEBP": ".webp"}       # 圖庫認得的（core/gallery_index.EXTS）
_BAD = re.compile(r'[<>:"/\\|?*\x00-\x1f]')
_RESERVED = {"CON", "PRN", "AUX", "NUL", *(f"COM{i}" for i in range(1, 10)), *(f"LPT{i}" for i in range(1, 10))}


def import_dir():
    """跟從 .kra、Eagle 參考圖加進圖庫的放在一起（server/kra.py、server/explore.import_ref）"""
    return Path(C.OUTPUT_DIR) / "imports"


def safe_stem(name):
    """瀏覽器給的檔名 → 可以放在 imports 裡的檔名主體：只取最後一段、換掉 Windows 不能用的字、
    拿掉頭尾的空白與點、太長截掉；空的或是 CON 這類保留名稱另外處理"""
    base = re.split(r"[\\/]", str(name or ""))[-1]
    stem = base.rpartition(".")[0] if "." in base.strip(".") else base
    stem = _BAD.sub("_", stem).strip(" .")[:100].strip(" .")
    if not stem:
        return "import"
    return f"_{stem}" if stem.upper() in _RESERVED else stem


def _sha1(path):
    h = hashlib.sha1()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _decode(data_url):
    """data URL → (位元組, 副檔名, (寬, 高))；不對回 {error}"""
    from PIL import Image
    head, _, body = str(data_url or "").partition(",")
    if not _HEAD.match(head) or not body:
        return {"error": tr("srv.cn.badType")}
    if len(body) > (MAX_BYTES + 2) // 3 * 4:
        return {"error": tr("srv.imgTooBig")}
    try:
        raw = base64.b64decode(body, validate=True)
    except (binascii.Error, ValueError):
        return {"error": tr("srv.imgUnreadable2")}
    try:
        with Image.open(io.BytesIO(raw)) as im:
            ext, size = _EXT.get(im.format), im.size
            if ext and max(size) <= MAX_SIDE:
                im.load()                       # 整張解得開（截斷、壞掉的檔現在就說，不要等到精修或縮圖才出錯）
    except Image.DecompressionBombError:
        return {"error": tr("srv.imp.tooBig", n=MAX_SIDE)}
    except Exception:                           # Pillow 讀壞檔會丟各種例外（OSError、SyntaxError、ValueError…）
        return {"error": tr("srv.imgUnreadable2")}
    if not ext:                                 # 標頭寫 PNG、內容其實是 GIF 這類：照實際內容認
        return {"error": tr("srv.cn.badType")}
    if max(size) > MAX_SIDE:
        return {"error": tr("srv.imp.tooBig", n=MAX_SIDE)}
    return raw, ext, size


def import_image(con, data):
    """data：{name（原本的檔名）, data（圖片的 data URL）}。回傳 {id, filename, existed} 或 {error}。
    呼叫的地方要拿著 DB_WRITE_LOCK（找名字到寫進去之間不能有另一個匯入插進來）"""
    got = _decode(data.get("data"))
    if isinstance(got, dict):
        return got
    raw, ext, _ = got
    return store(con, raw, ext, safe_stem(data.get("name")))


def store(con, raw, ext, stem, folder=None):
    """圖檔的位元組原封不動存進 folder（預設 imports）、加進圖庫索引（精修的空白畫布與手稿也走這裡，server/sketch.py）。
    同名而且內容一樣：用已經在的那份；同名但內容不同：存成「名稱_2」。回傳 {id, filename, existed} 或 {error}。
    呼叫的地方要拿著 DB_WRITE_LOCK"""
    try:
        import gallery_index as GI
    except ImportError:
        from core import gallery_index as GI
    folder = Path(folder) if folder else import_dir()
    digest = hashlib.sha1(raw).hexdigest()
    n, existed = 1, False
    while True:
        dest = folder / (f"{stem}{ext}" if n == 1 else f"{stem}_{n}{ext}")
        if not dest.exists():
            break
        if dest.is_file() and dest.stat().st_size == len(raw) and _sha1(dest) == digest:
            existed = True                      # 同一個檔開過了：用那一份
            break
        n += 1
    if not existed:
        try:
            folder.mkdir(parents=True, exist_ok=True)
            tmp = dest.with_name(dest.name + ".tmp")
            tmp.write_bytes(raw)
            tmp.replace(dest)
        except OSError:
            return {"error": tr("srv.x.importFail")}
    row = con.execute("SELECT id FROM images WHERE lower(path) = lower(?)", (str(dest),)).fetchone()
    if not row:
        if not GI.index_file(con, dest):
            return {"error": tr("srv.x.importFail")}
        con.commit()
        row = con.execute("SELECT id FROM images WHERE lower(path) = lower(?)", (str(dest),)).fetchone()
    if not row:
        return {"error": tr("srv.x.importFail")}
    return {"id": row[0], "filename": dest.name, "existed": existed}
