# -*- coding: utf-8 -*-
"""高清化（精修的「高清化」）：放大模型的清單、倍數與尺寸，以及「只放大」的結果怎麼存。

兩種做法：
  只放大：工作行程用放大模型（core/upscale.py）放大，這裡存成新圖——很快，不重畫
  放大＋補細節：走生成佇列（pipeline._hires）：放大後切成約 1MP 的重疊小塊，每塊用低修改幅度重畫再貼回
1 倍是大小不變：補細節時在放大的畫布上重畫再縮回（core/upscale.detail_size）；只放大時要選放大模型，不然圖不會變。
放大模型照模型總資料夾的分類（ESRGAN、RealESRGAN、upscale_models…）找，同一個檔案放在兩個地方只列一次。
"""

import json
import time
from pathlib import Path

from .resources import res_dirs
from .state import C

SCALES = (1, 1.5, 2, 3, 4)
MAX_SIDE = 4096            # 跟精修的上限一樣（refine.SIZE_MAX）
EXTS = (".safetensors", ".pth", ".pt")


def display_name(filename):
    """檔名 → 顯示的名字：副檔名拿掉（4x-UltraSharp.pth.pt 這種疊了兩層的也一起拿掉）"""
    name = filename
    changed = True
    while changed:
        changed = False
        for ext in EXTS:
            if name.lower().endswith(ext) and len(name) > len(ext):
                name, changed = name[:-len(ext)], True
    return name


def scan_files():
    """放大模型資料夾裡的檔案（ESRGAN 的模型多半是 .pth，資源庫的掃描不收，所以這裡自己找）"""
    files = []
    for d in res_dirs("upscaler"):
        try:
            files += sorted(x for x in Path(d).rglob("*") if x.is_file())
        except OSError:
            continue
    return files


def upscalers():
    """放大模型：[{name, path, bytes}]，照名字排；同名、同大小的（同一個檔案放在兩個資料夾）只留一個"""
    out, seen = [], set()
    for p in scan_files():
        if not p.name.lower().endswith(EXTS):
            continue
        try:
            size = p.stat().st_size
        except OSError:
            continue
        name = display_name(p.name)
        if (name.lower(), size) in seen:
            continue
        seen.add((name.lower(), size))
        out.append({"name": name, "path": str(p), "bytes": size})
    out.sort(key=lambda x: x["name"].lower())
    return out


def find(name):
    return next((m for m in upscalers() if m["name"] == name), None)


HIRES_MAX_SCALE = 4.0      # 生成台 Hires fix 的倍數上限（Forge 也是 4）


# 生成台 Hires fix 能用的架構（core/pipeline.hires_ok、web/js/options.js 的 HIRES_ARCHS）：SD 1.5 沒有 img2img 的路
HIRES_ARCHS = ("sdxl", "anima", "zimage", "krea2", "qwen21", "klein4", "klein9", "flux1", "flux1s", "kontext", "moss")


def hires_align(arch):
    """放大後的寬高對齊多少：跟 core/pipeline.hires_align 一樣（SDXL 照 Forge 對齊 8，其他 16）"""
    return 8 if arch == "sdxl" else 16


def hires_size(w, h, scale, align=8):
    """生成台 Hires fix 第二輪的大小：跟 core/pipeline.hires_size 一樣（寬 × 倍數取整數，再對齊）"""
    s = float(scale)
    return int(w * s) // align * align, int(h * s) // align * align


def hires_job(raw, cfg, w, h):
    """生成台的 Hires fix → 生成工作的 hires（core/pipeline._hires_fix）。
    raw：生成台送來的 {scale, strength, upscaler, steps}；不是 dict（API、AI 助理沒送，只有開關）就照設定的 HIRES_*。
    回傳 {"hires": …}，可能多一個 "warn"（找不到放大模型、改用一般縮放）；或 {"error": …}。warn／error 是 (語系鍵, 參數)"""
    src = raw if isinstance(raw, dict) else {}

    def num(k, key, default, lo, hi, cast=float):
        try:
            v = cast(src.get(k, cfg.get(key, default)))
        except (TypeError, ValueError):
            v = default
        if v != v:                                   # NaN
            v = default
        return min(hi, max(lo, v))

    scale = num("scale", "HIRES_SCALE", 1.5, 1.0, HIRES_MAX_SCALE)
    strength = num("strength", "HIRES_STRENGTH", 0.4, 0.05, 1.0)
    steps = num("steps", "HIRES_STEPS", 0, 0, 200, lambda x: int(float(x)))
    tw, th = hires_size(w, h, scale)          # 對齊 8：flow 架構對齊 16 只會更小，上限照這個查就夠
    if max(tw, th) > MAX_SIDE:
        return {"error": ("srv.h.upTooBig", {"n": MAX_SIDE})}
    out = {"hires": {"scale": scale, "strength": strength, "steps": steps, "upscaler": ""}}
    name = str(src.get("upscaler", cfg.get("HIRES_UPSCALER", "")) or "")
    if name and (tw, th) != (w, h):                 # 1 倍不放大，用不到放大模型
        m = find(name)
        if m:
            out["hires"]["upscaler"] = m["path"]
        else:
            out["warn"] = ("srv.h.hiresNoModel", {"name": name})
    return out


def target_size(w, h, scale):
    """放大後的大小（對齊 16，生成要求）；超過上限回 None"""
    try:
        scale = float(scale)
    except (TypeError, ValueError):
        return None
    if scale not in SCALES:
        return None
    tw, th = round(w * scale / 16) * 16, round(h * scale / 16) * 16
    return (tw, th) if max(tw, th) <= MAX_SIDE else None


def _source_meta(path):
    from PIL import Image
    try:
        with Image.open(path) as im:
            return im.info.get("parameters") or "", im.info.get("coco") or ""
    except OSError:
        return "", ""


def save_result(src_path, img, scale, model_name, out_dir=None):
    """只放大的結果存成新圖：生成參數照原圖的留著，coco JSON 記 init（版本列靠它）與 upscale"""
    from PIL import PngImagePlugin
    src = Path(src_path)
    params, coco = _source_meta(src)
    try:
        c = json.loads(coco) if coco else {}
    except ValueError:
        c = {}
    c = {k: v for k, v in c.items() if k not in ("init", "strength", "inpaint", "faces", "edit_of", "rembg", "upscale")}
    c.update({"init": str(src), "upscale": {"scale": scale, "model": model_name or "Lanczos", "detail": False}})
    info = PngImagePlugin.PngInfo()
    if params:
        info.add_text("parameters", params)
    info.add_text("coco", json.dumps(c, ensure_ascii=False))
    folder = Path(out_dir or (Path(C.OUTPUT_DIR) / time.strftime("%Y-%m-%d")))
    folder.mkdir(parents=True, exist_ok=True)
    tag = f"x{scale:g}"
    out = folder / f"{src.stem}_{tag}.png"
    n = 2
    while out.exists():
        out = folder / f"{src.stem}_{tag}_{n}.png"
        n += 1
    img.save(out, "PNG", pnginfo=info)
    return out
