# -*- coding: utf-8 -*-
"""分區提示詞（core/regions.py 的伺服器那邊，2026-11-17）：檢查生成台送來的方框，整理成工作要的樣子。

生成台的設定：REGIONS ＝ [{"box": [x0, y0, x1, y1]（0～1，圖的比例）, "prompt": 文字}]、REGIONS_ON（開關），
存檔時的整理在 core/settings.as_regions。送出時前端只在開著時帶 regions；這裡再檢查一次：數字、範圍、個數。
方框裡的 # 註解拿掉（跟其他提示詞一樣），<lora:…> 抽出來另外回傳——LoRA 只能整張套用
（方框各自用不同的 LoRA 要多算好幾次，之後再說），留在文字裡又會被當成提示詞。
"""

from i18n import tr

from .prompts import extract_loras, strip_comments
from .state import SET

MIN_SIDE = 0.02         # 方框最窄是圖的 2%（介面上畫不出更小的；太小的畫不出東西）


def clean(items):
    """生成台送來的 regions → {"items": [{box, prompt}], "loras": [(名字, 權重)]} 或 {"error"}。
    提示詞空白（或只有註解）的方框跳過，太小的也跳過（畫不出東西）；跳過的方框裡的 LoRA 也不算"""
    if not isinstance(items, list):
        return {"error": tr("srv.rg.bad")}
    if len(items) > SET.REGIONS_MAX:
        return {"error": tr("srv.rg.tooMany", n=SET.REGIONS_MAX)}
    out, loras = [], []
    for it in items:
        if not isinstance(it, dict):
            return {"error": tr("srv.rg.bad")}
        b = SET.region_box(it.get("box"))
        text = it.get("prompt")
        if b is None or (text is not None and not isinstance(text, str)):
            return {"error": tr("srv.rg.bad")}
        text, tags = extract_loras(strip_comments(text or ""))
        if not text.strip() or b[2] - b[0] < MIN_SIDE or b[3] - b[1] < MIN_SIDE:
            continue
        loras += tags
        out.append({"box": b, "prompt": text.strip()})
    return {"items": out, "loras": loras}
