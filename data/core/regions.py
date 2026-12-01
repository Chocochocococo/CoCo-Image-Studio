# -*- coding: utf-8 -*-
"""分區提示詞（使用者的點子，2026-11-17 決定先做；SDXL）：在畫面上畫幾個方框，每個方框寫自己的提示詞；
生成台的提示詞是整張共用的（畫風、光線、背景、人數）。

做法：注意力分區。跟 A1111 Regional Prompter 的 Attention 模式、ComfyUI 的 Attention Couple 是同一種想法，程式自己寫。
UNet 每一層「看提示詞」的那一步（cross-attention，diffusers 的 attn2），正面提示詞那一路：
  - 方框外：照原本，只看共用的提示詞
  - 方框裡：看「共用＋這個方框」的提示詞（兩段各自編碼再接起來，跟中間寫 BREAK 一樣）
  每一格照被方框蓋住的比例混合（注意力那層的格子比圖粗：1024² 的圖是 64² 與 32² 格），重疊的地方平分。
負面提示詞那一路、SDXL 的整句向量（pooled）照原本，用共用的。自注意力不動：整張還是一起算，所以畫面接得起來；
也因為這樣，方框只是大致的位置，邊界會有一點滲色。
多算的只有每層、每個方框一次 cross-attention（提示詞只有幾百個 token，比畫面的自注意力小很多），速度跟一般生成差不多。
沒有方框時完全不換注意力層，出圖跟以前逐位元相同。

構圖方式（2026-11-17，使用者測三人、四人失敗後要加強）：上面的做法只改「看提示詞」那一步，模型一開始決定只畫一個人時攔不住
（四格 2×2 四張都畫成一個人）。「混合」「分開」在雜訊還多的前 30%，把每個方框那塊潛空間單獨當成一張圖算一次再貼回去
（area_forward，想法參考 ComfyUI 的 Area Composition）：混合＝跟整張那份平均（場景比較連貫），分開＝方框裡只用方框那份
（人數最準，但每格的背景各自不同）。慢約三成，所以預設「一起畫」（只有上面的注意力分區）。
實測與試過不採用的做法（自注意力擋住別的方框、只調低、拿掉人數…）見 DEVLOG 2026-11-17。
"""

import contextlib
import math


class Regions:
    """一次生成的方框：ctxs 是每個方框的提示詞向量（共用＋方框，[1, token 數, 維度]），
    boxes 是 [x0, y0, x1, y1]（0～1，圖的比例），latent 是潛空間的大小（高, 寬）"""

    def __init__(self, ctxs, boxes, latent, compose="together", actxs=None):
        self.ctxs = _same_length(list(ctxs))
        self.boxes = [tuple(float(v) for v in b) for b in boxes]
        self.h, self.w = int(latent[0]), int(latent[1])
        self._w = {}
        self.kv = {}            # 每一層方框的 K、V：提示詞整次生成都一樣，第一步算好就留著（2 個方框約 0.1 GB）
        self.used = 0           # 套用了幾次（測試與紀錄用）
        # 構圖方式：混合、分開時，前 AREA 的時間步每個方框那塊單獨算一次再貼回去（area_forward）；一起畫＝不做
        self.compose = compose if compose in COMPOSE else "together"
        self.area = AREA if self.compose != "together" else 0.0
        self.area_full = COMPOSE[self.compose]
        # 方框單獨算時用的提示詞向量（共用的拿掉人數，strip_counts）；None＝同 ctxs
        self.actxs = list(actxs) if actxs is not None else None
        self.cropping = False   # 正在算方框那塊：分區的注意力層照原本（格子對不上整張）
        self.areaed = 0         # 貼回去幾次（測試與紀錄用）
        self.t = None           # 這一步的時間步（applied 掛在 UNet 上記下來；SDXL 是 999 → 0）

    def area_on(self):
        """這一步要不要先各自構圖：雜訊還多的前段（時間步 ≥ 1000 ×（1 − area））"""
        return self.area > 0 and self.t is not None and self.t >= 1000 * (1 - self.area)

    def grid(self, n):
        """注意力那層有 n 格 → (高, 寬, 縮小倍數)；對不上回 None。UNet 每往下一層長寬各除 2（無條件進位）"""
        for f in (1, 2, 4, 8, 16, 32):
            hh, ww = math.ceil(self.h / f), math.ceil(self.w / f)
            if hh * ww == n:
                return hh, ww, f
        return None

    def weights(self, n, device, dtype):
        """n 格 → (每個方框的權重 [方框數, n, 1], 方框外的權重 [n, 1])；格子對不上回 None"""
        key = (n, device, dtype)
        if key not in self._w:
            g = self.grid(n)
            self._w[key] = None if g is None else _weights(self.boxes, *g, self.h, self.w, device, dtype)
        return self._w[key]


def _same_length(ctxs):
    """方框的提示詞長度不同（多寫了一塊 75 個 token）時，每個都重複到一樣長，才能一次算完所有方框。
    注意力看重複幾次的同一串，結果跟看一次一樣（每個位置的份量平均分掉，加回來不變；conditioning._pad_pair 同一個道理）"""
    if len({c.shape[1] for c in ctxs}) <= 1:
        return ctxs
    n = math.lcm(*(c.shape[1] for c in ctxs))
    return [c.repeat(1, n // c.shape[1], 1) for c in ctxs]


def _weights(boxes, hh, ww, f, h, w, device, dtype):
    """每一格被每個方框蓋住的比例（照面積算，邊緣的格子是 0～1 之間）；加起來超過 1（重疊）的格子照比例縮回 1，
    剩下的給方框外（只看共用的提示詞）"""
    import torch
    c = _coverage(boxes, hh, ww, f, h, w)
    c = c / torch.clamp(c.sum(0, keepdim=True), min=1.0)
    bg = torch.clamp(1.0 - c.sum(0), min=0.0)
    return c[:, :, None].to(device, dtype), bg[:, None].to(device, dtype)


def _coverage(boxes, hh, ww, f, h, w):
    """每個方框蓋住每一格的比例 [方框數, 格數]（float64，還沒照重疊縮回）"""
    import torch

    def cover(lo, hi, cells, f, size):
        # 第 j 格蓋住潛空間的 [j·f, (j+1)·f)，最後一格可能超出圖（UNet 往下縮時無條件進位）：只算圖裡面的部分
        edges = torch.clamp(torch.arange(cells + 1, dtype=torch.float64) * f / size, max=1.0)
        a, b = edges[:-1], edges[1:]
        span = torch.clamp(b - a, min=1e-12)
        return torch.clamp(torch.minimum(b, torch.tensor(hi, dtype=torch.float64))
                           - torch.maximum(a, torch.tensor(lo, dtype=torch.float64)), min=0) / span

    cov = []
    for x0, y0, x1, y1 in boxes:
        cy, cx = cover(y0, y1, hh, f, h), cover(x0, x1, ww, f, w)
        cov.append((cy[:, None] * cx[None, :]).reshape(-1))
    return torch.stack(cov)


def _plain(attn):
    """這一層是 SDXL／SD 1.5 一般的 cross-attention（沒有額外的正規化、殘差）才換；其他的照原本"""
    return (getattr(attn, "spatial_norm", None) is None and getattr(attn, "group_norm", None) is None
            and not getattr(attn, "norm_cross", None) and getattr(attn, "norm_q", None) is None
            and getattr(attn, "norm_k", None) is None and not getattr(attn, "residual_connection", False))


class RegionAttn:
    """包住原本的注意力處理器：先照原本算（負面那一路、方框外都是這份），正面那一路再把方框的結果照權重混進去。
    diffusers 的 CFG 把一批排成 [負面, 正面]；CFG 關掉或 NGMS 省略負面時只有正面一份"""

    def __init__(self, base, reg):
        self.base, self.reg = base, reg

    def __call__(self, attn, hidden_states, encoder_hidden_states=None, attention_mask=None, temb=None, *args, **kwargs):
        import torch
        import torch.nn.functional as F
        out = self.base(attn, hidden_states, encoder_hidden_states, attention_mask, temb, *args, **kwargs)
        if (encoder_hidden_states is None or attention_mask is not None or hidden_states.ndim != 3
                or not self.reg.ctxs or self.reg.cropping or not _plain(attn)):
            return out
        n, cells = hidden_states.shape[:2]
        wb = self.reg.weights(cells, out.device, out.dtype)
        if wb is None:
            return out
        w, bg = wb
        lo = n // 2 if n > 1 else 0                         # 正面那一路
        hs = hidden_states[lo:]
        m, heads = hs.shape[0], attn.heads
        q = attn.to_q(hs)
        hd = q.shape[-1] // heads
        k, v = self._kv(attn, heads, hd, hs)                # [方框數, 頭, token, 每頭維度]
        r = k.shape[0]
        # 所有方框一次算：每一列正面 × 每個方框
        q = q.view(m, -1, heads, hd).transpose(1, 2)
        q = q[:, None].expand(-1, r, -1, -1, -1).reshape(m * r, heads, -1, hd)
        k = k[None].expand(m, -1, -1, -1, -1).reshape(m * r, heads, -1, hd)
        v = v[None].expand(m, -1, -1, -1, -1).reshape(m * r, heads, -1, hd)
        o = F.scaled_dot_product_attention(q, k, v, dropout_p=0.0, is_causal=False)
        o = o.transpose(1, 2).reshape(m, r, -1, heads * hd).to(hs.dtype)
        # 輸出的線性層先混再算一次（線性：Σ wᵢ·(W·oᵢ + b) = W·(Σ wᵢ·oᵢ) + b·Σ wᵢ），不用每個方框各算一次
        mix = (o * w[None]).sum(1)                          # [列, 格數, 維度]
        proj = attn.to_out[0]
        reg = proj(mix)
        bias = getattr(proj, "bias", None)
        if bias is not None:
            reg = reg + bias * (w.sum(0) - 1)
        reg = attn.to_out[1](reg) / attn.rescale_output_factor
        acc = out[lo:] * bg + reg
        self.reg.used += 1
        return torch.cat([out[:lo], acc]) if lo else acc

    def _kv(self, attn, heads, hd, like):
        """這一層所有方框的 K、V（[方框數, 頭, token, 每頭維度]）：第一次算好留著，之後每一步直接用"""
        import torch
        got = self.reg.kv.get(id(attn))
        if got is None:
            c = torch.cat(self.reg.ctxs).to(like.device, like.dtype)
            r = c.shape[0]
            k = attn.to_k(c).view(r, -1, heads, hd).transpose(1, 2)
            v = attn.to_v(c).view(r, -1, heads, hd).transpose(1, 2)
            got = self.reg.kv[id(attn)] = (k, v)
        return got


# 構圖方式 → 方框裡「整張那份」的份量（1＝跟方框那份平均；0＝只用方框那份）
COMPOSE = {"together": 1.0, "blend": 1.0, "apart": 0.0}
AREA = 0.3      # 前 30% 的時間步單獨算方框：實測四格前 30% 與 50% 一樣 6/6，30% 比較快、分格感也一樣
# 方框那份的邊緣漸變幾格潛空間（一格 8 像素），照實測過的：分開 12 格（比 4 格的接縫柔和，四格 6/6、四人並排 5/6）；
# 混合 4 格（實測的就是這個；整張那份一直都在，接縫本來就不明顯）
FEATHER = {"blend": 4, "apart": 12}

CN_KEYS = ("down_block_additional_residuals", "mid_block_additional_residual", "down_intrablock_additional_residuals")

# 講「整張有幾個人」的標籤：方框單獨算時拿掉（那一塊被當成一整張圖，看到 2girls、side by side 會在一格裡畫兩個人；
# 實測兩人並排 6/6 → 0/6）。每個方框自己寫的 1girl 不受影響（只拿掉共用提示詞裡的）
_COUNT = __import__("re").compile(r"^(\d+\+?(girl|boy|other)s?|multiple (girls|boys|others)|side by side|group|group picture|crowd)$")


def strip_counts(prompt):
    """共用提示詞拿掉人數那類標籤（逗號分開的一段整段拿掉；括號、權重照寫法認：(2girls:1.2)、(side_by_side)）"""
    keep = []
    for part in str(prompt or "").split(","):
        core = part.strip().strip("()[]").split(":")[0].strip().replace("_", " ").lower()
        if not _COUNT.match(core):
            keep.append(part)
    return ",".join(keep).strip().strip(",").strip()


def crop_of(box, h, w, align=8):
    """方框 → 潛空間裡要單獨算的那塊 (y0, y1, x0, x1)：往外對齊 8 格（UNet 往下縮三次，對齊了上下取樣才剛好），不超出圖"""
    x0, y0, x1, y1 = box
    a, b = int(math.floor(y0 * h / align)) * align, min(h, int(math.ceil(y1 * h / align)) * align)
    c, d = int(math.floor(x0 * w / align)) * align, min(w, int(math.ceil(x1 * w / align)) * align)
    return a, b, c, d


def ramp(y0, y1, x0, x1, h, w, feather, device, dtype):
    """方框那份的份量 [1, 1, 那塊的高, 寬]：裡面 1、靠邊 feather 格內漸變到接近 0；碰到圖邊的那一側不漸變（外面沒有別的畫面要接）"""
    import torch

    def edge(n, lo_open, hi_open):
        i = torch.arange(n, dtype=torch.float32)
        r = torch.ones(n)
        if feather > 0 and lo_open:
            r = torch.minimum(r, (i + 0.5) / feather)
        if feather > 0 and hi_open:
            r = torch.minimum(r, (n - i - 0.5) / feather)
        return r.clamp(0, 1)
    ry = edge(y1 - y0, y0 > 0, y1 < h)
    rx = edge(x1 - x0, x0 > 0, x1 < w)
    return (ry[:, None] * rx[None, :])[None, None].to(device, dtype)


def area_forward(unet, reg, orig):
    """方框先各自構圖（想法參考 ComfyUI 的 Area Composition／Conditioning Set Area，程式自己寫）：
    前段的步驟，先照原本算整張（負面、正面），再把每個方框那塊潛空間單獨當成一張圖、用「共用＋方框」的提示詞算一次
    （負面那幾列用原本的負面；共用的提示詞拿掉人數；SDXL 的尺寸條件照那塊的大小、裁切起點 0，讓模型把它當完整的一張圖構圖），
    照份量貼回去：方框裡 =（整張 × area_full ＋ 方框那份）÷ 份量和，方框那份的邊緣漸變。
    捲積、注意力都只看那一塊，所以方框之間真的不會互相影響。ControlNet 的殘差對不上那塊，有 ControlNet 時不做"""
    import torch

    def forward(sample, timestep, encoder_hidden_states=None, *a, **kw):
        out = orig(sample, timestep, encoder_hidden_states, *a, **kw)
        if not reg.area_on() or a or any(kw.get(k) is not None for k in CN_KEYS):
            return out
        eps = out[0] if isinstance(out, tuple) else out.sample
        n = sample.shape[0]
        lo = n // 2 if n > 1 else 0
        H, W = sample.shape[-2:]
        ack = kw.get("added_cond_kwargs")
        full_w = torch.ones(1, 1, H, W, device=eps.device, dtype=torch.float32)
        acc = torch.zeros_like(eps, dtype=torch.float32)
        cnt = torch.zeros(1, 1, H, W, device=eps.device, dtype=torch.float32)
        reg.cropping = True
        try:
            for box, ctx in zip(reg.boxes, reg.actxs or reg.ctxs):
                y0, y1, x0, x1 = crop_of(box, H, W)
                if y1 - y0 < 16 or x1 - x0 < 16:                    # 太小的方框單獨算畫不出東西，照整張的
                    continue
                # 負面那幾列也單獨算（用原本的負面）：只換正面的話，負面是整張的、正面是那一塊的，CFG 相減會放大
                # （實測飽和度從 60～78 跳到 112～122）。長度不同時重複到一樣長
                c = ctx.to(sample.device, sample.dtype)
                parts = [encoder_hidden_states[i:i + 1] for i in range(lo)] + [c] * (n - lo)
                ln = math.lcm(*(p.shape[1] for p in parts))
                ehs = torch.cat([p.repeat(1, ln // p.shape[1], 1) for p in parts])
                k2 = {}
                if ack is not None:
                    ids = ack["time_ids"]
                    ids = torch.tensor([[(y1 - y0) * 8, (x1 - x0) * 8, 0, 0, (y1 - y0) * 8, (x1 - x0) * 8]],
                                       dtype=ids.dtype, device=ids.device).expand(n, -1)
                    k2 = {"added_cond_kwargs": {"text_embeds": ack["text_embeds"], "time_ids": ids}}
                e = type(unet).forward(unet, sample[..., y0:y1, x0:x1], timestep, ehs, return_dict=False, **k2)[0]
                wb = ramp(y0, y1, x0, x1, H, W, FEATHER[reg.compose], eps.device, torch.float32)
                acc[..., y0:y1, x0:x1] += e.float() * wb
                cnt[..., y0:y1, x0:x1] += wb
                full_w[..., y0:y1, x0:x1] = torch.minimum(full_w[..., y0:y1, x0:x1], 1 - (1 - reg.area_full) * wb)
        finally:
            reg.cropping = False
        eps = ((eps.float() * full_w + acc) / (full_w + cnt)).to(eps.dtype)
        reg.areaed += 1
        if isinstance(out, tuple):
            return (eps,) + tuple(out[1:])
        out.sample = eps
        return out
    return forward


@contextlib.contextmanager
def applied(unet, reg):
    """生成期間把 UNet 的 cross-attention 換成 RegionAttn，記下每一步的時間步；混合、分開時 forward 再包一層 area_forward。
    結束（包括出錯）一定換回原本的處理器與 forward、拿掉記時間步的掛勾"""
    if reg is None or unet is None:
        yield
        return
    procs = dict(unet.attn_processors)

    def swap(k, p):
        return RegionAttn(p, reg) if k.endswith("attn2.processor") else p

    def step(_mod, args, kwargs):
        t = args[1] if len(args) > 1 else kwargs.get("timestep")
        try:
            reg.t = float(t.reshape(-1)[0]) if hasattr(t, "reshape") else float(t)
        except (TypeError, ValueError, IndexError):
            reg.t = None
    unet.set_attn_processor({k: swap(k, p) for k, p in procs.items()})
    hook = unet.register_forward_pre_hook(step, with_kwargs=True)
    own = "forward" in unet.__dict__            # NGMS 之類的可能已經包過一層 forward：換回時照原樣
    orig = unet.forward
    if reg.area > 0:
        unet.forward = area_forward(unet, reg, orig)
    try:
        yield
    finally:
        if reg.area > 0:
            if own:
                unet.forward = orig
            else:
                del unet.forward
        hook.remove()
        unet.set_attn_processor(procs)


def face_prompt(regions, box, size):
    """生成後自動修臉：臉的中心落在哪個方框裡，就把那個方框的提示詞加給這張臉（重疊時取最後畫的那個，跟畫面上蓋在上面的一樣）。
    regions：[{"box": [x0, y0, x1, y1]（0～1）, "prompt"}]；box 是臉的外框（像素）、size 是圖的 (寬, 高)。沒有回空字串"""
    try:
        cx = (float(box[0]) + float(box[2])) / 2 / float(size[0])
        cy = (float(box[1]) + float(box[3])) / 2 / float(size[1])
    except (TypeError, ValueError, IndexError, ZeroDivisionError):
        return ""
    hit = ""
    for r in regions or []:
        b = r.get("box") or []
        if len(b) == 4 and b[0] <= cx <= b[2] and b[1] <= cy <= b[3]:
            hit = str(r.get("prompt") or "").strip()
    return hit
