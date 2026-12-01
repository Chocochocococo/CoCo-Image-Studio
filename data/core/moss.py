# -*- coding: utf-8 -*-
"""
moss.py —— MOSS-Image（OpenMOSS 的 5B 單流 DiT，42 層；Base 與 SFT 兩版架構相同，檔案分不出來）

模型檔是 ComfyUI 的拆分式單檔（Comfy-Org/MOSS-Image 的 moss_image_*_bf16／int8_convrot），VAE 與文字編碼器要另外選：
  VAE          FLUX.2 的 VAE（官方附的是解碼器比較小的 flux2-vae_small；klein 用的 flux2-vae 也裝得上，latent 一樣）
  文字編碼器   Qwen3.5-9B（qwen3.5_9b_int8_convrot 或 bf16；只載文字的部分）
架構代號：moss。

**模型類別用官方的。** DiT、排程器、管線官方只放在模型庫裡（trust_remote_code），原封不動抄進
core/vendor/mossimage/（Apache 2.0）。CoCo 只改兩件事：
  鍵名      Comfy-Org 把每層的 q、k、v 合成一個 proj.qkv（q 在前），載入時拆回官方的三個（2026-11-10 拿官方權重第 3 層核對：
            順序 q、k、v；int8 還原後跟官方 bf16 差 0.85%，不旋轉差 137%）。LoRA 的鍵名也是官方那三個，不用另外對照
  計算精度  官方的 _Block.forward 拿 proj['q'].weight.dtype 當計算精度；int8 的權重會讓輸入被轉成 int8。
            換成 CocoMossBlock：只把那個精度固定成 bf16，其餘照抄（bf16 的檔逐位元相同，tests/test_moss.py）
去噪迴圈 CoCo 自己寫（denoise：要接 CoCo 的取樣器、進度、img2img 與局部重繪），跟官方管線同 seed 逐位元相同。

**int8 + convrot。** 跟 Qwen Image 2.1 同一種格式、同一套程式（qwen21 的 Int8Linear：有 comfy_kitchen 就直接用 int8 算）。
文字編碼器一次只編一句，先還原再算。

**排程。** 官方：shift 5（固定，不看解析度），σ 先平移、再貼到訓練時的 1000 格上（MOSSImageScheduler）。CoCo 算好整條 σ
交給取樣器（取樣器自己的 shift 設成 1）。CFG 3、負面那一路跳過第 22 層（官方的預設，兩路各算一次）。

**提示詞。** Qwen3.5 的對話模板（enable_thinking），取最後的 norm 之後的輸出，不補齊、最長 4096 個 token。
官方的 JSON 版面（layout）提示詞照原樣送，不當成權重語法清掉。

**放大過的底圖（修臉的小臉）。** 這個模型對底圖很忠實：修臉、只重畫遮罩附近時，裁出來的小塊放大好幾倍，是糊的，
它在很高的雜訊量下照樣畫成糊的（同一顆 VAE 的 klein 會自己畫清楚），周圍每一步都換回糊的底圖時，臉也跟著畫成糊的。
所以底圖放大過時（pipeline._inpaint 給的 _upscale > 1）做兩件事，沒放大的照一般的局部重繪：
  起點的雜訊多加一點（noise_boost）   A1111／Forge 放大重繪的 extra noise 同一個手法，模型才會補細節
  遮罩外只在前段換回底圖（RELEASE）   σ 降到 RELEASE 以下就整塊一起畫：前段定住顏色與構圖，後段周圍跟臉一起變清楚。
                                      遮罩外的像素最後照樣是原圖的（貼回時只用遮罩裡的，inpaint.paste_back）

**記憶體。** 主模型跟 Z-Image 同一套（放得下整個放，放不下邊算邊搬）；文字編碼器（int8 9.7 GB）直接映射檔案、
編碼時一層一層搬上顯示卡（qwen21.stream_text_encoder）。VAE 照官方用 32 位元。

**用指示修圖。** 官方沒有修圖模型：用社群的修圖 LoRA（chinoll/Moss-Image-Edit），伺服器在用 MOSS-Image 修圖時自動套上
（server/assets.moss_edit_lora）。參考圖每層的 k、v 開始前算一次（ref_kv），畫的時候接在後面（_with_refs），做法見「用指示修圖」那一節。
2026-11-15 RTX 5080 跟 ComfyUI 0.45.0 的官方修圖範本比（同 seed、CPU 抽的同一份雜訊、30 步、CFG 4）：10 張平均差 2.8/255，看不出差別。
"""

import json
import re
import time
import types
from pathlib import Path

import i18n

ROOT = Path(__file__).resolve().parent.parent
TOKENIZER = ROOT / "assets" / "moss" / "tokenizer"         # Qwen3.5 的詞彙（24.8 萬個，跟 Qwen3 的不一樣）

PREFIX = "model.diffusion_model."
TITLE = "MOSS-Image"
TE_FILE = ("Qwen3.5-9B", "qwen3.5_9b")
VAE_FILE = ("FLUX.2", "flux2-vae_small")
# Qwen3.5 的對話模板（一則 user 訊息、add_generation_prompt、enable_thinking）：跟官方 tokenizer 的 apply_chat_template
# 逐字相同（內容前後的空白模板會去掉）
TEMPLATE = "<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n<think>\n"
MAX_TOKENS = 4096                         # 官方的 max_sequence_length，超過的截掉
MULTIPLE = 16                             # 寬高要 16 的倍數（VAE 縮小 8 倍、再 2×2 打包）
SHIFT = 5.0                               # 官方 scheduler_config.json 的 shift
TRAIN_STEPS = 1000
TRAIN_SHIFT = 1.0                         # 官方的 training_shift：σ 貼到這條訓練時的格子上
DEFAULT_CFG, DEFAULT_STEPS = 3.0, 50      # 官方建議
UNCOND_SKIP = (22,)                       # 官方的 uncond_skip_layers：負面那一路跳過這層（從 0 算）
QUANT_OK = {"int8_tensorwise"}            # 認得的 ComfyUI 量化格式（其他的載入前就擋下）

# 官方 text_encoder/config.json 的 text_config（Qwen3.5-9B）；大小（層數、寬度、詞彙表）從權重讀
TEXT_CONFIG = {"attention_bias": False, "attention_dropout": 0.0, "head_dim": 256, "hidden_act": "silu",
               "linear_conv_kernel_dim": 4, "linear_key_head_dim": 128, "linear_num_key_heads": 16,
               "linear_num_value_heads": 32, "linear_value_head_dim": 128, "max_position_embeddings": 262144,
               "num_attention_heads": 16, "num_key_value_heads": 4, "rms_norm_eps": 1e-6,
               "rope_parameters": {"mrope_interleaved": True, "mrope_section": [11, 11, 10], "partial_rotary_factor": 0.25,
                                   "rope_theta": 10000000, "rope_type": "default"},
               "tie_word_embeddings": False, "use_cache": False}


def te_name():
    """「Qwen3.5-9B（qwen3.5_9b）」，照介面語言"""
    return i18n.tr("srv.part.hint", name=TE_FILE[0], file=TE_FILE[1])


# ---------------------------------------------------------------- 認檔、鍵名

def _strip(k):
    return k[len(PREFIX):] if k.startswith(PREFIX) else k


def is_moss(keys):
    """MOSS-Image 的 transformer 單檔：全模型共用的 modulation、video_embedder、兩層的 text_embedder"""
    ks = {_strip(k) for k in keys}
    return "shared_block_modulation.weight" in ks and "video_embedder.weight" in ks and "text_embedder.proj.weight" in ks


def convert(raw):
    """單檔 → 官方的鍵名。Comfy-Org 把每層的 proj.q／k／v 合成 proj.qkv（q 在前），拆回三個
    （int8 的每列比例一起切；各自複製一份，三個才不會共用同一塊記憶體）。量化的說明另外讀（split_quant）。
    官方命名的檔照原樣"""
    out = {}
    for k, v in raw.items():
        k = _strip(k)
        if k.endswith((".comfy_quant", ".comfy_attention.config")):
            continue
        if ".proj.qkv." in k:
            if v.shape[0] % 3:
                raise RuntimeError(i18n.tr("eng.m.badQkv", k=k, shape=tuple(v.shape)))
            for name, part in zip("qkv", v.chunk(3, dim=0)):
                out[k.replace(".proj.qkv.", f".proj.{name}.")] = part.clone()
        else:
            out[k] = v
    return out


def split_quant(quant):
    """{模組: 旋轉的分組大小}：合起來的 proj.qkv 照 convert 拆成三個"""
    out = {}
    for k, g in quant.items():
        if k.endswith(".proj.qkv"):
            for name in "qkv":
                out[k[:-len("qkv")] + name] = g
        else:
            out[k] = g
    return out


def _count(sd, prefix):
    idx = {int(k[len(prefix):].split(".")[0]) for k in sd if k.startswith(prefix)}
    return max(idx) + 1 if idx else 0


def _transformer_config(sd):
    dim, latent = sd["video_embedder.weight"].shape
    return {"dim": dim, "ffn_dim": sd["layers.0.proj.ffn_down.weight"].shape[1],
            "num_heads": dim // sd["layers.0.q_norm.weight"].shape[0], "num_layers": _count(sd, "layers."),
            "text_dim": sd["text_embedder.proj.weight"].shape[1], "freq_dim": sd["time_embedding.0.weight"].shape[1],
            "latent_channels": latent, "rope_base": 10000.0}


def _text_config(sd):
    """Qwen3.5 文字模型的設定：官方的值加上從權重讀的大小；哪幾層是線性注意力看鍵名（官方每 4 層一層完整注意力）"""
    n = _count(sd, "layers.")
    vocab, width = sd["embed_tokens.weight"].shape
    return dict(TEXT_CONFIG, vocab_size=vocab, hidden_size=width, num_hidden_layers=n,
                intermediate_size=sd["layers.0.mlp.gate_proj.weight"].shape[0],
                layer_types=["linear_attention" if f"layers.{i}.linear_attn.in_proj_qkv.weight" in sd else "full_attention"
                             for i in range(n)])


# ---------------------------------------------------------------- 載入

def _z():
    try:
        from core import zimage
    except ImportError:
        import zimage
    return zimage


def _krea2():
    try:
        from core import krea2
    except ImportError:
        import krea2
    return krea2


def _q21():
    try:
        from core import qwen21
    except ImportError:
        import qwen21
    return qwen21


def _flux2():
    try:
        from core import flux2
    except ImportError:
        import flux2
    return flux2


def _an():
    try:
        from core import anima
    except ImportError:
        import anima
    return anima


def official():
    """官方的模組（core/vendor/mossimage/pipeline_moss_image.py）"""
    try:
        from core.vendor.mossimage import pipeline_moss_image as m
    except ImportError:
        from vendor.mossimage import pipeline_moss_image as m
    return m


# ---------------------------------------------------------------- 合併運算（主模型每一層裡逐元素的小運算）
# 一層裡正規化、位置旋轉、SiTU、殘差加起來五十幾個逐元素的運算，每個都把整個張量讀一遍寫一遍：1024² 主模型算一次
# 397 毫秒，這些佔一半（2026-11-11，RTX 5080）。這裡把相鄰的合成一個 CUDA 運算（PyTorch 內建的 torch.cuda.jiterator，
# 每個行程第一次用的時候由 NVRTC 編譯，連驗證約 0.2 秒），算一次 298 毫秒。
# 每一步照官方的順序、每一步都先捨入成 bf16 再往下算（分開做的時候 PyTorch 就是這樣），所以結果逐位元相同。
# 編好先驗一遍（_self_check）；編不起來或有一個值對不上，就照原本一步一步算（fused_ops）。
# 平均值不併進來：它要加總，加總的順序一變最後一位就不一樣。
#
# **正規化另外有更快的（設定「MOSS-Image 使用較快的運算」，預設開；2026-11-11 使用者要求做成可以選）。** comfy_kitchen（ComfyUI 用的，
# int8 的層本來就靠它）有連加總一起併的運算：rms_adaln（正規化＋調變）、rms_rope_split_half（q、k 每個頭正規化＋轉位置）。
# 它在核心裡用 32 位元一路算到底、最後才捨入一次，所以跟官方一步一捨入的結果不一樣：同 seed 的圖構圖相同、細節不同，
# 量不出畫質的高低（使用者看圖覺得官方的好一點點）。開了才用（_kitchen_ops、_fast_check），用不了就是上面逐位元相同的那套，紀錄裡說一次。
# SiTU、閘門與殘差兩種情況都是上面那套。
# 2026-11-15（使用者要 MOSS-Image 修圖再快一點）同一個開關另外加兩件事：注意力用 comfy_kitchen 的 int8 注意力（ATTN，見下面），
# int8 層掛 LoRA 時把加回去那一步併進矩陣乘法（krea2.LowRankLinear 的 _coco_addmm）。RTX 5080：一般生圖一次前向 233 → 193 毫秒、
# 一張 50 步 25 → 21 秒；修圖（LoRA＋1MP 參考圖）385 → 279 毫秒、一張 30 步 26 → 19 秒。同 seed 的圖又多一點細節不同
# （跟官方算法比：只換正規化平均差 5/255，再加 int8 注意力 7.5/255；修圖跟改之前差 1～1.5/255）。

# 核心裡一律用 32 位元算（輸入是 bf16 也一樣，最後才轉回去），rb 把中間值捨入成 bf16：取最近的、平手取偶數（跟 PyTorch 的 bf16 一樣）
_ROUND = """
    auto rb = [](float v) -> float {
        unsigned int u = __float_as_uint(v);
        if ((u & 0x7fffffffu) > 0x7f800000u) { return v; }
        u += 0x7fffu + ((u >> 16) & 1u);
        return __uint_as_float(u & 0xffff0000u);
    };
"""
# 名稱 → (輸出幾個, CUDA 程式)。輸出的型別跟著輸入走：有 32 位元的輸入（正規化的倍數 r）輸出就是 32 位元，值已經是 bf16 的
KERNELS = {
    # x.float().square()；one 是 32 位元的 1，只為了讓輸出是 32 位元
    "sq": (1, "template <typename T> T coco_moss_sq(T x, T one) { return x * x; }"),
    # 官方 _RMSNorm 的後半（x.float() * r → bf16 → × weight）加上調變（× (1 + scale) + shift）
    "norm_mod": (1, "template <typename T> T coco_moss_norm_mod(T x, T r, T w, T s, T b) {" + _ROUND + """
    return rb(rb(rb(rb(x * r) * w) * s) + b);
}"""),
    # q、k：每個頭的 _RMSNorm 後半，接官方 _rotate（x * cos + cat(-後半, 前半) * sin）。a、b 是前後兩半
    "qk": (2, "template <typename T> void coco_moss_qk(T a, T b, T r, T wa, T wb, T c, T s, T& oa, T& ob) {" + _ROUND + """
    float na = rb(rb(a * r) * wa), nb = rb(rb(b * r) * wb);
    oa = rb(rb(na * c) + rb(-nb * s));
    ob = rb(rb(nb * c) + rb(na * s));
}"""),
    # 官方 _situ：(4 * tanh(gate / 4) * sigmoid(gate)) * (25 * tanh(hidden / 25))
    "situ": (1, "template <typename T> T coco_moss_situ(T hidden, T gate) {" + _ROUND + """
    float a = rb(rb(4.0f * rb(::tanh(rb(gate / 4.0f)))) * rb(1.0f / (1.0f + ::exp(-gate))));
    float b = rb(25.0f * rb(::tanh(rb(hidden / 25.0f))));
    return a * b;
}"""),
    # x + o * gate
    "add_gated": (1, "template <typename T> T coco_moss_add_gated(T x, T o, T g) {" + _ROUND + """
    return x + rb(o * g);
}"""),
}


def _ref_sq(x, one):
    return x.float().square()


def _ref_norm_mod(x, r, w, s, b):
    return (((x.float() * r).to(x.dtype) * w) * s + b).float()


def _ref_qk(a, b, r, wa, wb, c, s):
    na, nb = (a.float() * r).to(a.dtype) * wa, (b.float() * r).to(b.dtype) * wb
    return (na * c + (-nb) * s).float(), (nb * c + na * s).float()


def _ref_situ(hidden, gate):
    return official()._situ(hidden, gate)


def _ref_add_gated(x, o, g):
    return x + o * g


# 同樣的運算用一般的 PyTorch 一步一步算：驗合併運算用的標準答案（_self_check），沒有顯示卡的測試也用它走合併運算的流程
REFERENCE = {"sq": _ref_sq, "norm_mod": _ref_norm_mod, "qk": _ref_qk, "situ": _ref_situ, "add_gated": _ref_add_gated}


def _ops(fns, device, cuda, fast=(None, None)):
    """fast：comfy_kitchen 的 (rms_adaln, rms_rope_split_half[, int8_attention])，沒有就是 None（正規化用 fns 裡逐位元相同的、
    注意力用 PyTorch 的 SDPA）。rope_for、freqs 是 _freqs 留的上一份"""
    import torch
    return types.SimpleNamespace(cuda=cuda, one=torch.ones(1, device=device), adaln=fast[0], rope=fast[1],
                                 attn=fast[2] if len(fast) > 2 else None, rope_for=None, freqs=None, **fns)


def reference_ops(device="cpu", fast=(None, None)):
    """合併運算的對照版（一般的 PyTorch 運算）"""
    return _ops(REFERENCE, device, False, fast)


def _compile(device):
    from torch.cuda.jiterator import _create_jit_fn, _create_multi_output_jit_fn
    return _ops({name: _create_jit_fn(code) if outs == 1 else _create_multi_output_jit_fn(code, num_outputs=outs)
                 for name, (outs, code) in KERNELS.items()}, device, True)


def _probes(device):
    """驗合併運算用的輸入。每個運算的主要輸入走過全部 65536 個 bf16 值（含無限大、NaN、次正規），其餘隨機、大小差到百萬倍；
    形狀照真的用法（有廣播、有不連續的切片）。SiTU 的 tanh、sigmoid 各只看一個輸入，所以它是全部驗過"""
    import torch
    bf = torch.bfloat16
    g = torch.Generator().manual_seed(0)
    every = torch.arange(-32768, 32768, dtype=torch.int16).view(bf)

    def shuffled(*shape):
        return every[torch.randperm(every.numel(), generator=g)].view(shape)

    def positive(*shape):                    # 正規化的倍數：正的、32 位元
        return 10 ** (torch.rand(shape, generator=g) * 6 - 3)

    def rnd(*shape):
        return (torch.randn(shape, generator=g) * positive(*shape)).to(bf)

    # 先搬上裝置再切：切片搬上去會變成連續的，就驗不到模型裡「切出來的兩半」那種情況
    x, q, w, rope, both, r3, r4, s, b, o, g1, one = (t.to(device) for t in (
        shuffled(1, 512, 128), shuffled(1, 64, 8, 128), rnd(128), rnd(1, 64, 1, 128),
        torch.cat((shuffled(1, 256, 256), shuffled(1, 256, 256)), -1), positive(1, 512, 1), positive(1, 64, 8, 1),
        rnd(1, 1, 128), rnd(1, 1, 128), shuffled(1, 512, 128), rnd(1, 1, 128), torch.ones(1)))
    halves = both.chunk(2, -1)
    return {"sq": [(x, one)],
            "norm_mod": [(x, r3, w, s, b)],
            "qk": [(q[..., :64], q[..., 64:], r4, w[:64], w[64:], rope[..., 64:], rope[..., :64])],
            "situ": [halves, tuple(t.contiguous() for t in halves)],          # 連續的走另一個編譯結果
            "add_gated": [(x, o, g1)]}


def _same_bits(a, b):
    """逐位元相同（兩邊都是 NaN 也算，NaN 裡多的位元不影響結果）"""
    import torch
    ints = {torch.bfloat16: torch.int16, torch.float32: torch.int32}
    if a.dtype != b.dtype or a.shape != b.shape or a.dtype not in ints:
        return False
    ai, bi = a.contiguous().view(ints[a.dtype]), b.contiguous().view(ints[b.dtype])
    return bool(((ai == bi) | (a.isnan() & b.isnan())).all())


def _self_check(ops, device):
    """每個合併運算跟一步一步算的比；回傳第一個對不上的名稱（都對上回傳空字串）"""
    for name, cases in _probes(device).items():
        for args in cases:
            got, want = getattr(ops, name)(*args), REFERENCE[name](*args)
            if not isinstance(got, tuple):
                got, want = (got,), (want,)
            if len(got) != len(want) or not all(_same_bits(a, b) for a, b in zip(got, want)):
                return name
    return ""


FAST = ("rms_adaln", "rms_rope_split_half")
# comfy_kitchen 的正規化跟官方的式子平均差超過這個比例就不用。實測只差在捨入（_fast_check 的輸入：0.28%、0.26%，RTX 5080）；
# 接錯了會差很多（權重沒併進去 23%、sin 與 cos 放反 129%）
FAST_TOLERANCE = 0.02
# 較快的運算另外把注意力換成 comfy_kitchen 的 int8 注意力（Q、K 量化成 int8 再算；ComfyUI 跑 Comfy-Org 這個模型檔的預設，
# 檔裡每層標著 comfy_attention「comfy_kitchen_int8」）。2026-11-15 RTX 5080：修圖那種 4216×8312 一次 3.96 → 1.77 毫秒，
# 一般生圖一次前向 233 → 189 毫秒；跟 32 位元的標準答案平均差 2.7%（PyTorch 的 bf16 SDPA 0.18%），整張圖跟只換正規化的比平均差 1～6/255、
# 構圖一樣。用不了（舊顯示卡、沒有這個運算）或驗不過就只拿掉它，正規化照樣用快的
ATTN = "int8_attention"
ATTN_TOLERANCE = 0.06        # _fast_check 的輸入實測 2.7%；接錯了（k、v 放反、頭與長度對調）差 50% 以上


def _kitchen_ops(device):
    """comfy_kitchen 的 (rms_adaln, rms_rope_split_half, int8_attention 或 None)；正規化那兩個用不了丟出原因。
    要 CUDA 的那份：它另有一般 PyTorch 寫的版本，算得出來但不會比較快，捨入也不一樣。
    int8 注意力不在後端的清單裡，另外問 int8_attention_is_available；用不了就是 None（只慢一點）"""
    import torch
    Q = _q21()
    ck = Q.kitchen()
    if ck is None:
        raise RuntimeError(Q._KITCHEN.get("why") or "comfy_kitchen")
    cuda = ck.list_backends().get("cuda") or {}
    missing = [name for name in FAST if name not in (cuda.get("capabilities") or ())]
    if not cuda.get("available") or missing:
        raise RuntimeError(f"comfy_kitchen cuda: {cuda.get('unavailable_reason') or ', '.join(missing)}")
    attn = getattr(ck, ATTN, None)
    try:
        if attn is not None and not ck.int8_attention_is_available(torch.device(device)):
            attn = None
    except Exception:
        attn = None
    return (*(getattr(ck, name) for name in FAST), attn)


def _fast_check(fast, device):
    """comfy_kitchen 的正規化照 CoCo 的接法（_norm_mod、_norm_rotate）算，跟官方的式子比；
    回傳第一個差太多的名稱（都在捨入的範圍裡回傳空字串）。形狀照真的用法：一批、每頭 128 維"""
    import torch
    device = torch.device(device)
    g = torch.Generator().manual_seed(0)

    def rnd(*shape, std=1.0):
        return (torch.randn(shape, generator=g) * std).to(torch.bfloat16).to(device)

    cuda = device.type == "cuda"
    exact, quick = _ops(REFERENCE, device, cuda), _ops(REFERENCE, device, cuda, fast)
    x, weight, scale, shift = rnd(1, 512, 256, std=3), 1 + rnd(256, std=0.3), rnd(1, 1, 256, std=0.3), rnd(1, 1, 256, std=0.3)
    q, k, q_weight, k_weight = rnd(1, 512, 256), rnd(1, 512, 256), 1 + rnd(128, std=0.3), 1 + rnd(128, std=0.3)
    angle = torch.rand(1, 512, 64, generator=g) * 6.2832
    rope = torch.cat((angle.sin(), angle.cos()), -1).to(torch.bfloat16).to(device)
    cases = {FAST[0]: lambda ops: _norm_mod(ops, x, weight, scale, shift),
             FAST[1]: lambda ops: torch.stack(_norm_rotate(ops, q, k, q_weight, k_weight, rope, 2))}
    for name, run in cases.items():
        got, want = run(quick).float(), run(exact).float()
        if not ((got - want).abs().mean() / want.abs().mean()).item() <= FAST_TOLERANCE:      # NaN 也不過
            return name
    if quick.attn is not None:
        # int8 注意力：照 _fused_block 的用法（(批, 頭, 長, 128)，q、k 是正規化過的大小；k、v 比 q 長，修圖時接了參考圖）
        # 跟 32 位元的 SDPA 比
        aq, ak, av = rnd(1, 2, 300, 128, std=1.5), rnd(1, 2, 500, 128, std=1.5), rnd(1, 2, 500, 128)
        want = torch.nn.functional.scaled_dot_product_attention(aq.float(), ak.float(), av.float())
        try:
            got = quick.attn(aq, ak, av).float()
        except Exception:                        # 出錯也是用不了它（不連累正規化）
            return ATTN
        if got.shape != want.shape or not ((got - want).abs().mean() / want.abs().mean()).item() <= ATTN_TOLERANCE:
            return ATTN
    return ""


_FUSED = {}          # 裝置 → {"exact": 逐位元相同的那套（用不了是 None）, "fast": 加上 comfy_kitchen 的（要過才有這個鍵；用不了是 None）}


def fused_ops(device, log=print, fast=False, compile=None, kitchen=None):
    """這張顯示卡的合併運算；不在顯示卡上回傳 None（照原本一步一步算）。
    fast＝False：逐位元相同的那套（出圖跟官方的算法一樣）；用不了回 None。
    fast＝True：正規化另外用 comfy_kitchen 的、注意力用它的 int8 注意力（更快，同 seed 的圖細節不同）；正規化用不了就跟 fast＝False 一樣，
    只有 int8 注意力用不了就不用它。
    兩套各只編一次、驗一次；用不了的原因寫進紀錄一次（沒要過 fast 就不去碰 comfy_kitchen）"""
    import torch
    device = torch.device(device)
    if device.type != "cuda":
        return None
    state = _FUSED.get(device)
    if state is None:
        try:
            exact = (compile or _compile)(device)
            bad = _self_check(exact, device)
            if bad:
                raise ValueError(i18n.tr("eng.m.fusedDiffers", name=bad))
        except Exception as e:                   # 沒有 NVRTC、驅動程式太舊、PyTorch 改了這個還在測試階段的介面……
            exact = None
            log("[!] " + i18n.tr("eng.m.noFused", why=f"{type(e).__name__}: {str(e)[:160]}"))
        state = _FUSED[device] = {"exact": exact}
    if not fast:
        return state["exact"]
    if "fast" not in state:
        try:
            found = (kitchen or _kitchen_ops)(device)
            bad = _fast_check(found, device)
            if bad == ATTN:
                # 只有 int8 注意力對不上：拿掉它（注意力照一般的算），正規化照樣用快的
                log("[!] " + i18n.tr("eng.m.noI8Attn", why=i18n.tr("eng.m.fusedDiffers", name=ATTN)))
                found, bad = tuple(found[:2]), ""          # 正規化在它之前已經驗過
            if bad:
                raise ValueError(i18n.tr("eng.m.fusedDiffers", name=bad))
            # 另外一份，不動 exact。逐位元相同的那套用不了時，SiTU 那幾步用一般的運算、正規化照樣用快的
            exact = state["exact"]
            state["fast"] = _ops({name: getattr(exact, name) for name in KERNELS} if exact else REFERENCE, device, True, found)
        except Exception as e:                   # 沒裝 comfy_kitchen、它的 CUDA 執行檔載不進來、改版後算的不一樣……
            state["fast"] = None
            log("[!] " + i18n.tr("eng.m.noFast", why=f"{type(e).__name__}: {str(e)[:160]}"))
    return state["fast"] or state["exact"]


def use_fused(pipe, device, log=print, fast=False):
    """主模型每一層用（或不用）合併運算。fast：正規化與注意力用 comfy_kitchen 的（設定「MOSS-Image 使用較快的運算」）。
    實際用的記在 pipe._coco_moss_math（"fast"＝正規化用快的、"fast+int8attn"＝注意力也用 int8 的，空字串＝跟官方的算法一樣）：
    存圖時記進參數，換了的時候紀錄說一次。
    較快的運算另外讓 int8 存放的層掛 LoRA 時（低秩的路，krea2.LowRankLinear），把加回去那一步併進矩陣乘法（_coco_addmm）"""
    ops = fused_ops(device, log, fast=fast)
    math = ""
    if ops is not None and ops.adaln is not None:
        math = MATH_ATTN if ops.attn is not None else "fast"
    if math != getattr(pipe, "_coco_moss_math", ""):
        log(i18n.tr("eng.m.mathFast" if math else "eng.m.mathStd"))
    pipe._coco_moss_math = math
    for blk in pipe.transformer.layers:
        blk._coco_ops = ops
    for m in pipe.transformer.modules():
        if hasattr(m, "add_lowrank"):
            m._coco_addmm = bool(math)


MATH_ATTN = "fast+int8attn"


def _rms_scale(ops, x):
    """官方 _RMSNorm 的前半：rsqrt(mean(x²) + 1e-6)，32 位元"""
    import torch
    return torch.rsqrt(ops.sq(x, ops.one).mean(-1, keepdim=True) + 1e-6)


def _norm_mod(ops, x, weight, scale, shift):
    """官方的 norm(x) * (1 + scale) + shift，回傳跟 x 同一種精度"""
    if ops.adaln is not None:
        # comfy_kitchen 的式子是 rmsnorm(x) * (1 + s) + shift，沒有正規化的權重：併進 s（s 要跟 x 同一種精度）。
        # 真的模型裡 權重 × (1 + scale) 多半在 0.45～3.5（中位數 0.9），存成 bf16 的 s 平均只差 0.1%（2026-11-11 量 SFT 版）
        return ops.adaln(x, (weight.float() * (1 + scale.float()) - 1).to(x.dtype), shift, 1e-6)
    return ops.norm_mod(x, _rms_scale(ops, x), weight, 1 + scale, shift).to(x.dtype)


def _freqs(ops, rope):
    """rope（前半 sin、後半 cos）→ comfy_kitchen 要的旋轉矩陣 (1, 長, 1, 每頭的一半, 2, 2)：[[cos, −sin], [sin, cos]]。
    主模型算一次，每一層拿到的是同一個 rope：只在換了的時候重算。比的是物件本身、而且留著它不放——
    比位址的話，舊的釋放後新的可能剛好配到同一個位址（長度一樣、長寬不同的另一張圖），會拿到舊的旋轉"""
    import torch
    if ops.rope_for is not rope:
        half = rope.shape[-1] // 2
        sin, cos = rope[..., :half], rope[..., half:]
        ops.freqs = torch.stack((torch.stack((cos, -sin), -1), torch.stack((sin, cos), -1)), -2).unsqueeze(2)
        ops.rope_for = rope
    return ops.freqs


def _rotate_half(ops, x, weight, rope):
    """q 或 k（已經分好頭）：逐位元相同的那套。rope 的前半是 sin、後半是 cos"""
    import torch
    half = x.shape[-1] // 2
    a, b = ops.qk(x[..., :half], x[..., half:], _rms_scale(ops, x), weight[:half], weight[half:],
                  rope[..., None, half:], rope[..., None, :half])
    # 兩半（32 位元）直接寫進 bf16 的結果裡：比先接起來再轉型少讀寫一遍（主模型一次 305 → 298 毫秒）。
    # 前後兩半的位置不能放反：q、k 一起放反的話內積的值一樣、但加的順序變了，1024² 就不再逐位元相同
    out = torch.empty(x.shape, dtype=x.dtype, device=x.device)
    out[..., :half].copy_(a)
    out[..., half:].copy_(b)
    return out


def _norm_rotate(ops, q, k, q_weight, k_weight, rope, heads):
    """q、k：每個頭各自正規化、轉位置，回傳兩個 (批, 頭, 長, 每頭的維度)"""
    q, k = q.unflatten(-1, (heads, -1)), k.unflatten(-1, (heads, -1))
    if ops.rope is not None:
        q, k = ops.rope(q, k, _freqs(ops, rope), q_weight, k_weight, 1e-6)
    else:
        q, k = _rotate_half(ops, q, q_weight, rope), _rotate_half(ops, k, k_weight, rope)
    return q.transpose(1, 2), k.transpose(1, 2)


def _with_refs(blk, k, v):
    """修圖的參考圖（社群的 Moss-Image-Edit LoRA 的做法）：k、v 是這層轉好位置、(b, 頭, token, 維) 的樣子。
    算參考圖時（ref_kv）把這層的 k、v 存起來；畫的時候把存好的接在後面，畫的圖與文字看得到參考圖，參考圖只看參考圖。
    兩個都沒設時原樣傳回（一般生圖逐位元不變）"""
    if blk._coco_kv_out is not None:
        blk._coco_kv_out.append((k, v))
    ref = blk._coco_ref_kv
    if ref is not None:
        import torch
        k, v = torch.cat((k, ref[0]), 2), torch.cat((v, ref[1]), 2)
    return k, v


def _attention(blk, q, k, v, rope):
    """官方 _attention（Apache 2.0）照抄，SDPA 前多一步 _with_refs"""
    import torch.nn.functional as F
    O = official()
    shape = (*q.shape[:2], blk.heads, q.shape[-1] // blk.heads)
    q = O._rotate(q.reshape(shape), rope).transpose(1, 2)
    k = O._rotate(k.reshape(shape), rope).transpose(1, 2)
    v = v.reshape(shape).transpose(1, 2)
    k, v = _with_refs(blk, k.to(v.dtype), v)
    return F.scaled_dot_product_attention(q.to(v.dtype), k, v).transpose(1, 2).flatten(2)


def _fused_block(ops, blk, x, rope, modulation):
    """CocoMossBlock.forward 的合併運算版：同樣的式子、同樣的順序"""
    import torch.nn.functional as F
    shift_a, scale_a, gate_a, shift_f, scale_f, gate_f = modulation.unbind(1)
    y = _norm_mod(ops, x, blk.norm1.weight, scale_a[:, None], shift_a[:, None])
    q, k = _norm_rotate(ops, blk.proj['q'](y), blk.proj['k'](y), blk.q_norm.weight, blk.k_norm.weight, rope, blk.heads)
    v = blk.proj['v'](y).unflatten(-1, (blk.heads, -1)).transpose(1, 2)
    k, v = _with_refs(blk, k, v)
    attn = (ops.attn or F.scaled_dot_product_attention)(q, k, v).transpose(1, 2).flatten(2)
    x = ops.add_gated(x, blk.proj['o'](attn), gate_a[:, None])
    y = _norm_mod(ops, x, blk.norm2.weight, scale_f[:, None], shift_f[:, None])
    hidden, gate = blk.proj['ffn_up_gate'](y).chunk(2, -1)
    return ops.add_gated(x, blk.proj['ffn_down'](ops.situ(hidden, gate)), gate_f[:, None])


_CLS = {}


def _classes():
    """(CocoMossBlock, CocoMossPipeline)"""
    if not _CLS:
        import torch
        O = official()

        class CocoMossBlock(O._Block):
            """官方 _Block.forward（Apache 2.0）照抄，只有計算精度不再看 proj['q'].weight.dtype：
            int8 存放的層（Int8Linear）那個型別是 int8，輸入會被轉成整數。注意力走 _attention（修圖時接上參考圖）"""
            _coco_dtype = torch.bfloat16
            _coco_ops = None            # 合併運算（use_fused 填；None＝照下面一步一步算）
            _coco_kv_out = None         # 修圖：算參考圖時，這層的 (k, v) 存進這個清單（ref_kv）
            _coco_ref_kv = None         # 修圖：畫的時候接在 k、v 後面的參考圖 (k, v)（generate 填、畫完清掉）

            def forward(self, x, rope, modulation):
                ops = self._coco_ops
                # 合併運算裡的捨入寫死是 bf16、不能算梯度；張量要在編譯它的那種裝置上
                if (ops is not None and x.dtype == torch.bfloat16 and x.is_cuda == ops.cuda
                        and not torch.is_grad_enabled()):
                    return _fused_block(ops, self, x, rope, modulation)
                shift_a, scale_a, gate_a, shift_f, scale_f, gate_f = modulation.unbind(1)
                y = self.norm1(x) * (1 + scale_a[:, None]) + shift_a[:, None]
                dtype = self._coco_dtype
                y = y.to(dtype)
                q = self.q_norm(self.proj['q'](y).unflatten(-1, (self.heads, -1))).flatten(2)
                k = self.k_norm(self.proj['k'](y).unflatten(-1, (self.heads, -1))).flatten(2)
                x = x + self.proj['o'](_attention(self, q, k, self.proj['v'](y), rope)) * gate_a[:, None]
                y = self.norm2(x) * (1 + scale_f[:, None]) + shift_f[:, None]
                hidden, gate = self.proj['ffn_up_gate'](y.to(dtype)).chunk(2, -1)
                return x + self.proj['ffn_down'](O._situ(hidden, gate)) * gate_f[:, None]

        class CocoMossPipeline(O.MOSSImagePipeline):
            """跟 Z-Image 一樣：文字編碼器平常在系統記憶體，diffusers 挑到它會整條判成 CPU。有顯示卡就一律在顯示卡上算"""
            @property
            def _execution_device(self):
                return torch.device("cuda" if torch.cuda.is_available() else "cpu")

        _CLS.update(block=CocoMossBlock, pipe=CocoMossPipeline)
    return _CLS["block"], _CLS["pipe"]


def fix_blocks(transformer, dtype):
    """每一層換成 CocoMossBlock（計算精度固定成 dtype）"""
    block, _ = _classes()
    for layer in transformer.layers:
        layer.__class__ = block
        layer._coco_dtype = dtype


def text_encoder_from(te_path, dtype, text_dim, log=print):
    """Qwen3.5 的文字模型（看圖的部分、輸出層用不到）。權重直接映射檔案，不另外讀進系統記憶體；
    int8 的層照原樣存放、算的時候還原。編碼時才搬上顯示卡"""
    import logging
    from transformers import Qwen3_5TextConfig, Qwen3_5TextModel
    Z, Q = _z(), _q21()
    raw, mm = Z._mapped(te_path)
    sd, quant, _ = Q._te_weights(raw)
    del raw
    name = Path(te_path).name
    emb = sd.get("embed_tokens.weight")
    if emb is None or not any(".linear_attn." in k for k in sd):
        raise RuntimeError(i18n.tr("eng.m.notTe", name=name, te=te_name()))
    if emb.shape[1] != text_dim:
        raise RuntimeError(i18n.tr("eng.teDim", got=emb.shape[1], want=text_dim, model=TITLE, te=te_name()))
    # transformers 每次都提醒「沒裝 flash-linear-attention，改用 PyTorch 的寫法」：一句提示詞用 PyTorch 的寫法就夠快，
    # 使用者看了只會以為少裝了東西
    logging.getLogger("transformers.models.qwen3_5.modeling_qwen3_5").setLevel(logging.ERROR)
    te, _ = Q._build(Qwen3_5TextModel, Qwen3_5TextConfig(**_text_config(sd)), sd, quant, dtype, "　text_encoder", log)
    te._coco_mapped, te._coco_file = True, (mm, str(te_path))
    return te.eval()


def load(model_path, vae_path, te_path, log=print, dtype=None, fp8=False):
    import torch
    from diffusers import FlowMatchEulerDiscreteScheduler
    from safetensors.torch import load_file
    from transformers import Qwen2Tokenizer
    K, Q = _krea2(), _q21()

    dtype = dtype or torch.bfloat16
    if not vae_path or not te_path:
        raise RuntimeError(i18n.tr("eng.needParts", model=TITLE, vae=i18n.tr("eng.vaeOf", name=VAE_FILE[0], file=VAE_FILE[1]),
                                   te=te_name()))
    for p, what in ((vae_path, "VAE"), (te_path, i18n.tr("eng.teCap"))):
        if not Path(p).is_file():
            raise RuntimeError(i18n.tr("eng.fileMissing", what=what, p=p))
    # 還不支援的量化格式（文字編碼器的 w4a8 這類）：讀權重之前只看檔頭就說
    K.check_quant(model_path, i18n.tr("eng.lbl.main"), QUANT_OK, i18n.tr("eng.alt.int8bf16"))
    K.check_quant(te_path, i18n.tr("eng.lbl.te"), QUANT_OK, i18n.tr("eng.alt.int8bf16"))

    log(i18n.tr("eng.loading", model=TITLE))
    raw = load_file(str(model_path))
    quant = split_quant(Q.quant_info(raw, _strip))
    sd = convert(raw)
    del raw
    tcfg = _transformer_config(sd)
    log("　" + i18n.tr("eng.tf3", layers=tcfg["num_layers"], heads=tcfg["num_heads"], dim=tcfg["dim"]))
    transformer, quantized = Q._build(official().MOSSImageTransformer, tcfg, sd, quant, dtype, "　transformer", log)
    del sd
    fix_blocks(transformer, dtype)
    if fp8 and not quantized:
        log("[!] " + i18n.tr("eng.m.noFp8"))

    vae = _flux2().load_vae(vae_path, torch.float32, log)          # 官方：VAE 用 32 位元
    text_encoder = text_encoder_from(te_path, dtype, tcfg["text_dim"], log)

    tokenizer = Qwen2Tokenizer.from_pretrained(str(TOKENIZER))
    tokenizer.model_max_length = MAX_TOKENS                 # 生成台的 token 計數照這個上限顯示
    # σ 由 CoCo 照官方算好（sigmas），排程器的 shift 固定 1、不做動態平移
    pipe = _classes()[1](transformer=transformer,
                         scheduler=FlowMatchEulerDiscreteScheduler(num_train_timesteps=TRAIN_STEPS, shift=1.0,
                                                                   use_dynamic_shifting=False),
                         text_encoder=text_encoder, tokenizer=tokenizer, vae=vae)
    pipe.set_progress_bar_config(disable=True)
    pipe.update_components = lambda **kw: pipe.register_modules(**kw)     # 取樣器沿用 Anima 那套（見 zimage.load）
    pipe._coco_is_moss = True
    pipe._coco_arch = "moss"
    pipe._coco_dtype = dtype
    pipe._coco_fp8 = False                 # int8 不算 fp8；Model dtype 另外記（_coco_weights，int8 的由 set_fast 填）
    pipe._coco_weights = ""
    pipe._coco_embeds = None               # 編過的句子（encode）
    pipe._coco_parked_blocks = []          # 解碼前暫時挪開的幾層（_room_for_decode）
    pipe._coco_moss_shift = SHIFT
    pipe._coco_moss_math = ""              # 實際用的運算（use_fused 填："fast" 或空字串）
    pipe._coco_te_map = text_encoder._coco_file[0]      # 編碼完把讀過的頁面還給系統快取（zimage._trim）
    Q.set_fast(pipe, True, log, label=TITLE)            # int8 的主模型直接用 int8 算（沒有 comfy_kitchen 會退回、說清楚）
    log("　" + i18n.tr("eng.assembled"))
    return pipe


# ---------------------------------------------------------------- 記憶體（主模型跟 Z-Image 同一套，文字編碼器跟 Qwen Image 2.1）

def parked(vram_mode):
    return ("text_encoder",)


def place(pipe, vram_mode, log=print):
    """主模型放得下就整個放（zimage.place）；文字編碼器一律邊算邊搬（qwen21.stream_text_encoder），主模型不用讓開"""
    _z().place(pipe, vram_mode, log, label=TITLE)
    _q21().stream_text_encoder(pipe, log, label=TITLE)


def configure_memory(pipe, vram_mode, log=print):
    _q21()._te_to(pipe, "cpu")


# ---------------------------------------------------------------- 排程

def set_scheduler(pipe, sampler, schedule, shift, log=print):
    """取樣器沿用 Anima 那套，取樣器自己的 shift 一律 1（σ 在 sigmas 裡算好）；介面的 shift 另外記"""
    try:
        pipe._coco_moss_shift = float(shift) if shift not in (None, "") else SHIFT
    except (TypeError, ValueError):
        pipe._coco_moss_shift = SHIFT
    if pipe._coco_moss_shift <= 0:
        pipe._coco_moss_shift = SHIFT
    _an().set_scheduler(pipe, sampler, schedule, 1.0, lambda m: log(re.sub(r"\s*· shift 1\.0", "", m)))
    log(i18n.tr("eng.m.shift", s=f"{pipe._coco_moss_shift:g}"))


def sigmas(steps, shift=SHIFT):
    """官方的 σ（MOSSImageScheduler.set_timesteps，照抄運算順序，逐位元相同）：linspace 先照 shift 平移，
    再貼到訓練時的 1000 格（training_shift 1）上最近的一格，連續重複的只留一個。
    步數很多（shift 5 時約 200 步以上）前面幾格會重複，回傳的長度可能比 steps 少"""
    import torch
    total = TRAIN_STEPS

    def grid(count, sh):
        lower = sh / (total + sh - 1)
        values = torch.linspace(1, lower, count)
        return sh * values / (1 + (sh - 1) * values)

    s = grid(int(steps), float(shift))
    training = grid(total, TRAIN_SHIFT).flip(0)
    upper = torch.searchsorted(training, s).clamp(max=total - 1)
    lower = (upper - 1).clamp(min=0)
    nearest = torch.where((s - training[lower]).abs() <= (training[upper] - s).abs(), lower, upper)
    return torch.unique_consecutive(training[nearest]).numpy()


# ---------------------------------------------------------------- 提示詞

def clean(text):
    """拿掉 (詞:1.2) 這類權重語法（文字編碼器是語言模型，括號和數字會被當成字）。
    整段是 JSON 物件的照原樣：官方的版面（layout）提示詞，裡面的 [ ] 是座標，不是權重語法"""
    s = (text or "").strip()
    try:
        if isinstance(json.loads(s), dict):
            return s
    except ValueError:
        pass
    return _z()._clean(text)


def embed(pipe, text):
    """一則提示詞 → (1, token 數, 4096)：對話模板包起來，取文字模型最後的輸出（官方 encode_prompt 的做法）。
    一次一句、不補齊（官方：補齊的 token 會影響 Qwen3.5 的線性注意力層）"""
    te = pipe.text_encoder
    dev = _q21()._te_device(te)
    tok = pipe.tokenizer(TEMPLATE.format((text or "").strip()), return_tensors="pt", truncation=True, max_length=MAX_TOKENS)
    out = te(input_ids=tok.input_ids.to(dev), attention_mask=tok.attention_mask.to(dev), use_cache=False)
    return out.last_hidden_state


EMBED_CACHE = 4            # 記住最近幾句的編碼結果（一句約 1 MB）


def encode(pipe, prompt, negative, use_cfg, log=print):
    """回傳 (正面, 負面)。編過的句子直接用上次的（一句一句記：只改正面時，負面不用重編；一句約 1.4 秒）。
    文字編碼器平常邊算邊搬（place）；沒有的話（沒顯示卡）整個搬，主模型整個放在顯示卡、又擠不下時先讓開
    （跟 Qwen Image 2.1 的 encode 一樣）。LoRA 動到文字編碼器（_coco_lora_ver 變了）就全部重編"""
    import torch
    Z, Q = _z(), _q21()
    ver = getattr(pipe, "_coco_lora_ver", 0)
    cache = pipe._coco_embeds if isinstance(pipe._coco_embeds, dict) and pipe._coco_embeds.get("ver") == ver else {"ver": ver}
    pipe._coco_embeds = cache
    want = [prompt] + ([negative] if use_cfg else [])
    todo = [t for t in dict.fromkeys(want) if t not in cache.setdefault("texts", {})]
    if not todo:
        return cache["texts"][prompt], (cache["texts"][negative] if use_cfg else None)
    tr = pipe.transformer
    moved_tr = False
    if torch.cuda.is_available():
        if Z._device(tr) == "cuda" and not getattr(tr, "_coco_grouped", False):
            torch.cuda.empty_cache()
            free, _ = torch.cuda.mem_get_info()
            if free < Q._te_room(pipe) + (1.5 * 2 ** 30):
                Z._to(pipe, "transformer", "cpu")
                moved_tr = True
        Q._te_to(pipe, "cuda")
    t = time.perf_counter()
    texts = cache["texts"]
    try:
        with torch.no_grad():
            for text in todo:
                texts[text] = embed(pipe, text)
    finally:
        Q._te_to(pipe, "cpu")
        Z._trim(pipe)
        if moved_tr:
            Z._to(pipe, "transformer", "cuda")
    log(i18n.tr("eng.encodeTime", model=TITLE, s=f"{time.perf_counter() - t:.1f}") + (i18n.tr("eng.trMoved") if moved_tr else ""))
    out = texts[prompt], (texts[negative] if use_cfg else None)
    for old in [k for k in texts if k not in want][:max(0, len(texts) - EMBED_CACHE)]:
        del texts[old]                              # 這次用到的不丟，其他的從最舊的丟起
    return out


# ---------------------------------------------------------------- latent

def patchify(z):
    """VAE 的 (b, 32, h, w) → 模型吃的 (b, 128, h/2, w/2)：2×2 打包（官方解碼時那一步反過來）"""
    b, c, h, w = z.shape
    return z.view(b, c, h // 2, 2, w // 2, 2).permute(0, 1, 3, 5, 2, 4).reshape(b, c * 4, h // 2, w // 2)


def decode(pipe, latents):
    """latent → PIL Image：官方管線 __call__ 最後那段（用 bn 的統計值還原、拆開 2×2、VAE 解碼）。
    解碼時配置器改用可以延伸的區段（anima._expandable）：32 位元的解碼一層比一層大，一般的區段切不出來就再要新的、
    舊的留著。2026-11-10 RTX 5080、int8 主模型整個放、flux2-vae_small：1024² reserved 11.27 → 8.89 GiB（0.53 → 0.27 秒）；
    1536×1024 14.13（擠滿顯示卡）→ 10.59 GiB（1.63 → 0.42 秒）。出圖不變"""
    import torch
    vae = pipe.vae
    z = latents.to(device=next(vae.parameters()).device, dtype=vae.dtype)
    bn, eps = vae.bn, vae.config.batch_norm_eps
    z = z * (bn.running_var + eps).sqrt().to(z).view(1, -1, 1, 1) + bn.running_mean.to(z).view(1, -1, 1, 1)
    b, c, h, w = z.shape
    z = z.reshape(b, c // 4, 2, 2, h, w).permute(0, 1, 4, 2, 5, 3).reshape(b, c // 4, 2 * h, 2 * w)
    grow = _an()._expandable(True)
    try:
        with torch.no_grad():
            images = vae.decode(z, return_dict=False)[0].clamp(-1, 1)
    finally:
        if grow:
            _an()._expandable(False)
    return pipe.image_processor.postprocess(images, output_type="pil")[0]


# 32 位元解碼每百萬像素要的空間。2026-11-10 實測 flux2-vae_small：1.05 MP 實際用 2.86 GiB、1.57 MP 4.23 GiB（每 MP 約 2.7），
# 加上配置器的零碎約 3.4；klein 那份解碼器的通道多三分之一，抓 4.5
DECODE_PER_MP = 4.5 * 2 ** 30


def _room_for_decode(pipe, px, log):
    """主模型整個放在顯示卡、解碼又放不下時，把主模型最後面幾層挪回系統記憶體，挪到剛好夠（出圖不變；
    下一張開始時搬回來，_restore_blocks）。不挪的話擠出顯示卡、借系統記憶體，解碼慢好幾倍。
    跟 Qwen Image 2.1 同一個做法（qwen21._room_for_decode）。邊算邊搬、分塊解碼（大圖自動開）時用不著"""
    import torch
    Z = _z()
    tr = pipe.transformer
    if (not torch.cuda.is_available() or getattr(tr, "_coco_grouped", False) or Z._device(tr) != "cuda"
            or getattr(pipe, "_coco_tiled", False)):
        return
    torch.cuda.empty_cache()
    free, _ = torch.cuda.mem_get_info()
    need = DECODE_PER_MP * px / 1e6
    if free >= need:
        return
    # 先登記再搬（R75）：搬到一半失敗（系統記憶體不夠…）時，已經挪開的也在清單裡，下一張照樣搬得回來；
    # 不然模型的第一個參數還在顯示卡，整個搬回（zimage._to）會略過，留下一半在系統記憶體的模型
    parked = pipe._coco_parked_blocks = list(getattr(pipe, "_coco_parked_blocks", None) or [])
    moved, freed = 0, 0
    for blk in reversed(tr.layers):
        if free + freed >= need:
            break
        parked.append(blk)
        blk.to("cpu")
        moved += 1
        freed += Z._bytes(blk)
    torch.cuda.empty_cache()
    log(i18n.tr("eng.q.park", n=moved, free=f"{free / 2 ** 30:.1f}", need=f"{need / 2 ** 30:.1f}"))


def _restore_blocks(pipe):
    """上一張解碼前挪開的幾層搬回顯示卡"""
    for blk in getattr(pipe, "_coco_parked_blocks", None) or ():
        blk.to("cuda")
    pipe._coco_parked_blocks = []


def _pipeline():
    try:
        from core import pipeline as P
    except ImportError:
        import pipeline as P
    return P


def _encode_init(pipe, req, width, height):
    """底圖 → 正規化過的 latent（encode_image）"""
    return encode_image(pipe, _pipeline().load_init_image(req["init_image"], width, height))


def encode_image(pipe, img):
    """一張圖（RGB）→ 正規化過的 latent（(1, 128, h/16, w/16)，float32）：VAE 編碼（眾數，不抽樣）→ 2×2 打包 →
    用 bn 的統計值正規化（decode 反過來）。同一張圖每次編出一樣的 latent"""
    import numpy as np
    import torch
    vae = pipe.vae
    w = next(vae.parameters())
    x = torch.from_numpy(np.array(img)).to(torch.float32) / 127.5 - 1.0
    x = x.permute(2, 0, 1)[None].to(device=w.device, dtype=w.dtype)
    grow = _an()._expandable(True)             # 跟解碼一樣：32 位元的編碼也一層比一層大（見 decode）
    try:
        with torch.no_grad():
            z = patchify(vae.encode(x).latent_dist.mode())
    finally:
        if grow:
            _an()._expandable(False)
    mean = vae.bn.running_mean.view(1, -1, 1, 1).to(z.device, z.dtype)
    std = torch.sqrt(vae.bn.running_var.view(1, -1, 1, 1) + vae.config.batch_norm_eps).to(z.device, z.dtype)
    return ((z - mean) / std).to(torch.float32)


# 放大過的底圖：起點的雜訊多加多少（每放大一倍多 NOISE_PER_OCTAVE，最多 NOISE_MAX），遮罩外換回底圖做到哪個 σ 為止。
# 2026-11-10～11 RTX 5080、SFT int8、1344×768 的圖裡 46×69 的臉（裁 138×161 放大 6.84 倍到 944×1104）：
#   不加雜訊             強度 0.4～0.8 都跟放大的底圖一樣糊；負面提示詞寫 blurry 沒有用；強度 0.9 整張臉換了姿勢
#   雜訊 ×1.05／1.10／1.15／1.20（整塊一起畫）   偏糊／清楚一些／清楚、鬍渣與髮絲都有／開始出現多餘的紋路
#   每一步都把周圍換回底圖   加了雜訊臉還是糊的（模型讓臉跟糊的周圍一致）
#   完全不換回底圖           臉清楚，但周圍的顏色跑掉（夜空變藍），貼回去臉旁邊有一圈色差
#   換到 σ 0.7 為止          臉清楚、周圍顏色不變（0.5、0.35 為止的比較糊）
# 另一張 1344×768、14 個人的圖（臉約 45×50，放大 7.3 倍）、強度 0.4、換到 σ 0.7 為止：×1.07 比原圖糊；×1.10 跟原圖一樣清楚、
# 五官比較端正；×1.15 眼睛、眼鏡框最清楚，但皮膚多出紋路，六張臉裡兩個小孩看起來變老。取 1.10：修臉不能把好的臉改壞
NOISE_PER_OCTAVE = 0.036
NOISE_MAX = 1.10
RELEASE = 0.7


def noise_boost(upscale):
    """底圖放大了 upscale 倍 → 起點的雜訊乘多少（沒放大是 1）"""
    import math
    try:
        f = float(upscale or 1.0)
    except (TypeError, ValueError):
        return 1.0
    if not f > 1.0:
        return 1.0
    return min(NOISE_MAX, 1.0 + NOISE_PER_OCTAVE * math.log2(f))


def mask_steps_until(scheduler, x0, eps, m, release):
    """anima.mask_steps 的變形：每一步之後把遮罩外換回底圖在「下一個 σ」的加噪版本，但下一個 σ 小於 release 就不換了
    （之後整塊一起畫）。回傳還原用的函式"""
    import functools
    prev = scheduler.__dict__.get("step")
    inner = scheduler.step

    @functools.wraps(inner)
    def step(*a, **kw):
        out = inner(*a, **kw)
        i = scheduler.step_index
        sig = float(scheduler.sigmas[i]) if i is not None and i < len(scheduler.sigmas) else 0.0
        if sig < release - 1e-6:            # σ 是 32 位元的（0.7 存成 0.69999999）：剛好等於 release 的那一步照樣換
            return out
        lat = out[0] if isinstance(out, tuple) else out.prev_sample
        known = ((1.0 - sig) * x0 + sig * eps).to(device=lat.device, dtype=lat.dtype)
        mm = m.to(device=lat.device, dtype=lat.dtype)
        lat = mm * lat + (1.0 - mm) * known
        if isinstance(out, tuple):
            return (lat, *out[1:])
        out.prev_sample = lat
        return out

    scheduler.step = step

    def restore():
        if prev is None:
            scheduler.__dict__.pop("step", None)
        else:
            scheduler.step = prev
    return restore


def _prepare_img2img(pipe, req, generator, width, height, shift, log):
    """跟 Anima、Z-Image、FLUX.2 同一套：完整排程照文生圖算（官方的 σ），跳過前面幾步、從切點的 σ 開始；
    起點 x = (1−σ)·x₀ + σ·ε。局部重繪另外每一步把遮罩外換回底圖的加噪版本（anima.mask_steps）。
    σ 取整條的最後 run 個：步數很多時前面重複的格子被拿掉（見 sigmas），從後面數才是要跑的那一段。
    底圖放大過（req["_upscale"]，pipeline._inpaint 給的）：ε 乘上 noise_boost，遮罩外換回底圖時用同一個 ε、
    只換到 σ 降到 RELEASE 為止（mask_steps_until）。
    回傳 (latents, 這次的 σ, 還原函式)"""
    import torch
    try:
        from core import pipeline as P
    except ImportError:
        import pipeline as P
    n_all, run = P.img2img_steps(req["steps"], req.get("strength", 0.5))
    full = sigmas(n_all, shift)
    part = full[max(0, len(full) - run):]
    s0 = float(part[0])
    x0 = _encode_init(pipe, req, width, height)
    eps = torch.randn(x0.shape, generator=generator, device=generator.device, dtype=torch.float32).to(x0.device)
    boost = noise_boost(req.get("_upscale"))
    if boost > 1.0:
        eps = eps * boost
    latents = (1.0 - s0) * x0 + s0 * eps
    restore = None
    if req.get("_mask") is not None:
        try:
            from core import inpaint as IP
        except ImportError:
            import inpaint as IP
        h, w = x0.shape[-2:]
        m = torch.from_numpy(IP.latent_mask(req["_mask"], w, h))[None, None].to(x0.device).expand_as(x0)
        m = m.contiguous()
        restore = mask_steps_until(pipe.scheduler, x0, eps, m, RELEASE) if boost > 1.0 else _an().mask_steps(pipe.scheduler, x0, eps, m)
    strength = min(1.0, max(P.STRENGTH_MIN, float(req.get("strength", 0.5))))
    log(i18n.tr("eng.i2iFrom", model=TITLE, mode=i18n.tr("eng.inpaint") if req.get("_mask") is not None else "img2img",
                s=f"{strength:g}", s0=f"{s0:.3f}", run=len(part), n=n_all)
        + (i18n.tr("eng.m.noiseBoost", f=f"{float(req['_upscale']):.1f}", k=f"{boost:.2f}") if boost > 1.0 else ""))
    return latents, part, restore or (lambda: None)


# ---------------------------------------------------------------- 用指示修圖（參考圖）
# 官方沒有修圖模型。用社群的修圖 LoRA（chinoll/Moss-Image-Edit，rank 64；Comfy-Org/MOSS-Image 收的
# moss_image_edit_lora_rank_64_bf16 是同一個檔），照它訓練時的做法（檔頭的 edit_contract「ref-prefix-only-t0__target-text-original-moss-v1」、
# 作者的說明、ComfyUI 的「Moss-Image-Edit」格式）：
#   參考圖過 VAE、用主模型的 video_embedder 轉成 token；時間步固定 0（不加雜訊、用 t=0 的調變）
#   位置 (r, f, h, w) = (第幾張、從 1 算, 0, 列, 行)，列與行以各自的中心為 0；畫的圖與文字的位置跟一般生圖一樣
#   參考圖只看參考圖，畫的圖與文字看全部（自己＋參考圖）；文字編碼器不看參考圖（提示詞照一般的編碼）
# 參考圖跟文字、時間步都無關，所以每層的 k、v 開始前算一次（ref_kv），之後每一步、正負兩路都接同一份（_with_refs）。
# 一張 1MP 的參考圖存起來約 2 GiB（每個 token 42 層 × k、v × 3072 × bf16）。
EDIT_PX = 1024 * 1024        # 只改塗到的地方時畫多大（edit_work；ComfyUI 官方範本也把圖縮到 100 萬像素）
REF_PX = 1536 * 1024         # 正在修的這張（圖1）照畫的大小，超過這麼多像素才等比例縮小
EXTRA_PX = 512 * 1024        # 其他參考圖（圖2、圖3）每張最多這麼多像素。2026-11-15 RTX 5080 模擬：畫 1024² 加 2 張 1MP 參考圖
                             # 整張卡用到 13.1 GiB、4 張塞滿（每步 0.94 → 3.3 秒），參考圖合計壓在 2MP 以內


def edit_work(ratio):
    """用指示修圖只改塗到的地方時畫多大（inpaint.plan_edit）：100 萬像素以內、往下對齊 16。裁出來的那塊就是圖1，一格對一格"""
    import math
    w = int(math.sqrt(EDIT_PX * ratio) // MULTIPLE * MULTIPLE)
    h = int(math.sqrt(EDIT_PX / ratio) // MULTIPLE * MULTIPLE)
    return max(MULTIPLE * 8, w), max(MULTIPLE * 8, h)


def _fit(w, h, px):
    """等比例縮到 px 像素以內（不放大）、往下對齊 16"""
    import math
    r = min(1.0, math.sqrt(px / (w * h)))
    return max(MULTIPLE, int(w * r) // MULTIPLE * MULTIPLE), max(MULTIPLE, int(h * r) // MULTIPLE * MULTIPLE)


def edit_refs(req, width, height):
    """修圖的參考圖（RGB，透明的地方鋪白）：正在修的這張（圖1，也可以是只改塗到的地方時裁好的那塊）縮放成畫的大小
    （超過 REF_PX 等比例縮小），其他參考圖（圖2、圖3）等比例縮到 EXTRA_PX 以內"""
    from PIL import Image
    P = _pipeline()
    out = []
    for i, f in enumerate([req["edit_image"], *(req.get("edit_refs") or [])]):
        if i == 0:
            size = _fit(width, height, REF_PX)
        elif isinstance(f, Image.Image):
            size = _fit(f.width, f.height, EXTRA_PX)
        else:
            with Image.open(f) as im:
                size = _fit(im.width, im.height, EXTRA_PX)
        out.append(P.load_init_image(f, *size))
    return out


def ref_rope(tr, shapes, device):
    """參考圖的位置（照官方 _RoPE.forward 的算法，座標換成參考圖的）：第 i 張（從 0 算）r = i + 1、f = 0，
    列與行以那張的中心為 0。shapes：每張 latent 的 (高, 寬)"""
    import torch
    rope = tr.rope
    bands = rope.bands if rope.bands.dtype == torch.float32 else rope._default_bands(device)
    ids = []
    for i, (h, w) in enumerate(shapes):
        hh, ww = torch.meshgrid(torch.arange(h, device=device), torch.arange(w, device=device), indexing='ij')
        pos = torch.stack((torch.full_like(hh, i + 1), torch.zeros_like(hh), hh, ww), -1).flatten(0, 1).float()
        pos[:, 2] -= (h - 1) / 2
        pos[:, 3] -= (w - 1) / 2
        ids.append(pos)
    phase = torch.cat(ids).unsqueeze(-1) * bands.to(device)
    return torch.cat((phase.sin(), phase.cos()), -2).flatten(-2).unsqueeze(0)


def _modulation_t0(tr, device):
    """時間步 0 的調變：官方 forward 算 mod 那幾行（Apache 2.0）照抄，(1, 6, dim)"""
    import torch
    times = torch.zeros(1, device=device, dtype=torch.float32)
    half = tr.config.freq_dim // 2
    freq = 10000 ** (-torch.arange(half, device=device, dtype=torch.float64) / half)
    phase = times.double()[:, None] * freq
    embedding = torch.cat((phase.cos(), phase.sin()), -1).float()
    time = tr.time_embedding(embedding.to(tr.time_embedding[0].weight.dtype)).float()
    return tr.shared_block_modulation(time.to(tr.shared_block_modulation.weight.dtype)).view(1, 6, -1)


def ref_kv(pipe, latents, device):
    """參考圖（encode_image 的 latent，一張一個）→ 每層的 (k, v)：參考圖自己走一遍主模型（時間步 0、只看參考圖），
    每層注意力用到的 k、v 存起來（_with_refs）。最後一層之後的輸出用不到"""
    import torch
    tr = pipe.transformer
    emb = tr.video_embedder
    kv = []
    # 邊算邊搬（zimage.place 的 group offload）時，layers 以外的模組只在整個主模型 forward 時才搬上顯示卡；
    # 這裡直接呼叫，先自己搬、算完搬回去（那一組的 hook 也是用 .to() 搬，狀態對得上）。各層照常由各自的 hook 搬
    want = torch.device(device).type
    small = [m for m in (emb, tr.time_embedding, tr.shared_block_modulation) if next(m.parameters()).device.type != want]
    home = [next(m.parameters()).device for m in small]
    try:
        for m in small:
            m.to(device)
        with torch.no_grad():
            x = torch.cat([emb(z.to(device).flatten(2).transpose(1, 2).to(emb.weight.dtype).contiguous()) for z in latents], 1)
            mod = _modulation_t0(tr, device)
    finally:
        for m, d in zip(small, home):
            m.to(d)
    with torch.no_grad():
        rope = ref_rope(tr, [tuple(z.shape[-2:]) for z in latents], device).to(x.dtype)
        for layer in tr.layers:
            layer._coco_kv_out = kv
            try:
                x = layer(x, rope, mod)
            finally:
                layer._coco_kv_out = None
    return kv


# ---------------------------------------------------------------- 生成

def _snap(v):
    return max(MULTIPLE, -(-int(v) // MULTIPLE) * MULTIPLE)


def denoise(pipe, latents, pos, neg, cfg, sig, on_step=None):
    """去噪迴圈：官方 MOSSImagePipeline.__call__ 的那一段（Apache 2.0）。差在排程器是 CoCo 選的取樣器、
    σ 是算好傳進來的（官方排程器自己算，同一組數字）。neg＝None 不跑 CFG；有的話負面那一路跳過 UNCOND_SKIP。
    兩路的預測先轉 32 位元再合（官方：只轉合起來的結果會留下 bf16 的捨入誤差），latent 全程 32 位元"""
    import torch
    tr, sch = pipe.transformer, pipe.scheduler
    sch.set_timesteps(sigmas=sig, device=latents.device, mu=None)
    n = len(sch.timesteps)
    with torch.no_grad():
        for i, t in enumerate(sch.timesteps):
            pred = tr(latents, t, pos, None).sample.float()
            if neg is not None:
                uncond = tr(latents, t, neg, None, skip_layers=UNCOND_SKIP).sample.float()
                pred = uncond + cfg * (pred - uncond)
            latents = sch.step(pred, t, latents, return_dict=False)[0]
            if on_step:
                on_step(i + 1, n)
    return latents


def generate(pipe, req, on_step=None, log=print):
    """回傳 (PIL Image, seed)。介面與 pipeline.generate 對齊"""
    import torch
    from PIL import Image
    Z, AN = _z(), _an()

    seed = int(req.get("seed", -1))
    if seed < 0:
        import random
        seed = random.randrange(1 << 31)
    generator = torch.Generator("cpu" if str(req.get("rng") or "gpu").lower() == "cpu" else "cuda").manual_seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    scheduler = pipe.scheduler
    AN._bind_scheduler_generator(scheduler)
    scheduler._coco_generator = generator

    # CFG 照一般的定義（官方管線就是：負 + CFG ×（正 − 負））。CFG 1（含以下）不跑負面
    cfg = float(req.get("cfg", DEFAULT_CFG))
    use_cfg = cfg > 1.0
    prompt, negative = clean(req.get("prompt", "")), clean(req.get("negative", ""))
    if prompt != (req.get("prompt") or "").strip():
        log(i18n.tr("eng.noWeightSyntax", model=TITLE))
    pos, neg = encode(pipe, prompt, negative, use_cfg, log)

    gpu = torch.cuda.is_available()
    if gpu and not getattr(pipe.transformer, "_coco_grouped", False):
        _restore_blocks(pipe)
        Z._to(pipe, "transformer", "cuda")
    Z._to(pipe, "vae", "cuda" if gpu else "cpu")
    device = pipe._execution_device
    use_fused(pipe, device, log, fast=bool(req.get("moss_fast")))

    width, height = int(req["width"]), int(req["height"])
    w, h = _snap(width), _snap(height)
    if (w, h) != (width, height):
        log(i18n.tr("eng.multipleOf", model=TITLE, m=MULTIPLE, w=w, h=h, tw=width, th=height))
    shift = getattr(pipe, "_coco_moss_shift", SHIFT)
    restore, kv = None, None
    edit = req.get("edit_image") is not None
    if edit:
        # 用指示修圖：參考圖編碼、每層的 k、v 先算好（ref_kv）；提示詞照一般的編碼（文字編碼器不看參考圖）
        ims = edit_refs(req, w, h)
        names = [req.get("_edit_name") or Path(str(req["edit_image"])).name, *(Path(str(f)).name for f in (req.get("edit_refs") or []))]
        log(i18n.tr("eng.editFrom", model=TITLE, name=names[0], w=ims[0].width, h=ims[0].height)
            + (i18n.tr("eng.editRefs", names=i18n.join(names[1:])) if len(names) > 1 else ""))
        kv = ref_kv(pipe, [encode_image(pipe, im) for im in ims], device)
    if req.get("init_image"):
        # 修圖只改塗到的地方（pipeline._inpaint）：裁出來的那塊同時是起點，strength 1、每一步把範圍外換回原圖（紀錄由 _inpaint 寫）
        latents, sig, restore = _prepare_img2img(pipe, req, generator, w, h, shift, (lambda *a: None) if edit else log)
        latents = latents.to(device)
    else:
        sig = sigmas(int(req["steps"]), shift)
        # 起始雜訊直接用 32 位元抽（官方：bf16 抽了再轉回來，精度補不回來）
        shape = (1, pipe.transformer.config.latent_channels, h // MULTIPLE, w // MULTIPLE)
        latents = torch.randn(shape, generator=generator, device=generator.device, dtype=torch.float32).to(device)
    try:
        for blk, pair in zip(pipe.transformer.layers, kv or ()):
            blk._coco_ref_kv = pair
        latents = denoise(pipe, latents, pos, neg if use_cfg else None, cfg, sig, on_step)
    finally:
        if kv is not None:
            for blk in pipe.transformer.layers:
                blk._coco_ref_kv = None
            kv = None                   # 一張 1MP 的參考圖約 2 GiB：解碼前就放掉
        if restore:
            restore()
        scheduler._coco_generator = None
    _room_for_decode(pipe, w * h, log)
    img = decode(pipe, latents)
    if img.size != (width, height):
        img = img.resize((width, height), Image.LANCZOS)
    return img, seed
