# -*- coding: utf-8 -*-
"""標籤庫搜尋與提示詞裡的 <lora:…> 解析。
"""

import re
import sqlite3

from .state import ROOT


# ---------------------------------------------------------------- 標籤庫
TAGS_DB = ROOT / "assets" / "tags" / "base.db"

# 中文翻譯與細分類的疊加檔：一行「標籤<TAB>中文<TAB>分類」，# 開頭的是註解。蓋過 base.db 的（base.db 是 20 MB 的
# 二進位檔，改一次 git 就多存一份；文字檔看得到差異、也可以直接打開來改）。中文或分類空著的照 base.db；
# 中文寫「-」＝清掉 base.db 的翻譯（base.db 有些是規則亂組的，例如把畫師 gray_gray 翻成「灰色灰色」）
ZH_CLEAR = "-"
ZH_FILE = ROOT / "assets" / "tags" / "zh_TW.tsv"
# 細分類（web/js/chips.js 的 CAT_GROUP 對得到顏色組的）；疊加檔寫了別的照 base.db
FINE_CATS = frozenset(("subject", "species", "age", "profession", "hair", "eyes", "appearance", "clothing", "accessory",
                       "expression", "mood", "pose", "action", "scene", "lighting", "weather_time", "composition", "effect",
                       "object", "quality", "meta", "negative", "uncategorized"))
_ZH = {"key": None, "map": {}}


def zh_overlay():
    """{標籤: (中文, 分類)}。檔案改了下次查詢就用新的，不用重開"""
    try:
        st = ZH_FILE.stat()
    except OSError:
        return {}
    key = (st.st_mtime_ns, st.st_size)
    if _ZH["key"] != key:
        out = {}
        for line in ZH_FILE.read_text(encoding="utf-8").splitlines():
            if not line.strip() or line.startswith("#"):
                continue
            name, zh, cat = (line.split("\t") + ["", ""])[:3]
            zh, cat = zh.strip(), cat.strip()
            out[name.strip()] = (zh, cat if cat in FINE_CATS else "")
        _ZH.update(key=key, map=out)
    return _ZH["map"]


def with_zh(row):
    """內建庫查到的一筆（dict，要有 name）換上疊加檔的中文與分類"""
    o = zh_overlay().get(row.get("name"))
    if o:
        if o[0]:
            row["zh"] = "" if o[0] == ZH_CLEAR else o[0]
        if o[1]:
            row["cat"] = o[1]
    return row


# 畫師與角色名佔了整個庫的 68%，對描述性標籤的自動完成是雜訊。
# 不排除（Illustrious 系模型很吃畫師名），但排在後面。
_TAG_BACK = ("artist", "character", "copyright", "contributor")

# 查詢裡有中文字就用中文找（打「紅髮」找到 red_hair）
CJK = re.compile(r"[\u3400-\u9fff\uf900-\ufaff]")
_ZHIDX = {"key": None, "rows": []}


def _zh_index():
    """中文搜尋的索引：[(中文, 標籤, 使用次數, 慣例標籤嗎)]。疊加檔的中文加上 base.db 原本的
    （疊加檔改過或清掉的照疊加檔）。疊加檔改了就重建（約 0.2 秒），之後每次查詢只掃這份清單"""
    over = zh_overlay()
    if _ZHIDX["key"] == (_ZH["key"], TAGS_DB) and _ZHIDX["rows"]:
        return _ZHIDX["rows"]
    rows = []
    if TAGS_DB.exists():
        con = sqlite3.connect(f"file:{TAGS_DB}?mode=ro", uri=True)
        try:
            zh = {n: z for n, z in con.execute("SELECT name, zh FROM tags WHERE zh != ''")}
            for name, (z, _) in over.items():
                if z:
                    zh[name] = z               # 清掉的變成「-」，中文查詢不會比對到
            names = list(zh)
            for i in range(0, len(names), 500):
                part = names[i:i + 500]
                for n, posts, pin in con.execute(
                        f"SELECT name, posts, pin FROM tags WHERE name IN ({','.join('?' * len(part))})", part):
                    rows.append((zh[n], n, posts or 0, pin or 0))
        except sqlite3.Error:
            rows = []
        finally:
            con.close()
    _ZHIDX.update(key=(_ZH["key"], TAGS_DB), rows=rows)
    return rows


def _zh_search(q, limit):
    """中文找標籤：中文完全相同的最前面，接著開頭相同、包含；同一級照慣例標籤、使用次數。
    不像英文那樣把角色排後面：畫師沒有中文，角色有中文的都是常用的（打「初音」要先看到初音未來）"""
    hits = []
    for zh, name, posts, pin in _zh_index():
        i = zh.find(q)
        if i >= 0:
            hits.append((0 if zh == q else 1 if i == 0 else 2, -pin, -posts, name))
    names = [h[-1] for h in sorted(hits)[:limit]]
    if not names:
        return []
    con = sqlite3.connect(f"file:{TAGS_DB}?mode=ro", uri=True)
    con.row_factory = sqlite3.Row
    try:
        got = {r["name"]: with_zh(dict(r)) for r in con.execute(
            f"SELECT name, zh, cat, kind, posts, nsfw, '' AS via FROM tags WHERE name IN ({','.join('?' * len(names))})", names)}
    except sqlite3.Error:
        got = {}
    finally:
        con.close()
    return [got[n] for n in names if n in got]


def tag_search(q, limit=15):
    """標籤自動完成。空字串就回熱門的；有中文字就用中文找（_zh_search）"""
    q = (q or "").strip()
    if CJK.search(q):
        return _with_mine(q, _zh_search(q, limit) if TAGS_DB.exists() else [], limit)
    q = q.lower().replace(" ", "_")
    if not TAGS_DB.exists():
        return []
    con = sqlite3.connect(f"file:{TAGS_DB}?mode=ro", uri=True)
    con.row_factory = sqlite3.Row
    try:
        like = q.replace("%", r"\%").replace("_", r"\_") + "%" if q else "%"
        # 排序一定要在 SQL 裡做完。先前是撈一批再用 Python 重排，
        # 但 SQL 的 LIMIT 是按熱門度截的——查 dark 會被
        # dark_blue_eyes（別名，170 萬）之類擠掉，真正的 dark（1.5 萬）
        # 根本進不了候選名單。
        #   rank 0 名稱完全相符　1 名稱開頭或別名完全相符　2 別名開頭相符
        # 別名完全相符放在第 1 級而不是第 0 級，讓熱門度去分高下：
        #   boobs → breasts（別名相符 340 萬）勝過 boobs_on_face（名稱相符 26）
        #   twin  → twintails（名稱相符 90 萬）勝過 twins_(lore)（別名相符 9 千）
        # 放第 0 級的話後者會贏，但那顯然不是使用者要的
        rows = con.execute("""
            SELECT name, zh, cat, kind, posts, nsfw, via FROM (
              SELECT name, zh, cat, kind, posts, nsfw, pin, '' AS via,
                     CASE WHEN name = ?2 THEN 0 ELSE 1 END AS rank
                FROM tags WHERE name LIKE ?1 ESCAPE '\\'
              UNION ALL
              SELECT t.name, t.zh, t.cat, t.kind, t.posts, t.nsfw, t.pin,
                     a.alias,
                     CASE WHEN a.alias = ?2 THEN 1 ELSE 2 END
                FROM aliases a JOIN tags t ON t.id = a.tag_id
               WHERE a.alias LIKE ?1 ESCAPE '\\'
            )
            GROUP BY name
            ORDER BY MIN(rank),
                     MAX(COALESCE(pin,0)) DESC,   -- 品質詞等慣例標籤排前面
                     MIN(CASE WHEN kind IN
                       ('artist','character','copyright','contributor')
                     THEN 1 ELSE 0 END), posts DESC
            LIMIT ?3
        """, (like, q, limit)).fetchall()
    except sqlite3.Error:
        rows = []
    finally:
        con.close()
    return _with_mine(q, [with_zh(dict(r)) for r in rows], limit)


def _with_mine(q, rows, limit):
    """併進你的標籤庫（server/usertags.py）：完全相符的最前面，接著你自己的標籤，內建的收藏排在其他內建標籤前面"""
    from . import usertags
    try:
        own, favs = usertags.mine_search(q, limit)
    except sqlite3.Error:
        return rows
    for r in rows:
        r["fav"] = 1 if r["name"] in favs else 0
    own = [{"name": r["name"], "zh": r["zh"], "cat": r["cat"], "kind": "mine", "posts": 0, "nsfw": 0, "via": "", "fav": r["fav"],
            "mine": 1} for r in own if r["name"] not in {x["name"] for x in rows}]
    exact = [r for r in rows + own if r["name"] == q]
    rest = own + sorted((r for r in rows if r["name"] != q), key=lambda r: -r["fav"])
    return (exact + [r for r in rest if r not in exact])[:limit]


def tag_key(text):
    """提示詞裡的寫法 → 標籤庫的鍵：Blue Eyes → blue_eyes、hakurei reimu \\(touhou\\) → hakurei_reimu_(touhou)"""
    return re.sub(r"\\([()])", r"\1", (text or "").strip()).replace(" ", "_").lower()


# ---------------------------------------------------------------- 照分類瀏覽內建庫（資源庫 → 標籤 →「內建標籤庫」，2026-11-13）
# 左邊清單的順序：描述性的照標籤模式的顏色組排，角色、作品、畫師這幾個很大的放最後
BROWSE_CATS = ("subject", "age", "species", "profession", "hair", "eyes", "appearance", "clothing", "accessory", "expression",
               "mood", "pose", "action", "composition", "scene", "lighting", "weather_time", "effect", "object", "quality",
               "meta", "negative", "uncategorized", "character", "copyright", "artist", "lore", "contributor")
HAS_ZH, IS_NSFW = 1, 2
_BROWSE = {"key": None}
# 提示詞的「隨機」能抽的內建分類（品質、負面常用、未分類、設定、貢獻者拿來抽沒有意義）
RANDOM_CATS = tuple(c for c in BROWSE_CATS if c not in ("quality", "negative", "uncategorized", "lore", "contributor"))

# 內建庫的 NSFW 標記只有泳裝、胸部這一級（10902 個），e621 來的露骨詞幾乎都標成 0：2026-11-13 查各分類常用的前 300 個，
# 姿勢有 cowgirl_position、doggystyle，外觀有 balls、genital_fluids，主體有 male/female、anthro_on_feral…（加「只要有中文的」
# 也擋不掉，都翻譯了）。所以「排除 NSFW」另外照名字擋（概念同使用者 WAI 靈感生成器的黑名單）：名稱照 _ / - 空白 括號拆成字，
# 整個字相同才算——glass、grass、buttons、butterfly、spread_arms 不會被誤擋。寧可多擋：隨機抽少一個正常詞沒差，抽到露骨的就糟了
NSFW_WORDS = frozenset((
    # 身體
    "nude", "naked", "nudity", "nipple", "nipples", "areola", "areolae", "pussy", "vagina", "vaginal", "vulva", "penis", "penises",
    "penile", "cock", "dick", "glans", "foreskin", "circumcised", "uncircumcised", "testicles", "testicle", "scrotum", "balls",
    "backsack", "knotted", "knotting", "sheath", "sheathed", "teats", "clitoris", "clitoral", "labia", "urethral", "anus", "anal",
    "genital", "genitals", "genitalia", "privates", "pubic", "pubes", "crotch", "groin", "cameltoe", "bulge", "erection",
    "breast", "breasts", "boob", "boobs", "moobs", "oppai", "ass", "butt", "hyper", "intersex", "futanari", "futa", "gynomorph",
    "andromorph", "herm", "maleherm", "lactation", "lactating", "pregnant", "pregnancy", "impregnation", "breeding",
    # 體液
    "cum", "cumshot", "cumming", "creampie", "bukkake", "semen", "precum", "ejaculation", "pee", "peeing", "urine", "wetting",
    "watersports", "scat", "scatplay", "pooping", "soiling",
    # 行為
    "sex", "sexes", "sexual", "sexually", "sexy", "hetero", "orgasm", "orgasms", "fellatio", "blowjob", "deepthroat", "cunnilingus",
    "paizuri", "titfuck", "titjob", "handjob", "footjob", "fingering", "rimming", "fondling", "groping", "grope", "sucking",
    "masturbation", "thrusting", "humping", "tribadism", "facesitting", "oral", "penetration", "penetrating", "penetrated",
    "insertion", "threesome", "foursome", "ffm", "mmf", "orgy", "gangbang", "rape", "raped", "consent", "consentacles",
    "fuck", "fucked", "fucking", "oviposition", "voyeur", "voyeurism", "exhibitionism", "stripping",
    "undressing", "topless", "bottomless", "spanking", "petplay", "ageplay", "femdom", "maledom",
    # 體位
    "position", "missionary", "doggystyle", "congress", "straddle", "presenting", "hindquarters",
    # 表情、氣氛
    "ahegao", "pleasure", "pleasured", "moan", "moans", "moaning", "aroused", "arousal", "lust", "lustful", "overstimulation",
    "lewd", "hentai", "nsfw", "pervert", "fetish", "kink", "cuckold", "cuckolding", "netorare", "ntr", "infidelity", "incest",
    "incestuous", "twincest", "snuff", "endosoma", "xenophilia", "infantilism", "olfactophilia", "humiliation", "degradation",
    "submission", "unchastity", "prostitution", "prostitute", "hooker", "escort", "porn", "pornstar", "stripper", "yuujo",
    # 關係（e621、BDSM）
    "dominant", "submissive", "dominatrix", "dom", "doms", "sub", "subs", "slave", "barazoku", "mesugaki",
    "loli", "lolicon", "lolidom", "shota", "shotacon", "shotadom", "toddlercon", "cub", "pred", "prey", "vore",
    # 衣著、道具
    "pantyshot", "upskirt", "upshorts", "downblouse", "panties", "panty", "underwear", "lingerie", "thong", "bra", "skimpy",
    "pasties", "maebari", "buttplug", "dildo", "vibrator", "condom", "condoms", "chastity", "bondage", "bdsm", "shibari",
    "hogtie", "frogtie", "bound", "gag", "gagged", "restrained", "restrainted", "restraint", "restraints",
    "tentacle", "tentacles", "gore", "guro", "censored", "censor", "censorship", "censoring", "uncensored", "mosaic",
    "inflation", "expansion",
    # 第二輪（看過第一輪擋完、新擠進前 300 的）
    "dominating", "cuck", "cuckquean", "futasub", "nudist", "cheating", "pantsless", "virgin", "cunt", "cuntboy", "eunuch",
    "fivesome", "versatile", "seme", "uke", "leashed", "leashing", "hung", "hemipenes", "hemipenis", "sucked", "suspension",
    "frogtied", "stuck", "toying", "irrumatio", "defloration", "spitroast", "pokephilia", "zoophilia", "bestiality", "fondle",
    "erect", "spanked", "cervical", "smothering", "backboob", "indecency", "digestion", "musk", "cumdrip", "throbbing",
    "fluids", "fart", "slosh", "sloshing", "strapon", "diaper", "diapers", "feces", "bara", "newhalf", "inbred", "tits", "titty",
    "nudes"))
# 字串裡出現就擋：黏在一起的寫法（pussyjob、micropenis、caught_masturbating、pornography 在前 1000 個裡）。
# 只放不會出現在正常詞裡的字根——sex（sextuplets）、cum（cucumber、cumulonimbus）、cock（cockpit、peacock）不能放，寫完整的詞
NSFW_PHRASES = ("fuck", "penis", "pussy", "masturbat", "fellat", "porn", "nipple", "ejaculat", "orgasm", "hentai", "vagin",
                "breastfeed", "breastmilk", "breastless", "crotchless", "manboob", "bondage", "cumdump", "cumshot", "cumlube",
                "cumsplosion", "cumflation", "titfuck", "teatfuck", "sexbot", "sexting", "sexsomnia", "sexercise", "sextoy",
                "cockslap", "kinktober", "buttsex",
                "see-through", "cross-section", "x-ray", "spread_legs", "no_panties", "no_bra", "no_pants", "pants_down",
                "bottomwear_down", "partially_clothed", "revealing_clothes", "micro_bikini", "slingshot_swimsuit",
                "reverse_bunnysuit", "wardrobe_malfunction", "clothes_lift", "clothing_lift", "shirt_lift", "skirt_lift",
                "dress_lift", "sweater_lift", "lifting_own_clothes", "raised_shirt", "raised_topwear", "raised_clothing",
                "clothing_aside", "clothes_pull", "clothing_pull", "shirt_pull", "shorts_pull", "dress_pull", "pants_pull",
                "pulling_own_clothes", "strap_pull", "bodily_fluids", "camel_toe", "cleft_of_venus", "ball_tuft", "ball_lick",
                "ball_slap", "ball_fondling", "ball_suck", "ball_grab", "deep_throat", "mating_press", "prone_bone",
                "top-down_bottom-up", "sitting_on_face", "hot_dogging", "hands-free", "fully_inside", "partially_inside",
                "reach_around", "caught_in_the_act", "sheet_grab", "grabbing_sheets", "foot_play", "foot_lick", "food_play",
                "size_play", "in_heat", "pent_up", "begging_for_more", "secretly_loves_it", "naughty_face", "post_nut",
                "free_use", "bad_end", "child_grooming", "child_bride", "blowing_adult", "blowing_young", "porn_star",
                "av_idol", "exotic_dancer", "prince_albert", "legs_tied", "hands_tied", "arms_tied", "leather_daddy",
                "ugly_bastard", "multiple_partners", "ball_size", "throat_swabbing", "lifting_another's_clothes", "male_pov",
                "servicing_from_below", "taker_pov", "receiving_pov", "clothes_on_and_off", "through_clothing",
                "inside_clothing", "view_between_legs", "inside_stomach", "stomach_acid", "morning_after", "steaming_body",
                "slap_mark", "knot_train", "public_exposure", "casual_exposure", "assisted_exposure", "friends_with_benefits",
                "master/pet", "human_pet", "larger_young", "overweight_top", "adult_baby")
# e621 的配對寫法：male/female、gynomorph/herm（誰跟誰做）；anthro_on_feral、adult_on_young（誰在誰上面）；girl_on_top、male_on_bottom。
# animal_on_head、sitting_on_chair 這種不算（前面的字不是人或性別）
_PAIR = re.compile(r"(?:^|_)(?:anthro|human|feral|humanoid|male|female|young|younger|adult|older|child|toddler|ambiguous|gynomorph"
                   r"|andromorph|herm|adolescent|teenager|loli|cub|monster|taur|muscular|macro|micro|femboy|larger|smaller|tentacle)_on_"
                   r"|(?:^|_)on_(?:top|bottom)$"
                   r"|^(?:male|female|gynomorph|andromorph|herm|maleherm|ambiguous|intersex|femboy|anthro|feral|human|humanoid)/")
# 單獨一個字才算：facial（顏射）、internal（透視性交）、69、knot（犬科性器）、flashing（露出）、folded（壓腿的體位）；
# facial_hair、top_knot、flower_knot、flashing_light、folded_ponytail 是正常的詞
NSFW_EXACT = frozenset(("facial", "internal", "69", "knot", "flashing", "folded"))
_NAME_WORDS = re.compile(r"[_/\-\s()]+")


def _any_of(words):
    """「字串裡有沒有其中一個」的正規表示式，照字首合併成樹（porn、porn_star → porn(?:_star)?）。
    內建庫 22 萬個逐一 `p in n` 要 1.1 秒、直接用 | 串起來 0.43 秒、合併成樹 0.1 秒（2026-11-13，第一次瀏覽、第一次抽內建分類時等的就是這個）"""
    tree = {}
    for w in words:
        d = tree
        for ch in w:
            d = d.setdefault(ch, {})
        d[""] = {}

    def build(d):
        alts = [re.escape(ch) + build(sub) for ch, sub in sorted(d.items()) if ch]
        if not alts:
            return ""
        body = alts[0] if len(alts) == 1 else "(?:" + "|".join(alts) + ")"
        return f"(?:{body})?" if "" in d else body
    return re.compile(build(tree))


_PHRASES = _any_of(NSFW_PHRASES)


def nsfw_name(name):
    """名稱看起來是 NSFW 的（內建庫沒標到的那些）。你的標籤可能用空白、括號前帶反斜線，先統一成內建庫的寫法"""
    n = str(name or "").lower().replace("\\", "").replace(" ", "_")
    return (n in NSFW_EXACT or bool(_PHRASES.search(n)) or bool(_PAIR.search(n))
            or not NSFW_WORDS.isdisjoint(_NAME_WORDS.split(n)))


def _browse_index():
    """{cats: {分類: array（標籤 id，使用次數多的在前）}, flags: bytearray（id → 有中文 1｜NSFW 2）, counts: {分類: [全部, 有中文, 非 NSFW, 兩者]}}。
    分類與中文照疊加檔（標籤模式顯示的那個），base.db 沒有分類的索引、疊加檔又改了不少分類，所以先掃一遍建好（約半秒）；
    只記 id 與旗標（約 2～3 MB，整份資料放記憶體要 50 MB），疊加檔改了才重建"""
    over = zh_overlay()
    key = (_ZH["key"], str(TAGS_DB))
    if _BROWSE["key"] == key:
        return _BROWSE
    from array import array
    cats, counts = {}, {}
    con = sqlite3.connect(f"file:{TAGS_DB}?mode=ro", uri=True)
    try:
        top = con.execute("SELECT MAX(id) FROM tags").fetchone()[0] or 0
        flags = bytearray(top + 1)
        for rid, name, zh, cat, nsfw in con.execute("SELECT id, name, zh, cat, nsfw FROM tags ORDER BY posts DESC, id"):
            o = over.get(name)
            if o and o[0]:
                zh = "" if o[0] == ZH_CLEAR else o[0]
            cat = o[1] if o and o[1] else cat
            f = (HAS_ZH if zh else 0) | (IS_NSFW if nsfw or nsfw_name(name) else 0)
            flags[rid] = f
            cats.setdefault(cat, array("i")).append(rid)
            c = counts.setdefault(cat, [0, 0, 0, 0])
            c[0] += 1
            c[1] += bool(f & HAS_ZH)
            c[2] += not f & IS_NSFW
            c[3] += bool(f & HAS_ZH) and not f & IS_NSFW
    finally:
        con.close()
    _BROWSE.update(key=key, cats=cats, flags=flags, counts=counts)
    return _BROWSE


def _rows(ids):
    """id → 一筆（name、中文、分類照疊加檔、使用次數、NSFW），照 ids 的順序"""
    if not ids:
        return []
    con = sqlite3.connect(f"file:{TAGS_DB}?mode=ro", uri=True)
    con.row_factory = sqlite3.Row
    try:
        got = {}
        for i in range(0, len(ids), 500):
            part = list(ids[i:i + 500])
            for r in con.execute(f"SELECT id, name, zh, cat, posts, nsfw FROM tags WHERE id IN ({','.join('?' * len(part))})", part):
                got[r["id"]] = with_zh({k: r[k] for k in ("name", "zh", "cat", "posts", "nsfw")})
    finally:
        con.close()
    return [got[i] for i in ids if i in got]


def tag_browse(cat, q="", offset=0, limit=120, zh_only=True, sfw=True):
    """一個分類的標籤，使用次數多的在前。zh_only：只要有中文的；sfw：不要標成 NSFW 的；q：名稱（空白當底線）或中文含這幾個字。
    回傳 {cats: [{cat, n}]（照目前的篩選算張數）, items, more（後面還有）, total（沒有 q 時這個分類符合篩選的數量）}"""
    if not TAGS_DB.exists():
        return {"cats": [], "items": [], "more": False, "total": 0}
    idx = _browse_index()
    col = (1 if zh_only else 0) + (2 if sfw else 0)
    cats = [{"cat": c, "n": idx["counts"][c][[0, 1, 2, 3][col]]} for c in BROWSE_CATS if c in idx["counts"]]
    flags = idx["flags"]
    ok = [rid for rid in idx["cats"].get(cat, ()) if (not zh_only or flags[rid] & HAS_ZH) and (not sfw or not flags[rid] & IS_NSFW)]
    offset, limit = max(0, int(offset)), max(1, min(500, int(limit)))
    q = (q or "").strip()
    if not q:
        return {"cats": cats, "items": _rows(ok[offset:offset + limit]), "more": len(ok) > offset + limit, "total": len(ok)}
    # 先找出符合的 id 再跟這個分類取交集（一批批讀名稱比對的話，在八萬多個畫師裡找要 1.7 秒）：
    # 中文用中文搜尋的索引（疊加檔清掉的不算），英文用名稱的 LIKE（空白當底線，% _ 跳脫）
    match = set()
    con = sqlite3.connect(f"file:{TAGS_DB}?mode=ro", uri=True)
    try:
        if CJK.search(q):
            names = list({n for z, n, _, _ in _zh_index() if q in z})
            for i in range(0, len(names), 500):
                part = names[i:i + 500]
                match.update(r[0] for r in con.execute(f"SELECT id FROM tags WHERE name IN ({','.join('?' * len(part))})", part))
        else:
            like = "%" + q.lower().replace(" ", "_").replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_") + "%"
            match.update(r[0] for r in con.execute("SELECT id FROM tags WHERE name LIKE ? ESCAPE '\\'", (like,)))
    finally:
        con.close()
    hits = [rid for rid in ok if rid in match]
    return {"cats": cats, "items": _rows(hits[offset:offset + limit]), "more": len(hits) > offset + limit, "total": len(hits)}


def tag_top(cat, top=300, sfw=True):
    """提示詞的「隨機」用：一個內建分類最常用的前 top 個標籤名稱（sfw：先排除 NSFW 再取前 top 個）。
    不收 RANDOM_CATS 以外的分類。從整個分類抽會抽到很冷門、看不懂的詞，所以只從常用的裡面抽"""
    if cat not in RANDOM_CATS or not TAGS_DB.exists():
        return []
    idx = _browse_index()
    flags = idx["flags"]
    ok = [rid for rid in idx["cats"].get(cat, ()) if not (sfw and flags[rid] & IS_NSFW)][:max(1, int(top))]
    return [r["name"] for r in _rows(ok)]


def tag_lookup(names, limit=400):
    """一次查一批標籤的分類與中文（標籤模式的顏色用）。

    回傳 {原本的寫法: {name, cat, zh}}，查不到的不放。先比名稱、再比別名——
    提示詞裡常寫別名（boobs），顏色要跟正名（breasts）一樣。
    """
    want = {}
    for n in list(dict.fromkeys(names or []))[:limit]:
        if isinstance(n, str) and n.strip():
            want.setdefault(tag_key(n), []).append(n)
    if not want:
        return {}
    if not TAGS_DB.exists():                       # 沒有內建庫照樣查你的標籤
        con = sqlite3.connect(":memory:")
        con.executescript("CREATE TABLE tags (id, name, cat, zh, posts); CREATE TABLE aliases (alias, tag_id);")
    else:
        con = sqlite3.connect(f"file:{TAGS_DB}?mode=ro", uri=True)
    con.row_factory = sqlite3.Row
    hits = {}
    try:
        keys = list(want)
        for i in range(0, len(keys), 200):
            part = keys[i:i + 200]
            q = ",".join("?" * len(part))
            for r in con.execute(f"SELECT name, cat, zh FROM tags WHERE name IN ({q})", part):
                hits[r["name"]] = with_zh(dict(r))
            rest = [k for k in part if k not in hits]
            if rest:
                q = ",".join("?" * len(rest))
                for r in con.execute(f"""
                        SELECT a.alias, t.name, t.cat, t.zh FROM aliases a JOIN tags t ON t.id = a.tag_id
                         WHERE a.alias IN ({q}) ORDER BY t.posts DESC""", rest):
                    hits.setdefault(r["alias"], with_zh({"name": r["name"], "cat": r["cat"], "zh": r["zh"]}))
    except sqlite3.Error:
        hits = {}
    finally:
        con.close()
    # 你的標籤庫：自己的標籤補上（內建庫沒有的），收藏的改過中文或分類就照你的
    from . import usertags
    try:
        mine = usertags.mine_lookup(list(want) + [v["name"] for v in hits.values()])
    except sqlite3.Error:
        mine = {}
    for k in want:
        if k not in hits and k in mine:
            hits[k] = mine[k]
    out = {}
    for k, v in hits.items():
        m = mine.get(v["name"]) or {}
        item = {"name": v["name"], "cat": m.get("cat") or v["cat"] or "", "zh": m.get("zh") or v["zh"] or ""}
        if m.get("own"):
            item["mine"] = 1
        for orig in want.get(k, []):
            out[orig] = item
    return out


_LORA_TAG = re.compile(r"<lora:([^:>]+?)(?::([-\d.]+))?>", re.I)


def strip_comments(text):
    """# 到行尾是註解（跟 core/template.py 的 _re_comment 一樣），生成前一律拿掉（2026-11-17，使用者決定）。
    以前只有提示詞有動態語法、前端送去展開時才拿掉；一般的提示詞、負面提示詞連 # 和註解的字都會送去編碼，跟手冊寫的「不會送出」不符。
    只動有 # 的行：拿掉 # 到行尾與它前面的空白，拿掉之後空了的那行連換行一起拿掉（當作沒寫過那行）；
    沒有 # 的原樣傳回（出圖逐位元相同）。不是字串的原樣傳回，交給後面照舊處理"""
    if not isinstance(text, str) or "#" not in text:
        return text
    out = []
    for line in text.split("\n"):
        if "#" in line:
            line = line[:line.index("#")].rstrip()
            if not line.strip():
                continue
        out.append(line)
    return "\n".join(out)

# 動態語法的標記。有這些的話，token 計數量到的是**模板**而不是實際送去
# 編碼的字串——展開之後每一則的長度都不一樣（見 core/template.py）。
_DYN_SYNTAX = re.compile(r"__[^_]+__|\{[^}]*\}|\[\[")


def extract_loras(prompt):
    """把提示詞裡的 <lora:名字:權重> 抽出來

    回傳 (去掉標記的提示詞, [(名字, 權重), ...])。

    為什麼要有這個：LoRA 用點卡片選很直覺，但**沒辦法做對照測試**。
    Forge 的做法是把 LoRA 寫在提示詞裡，於是可以用動態語法包起來：

        [[<lora:A:0.8>|<lora:B:0.8>|]]

    展開成三組（A、B、都不用），配上固定種子，就是標準的 LoRA 版本對照。
    卡片式介面做不到這件事，所以兩種並存：卡片管常用的，
    提示詞標記管這次要比較的。
    """
    found = []
    for m in _LORA_TAG.finditer(prompt or ""):
        name = m.group(1).strip()
        try:
            w = float(m.group(2)) if m.group(2) else 1.0
        except ValueError:
            w = 1.0
        if name:
            found.append((name, w))
    clean = _LORA_TAG.sub("", prompt or "")
    clean = re.sub(r"[ \t]{2,}", " ", clean)
    clean = re.sub(r"(,\s*){2,}", ", ", clean).strip().strip(",").strip()
    return clean, found
