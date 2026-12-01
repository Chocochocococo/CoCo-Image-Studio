# -*- coding: utf-8 -*-
"""你的標籤庫（使用者筆記 #1、#2；資源庫的「標籤」分頁）。

三樣東西，存在 CoCo 資料夾的 user_tags.db（不放進 gallery.db：那是可以重建的索引，這是你整理的資料）：
  自己的標籤   內建庫沒有的詞（角色名、LoRA 觸發詞、自創的詞），可以設分類與中文。
               自動完成與標籤模式的顏色都會一起查（prompts.tag_search／tag_lookup）
  收藏         內建庫的標籤加星號：自動完成排前面，標籤分頁點一下就加進提示詞
  標籤組合     一串標籤存成一組（例如自己角色的外觀），點一下整組加進提示詞
               ——跟萬用字元不同，萬用字元是每次抽一個，這是整組一起用

  自訂分類     自己取名的分類（2026-11-13，使用者要求），把標籤放進去；一個標籤可以在好幾個分類，
               內建庫的標籤不用先收藏。生成台提示詞的「隨機」從這裡抽（draw）。第一次用時照
               assets/tags/starter_cats.json 建好一套起始分類（之後自己增刪；刪掉的不會自己回來）。
               跟標籤模式的十種顏色（cat 欄）是兩回事：顏色照舊

圖庫裡出現內建庫沒有的詞時不直接收：先列在「待確認」（依出現張數排序），收下才算；
略過的記起來，之後不再出現（打錯的字、句子、一次性的實驗詞才不會混進來）。

新增前比對內建庫：名稱相同的就是內建標籤（改成收藏），是別名的指出正名
（6.5 萬個同義詞：boobs → breasts），不另外收一份。
"""

import json
import random
import re
import sqlite3
import threading
import time

from .prompts import RANDOM_CATS, TAGS_DB, extract_loras, nsfw_name, tag_key, tag_top, with_zh
from .state import ROOT

import i18n
from i18n import tr

DB = ROOT / "user_tags.db"
_LOCK = threading.Lock()

# 分類就是標籤模式的十種顏色（web/js/chips.js 的 CAT_GROUP），每種存一個內建庫的分類名
CATS = {"subject": "subject", "hair": "hair", "eyes": "eyes", "body": "appearance", "wear": "clothing",
        "face": "expression", "pose": "pose", "scene": "scene", "meta": "meta", "who": "character"}

SCHEMA = """
CREATE TABLE IF NOT EXISTS mine (
  name  TEXT PRIMARY KEY,          -- 標籤庫的寫法（小寫、底線）
  own   INTEGER NOT NULL,          -- 1 自己的標籤（內建庫沒有）、0 收藏的內建標籤
  zh    TEXT DEFAULT '',
  cat   TEXT DEFAULT '',
  fav   INTEGER DEFAULT 0,
  note  TEXT DEFAULT '',
  added REAL,
  uses  INTEGER DEFAULT 0,
  used  REAL
);
CREATE TABLE IF NOT EXISTS groups (
  id      INTEGER PRIMARY KEY,
  name    TEXT NOT NULL,
  folder  TEXT DEFAULT '',
  text    TEXT NOT NULL,           -- 照提示詞的寫法（可以有權重）
  fav     INTEGER DEFAULT 0,
  note    TEXT DEFAULT '',
  added   REAL,
  updated REAL,
  uses    INTEGER DEFAULT 0,
  used    REAL
);
CREATE TABLE IF NOT EXISTS ignored (name TEXT PRIMARY KEY, added REAL);
CREATE TABLE IF NOT EXISTS cats (
  id      INTEGER PRIMARY KEY,
  name    TEXT NOT NULL,
  sort    INTEGER DEFAULT 0,       -- 隨機抽出來的提示詞照這個順序排
  n       INTEGER DEFAULT 1,       -- 隨機時預設抽幾個
  note    TEXT DEFAULT '',
  starter TEXT DEFAULT '',         -- 從哪一個起始分類來的（starter_cats.json 的 key）；自己建的是空的
  added   REAL
);
CREATE TABLE IF NOT EXISTS cat_items (cat INTEGER NOT NULL, name TEXT NOT NULL, added REAL, PRIMARY KEY (cat, name));
CREATE TABLE IF NOT EXISTS meta (k TEXT PRIMARY KEY, v TEXT);
"""

MAX_NAME = 120
MAX_TEXT = 5000
MAX_CATS = 200                     # 分類最多幾個
MAX_ITEMS = 5000                   # 一個分類最多幾個標籤
MAX_PICK = 20                      # 隨機時一個分類最多抽幾個
MAX_SETS = 10                      # 一次最多抽幾組
STARTER_FILE = ROOT / "assets" / "tags" / "starter_cats.json"


def connect():
    con = sqlite3.connect(str(DB), timeout=10)
    con.row_factory = sqlite3.Row
    con.executescript(SCHEMA)
    return con


def _base():
    return sqlite3.connect(f"file:{TAGS_DB}?mode=ro", uri=True) if TAGS_DB.exists() else None


def base_info(keys):
    """{鍵: {"name": 正名, "cat", "zh", "posts", "alias": 是不是別名}}，內建庫沒有的不放"""
    out = {}
    base = _base()
    if base is None:
        return out
    try:
        keys = [k for k in dict.fromkeys(keys) if k]
        for i in range(0, len(keys), 300):
            part = keys[i:i + 300]
            q = ",".join("?" * len(part))
            for r in base.execute(f"SELECT name, cat, zh, posts FROM tags WHERE name IN ({q})", part):
                out[r[0]] = with_zh({"name": r[0], "cat": r[1] or "", "zh": r[2] or "", "posts": r[3] or 0, "alias": False})
            rest = [k for k in part if k not in out]
            if rest:
                q = ",".join("?" * len(rest))
                for r in base.execute(f"""SELECT a.alias, t.name, t.cat, t.zh, t.posts FROM aliases a JOIN tags t ON t.id = a.tag_id
                                           WHERE a.alias IN ({q}) ORDER BY t.posts DESC""", rest):
                    out.setdefault(r[0], with_zh({"name": r[1], "cat": r[2] or "", "zh": r[3] or "", "posts": r[4] or 0, "alias": True}))
    finally:
        base.close()
    return out


def check(name):
    """新增前的比對：{key, base（內建庫的正名）, alias（是別名）, mine（已經在你的標籤庫）}"""
    key = tag_key(name)
    if not key:
        return {"error": tr("srv.ut.nameEmpty")}
    b = base_info([key]).get(key)
    with _LOCK:
        con = connect()
        try:
            row = con.execute("SELECT own, fav FROM mine WHERE name = ?", (b["name"] if b else key,)).fetchone()
        finally:
            con.close()
    return {"key": key, "base": b["name"] if b else "", "alias": bool(b and b["alias"]),
            "mine": bool(row and (row["own"] or row["fav"]))}


# ---------------------------------------------------------------- 清單

def listing():
    with _LOCK:
        con = connect()
        try:
            _seed(con)
            tags = [dict(r) for r in con.execute("SELECT * FROM mine")]
            groups = [dict(r) for r in con.execute("SELECT * FROM groups")]
            ignored = con.execute("SELECT COUNT(*) FROM ignored").fetchone()[0]
            ucats = _cats(con)
            member = {}
            for r in con.execute("SELECT cat, name FROM cat_items ORDER BY cat"):
                member.setdefault(r[1], []).append(r[0])
            missing = len(_missing_starters(con))
        finally:
            con.close()
    # 收藏的內建標籤：分類與中文沒改過的照內建庫
    info = base_info([t["name"] for t in tags if not t["own"]])
    for t in tags:
        b = info.get(t["name"])
        t["base_zh"], t["base_cat"], t["posts"] = (b["zh"], b["cat"], b["posts"]) if b else ("", "", 0)
    # cats 是標籤模式的十種顏色；ucats 是自訂分類，member 是每個標籤在哪幾個自訂分類（id）；
    # bcats 是隨機也能抽的內建分類（prompts.RANDOM_CATS，名稱在語系檔的 tbase.cat.*）
    return {"tags": tags, "groups": groups, "ignored": ignored, "cats": list(CATS), "ucats": ucats, "member": member,
            "starter_missing": missing, "bcats": list(RANDOM_CATS)}


# ---------------------------------------------------------------- 標籤

def save_tag(data):
    """新增或修改。內建庫的別名不收（回 alias_of 讓畫面問要不要收藏正名）；名稱跟內建庫相同的存成收藏"""
    key = tag_key(data.get("name"))
    if not key or len(key) > MAX_NAME:
        return {"error": tr("srv.ut.nameBad")}
    b = base_info([key]).get(key)
    if b and b["alias"]:
        return {"error": "alias", "alias_of": b["name"]}
    own = 0 if b else 1
    cat = str(data.get("cat") or "")
    if cat and cat not in CATS.values():
        cat = CATS.get(cat, "")
    now = time.time()
    with _LOCK:
        con = connect()
        try:
            old = con.execute("SELECT * FROM mine WHERE name = ?", (key,)).fetchone()
            row = dict(old) if old else {"name": key, "own": own, "zh": "", "cat": "", "fav": 0 if own else 1, "note": "",
                                         "added": now, "uses": 0, "used": None}
            for k in ("zh", "note"):
                if k in data:
                    row[k] = str(data[k] or "")[:MAX_NAME if k == "zh" else 1000].strip()
            if "cat" in data:
                row["cat"] = cat
            if "fav" in data:
                row["fav"] = 1 if data["fav"] else 0
            row["own"] = own
            if not own and not row["fav"] and not row["zh"] and not row["note"] and not row["cat"]:
                con.execute("DELETE FROM mine WHERE name = ?", (key,))      # 取消收藏、又沒改過什麼：不留
                con.commit()
                return {"ok": True, "name": key, "removed": True}
            con.execute("""INSERT OR REPLACE INTO mine (name, own, zh, cat, fav, note, added, uses, used)
                           VALUES (:name, :own, :zh, :cat, :fav, :note, :added, :uses, :used)""", row)
            con.execute("DELETE FROM ignored WHERE name = ?", (key,))
            con.commit()
        finally:
            con.close()
    return {"ok": True, "name": key, "own": own}


def delete_tag(name):
    key = tag_key(name)
    with _LOCK:
        con = connect()
        try:
            con.execute("DELETE FROM mine WHERE name = ?", (key,))
            con.commit()
        finally:
            con.close()
    return {"ok": True}


def used(names=(), group=None):
    """標籤分頁點了加進提示詞：記次數與時間（「最常用」「最近用過」排序用）"""
    now = time.time()
    with _LOCK:
        con = connect()
        try:
            for n in names or ():
                con.execute("UPDATE mine SET uses = uses + 1, used = ? WHERE name = ?", (now, tag_key(n)))
            if group is not None:
                con.execute("UPDATE groups SET uses = uses + 1, used = ? WHERE id = ?", (now, int(group)))
            con.commit()
        finally:
            con.close()
    return {"ok": True}


# ---------------------------------------------------------------- 組合

def save_group(data):
    name = str(data.get("name") or "").strip()[:MAX_NAME]
    text = str(data.get("text") or "").strip()[:MAX_TEXT]
    if not name:
        return {"error": tr("srv.ut.groupName")}
    if not text:
        return {"error": tr("srv.ut.groupEmpty")}
    folder = str(data.get("folder") or "").strip()[:MAX_NAME]
    now = time.time()
    with _LOCK:
        con = connect()
        try:
            gid = data.get("id")
            if gid not in (None, ""):
                cur = con.execute("UPDATE groups SET name = ?, folder = ?, text = ?, fav = ?, note = ?, updated = ? WHERE id = ?",
                                  (name, folder, text, 1 if data.get("fav") else 0, str(data.get("note") or "")[:1000], now, int(gid)))
                if not cur.rowcount:
                    return {"error": tr("srv.ut.groupNotFound")}
            else:
                gid = con.execute("INSERT INTO groups (name, folder, text, fav, note, added, updated) VALUES (?, ?, ?, ?, ?, ?, ?)",
                                  (name, folder, text, 1 if data.get("fav") else 0, str(data.get("note") or "")[:1000], now, now)).lastrowid
            con.commit()
        finally:
            con.close()
    return {"ok": True, "id": int(gid)}


def delete_group(gid):
    with _LOCK:
        con = connect()
        try:
            con.execute("DELETE FROM groups WHERE id = ?", (int(gid),))
            con.commit()
        finally:
            con.close()
    return {"ok": True}


# ---------------------------------------------------------------- 待確認（圖庫裡出現、內建庫沒有的）

_DYNAMIC = re.compile(r"__|\||\{|\}|\[\[|\]\]")
_WEIGHT = re.compile(r":\s*[-+]?[\d.]+\s*$")


def prompt_tags(prompt):
    """提示詞 → 標籤庫的鍵（去掉 LoRA、權重、括號；動態語法與註解不算）"""
    text, _ = extract_loras(prompt or "")
    text = re.sub(r"<[^>]*>", "", text)
    out = []
    for line in text.splitlines():
        line = re.split(r"(?:^|\s)#", line, maxsplit=1)[0]
        for raw in re.split(r",|\bBREAK\b", line):
            t = raw.strip()
            if not t or _DYNAMIC.search(t):
                continue
            for _ in range(3):                                  # ((詞:1.2)) 這種一層一層剝
                t = _WEIGHT.sub("", t.strip())
                t = re.sub(r"^(?<!\\)[(\[]+|(?<!\\)[)\]]+$", "", t).strip()
            key = tag_key(t)
            if key and len(key) <= 60 and not re.fullmatch(r"[\d._\-:]+", key):
                out.append(key)
    return out


def candidates(gallery, limit=400):
    """圖庫提示詞裡、內建庫沒有、也還沒收下或略過的詞，依出現張數排序。
    words＝幾個字（5 個以上多半是句子，畫面預設收起來）；sample＝最近一張用到的圖"""
    seen = {}
    for r in gallery.execute("SELECT id, mtime, prompt FROM images WHERE prompt != '' ORDER BY mtime DESC"):
        for key in set(prompt_tags(r["prompt"])):
            hit = seen.get(key)
            if hit:
                hit[0] += 1
            else:
                seen[key] = [1, r["id"], r["mtime"]]
    known = base_info(list(seen))
    with _LOCK:
        con = connect()
        try:
            skip = {r[0] for r in con.execute("SELECT name FROM mine")} | {r[0] for r in con.execute("SELECT name FROM ignored")}
        finally:
            con.close()
    rows = [{"name": k, "images": v[0], "sample": {"id": v[1], "v": v[2]}, "words": len([w for w in k.split("_") if w])}
            for k, v in seen.items() if k not in known and k not in skip]
    rows.sort(key=lambda x: (-x["images"], x["name"]))
    return {"items": rows[:limit], "total": len(rows)}


def accept(names, cat=""):
    """待確認的收下：當成自己的標籤，可以一次指定分類"""
    done = 0
    for n in names or ():
        r = save_tag({"name": n, "cat": cat})
        done += 1 if r.get("ok") else 0
    return {"ok": True, "added": done}


def ignore(names, undo=False):
    now = time.time()
    with _LOCK:
        con = connect()
        try:
            for n in names or ():
                key = tag_key(n)
                if undo:
                    con.execute("DELETE FROM ignored WHERE name = ?", (key,))
                else:
                    con.execute("INSERT OR REPLACE INTO ignored (name, added) VALUES (?, ?)", (key, now))
            con.commit()
        finally:
            con.close()
    return {"ok": True}


def ignored_list():
    with _LOCK:
        con = connect()
        try:
            return {"items": [r[0] for r in con.execute("SELECT name FROM ignored ORDER BY added DESC")]}
        finally:
            con.close()


# ---------------------------------------------------------------- 給自動完成與標籤模式

def mine_search(q, limit=15):
    """自動完成：自己的標籤（名稱開頭、或中文含這幾個字）與收藏的名字。回傳 ([自己的標籤], {收藏的名字})"""
    q = (q or "").strip().lower().replace(" ", "_")
    if not DB.exists():
        return [], set()
    with _LOCK:
        con = connect()
        try:
            favs = {r[0] for r in con.execute("SELECT name FROM mine WHERE own = 0 AND fav = 1")}
            like = q.replace("%", r"\%").replace("_", r"\_") + "%"
            rows = con.execute("""SELECT name, zh, cat, fav FROM mine WHERE own = 1
                                    AND (name LIKE ?1 ESCAPE '\\' OR (?2 != '' AND zh LIKE '%' || ?2 || '%'))
                                  ORDER BY CASE WHEN name = ?3 THEN 0 ELSE 1 END, fav DESC, uses DESC, name LIMIT ?4""",
                               (like, q, q, limit)).fetchall()
        finally:
            con.close()
    return [dict(r) for r in rows], favs


def mine_lookup(keys):
    """標籤模式的顏色與中文：{鍵: {name, cat, zh}}。自己的標籤，以及改過中文或分類的收藏"""
    if not DB.exists() or not keys:
        return {}
    out = {}
    keys = list(dict.fromkeys(keys))
    with _LOCK:
        con = connect()
        try:
            for i in range(0, len(keys), 300):
                part = keys[i:i + 300]
                q = ",".join("?" * len(part))
                for r in con.execute(f"SELECT name, own, zh, cat FROM mine WHERE name IN ({q})", part):
                    if r["own"] or r["zh"] or r["cat"]:
                        out[r["name"]] = {"name": r["name"], "cat": r["cat"] or "", "zh": r["zh"] or "", "own": bool(r["own"])}
        finally:
            con.close()
    return out


# ---------------------------------------------------------------- 自訂分類（2026-11-13）與隨機

def _starters():
    """assets/tags/starter_cats.json：[{key, zh, en, n, tags}]；讀不到就當沒有"""
    try:
        data = json.loads(STARTER_FILE.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    return [s for s in data if isinstance(s, dict) and s.get("key") and isinstance(s.get("tags"), list)]


def _missing_starters(con):
    have = {r[0] for r in con.execute("SELECT starter FROM cats WHERE starter != ''")}
    return [s for s in _starters() if s["key"] not in have]


def _add_starters(con):
    """還沒有的起始分類加在最後面（照 key 認，改過名字的不會重複加）；名稱照現在的介面語言。回傳加了幾個"""
    sort = con.execute("SELECT COALESCE(MAX(sort), -1) FROM cats").fetchone()[0]
    now = time.time()
    added = 0
    for s in _missing_starters(con):
        sort += 1
        name = str(s.get("en" if i18n.lang() == "en" else "zh") or s["key"])
        cid = con.execute("INSERT INTO cats (name, sort, n, starter, added) VALUES (?, ?, ?, ?, ?)",
                          (name, sort, int(s.get("n") or 1), s["key"], now)).lastrowid
        con.executemany("INSERT OR IGNORE INTO cat_items (cat, name, added) VALUES (?, ?, ?)",
                        [(cid, tag_key(t), now + i * 1e-6) for i, t in enumerate(s["tags"])])
        added += 1
    return added


def _seed(con):
    """第一次用時建好起始分類。只做一次（記在 meta）：使用者刪掉的不會自己回來，要的話按「加回起始分類」"""
    if con.execute("SELECT 1 FROM meta WHERE k = 'starter'").fetchone():
        return
    _add_starters(con)
    con.execute("INSERT OR REPLACE INTO meta (k, v) VALUES ('starter', '1')")
    con.commit()


def _cats(con):
    return [dict(r) for r in con.execute("""SELECT c.id, c.name, c.sort, c.n, c.note, c.starter,
                                              (SELECT COUNT(*) FROM cat_items i WHERE i.cat = c.id) AS count
                                            FROM cats c ORDER BY c.sort, c.id""")]


def _nsfw(keys):
    """內建庫的 NSFW 標記 {鍵: 0～3}；內建庫沒有的（自己的標籤）不放"""
    base = _base()
    if base is None:
        return {}
    out = {}
    try:
        keys = list(dict.fromkeys(keys))
        for i in range(0, len(keys), 300):
            part = keys[i:i + 300]
            for r in base.execute(f"SELECT name, nsfw FROM tags WHERE name IN ({','.join('?' * len(part))})", part):
                out[r[0]] = r[1] or 0
    finally:
        base.close()
    return out


def _info(names):
    """分類裡的標籤給畫面用：{鍵: {name, zh, cat, nsfw}}。中文與顏色：你改過的優先，再來是內建庫。不能在 _LOCK 裡叫"""
    names = list(dict.fromkeys(names))
    base, mine, flags = base_info(names), mine_lookup(names), _nsfw(names)
    out = {}
    for n in names:
        b = base.get(n) or {}
        m = mine.get(n) or {}
        out[n] = {"name": n, "zh": m.get("zh") or b.get("zh") or "", "cat": m.get("cat") or b.get("cat") or "",
                  "nsfw": flags.get(n, 0)}
    return out


_WRAP = re.compile(r"^(?<!\\)[(\[](.*?)(?::\s*[-+]?[\d.]+)?(?<!\\)[)\]]$")


def _split_list(text):
    """貼進分類的一串 → 標籤庫的鍵。逗號、全形逗號、頓號、換行都算分隔；<lora:…> 拿掉；動態語法跳過；
    整個包起來的權重括號拆掉（(blue eyes:1.2)、((x))、[x]），但名字裡的括號留著：spring (season) 是 spring_(season)
    （prompt_tags 會把結尾的 ) 當成強調剝掉，不能拿來用）。純數字、太長的不收"""
    out = []
    for raw in re.split(r"[,\n，、]", re.sub(r"<[^>]*>", "", str(text or ""))):
        t = raw.strip()
        if not t or _DYNAMIC.search(t):
            continue
        for _ in range(3):
            m = _WRAP.match(t)
            if not m:
                break
            t = m.group(1).strip()
        key = tag_key(t)
        if key and len(key) <= 60 and not re.fullmatch(r"[\d._\-:]+", key):
            out.append(key)
    return out


def _canon(text):
    """貼進來的一串 → 標籤庫的鍵（_split_list；內建庫的別名換成正名）。回傳 (鍵的清單, [(原本的, 正名)…])"""
    keys = list(dict.fromkeys(_split_list(text)))
    info = base_info(keys)
    out, renamed = [], []
    for k in keys:
        b = info.get(k)
        if b and b["alias"]:
            renamed.append((k, b["name"]))
            k = b["name"]
        if k not in out:
            out.append(k)
    return out, renamed


def cat_detail(cid):
    """一個分類的標籤（加進去的順序）"""
    with _LOCK:
        con = connect()
        try:
            row = con.execute("SELECT * FROM cats WHERE id = ?", (int(cid),)).fetchone()
            names = [r[0] for r in con.execute("SELECT name FROM cat_items WHERE cat = ? ORDER BY added, rowid", (int(cid),))]
        finally:
            con.close()
    if not row:
        return {"error": tr("srv.ut.catNotFound")}
    info = _info(names)
    return {**dict(row), "items": [info[n] for n in names]}


def save_cat(data):
    """新增分類或改名稱、備註、預設抽幾個。名稱不能跟別的分類一樣（不分大小寫）"""
    name = str(data.get("name") or "").strip()[:60]
    if not name:
        return {"error": tr("srv.ut.catName")}
    cid = data.get("id")
    with _LOCK:
        con = connect()
        try:
            dup = con.execute("SELECT id FROM cats WHERE lower(name) = lower(?) AND id != ?",
                              (name, int(cid) if cid not in (None, "") else -1)).fetchone()
            if dup:
                return {"error": tr("srv.ut.catDup", name=name)}
            note = str(data.get("note") or "").strip()[:1000]
            try:
                n = max(0, min(MAX_PICK, int(data.get("n", 1))))
            except (TypeError, ValueError):
                n = 1
            if cid not in (None, ""):
                cur = con.execute("UPDATE cats SET name = ?, note = ?, n = ? WHERE id = ?", (name, note, n, int(cid)))
                if not cur.rowcount:
                    return {"error": tr("srv.ut.catNotFound")}
            else:
                if con.execute("SELECT COUNT(*) FROM cats").fetchone()[0] >= MAX_CATS:
                    return {"error": tr("srv.ut.catTooMany", n=MAX_CATS)}
                sort = con.execute("SELECT COALESCE(MAX(sort), -1) FROM cats").fetchone()[0] + 1
                cid = con.execute("INSERT INTO cats (name, sort, n, note, added) VALUES (?, ?, ?, ?, ?)",
                                  (name, sort, n, note, time.time())).lastrowid
            con.commit()
        finally:
            con.close()
    return {"ok": True, "id": int(cid)}


def delete_cat(cid):
    """刪掉分類（標籤本身不動：你的標籤、收藏照舊）"""
    with _LOCK:
        con = connect()
        try:
            con.execute("DELETE FROM cat_items WHERE cat = ?", (int(cid),))
            con.execute("DELETE FROM cats WHERE id = ?", (int(cid),))
            con.commit()
        finally:
            con.close()
    return {"ok": True}


def move_cat(cid, step):
    """往前（-1）或往後（+1）一格。隨機抽出來的提示詞照分類的順序排"""
    with _LOCK:
        con = connect()
        try:
            ids = [r[0] for r in con.execute("SELECT id FROM cats ORDER BY sort, id")]
            if int(cid) not in ids:
                return {"error": tr("srv.ut.catNotFound")}
            i = ids.index(int(cid))
            j = max(0, min(len(ids) - 1, i + (1 if int(step) > 0 else -1)))
            ids[i], ids[j] = ids[j], ids[i]
            con.executemany("UPDATE cats SET sort = ? WHERE id = ?", [(k, x) for k, x in enumerate(ids)])
            con.commit()
        finally:
            con.close()
    return {"ok": True}


def add_items(cid, text, names=None):
    """把一串標籤放進分類（逗號或換行隔開；已經在的跳過；別名換成正名）。
    names：直接給標籤（內建庫瀏覽多選、詳細欄的勾選）——已經是標籤庫的寫法，不經過貼上的拆法，只換成鍵
    （自己取的標籤名剛好整個用括號包起來時，貼上的拆法會當成權重括號拆掉）"""
    if names is not None:
        keys, renamed = list(dict.fromkeys(k for k in (tag_key(n) for n in names) if k)), []
    else:
        keys, renamed = _canon(text)
    if not keys:
        return {"error": tr("srv.ut.catNoTags")}
    now = time.time()
    with _LOCK:
        con = connect()
        try:
            if not con.execute("SELECT 1 FROM cats WHERE id = ?", (int(cid),)).fetchone():
                return {"error": tr("srv.ut.catNotFound")}
            have = {r[0] for r in con.execute("SELECT name FROM cat_items WHERE cat = ?", (int(cid),))}
            new = [k for k in keys if k not in have][:max(0, MAX_ITEMS - len(have))]
            con.executemany("INSERT INTO cat_items (cat, name, added) VALUES (?, ?, ?)",
                            [(int(cid), k, now + i * 1e-6) for i, k in enumerate(new)])
            con.commit()
        finally:
            con.close()
    return {"ok": True, "added": len(new), "skipped": len(keys) - len(new), "renamed": renamed}


def remove_items(cid, names):
    keys = [tag_key(n) for n in names or () if tag_key(n)]
    with _LOCK:
        con = connect()
        try:
            con.executemany("DELETE FROM cat_items WHERE cat = ? AND name = ?", [(int(cid), k) for k in keys])
            con.commit()
        finally:
            con.close()
    return {"ok": True}


def add_starters():
    """「加回起始分類」：刪掉的起始分類加回來（還在的不動，改過的不會蓋掉）"""
    with _LOCK:
        con = connect()
        try:
            _seed(con)
            n = _add_starters(con)
            con.commit()
        finally:
            con.close()
    return {"ok": True, "added": n}


def _cat_id(v):
    """隨機的分類 id：自訂分類是數字；內建分類是「b:分類」（字串照原樣）"""
    if isinstance(v, str) and v.startswith("b:"):
        return v
    return int(v)


def draw(spec, rng=None):
    """提示詞的「隨機」：照勾的分類各抽幾個。spec：
      cats  [{id, n}]（照這個順序排；id 是自訂分類的數字，或「b:內建分類」，例如 b:clothing）   sets  抽幾組（1～10）
      sfw   不抽 NSFW 的（內建庫的標記＋名字看起來是的，prompts.nsfw_name）   top  內建分類從常用的前幾個抽（20～5000，預設 300）
      keep  {分類 id: [標籤…]}（鎖住的：每一組都用這幾個）   avoid  [標籤…]（不要抽到的：單一分類重抽時，同一組別的分類已經有的）
    同一組裡一個標籤只出現一次（一個標籤可以在好幾個分類）。分類不夠抽就給全部。回傳 {sets: [[{id, tags: [{name, zh, cat, nsfw}]}]]}"""
    rng = rng or random.SystemRandom()
    want = []
    for c in spec.get("cats") or []:
        try:
            want.append((_cat_id(c["id"]), max(0, int(c.get("n", 1)))))      # 比分類大的照分類有的給（sample 前取 min）
        except (TypeError, ValueError, KeyError):
            continue
    try:
        top = max(20, min(5000, int(spec.get("top") or 300)))
    except (TypeError, ValueError):
        top = 300
    try:
        sets = max(1, min(MAX_SETS, int(spec.get("sets") or 1)))
    except (TypeError, ValueError):
        sets = 1
    keep = {}
    for k, v in (spec.get("keep") or {}).items():
        try:
            keep[_cat_id(k)] = [tag_key(x) for x in v if isinstance(x, str) and tag_key(x)]
        except (TypeError, ValueError):
            continue
    avoid = {tag_key(x) for x in spec.get("avoid") or [] if isinstance(x, str)}
    with _LOCK:
        con = connect()
        try:
            pools = {}
            for cid, _ in want:                            # 內建分類（b:…）這裡查不到，下面另外讀
                if con.execute("SELECT 1 FROM cats WHERE id = ?", (cid,)).fetchone():
                    pools[cid] = [r[0] for r in con.execute("SELECT name FROM cat_items WHERE cat = ? ORDER BY added, rowid", (cid,))]
        finally:
            con.close()
    sfw = bool(spec.get("sfw"))
    for cid, _ in want:
        if isinstance(cid, str) and cid[2:] in RANDOM_CATS:
            pools[cid] = tag_top(cid[2:], top, sfw)
    if sfw:
        flags = _nsfw({n for p in pools.values() for n in p})
        pools = {cid: [n for n in p if not flags.get(n) and not nsfw_name(n)] for cid, p in pools.items()}
    locked = {cid: v for cid, v in keep.items() if cid in pools}
    out = []
    for _ in range(sets):
        used = avoid | {n for v in locked.values() for n in v}
        row = []
        for cid, n in want:
            if cid not in pools:
                continue                                   # 分類剛被刪掉
            if cid in locked:
                picks = locked[cid]
            else:
                cand = [x for x in pools[cid] if x not in used]
                picks = rng.sample(cand, min(n, len(cand)))
                used.update(picks)
            row.append({"id": cid, "tags": picks})
        out.append(row)
    info = _info([n for row in out for r in row for n in r["tags"]])
    return {"sets": [[{"id": r["id"], "tags": [info[n] for n in r["tags"]]} for r in row] for row in out]}
