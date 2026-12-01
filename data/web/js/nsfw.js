// NSFW 圖片模糊顯示（使用者要求 2026-11-25）。圖庫的圖有分級（server/nsfw.py：一般 0、輕度 1、限制 2，手動設的優先），
// ⚙ 設定 → 圖庫 →「NSFW 圖片」選了模糊時，畫面上的縮圖與大圖照分級模糊，點一下暫時顯示（這次開著時記住）。
//
// 不必每個畫面各自處理：圖庫的圖一律用 /api/thumb?id=N、/api/full?id=N 顯示（兩道牆、看大圖、比較、探索的「我的圖」、
// 動作列的小圖…）。這裡看整頁新出現、或換了 src 的 <img>，照 id 標上 data-nsfw（分級）與 data-nsfw-on（現在要模糊），
// 模糊本身是 base.css 的 img[data-nsfw-on]。探索的參考圖（/api/explore/ref/…）不在圖庫裡、沒有分級，不模糊。
// 分級與設定：每 POLL 毫秒問一次 /api/nsfw，伺服器的 ver 變了才附上分級（判斷了一批、手動改了、圖庫掃描過）。

import {get, post} from "./api.js";
import {t} from "./i18n.js";

const SRC = /\/api\/(?:thumb|full)\?id=(\d+)/;
const POLL = 6000;
// all：頂端列的「暫時不模糊」開著（使用者要求 2026-11-25：一次全部顯示）；跟點開過的（shown）一樣只記在這個頁面，重新整理就恢復模糊
const N = {mode: "off", ver: null, lv: new Map(), shown: new Set(), all: false, status: null, fns: new Set()};

// 選的模糊程度要從哪一級開始模糊（off 是 9：都不模糊）
const from = () => (N.mode === "sensitive" ? 1 : N.mode === "restricted" ? 2 : 9);

export const levelOf = id => N.lv.get(Number(id)) || 0;
// 當成已經點開過（看大圖正在看的那張改了分級：不要改完馬上又糊掉）
export const keepShown = id => { N.shown.add(Number(id)); };
export const nsfwMode = () => N.mode;
export const revealAll = () => N.all;
// 暫時不模糊／恢復模糊：整頁馬上換；分級或設定變了要跟著改的（頂端列的鈕）一起通知
export function setRevealAll(on) {
  N.all = !!on;
  markAll();
  for (const fn of N.fns) fn(N.status || {mode: N.mode});
}
export const nsfwStatus = () => N.status;
// 分級或設定變了要跟著改的（設定頁的進度）；回傳取消用的函式
export function onNsfw(fn) { N.fns.add(fn); return () => N.fns.delete(fn); }

function idOf(img) {
  const m = SRC.exec(img.getAttribute("src") || "");
  return m ? Number(m[1]) : null;
}

function mark(img) {
  const id = idOf(img);
  const lv = id == null ? 0 : levelOf(id);
  if (lv) img.dataset.nsfw = String(lv);
  else delete img.dataset.nsfw;
  if (lv >= from() && !N.all && !N.shown.has(id)) img.dataset.nsfwOn = "";
  else delete img.dataset.nsfwOn;
}

const markAll = () => document.querySelectorAll("img").forEach(mark);

// 點模糊的圖：先顯示，這一下不算點（不會選取、不會打開看大圖）。按著 Ctrl／Shift 的照常（多選）
function revealClick(e) {
  if (e.button !== 0 || e.ctrlKey || e.metaKey || e.shiftKey || e.altKey) return;
  const el = e.target;
  // 點到的可能是圖外面那一格（例如比較的滑桿兩張疊在一起）：那一格裡直接放著的模糊圖一起顯示
  const imgs = el.matches?.("img[data-nsfw-on]") ? [el] : [...(el.querySelectorAll?.(":scope > img[data-nsfw-on]") || [])];
  if (!imgs.length) return;
  e.preventDefault();
  e.stopImmediatePropagation();
  for (const img of imgs) { const id = idOf(img); if (id != null) N.shown.add(id); }
  markAll();
}

export async function refreshNsfw(force = false) {
  let d;
  try {
    d = await get(`/api/nsfw${!force && N.ver != null ? `?ver=${N.ver}` : ""}`);
  } catch {
    return;
  }
  if (!d || d.error) return;
  const modeChanged = d.mode !== N.mode;
  N.mode = d.mode;
  if (N.mode === "off") N.all = false;       // 關掉模糊再打開：從模糊開始
  N.status = d;
  if (d.levels) {
    N.lv = new Map([...d.levels["1"].map(id => [id, 1]), ...d.levels["2"].map(id => [id, 2])]);
    N.ver = d.ver;
  }
  // 模糊的圖上的「點一下顯示」（base.css 用 var(--nsfw-tip)）：每次都設，換了介面語言也跟著換
  document.documentElement.style.setProperty("--nsfw-tip", JSON.stringify(t("nsfw.reveal")));
  if (d.levels || modeChanged) markAll();
  for (const fn of N.fns) fn(d);
}

// 手動設分級：level 0／1／2，null＝改回自動判斷。回傳伺服器的結果（失敗時 {error}）
export async function setLevel(ids, level) {
  const r = await post("/api/nsfw/set", {ids, level}).catch(e => ({error: e.message}));
  if (!r.error) await refreshNsfw(true);
  return r;
}

export function initNsfw() {
  new MutationObserver(list => {
    for (const m of list) {
      if (m.type === "attributes") { if (m.target.tagName === "IMG") mark(m.target); continue; }
      for (const n of m.addedNodes) {
        if (n.nodeType !== 1) continue;
        if (n.tagName === "IMG") mark(n);
        else n.querySelectorAll("img").forEach(mark);
      }
    }
  }).observe(document.body, {childList: true, subtree: true, attributes: true, attributeFilter: ["src"]});
  document.addEventListener("click", revealClick, true);
  // 圖庫變了（掃描、還原、丟掉）：還原的圖 id 會換，重抓一次
  addEventListener("coco:gallery", () => refreshNsfw(true));
  refreshNsfw(true);
  setInterval(() => { if (!document.hidden) refreshNsfw(); }, POLL);
}
