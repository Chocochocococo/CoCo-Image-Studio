// AI 整理紀錄（圖庫「⋯」；docs/MCP_PLAN.md §7）：AI 助理（MCP）做過的每一次整理——搬移、評分、分級、比較組——
// 一筆一列，可以復原。後端在 server/mcporg.py（/api/ailog）；復原時之後又被改過的圖不動，回報幾張沒復原。
// 復原要按兩次（第一次變成「確定復原？」）

import {get, post} from "./api.js";
import {$, h} from "./dom.js";
import {lang, t, translate} from "./i18n.js";
import {info} from "./hint.js";
import {closePop} from "./pop.js";

const A = {el: null, items: [], back: null, onChanged: null, arm: null, armTimer: null};

// 「⋯」裡的按鈕：有紀錄、或開著 AI 助理連線時才出現（沒用過的人不用多一顆按鈕）
export function ailogButton(onChanged) {
  const btn = h("button.pill", {type: "button", hidden: true, "aria-haspopup": "dialog", "data-i18n": "ailog.title",
                                "data-i18n-title": "ailog.open", on: {click: () => { closePop(); openAilog(onChanged); }}});
  get("/api/ailog").then(d => { btn.hidden = !(d.enabled || d.items?.length); }).catch(() => {});
  return btn;
}

export async function openAilog(onChanged) {
  closePop();
  A.onChanged = onChanged;
  A.back = document.activeElement;
  A.el?.remove();
  A.el = h("div.assets.ailog", {role: "dialog", "aria-modal": "true", "aria-labelledby": "ailogTitle"});
  A.el.addEventListener("click", e => { if (e.target === A.el) closeAilog(); });
  document.body.append(A.el);
  document.body.classList.add("viewing");
  await load();
}

export function closeAilog() {
  if (!A.el) return;
  clearTimeout(A.armTimer);
  A.arm = null;
  A.el.remove();
  A.el = null;
  document.body.classList.remove("viewing");
  A.back?.focus?.();
}

async function load() {
  const d = await get("/api/ailog").catch(() => ({items: []}));
  A.items = d.items || [];
  draw();
}

const when = s => new Date(s * 1000).toLocaleString(lang() || undefined, {year: "numeric", month: "2-digit", day: "2-digit", hour: "2-digit", minute: "2-digit"});

function folders(list) {
  // 資料夾名稱裡常有英文，「A和B」黏在一起不好讀：用語系檔的分隔（、或 , ）
  const names = (list || []).map(x => x.to);
  return names.slice(0, 4).join(t("ailog.sep")) + (names.length > 4 ? " …" : "");
}

function what(it) {
  if (it.kind === "move") return t("ailog.move", {n: it.n, to: folders(it.to)});
  if (it.kind === "rate") return it.stars ? t("ailog.rate", {n: it.n, stars: it.stars}) : t("ailog.rate0", {n: it.n});
  if (it.kind === "level") return it.level == null ? t("ailog.levelAuto", {n: it.n}) : t("ailog.level", {n: it.n, lv: t(`nsfw.lv.${it.level}`)});
  if (it.kind === "compare") return t("ailog.compare", {n: it.n, name: it.set_name || ""});
  return it.kind || "";
}

function result(r) {
  if (!r) return "";
  return [t("ailog.restored", {n: r.restored || 0}), r.skipped ? t("ailog.skipped", {n: r.skipped}) : ""].filter(Boolean).join(" · ");
}

function say(text, kind = "ok") {
  const m = $("ailogMsg");
  if (!m) return;
  m.textContent = text;
  m.dataset.kind = kind;
}

// 第一次按變成「確定復原？」，4 秒內再按才做
function undoClick(id, btn) {
  if (A.arm !== id) {
    A.el?.querySelectorAll(".alrow .mini.armed").forEach(b => { b.classList.remove("armed"); b.textContent = t("ailog.undo"); });
    clearTimeout(A.armTimer);
    A.arm = id;
    btn.classList.add("armed");
    btn.textContent = t("ailog.undoSure");
    A.armTimer = setTimeout(() => { A.arm = null; btn.classList.remove("armed"); btn.textContent = t("ailog.undo"); }, 4000);
    return;
  }
  clearTimeout(A.armTimer);
  A.arm = null;
  undo(id, btn);
}

async function undo(id, btn) {
  btn.disabled = true;
  const d = await post("/api/ailog/undo", {id}).catch(e => ({error: e.message}));
  if (d.error) {
    btn.disabled = false;
    btn.classList.remove("armed");
    btn.textContent = t("ailog.undo");
    say(t("lib.err", {msg: d.error}), "err");
    return;
  }
  await load();
  say(result({restored: d.restored, skipped: d.not_restored}), d.not_restored ? "warn" : "ok");
  if (d.restored) A.onChanged?.();
}

function draw() {
  const [infoBtn, infoText] = info("ailog.hint");
  const row = it => h("li.alrow", {},
    h("span.dim.mono", {text: when(it.time)}),
    h("span.alwhat", {text: what(it)}),
    h("span.sp"),
    it.undone
      ? h("span.dim", {text: result(it.result) || t("ailog.undone")})
      : h("button.mini", {type: "button", "data-i18n": "ailog.undo", on: {click: e => undoClick(it.id, e.currentTarget)}}));
  A.el.replaceChildren(h("div.apanel.tpanel.alpanel", {},
    h("div.ahd", {},
      h("h2.title", {id: "ailogTitle", "data-i18n": "ailog.title"}), infoBtn,
      h("span.sp"),
      h("button.round", {type: "button", "data-i18n-aria": "view.close", "data-i18n-title": "view.close", on: {click: closeAilog}}, "✕")),
    infoText,
    A.items.length
      ? h("ul.allist", {}, A.items.map(row))
      : h("div.tnone", {}, h("p.dim", {"data-i18n": "ailog.none"})),
    h("div.sfoot", {}, h("span.msg", {id: "ailogMsg", role: "status"}))));
  translate(A.el);
}

document.addEventListener("keydown", e => {
  if (!A.el || e.key !== "Escape" || e.defaultPrevented) return;
  e.preventDefault();
  closeAilog();
});
