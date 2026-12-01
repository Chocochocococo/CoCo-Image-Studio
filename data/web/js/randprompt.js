// 生成台提示詞的「隨機」（使用者要求 2026-11-13，概念同一般的提示詞靈感產生器）：
// 從資源庫 → 標籤 → 分類 抽詞（server/usertags.draw）。勾要用的分類、每個分類抽幾個，按「隨機」；
// 一次可以抽好幾組。每一列可以只重抽那個分類（🎲）、或鎖住（🔒：下次隨機每一組都用這幾個詞）。
// 結果可以複製、加到提示詞後面、或「取代上次隨機的」（只動正面提示詞）：只換掉上次用隨機加進去的那幾個標籤，
// 自己寫的不動（使用者要求 2026-11-16；以前是整段取代）。上次加了哪些記在 R.last，跟抽到的一樣重新整理頁面才清掉。
// 每一組的整段提示詞可以切成標籤顯示（「標籤」，使用者要求 2026-11-16）：跟看大圖的標籤模式同一套（chips.js 的 chipView），
// 一個標籤一格、附中文翻譯與分類顏色，點一下複製那個標籤。
// 勾了哪些、各抽幾個、排除 NSFW、組數、結果用不用標籤顯示（chips）記在介面偏好 rand（分類 id → 數量；off 是沒勾的）。
// 上次抽出來的與鎖住的，關掉再打開還在，重新整理頁面才清掉（不存檔）

import {get, post} from "./api.js";
import {h} from "./dom.js";
import {t, translate} from "./i18n.js";
import {info} from "./hint.js";
import {closePop} from "./pop.js";
import {genSettings, setField} from "./generate.js";
import {swapTags, tagOut} from "./prompttext.js";
import {chipView} from "./chips.js";
import {copyable} from "./viewer.js";

// cats：自訂分類；bcats：內建分類（id 是「b:分類」，使用者回報 2026-11-13：隨機沒有內建分類），預設不勾
// last：上次加進提示詞的標籤（「取代上次隨機的」換掉這幾個）
const R = {el: null, ui: null, cats: [], bcats: [], sets: [], locks: new Map(), back: null, msgTimer: 0, onEdit: null, last: []};
const MAX_SETS = 10, MAX_PICK = 20, TOP = [20, 5000];
const allCats = () => [...R.cats, ...R.bcats];

const label = name => tagOut(name).replace(/\\([()])/g, "$1");
// off：沒勾的自訂分類；bon：勾了的內建分類；top：內建分類只從最常用的前幾個標籤抽；chips：結果用標籤顯示（預設照舊是文字）
const pref = () => ({off: [], bon: [], n: {}, sfw: true, sets: 1, top: 300, ...(R.ui?.rand || {})});
const isOn = c => (c.builtin ? pref().bon.includes(c.id) : !pref().off.includes(c.id));
const countOf = c => { const v = pref().n[c.id]; return Number.isInteger(v) ? v : c.n; };
const savePref = patch => {
  const next = {...pref(), ...patch};
  if (R.ui) R.ui.rand = next;
  post("/api/ui", {rand: next}).catch(() => { /* 只影響下次打開 */ });
};
const catName = id => allCats().find(c => c.id === id)?.name || "";
// 一組的提示詞：照分類的順序、用提示詞的寫法（底線換空白、括號跳脫）
const setTags = set => set.flatMap(r => r.tags.map(x => tagOut(x.name)));
const setText = set => setTags(set).join(", ");

// openAssetsTags：「編輯分類」開資源庫的標籤 → 分類（main.js 給）
export async function openRandom(ui, openAssetsTags = null) {
  R.ui = ui;
  R.onEdit = openAssetsTags;
  closePop();
  R.back = document.activeElement;
  R.el?.remove();
  R.el = h("div.assets.confirm.rndwrap", {role: "dialog", "aria-modal": "true", "aria-labelledby": "rndTitle"});
  R.el.addEventListener("click", e => { if (e.target === R.el) close(); });
  addEventListener("keydown", onKey, true);
  document.body.append(R.el);
  document.body.classList.add("viewing");
  const d = await get("/api/mytags").catch(() => ({ucats: []}));
  R.cats = d.ucats || [];
  R.bcats = (d.bcats || []).map(k => ({id: `b:${k}`, name: t("rnd.builtinName", {name: t(`tbase.cat.${k}`)}),
                                       short: t(`tbase.cat.${k}`), builtin: true, n: 1}));
  for (const id of [...R.locks.keys()]) if (!allCats().some(c => c.id === id)) R.locks.delete(id);
  draw();
}

function close() {
  if (!R.el) return;
  removeEventListener("keydown", onKey, true);
  R.el.remove();
  R.el = null;
  document.body.classList.remove("viewing");
  R.back?.focus?.();
}

// 資料夾視窗之類蓋在上面時，Esc 是關它的
function onKey(e) {
  if (e.key === "Escape" && document.body.lastElementChild === R.el) { e.preventDefault(); e.stopPropagation(); close(); }
}

function say(text, kind = "ok") {
  const m = R.el?.querySelector("#rndMsg");
  if (!m) return;
  m.textContent = text;
  m.dataset.kind = kind;
  clearTimeout(R.msgTimer);
  R.msgTimer = setTimeout(() => { m.textContent = ""; }, 5000);
}

function draw() {
  if (!R.el) return;
  const p = pref();
  const [hintBtn, hint] = info("rnd.howTo");
  const go = h("button.pill.primary", {type: "button", "data-i18n": "rnd.go", on: {click: roll}});
  const sets = h("input.tlfield.tlnum", {type: "number", min: "1", max: String(MAX_SETS), value: String(p.sets), "data-i18n-aria": "rnd.sets",
                                         on: {change: e => {
                                           const v = Math.max(1, Math.min(MAX_SETS, Math.round(Number(e.target.value)) || 1));
                                           e.target.value = v;
                                           savePref({sets: v});
                                         }}});
  // 內建分類從常用的前幾個抽（太後面的多半是冷門、看不懂的詞）
  const top = h("input.tlfield.tlnum", {type: "number", min: String(TOP[0]), max: String(TOP[1]), step: "50", value: String(p.top),
                                        "data-i18n-aria": "rnd.top", on: {change: e => {
                                          const v = Math.max(TOP[0], Math.min(TOP[1], Math.round(Number(e.target.value)) || 300));
                                          e.target.value = v;
                                          savePref({top: v});
                                        }}});
  R.el.replaceChildren(h("div.apanel.cfpanel.rndpanel", {},
    h("div.rhd", {}, h("h2.title", {id: "rndTitle", "data-i18n": "rnd.title"}), hintBtn, h("span.sp"),
      R.onEdit ? h("button.pill", {type: "button", "data-i18n": "rnd.edit", on: {click: () => { close(); R.onEdit(); }}}) : null,
      h("button.round", {type: "button", "data-i18n-aria": "view.close", "data-i18n-title": "view.close", on: {click: close}}, "✕")),
    hint,
    allCats().length ? h("div.rndbody", {},
      h("div.rndside", {},
        h("div.rndcats", {role: "list"}, ...[
          R.cats.length ? h("div.rndall", {},
            h("b.small", {"data-i18n": "rnd.mine"}), h("span.sp"),
            h("button.mini", {type: "button", "data-i18n": "rnd.all", on: {click: () => { savePref({off: []}); draw(); }}}),
            h("button.mini", {type: "button", "data-i18n": "rnd.none", on: {click: () => { savePref({off: R.cats.map(c => c.id)}); draw(); }}}))
            : h("p.dim.small", {"data-i18n": "rnd.noCats"}),
          ...R.cats.map(catRow),
          R.bcats.length ? h("div.rndall.rndbhead", {}, h("b.small", {"data-i18n": "rnd.builtin"})) : null,
          R.bcats.length ? h("label.rndsets", {"data-i18n-title": "rnd.topHint"}, h("span", {"data-i18n": "rnd.top"}), top) : null,
          ...R.bcats.map(catRow)].filter(Boolean)),
        h("label.tlcheck", {}, h("input", {type: "checkbox", checked: p.sfw !== false, on: {change: e => savePref({sfw: e.target.checked})}}),
          h("span", {"data-i18n": "rnd.sfw"})),
        h("label.rndsets", {}, h("span", {"data-i18n": "rnd.sets"}), sets),
        h("div.vacts", {}, go)),
      h("div.rndres", {id: "rndRes"}, ...results()))
      : h("p.hint", {"data-i18n": "rnd.noCats"}),
    h("p.msg.rndmsg", {id: "rndMsg", role: "status"})));
  translate(R.el);
  (allCats().length ? go : R.el.querySelector(".round"))?.focus();
}

function catRow(c) {
  const n = h("input.tlfield.tlnum", {type: "number", min: "0", max: String(MAX_PICK), value: String(countOf(c)), disabled: !isOn(c),
                                      "aria-label": t("rnd.count", {name: c.name}),
                                      on: {change: e => {
                                        const v = Math.max(0, Math.min(MAX_PICK, Math.round(Number(e.target.value)) || 0));
                                        e.target.value = v;
                                        savePref({n: {...pref().n, [c.id]: v}});
                                      }}});
  return h("div.rndcat", {role: "listitem", "data-off": isOn(c) ? null : "1"},
    h("label.tlcheck", {title: c.note || null}, h("input", {type: "checkbox", checked: isOn(c), on: {change: e => {
      // 自訂分類記沒勾的（預設都勾）、內建分類記勾了的（預設都不勾）
      const key = c.builtin ? "bon" : "off";
      const rest = pref()[key].filter(x => x !== c.id);
      const listed = c.builtin ? e.target.checked : !e.target.checked;
      savePref({[key]: listed ? [...rest, c.id] : rest});
      n.disabled = !e.target.checked;
      e.target.closest(".rndcat").toggleAttribute("data-off", !e.target.checked);
    }}}), h("span", {text: c.short || c.name}), c.builtin ? null : h("span.dim.small", {text: ` ${c.count}`})),
    n);
}

// 要抽的分類（勾了、數量大於 0）：照分類的順序
const wanted = () => allCats().filter(c => isOn(c) && countOf(c) > 0).map(c => ({id: c.id, n: countOf(c)}));

async function roll() {
  const cats = wanted();
  if (!cats.length) { say(t("rnd.pickSome"), "err"); return; }
  const keep = Object.fromEntries([...R.locks].filter(([id]) => cats.some(c => c.id === id)).map(([id, names]) => [id, names]));
  const d = await post("/api/mytags/random", {cats, sets: pref().sets, sfw: pref().sfw !== false, top: pref().top, keep})
    .catch(e => ({error: e.message}));
  if (d.error) { say(d.error, "err"); return; }
  R.sets = d.sets || [];
  drawResults();
}

// 只重抽一組裡的一個分類：同一組別的分類已經有的詞不要再抽到
async function reroll(si, id) {
  const set = R.sets[si];
  const c = allCats().find(x => x.id === id);
  if (!set || !c) return;
  const avoid = set.filter(r => r.id !== id).flatMap(r => r.tags.map(x => x.name));
  const d = await post("/api/mytags/random", {cats: [{id, n: countOf(c)}], sets: 1, sfw: pref().sfw !== false, top: pref().top, avoid})
    .catch(e => ({error: e.message}));
  if (d.error) { say(d.error, "err"); return; }
  const row = d.sets?.[0]?.[0];
  if (row) set.splice(set.findIndex(r => r.id === id), 1, row);
  drawResults();
}

function toggleLock(row) {
  if (R.locks.has(row.id)) R.locks.delete(row.id);
  else R.locks.set(row.id, row.tags.map(x => x.name));
  drawResults();
}

function drawResults() {
  const box = R.el?.querySelector("#rndRes");
  if (!box) return;
  box.replaceChildren(...results());
  translate(box);
}

function results() {
  if (!R.sets.length) return [h("p.dim.rndempty", {"data-i18n": "rnd.empty"})];
  const chips = pref().chips === true;
  return R.sets.map((set, si) => {
    const text = setText(set);
    return h("section.rndset", {},
      R.sets.length > 1 ? h("h3.rndsetno", {text: t("rnd.setNo", {n: si + 1})}) : null,
      ...set.map(row => {
        const locked = R.locks.has(row.id);
        return h("div.rndrow", {"data-locked": locked ? "1" : null},
          h("span.rndcatname", {text: catName(row.id)}),
          h("span.rndtags", {}, row.tags.length ? row.tags.map(x => h("span.rndtag", {title: x.zh || null},
            h("span", {text: label(x.name)}), x.zh ? h("small", {text: x.zh}) : null)) : h("span.dim.small", {"data-i18n": "rnd.noneLeft"})),
          h("button.mini", {type: "button", disabled: locked, "data-i18n-title": "rnd.reroll", "data-i18n-aria": "rnd.reroll",
                            on: {click: () => reroll(si, row.id)}}, "🎲"),
          h("button.mini.tog", {type: "button", "aria-pressed": String(locked), "data-i18n-title": "rnd.lock", "data-i18n-aria": "rnd.lock",
                                on: {click: () => toggleLock(row)}}, "🔒"));
      }),
      // 整段提示詞：文字，或用標籤顯示（看大圖的標籤模式同一套：中文翻譯、分類顏色，點一下複製那個標籤）
      chips && text ? chipView(text, copyable) : h("p.rndtext", {text: text || "—"}),
      h("div.vacts", {},
        h("button.pill", {type: "button", "data-i18n": "rnd.copy", on: {click: () => copy(text)}}),
        h("button.pill", {type: "button", "data-i18n": "rnd.append", on: {click: () => apply(set, false)}}),
        h("button.pill", {type: "button", "data-i18n": "rnd.replace", "data-i18n-title": "rnd.replaceHint", on: {click: () => apply(set, true)}}),
        h("span.sp"),
        h("button.mini.tog.rndchipbtn", {type: "button", "aria-pressed": String(chips), "data-i18n": "rnd.chips", "data-i18n-title": "rnd.chipsHint",
                                         on: {click: () => toggleChips(si)}})));
  });
}

// 「標籤」：每一組的整段提示詞一起換成標籤顯示（或換回文字），記在介面偏好，下次打開照舊；焦點留在按的那一顆
function toggleChips(si) {
  savePref({chips: pref().chips !== true});
  drawResults();
  R.el?.querySelectorAll(".rndchipbtn")[si]?.focus();
}

async function copy(text) {
  try {
    await navigator.clipboard.writeText(text);
  } catch {
    const ta = h("textarea", {value: text});
    document.body.append(ta);
    ta.select();
    document.execCommand("copy");
    ta.remove();
  }
  say(t("rnd.copied"));
}

// 加到後面：已經有的詞不重複加；取代：只換掉上次加進去、還在提示詞裡的那幾個，新的放在原本的位置，
// 找不到就加到後面（prompttext.swapTags）。只動正面提示詞。
// 記下這次加了哪些：加到後面時什麼都沒加（全都已經有了）就照舊記上一次的
function apply(set, replace) {
  const s = genSettings();
  if (!s) return;
  const tags = setTags(set);
  if (!tags.length) return;
  const r = swapTags(s.PROMPT || "", replace ? R.last : [], tags);
  setField("PROMPT", r.prompt);
  if (replace || r.added.length) R.last = r.added;
  say(!replace ? t("rnd.appended") : r.removed.length ? t("rnd.swapped", {n: r.removed.length}) : t("rnd.swapNone"));
}
