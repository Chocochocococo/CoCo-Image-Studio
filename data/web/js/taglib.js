// 資源庫的「標籤」分頁：你的標籤庫（使用者筆記 #1、#2；後端 server/usertags.py）。
// 六個檢視：
//   我的標籤    內建庫沒有的詞（角色名、LoRA 觸發詞、自創的詞），可以設分類（標籤模式的顏色）與中文
//   自訂分類    自己取名的分類（2026-11-13，使用者要求）：把標籤放進去（一次貼一串；內建庫的不用先收藏），
//               一個標籤可以在好幾個分類；生成台提示詞的「隨機」從這裡抽（randprompt.js）。第一次用時有一套起始分類
//   內建標籤庫  照分類瀏覽內建庫（2026-11-13，使用者要求），常用的在前；勾選好幾個一次放進自訂分類
//   組合        一串標籤存成一組，點一下整組加進提示詞（萬用字元是每次抽一個，這是整組一起用）
//   收藏      內建庫的標籤加星號：自動完成排前面
//   待確認    圖庫裡出現、內建庫沒有的詞，依出現張數排序；收下才算，略過的不再出現
// 跟其他分頁一樣：點卡片加進生成台正在編輯的那一邊（正面或負面），再點一次拿掉；右鍵只看詳細、編輯。
// assets.js 在「標籤」分頁時把工具列、牆、詳細欄交給這裡畫

import {get, post} from "./api.js";
import {h} from "./dom.js";
import {editingField, genSettings, setField} from "./generate.js";
import {lang, t, translate} from "./i18n.js";
import {searchLibrary} from "./library.js";
import {addTags, appendParts, dropTags, hasTag, parseChip, splitTags, tagOut} from "./prompttext.js";

const VIEWS = ["mine", "cats", "base", "group", "fav", "inbox"];
// 分類＝標籤模式的十種顏色（chips.js 的 CAT_GROUP），存的是內建庫的分類名
const CATS = [["subject", "subject"], ["hair", "hair"], ["eyes", "eyes"], ["body", "appearance"], ["wear", "clothing"],
              ["face", "expression"], ["pose", "pose"], ["scene", "scene"], ["meta", "meta"], ["who", "character"]];
const GROUP_OF = {subject: "subject", species: "subject", age: "subject", profession: "subject", hair: "hair", eyes: "eyes",
                  appearance: "body", clothing: "wear", accessory: "wear", expression: "face", mood: "face", pose: "pose",
                  action: "pose", scene: "scene", lighting: "scene", weather_time: "scene", composition: "scene", effect: "scene",
                  object: "scene", quality: "meta", meta: "meta", negative: "meta", artist: "who", character: "who",
                  copyright: "who", lore: "who", contributor: "who"};
const SORTS = ["name", "uses", "added"];

const Q = {view: "mine", q: "", cat: "", folder: "", sort: "name", sel: null, data: {tags: [], groups: [], ignored: 0},
           inbox: null, inboxSel: new Set(), sentences: false, showIgnored: false, ignoredList: [], arm: null,
           ucat: null, catItems: null, catMsg: "",
           // 內建標籤庫：分類、只看有中文的、排除 NSFW、載入的資料（cats、items、more、total、q）、勾選的、放進哪個分類、結果
           bcat: "subject", bzh: true, bsfw: true, bdata: null, bsel: new Set(), btarget: null, bmsg: "",
           // 左邊分類清單捲到哪（照檢視記：自訂分類、內建標籤庫各一個）
           listScroll: {}};
let redraw = () => {};

const low = s => String(s || "").toLowerCase();
const show = name => tagOut(name);                                  // 標籤庫的寫法 → 提示詞的寫法（括號要跳脫）
const label = name => show(name).replace(/\\([()])/g, "$1");          // 畫面上顯示的（不要跳脫的反斜線）
const side = () => editingField();
const prompt = () => genSettings()?.[side()] || "";
const catOf = it => it.cat || it.base_cat || "";
const zhOf = it => it.zh || it.base_zh || "";

export function bindTagTab(fn) { redraw = fn; }

export async function loadTagTab() {
  Q.data = await get("/api/mytags").catch(() => ({tags: [], groups: [], ignored: 0}));
  Q.inbox = null;
  if (Q.view === "inbox") await loadInbox();
  if (Q.view === "cats") await loadCat();
  if (Q.view === "base" && !Q.bdata) await loadBrowse();
  return Q.data;
}

// 別處（隨機視窗的「編輯分類」）要直接開到某個檢視
export function tagView(v) {
  if (VIEWS.includes(v)) { Q.view = v; Q.sel = null; Q.q = ""; }
}

async function loadInbox() {
  Q.inbox = await get("/api/mytags/candidates").catch(() => ({items: [], total: 0}));
  const names = new Set(Q.inbox.items.map(x => x.name));
  for (const n of [...Q.inboxSel]) if (!names.has(n)) Q.inboxSel.delete(n);
}

const tags = own => Q.data.tags.filter(x => own ? x.own : !x.own && x.fav);
const folders = () => [...new Set(Q.data.groups.map(g => g.folder).filter(Boolean))].sort((a, b) => a.localeCompare(b, lang()));

// ── 左邊：檢視、搜尋、篩選 ──
// box：左欄（分頁、新增、各分頁自己的工具）；head：資源庫頂端那一列（搜尋、分類、資料夾、排序；使用者 2026-11-29 從左欄移上去）
export function tagTools(box, head) {
  // 左欄整個重畫（點分類、勾篩選都會）時分類清單是新的元素：先記下捲到哪、畫完放回去，
  // 不然每點一個分類清單就跳回最上面（使用者回報 2026-11-13）
  const old = box.querySelector(".tlcats");
  if (old) Q.listScroll[old.dataset.view] = old.scrollTop;
  const count = {mine: tags(true).length, cats: ucats().length, group: Q.data.groups.length, fav: tags(false).length,
                 inbox: Q.inbox ? Q.inbox.total : null};
  const viewBtn = v => h("button.chip", {type: "button", "aria-pressed": String(Q.view === v), on: {click: () => switchView(v)}},
    h("span", {"data-i18n": `tlib.view.${v}`}), count[v] != null ? h("span.c", {text: ` ${count[v]}`}) : null);
  const search = h("input.find", {id: "assetSearch", type: "search", value: Q.q, "data-i18n-placeholder": "tlib.search",
                                  "data-i18n-aria": "tlib.search", autocomplete: "off", spellcheck: "false",
                                  on: {input: e => { Q.q = e.target.value; redraw("grid"); }}});
  const isTags = Q.view === "mine" || Q.view === "fav";
  head.replaceChildren(...[
    search,
    isTags ? h("label.asort", {}, h("span", {"data-i18n": "tlib.cat"}),
      h("select.chip", {"data-i18n-aria": "tlib.cat", on: {change: e => { Q.cat = e.target.value; redraw("grid"); }}},
        h("option", {value: "", text: t("tlib.catAll"), selected: !Q.cat}),
        CATS.map(([g]) => h("option", {value: g, text: t(`chip.cat.${g}`), selected: Q.cat === g})),
        h("option", {value: "-", text: t("tlib.catNone"), selected: Q.cat === "-"}))) : null,
    Q.view === "group" && folders().length ? h("label.asort", {}, h("span", {"data-i18n": "tlib.folder"}),
      h("select.chip", {"data-i18n-aria": "tlib.folder", on: {change: e => { Q.folder = e.target.value; redraw("grid"); }}},
        h("option", {value: "", text: t("tlib.folderAll"), selected: !Q.folder}),
        folders().map(f => h("option", {value: f, text: f, selected: Q.folder === f})))) : null,
    Q.view !== "inbox" && Q.view !== "cats" && Q.view !== "base" ? h("label.asort", {}, h("span", {"data-i18n": "lib.sort"}),
      h("select.chip", {"data-i18n-aria": "lib.sort", on: {change: e => { Q.sort = e.target.value; redraw("grid"); }}},
        SORTS.map(k => h("option", {value: k, text: t(`tlib.sort.${k}`), selected: Q.sort === k})))) : null,
  ].filter(Boolean));
  translate(head);
  box.replaceChildren(...[
    h("div.tlviews", {role: "group", "data-i18n-aria": "tlib.views"}, VIEWS.map(viewBtn)),
    Q.view !== "inbox" && Q.view !== "cats" && Q.view !== "base" ? h("button.pill", {type: "button", on: {click: () => { Q.sel = {new: Q.view === "group" ? "group" : "mine"}; redraw("sel"); }}},
      t(Q.view === "group" ? "tlib.newGroup" : "tlib.newTag")) : null,
    ...(Q.view === "cats" ? catTools() : []),
    ...(Q.view === "base" ? baseTools() : []),
    Q.view === "fav" ? h("p.dim.small", {"data-i18n": "tlib.favHow"}) : null,
    Q.view === "inbox" ? h("label.tlcheck", {}, h("input", {type: "checkbox", checked: Q.sentences,
      on: {change: e => { Q.sentences = e.target.checked; redraw("grid"); }}}), h("span", {"data-i18n": "tlib.sentences"})) : null,
    Q.view === "inbox" && Q.data.ignored ? h("label.tlcheck", {}, h("input", {type: "checkbox", checked: Q.showIgnored,
      on: {change: async e => { Q.showIgnored = e.target.checked; if (Q.showIgnored) Q.ignoredList = (await get("/api/mytags/ignored")).items || []; redraw("all"); }}}),
      h("span", {text: t("tlib.showIgnored", {n: Q.data.ignored})})) : null,
  ].filter(Boolean));
  translate(box);
  const list = box.querySelector(".tlcats");
  if (list) list.scrollTop = Q.listScroll[list.dataset.view] || 0;
}

async function switchView(v) {
  Q.view = v;
  Q.q = "";
  Q.sel = null;
  if (v === "inbox" && !Q.inbox) {
    redraw("tools");
    redraw("loading");
    await loadInbox();
  }
  if (v === "cats") await loadCat();
  if (v === "base" && !Q.bdata) await loadBrowse();
  redraw("all");
}

// ── 牆 ──
function sorted(list, nameOf) {
  const by = {
    name: (a, b) => nameOf(a).localeCompare(nameOf(b), lang()),
    uses: (a, b) => (b.uses || 0) - (a.uses || 0) || (b.used || 0) - (a.used || 0),
    added: (a, b) => (b.added || 0) - (a.added || 0),
  }[Q.sort];
  return [...list].sort((a, b) => (b.fav || 0) - (a.fav || 0) || by(a, b));
}

function visibleTags() {
  const q = low(Q.q).trim().replace(/ /g, "_");
  return sorted(tags(Q.view === "mine").filter(it =>
    (!q || low(it.name).includes(q) || low(zhOf(it)).includes(low(Q.q).trim()) || low(it.note).includes(low(Q.q).trim()))
    && (!Q.cat || (Q.cat === "-" ? !GROUP_OF[catOf(it)] : GROUP_OF[catOf(it)] === Q.cat))), it => it.name);
}

function visibleGroups() {
  const q = low(Q.q).trim();
  return sorted(Q.data.groups.filter(g => (!q || low(g.name).includes(q) || low(g.text).includes(q) || low(g.folder).includes(q))
    && (!Q.folder || g.folder === Q.folder)), g => g.name);
}

const tagOn = it => hasTag(prompt(), show(it.name));
const groupParts = g => splitTags(g.text);
const groupOn = g => { const p = prompt(); const parts = groupParts(g); return parts.length > 0 && parts.every(x => hasTag(p, x)); };

function tagCard(it) {
  const on = tagOn(it), sel = Q.sel?.tag === it.name;
  return h("div.tlcard", {role: "option", tabindex: "0", "aria-selected": String(on), "data-sel": sel ? "1" : null,
                         title: `${label(it.name)}${zhOf(it) ? `\n${zhOf(it)}` : ""}\n${t("tlib.how")}`,
                         on: {click: () => toggleTag(it), contextmenu: e => { e.preventDefault(); pick({tag: it.name}); },
                              keydown: e => keyed(e, () => toggleTag(it), () => pick({tag: it.name}))}},
    h("span.dot", {"data-c": GROUP_OF[catOf(it)] || null}),
    h("span.tlname", {text: label(it.name)}),
    zhOf(it) ? h("span.tlzh", {text: zhOf(it)}) : null,
    it.fav && it.own ? h("span.tlstar", {text: "★"}) : null);
}

function groupCard(g) {
  const on = groupOn(g), sel = Q.sel?.group === g.id;
  return h("div.acard.tlgroup", {role: "option", tabindex: "0", "aria-selected": String(on), "data-sel": sel ? "1" : null,
                                title: `${g.name}\n${t("tlib.howGroup")}`,
                                on: {click: () => toggleGroup(g), contextmenu: e => { e.preventDefault(); pick({group: g.id}); },
                                     keydown: e => keyed(e, () => toggleGroup(g), () => pick({group: g.id}))}},
    h("div.ainfo", {},
      h("b.aname", {text: `${g.fav ? "★ " : ""}${g.name}`}),
      g.folder ? h("span.tlfolder", {text: g.folder}) : null,
      h("span.tltext", {text: g.text})),
    on ? h("span.tape", {"data-i18n": "assets.inUse"}) : null);
}

function keyed(e, use, look) {
  if (e.key === "Enter" && e.shiftKey) { e.preventDefault(); look(); }
  else if (e.key === "Enter" || e.key === " ") { e.preventDefault(); use(); }
}

function pick(sel) {
  Q.sel = sel;
  Q.arm = null;
  redraw("sel");
}

export function tagGrid(grid) {
  if (Q.view === "inbox") { inboxGrid(grid); return; }
  if (Q.view === "cats") { catGrid(grid); return; }
  if (Q.view === "base") { baseGrid(grid); return; }
  const list = Q.view === "group" ? visibleGroups() : visibleTags();
  grid.classList.toggle("tlgrid", Q.view !== "group");
  grid.classList.remove("tlinbox");
  grid.replaceChildren(...list.map(Q.view === "group" ? groupCard : tagCard));
  // 搜尋時也找內建標籤庫（中文、英文都行）：你的標籤下面另一區，已經收藏或是你的標籤的不重複列
  let base = [];
  if ((Q.view === "mine" || Q.view === "fav") && Q.q.trim()) {
    loadBase();
    const have = new Set(Q.data.tags.filter(x => x.own || x.fav).map(x => x.name));
    base = BASE.q === Q.q.trim() ? BASE.items.filter(x => !have.has(x.name)) : [];
    if (base.length) grid.append(h("p.tlsec", {text: t("tlib.base", {n: base.length})}), ...base.map(baseCard));
  }
  if (!list.length && !base.length) grid.append(h("p.dim.aempty", {text: t(Q.q || Q.cat || Q.folder ? "assets.noMatch" : `tlib.empty.${Q.view}`)}));
  translate(grid);
}

// 內建標籤庫的搜尋結果（伺服器 /api/tags，跟提示詞的自動完成同一套：有中文字就用中文找）。打字停 0.2 秒才查
const BASE = {q: "", items: [], timer: null};

function loadBase() {
  const q = Q.q.trim();
  if (BASE.q === q) return;
  clearTimeout(BASE.timer);
  BASE.timer = setTimeout(async () => {
    const d = await get(`/api/tags?q=${encodeURIComponent(q)}&limit=40`).catch(() => ({items: []}));
    if (Q.q.trim() !== q) return;
    BASE.q = q;
    BASE.items = (d.items || []).filter(x => !x.mine);
    redraw("grid");
  }, 200);
}

// 跟你的標籤一樣：點一下加進提示詞、再點一次拿掉；☆ 加進收藏（自動完成排前面）
function baseCard(x) {
  const it = {name: x.name, zh: x.zh || "", cat: x.cat || ""};
  return h("div.tlcard", {role: "option", tabindex: "0", "aria-selected": String(tagOn(it)),
                         title: `${label(it.name)}${it.zh ? `\n${it.zh}` : ""}\n${t("tlib.how")}`,
                         on: {click: () => toggleTag(it), keydown: e => keyed(e, () => toggleTag(it), () => {})}},
    h("span.dot", {"data-c": GROUP_OF[it.cat] || null}),
    h("span.tlname", {text: label(it.name)}),
    it.zh ? h("span.tlzh", {text: it.zh}) : null,
    h("button.tlfav", {type: "button", text: "☆", title: t("tlib.baseFav"), "aria-label": t("tlib.baseFav"),
                       on: {click: async e => { e.stopPropagation(); await saveTag({name: it.name, fav: true}); redraw("all"); }}}));
}

function inboxGrid(grid) {
  grid.classList.add("tlgrid", "tlinbox");
  if (!Q.inbox) { grid.replaceChildren(h("p.dim", {text: t("wall.loading")})); return; }
  if (Q.showIgnored) {
    grid.replaceChildren(...Q.ignoredList.map(n => h("div.tlcard.tlignored", {title: t("tlib.unignoreHint"),
      role: "button", tabindex: "0", on: {click: () => unignore(n), keydown: e => keyed(e, () => unignore(n), () => {})}},
      h("span.tlname", {text: label(n)}), h("span.tlzh", {"data-i18n": "tlib.unignore"}))));
    if (!Q.ignoredList.length) grid.append(h("p.dim.aempty", {"data-i18n": "tlib.noIgnored"}));
    translate(grid);
    return;
  }
  const q = low(Q.q).trim().replace(/ /g, "_");
  const list = Q.inbox.items.filter(x => (Q.sentences || x.words < 5) && (!q || x.name.includes(q)));
  grid.replaceChildren(...list.map(x => {
    const on = Q.inboxSel.has(x.name);
    return h("label.tlcand", {"data-on": on ? "1" : null, title: t("tlib.inboxHow")},
      h("input", {type: "checkbox", checked: on, on: {change: e => {
        if (e.target.checked) Q.inboxSel.add(x.name); else Q.inboxSel.delete(x.name);
        e.target.closest(".tlcand").toggleAttribute("data-on", e.target.checked);
        redraw("sel");
      }}}),
      h("img", {src: `/api/thumb?id=${x.sample.id}&v=${encodeURIComponent(x.sample.v)}`, alt: "", loading: "lazy"}),
      h("span.tlname", {text: label(x.name)}),
      h("span.tlcount", {text: t("tlib.images", {n: x.images})}));
  }));
  if (!list.length) grid.append(h("p.dim.aempty", {text: t(Q.q ? "assets.noMatch" : "tlib.empty.inbox")}));
  translate(grid);
}

// ── 加進提示詞／拿掉 ──
function edit(fn) {
  const k = side();
  const before = prompt();
  const after = fn(before);
  if (after !== before) setField(k, after);
}

function toggleTag(it) {
  const name = show(it.name);
  if (tagOn(it)) edit(p => dropTags(p, [name], true).prompt);
  else {
    edit(p => addTags(p, [name]));
    post("/api/mytags/used", {names: [it.name]}).catch(() => {});
    it.uses = (it.uses || 0) + 1;
  }
  redraw("grid");
  if (Q.sel?.tag === it.name) redraw("sel");
}

function toggleGroup(g) {
  const parts = groupParts(g);
  if (groupOn(g)) {
    edit(p => dropTags(p, parts.map(x => (parseChip(x).kind === "tag" ? parseChip(x).text : x)), true).prompt);
  } else {
    edit(p => { const add = parts.filter(x => !hasTag(p, x)); return add.length ? appendParts(p, add) : p; });
    post("/api/mytags/used", {group: g.id}).catch(() => {});
    g.uses = (g.uses || 0) + 1;
  }
  redraw("grid");
  if (Q.sel?.group === g.id) redraw("sel");
}

// 組合照原本的寫法加（權重、LoRA 都留著）：addTags 會把權重當成不同的字，所以上面先篩掉已經有的，
// 再用 prompttext.appendParts 接上（最後一行有 # 註解時不會加進註解裡）

// ── 詳細欄 ──
export function tagDetail(box) {
  const s = Q.sel;
  let kids;
  if (Q.view === "inbox") kids = inboxDetail();
  else if (Q.view === "cats") kids = catDetail();
  else if (Q.view === "base") kids = baseDetail();
  else if (s?.new === "group" || s?.group != null) kids = groupDetail(s.group != null ? Q.data.groups.find(g => g.id === s.group) : null);
  else if (s?.new === "mine") kids = newTagDetail();
  else if (s?.tag) {
    const it = Q.data.tags.find(x => x.name === s.tag);
    kids = it ? tagEditor(it) : [h("p.dim", {"data-i18n": `tlib.hint.${Q.view}`})];
  } else kids = [h("p.dim", {"data-i18n": `tlib.hint.${Q.view}`})];
  box.replaceChildren(...kids.filter(Boolean));
  translate(box);
}

function catSelect(value, onChange) {
  const grp = GROUP_OF[value] || "";
  return h("select.chip", {"data-i18n-aria": "tlib.cat", on: {change: e => onChange(CATS.find(([g]) => g === e.target.value)?.[1] || "")}},
    h("option", {value: "", text: t("tlib.catNone"), selected: !grp}),
    CATS.map(([g]) => h("option", {value: g, text: t(`chip.cat.${g}`), selected: grp === g})));
}

async function saveTag(data) {
  const r = await post("/api/mytags/tag", data);
  if (r.error) return r;
  await loadTagTab();
  return r;
}

function deleteButton(label, sure, run) {
  return h("button.pill", {type: "button", "data-i18n": label, on: {click: async e => {
    const b = e.currentTarget;
    if (!Q.arm) {
      b.textContent = t(sure);
      b.classList.add("armed");
      Q.arm = setTimeout(() => { Q.arm = null; b.textContent = t(label); b.classList.remove("armed"); }, 4000);
      return;
    }
    clearTimeout(Q.arm);
    Q.arm = null;
    await run();
  }}});
}

function tagEditor(it) {
  const on = tagOn(it);
  const field = (key, value, area = false) => h(area ? "textarea.tlnote" : "input.tlfield", {
    type: area ? null : "text", value, "data-i18n-placeholder": `tlib.${key}Ph`, "data-i18n-aria": `tlib.${key}`,
    on: {change: async e => { await saveTag({name: it.name, [key]: e.target.value}); redraw("grid"); }}});
  return [
    h("div.tltitle", {}, h("span.dot", {"data-c": GROUP_OF[catOf(it)] || null}), h("b", {text: label(it.name)})),
    h("p.dim.small", {text: it.own ? t("tlib.isOwn") : t("tlib.isBase", {n: (it.posts || 0).toLocaleString(lang())})}),
    h("div.vacts", {},
      h("button.pill.primary", {type: "button", on: {click: () => toggleTag(it)}}, t(on ? "tlib.remove" : "tlib.add")),
      h("button.pill", {type: "button", "aria-pressed": String(!!it.fav), on: {click: async () => {
        const r = await saveTag({name: it.name, fav: !it.fav});
        if (r.removed) Q.sel = null;
        redraw("all");
      }}}, t(it.fav ? "tlib.unfav" : "tlib.fav")),
      h("button.pill", {type: "button", "data-i18n": "tlib.findImages", on: {click: () => searchLibrary(label(it.name))}})),
    h("label.tllbl", {}, h("span", {"data-i18n": "tlib.zh"}), field("zh", it.zh || "")),
    !it.own && it.base_zh ? h("p.dim.small", {text: t("tlib.baseZh", {zh: it.base_zh})}) : null,
    h("label.tllbl", {}, h("span", {"data-i18n": "tlib.cat"}),
      catSelect(catOf(it), async cat => { await saveTag({name: it.name, cat}); redraw("all"); })),
    ucats().length ? h("div.tllbl", {}, h("span", {"data-i18n": "tlib.inCats"}), memberBox(it.name)) : null,
    h("label.tllbl", {}, h("span", {"data-i18n": "tlib.note"}), field("note", it.note || "", true)),
    it.own ? deleteButton("tlib.delete", "tlib.deleteSure", async () => {
      await post("/api/mytags/tag/delete", {name: it.name});
      Q.sel = null;
      await loadTagTab();
      redraw("all");
    }) : null,
  ];
}

// 新增：打字時就比對內建庫（同名的變收藏、別名的指出正名）
function newTagDetail() {
  const name = h("input.tlfield", {type: "text", "data-i18n-placeholder": "tlib.namePh", "data-i18n-aria": "tlib.name",
                                  autocomplete: "off", spellcheck: "false"});
  const zh = h("input.tlfield", {type: "text", "data-i18n-placeholder": "tlib.zhPh", "data-i18n-aria": "tlib.zh"});
  let cat = "";
  const note = h("p.small.tlcheckmsg");
  const go = h("button.pill.primary", {type: "button", "data-i18n": "tlib.addTag", disabled: true});
  let timer = null, last = null;
  const check = async () => {
    const v = name.value.trim();
    if (!v) { note.textContent = ""; go.disabled = true; return; }
    const r = await get(`/api/mytags/check?name=${encodeURIComponent(v)}`).catch(() => null);
    if (!r || name.value.trim() !== v) return;
    last = r;
    go.disabled = r.mine;
    note.replaceChildren();
    if (r.mine) note.textContent = t("tlib.already");
    else if (r.alias) {
      note.append(t("tlib.isAlias", {name: label(r.base)}), " ",
        h("button.pill", {type: "button", text: t("tlib.favInstead", {name: label(r.base)}), on: {click: async () => {
          await saveTag({name: r.base, fav: true});
          Q.view = "fav";
          Q.sel = {tag: r.base};
          redraw("all");
        }}}));
      go.disabled = true;
    } else if (r.base) note.textContent = t("tlib.inBase");
    else note.textContent = t("tlib.newOk");
  };
  name.addEventListener("input", () => { clearTimeout(timer); timer = setTimeout(check, 250); });
  name.addEventListener("keydown", e => { if (e.key === "Enter" && !go.disabled) go.click(); });
  go.addEventListener("click", async () => {
    const r = await saveTag({name: name.value, zh: zh.value, cat, fav: last?.base ? true : undefined});
    if (r.error) { note.textContent = r.error === "alias" ? t("tlib.isAlias", {name: label(r.alias_of)}) : r.error; return; }
    if (!r.own) Q.view = "fav";
    Q.sel = {tag: r.name};
    redraw("all");
  });
  setTimeout(() => name.focus(), 0);
  return [
    h("h3.tltitle", {"data-i18n": "tlib.newTag"}),
    h("p.dim.small", {"data-i18n": "tlib.newHint"}),
    h("label.tllbl", {}, h("span", {"data-i18n": "tlib.name"}), name),
    note,
    h("label.tllbl", {}, h("span", {"data-i18n": "tlib.zh"}), zh),
    h("label.tllbl", {}, h("span", {"data-i18n": "tlib.cat"}), catSelect("", v => { cat = v; })),
    h("div.vacts", {}, go),
  ];
}

function groupDetail(g) {
  const name = h("input.tlfield", {type: "text", value: g?.name || "", "data-i18n-placeholder": "tlib.groupNamePh", "data-i18n-aria": "tlib.groupName"});
  const listId = "tlibFolders";
  const folder = h("input.tlfield", {type: "text", value: g?.folder || "", list: listId, "data-i18n-placeholder": "tlib.folderPh",
                                    "data-i18n-aria": "tlib.folder"});
  const text = h("textarea.tltextarea", {value: g?.text || "", "data-i18n-placeholder": "tlib.textPh", "data-i18n-aria": "tlib.text",
                                        spellcheck: "false"});
  const note = h("textarea.tlnote", {value: g?.note || "", "data-i18n-placeholder": "tlib.notePh", "data-i18n-aria": "tlib.note"});
  const msg = h("p.small.tlcheckmsg");
  const save = async () => {
    const r = await post("/api/mytags/group", {id: g?.id, name: name.value, folder: folder.value, text: text.value, note: note.value,
                                               fav: g?.fav || 0});
    if (r.error) { msg.textContent = r.error; return false; }
    await loadTagTab();
    Q.sel = {group: r.id};
    redraw("all");
    return true;
  };
  return [
    h("h3.tltitle", {text: g ? g.name : t("tlib.newGroup")}),
    g ? null : h("p.dim.small", {"data-i18n": "tlib.groupHint"}),
    g ? h("div.vacts", {},
      h("button.pill.primary", {type: "button", on: {click: () => toggleGroup(g)}}, t(groupOn(g) ? "tlib.remove" : "tlib.add")),
      h("button.pill", {type: "button", "aria-pressed": String(!!g.fav), on: {click: async () => {
        await post("/api/mytags/group", {...g, fav: !g.fav});
        await loadTagTab();
        redraw("all");
      }}}, t(g.fav ? "tlib.unfav" : "tlib.fav"))) : null,
    h("label.tllbl", {}, h("span", {"data-i18n": "tlib.groupName"}), name),
    h("label.tllbl", {}, h("span", {"data-i18n": "tlib.folder"}), folder),
    h("datalist", {id: listId}, folders().map(f => h("option", {value: f}))),
    h("label.tllbl", {}, h("span", {"data-i18n": "tlib.text"}), text),
    h("button.pill", {type: "button", "data-i18n": "tlib.fromPrompt", "data-i18n-title": "tlib.fromPromptHint",
                      on: {click: () => { text.value = prompt(); }}}),
    h("label.tllbl", {}, h("span", {"data-i18n": "tlib.note"}), note),
    msg,
    h("div.vacts", {},
      h("button.pill.primary", {type: "button", "data-i18n": g ? "tlib.save" : "tlib.addGroup", on: {click: save}}),
      g ? deleteButton("tlib.delete", "tlib.deleteSure", async () => {
        await post("/api/mytags/group/delete", {id: g.id});
        Q.sel = null;
        await loadTagTab();
        redraw("all");
      }) : null),
  ];
}

function inboxDetail() {
  if (Q.showIgnored) return [h("p.dim", {"data-i18n": "tlib.ignoredHint"})];
  const n = Q.inboxSel.size;
  let cat = "";
  const names = [...Q.inboxSel];
  const visible = () => (Q.inbox?.items || []).filter(x => (Q.sentences || x.words < 5)).map(x => x.name);
  const done = async () => { Q.inboxSel.clear(); await loadTagTab(); await loadInbox(); redraw("all"); };
  return [
    h("p.dim.small", {"data-i18n": "tlib.hint.inbox"}),
    Q.inbox ? h("p.small", {text: t("tlib.inboxTotal", {n: Q.inbox.total})}) : null,
    h("div.vacts", {},
      h("button.pill", {type: "button", "data-i18n": "tlib.selectShown", on: {click: () => { for (const x of visible()) Q.inboxSel.add(x); redraw("all"); }}}),
      n ? h("button.pill", {type: "button", "data-i18n": "tlib.selectNone", on: {click: () => { Q.inboxSel.clear(); redraw("all"); }}}) : null),
    h("p.small", {text: t("tlib.selected", {n})}),
    n ? h("label.tllbl", {}, h("span", {"data-i18n": "tlib.catForAll"}), catSelect("", v => { cat = v; })) : null,
    n ? h("div.vacts", {},
      h("button.pill.primary", {type: "button", "data-i18n": "tlib.accept", on: {click: async () => {
        await post("/api/mytags/accept", {names, cat});
        await done();
      }}}),
      h("button.pill", {type: "button", "data-i18n": "tlib.ignore", "data-i18n-title": "tlib.ignoreHint", on: {click: async () => {
        await post("/api/mytags/ignore", {names});
        await done();
      }}})) : null,
  ];
}

async function unignore(name) {
  await post("/api/mytags/ignore", {names: [name], undo: true});
  Q.ignoredList = Q.ignoredList.filter(n => n !== name);
  Q.data.ignored = Math.max(0, (Q.data.ignored || 1) - 1);
  Q.inbox = null;
  if (!Q.ignoredList.length) { Q.showIgnored = false; await loadInbox(); }
  redraw("all");
}

// ── 自訂分類（2026-11-13，使用者要求；server/usertags.py 的 cats、cat_items）──
// 左邊列分類（照順序，隨機抽出來的提示詞也照這個順序）；牆是選到的那個分類的標籤，點一下加進提示詞；
// 右邊是分類的設定（名稱、隨機時預設抽幾個、一次貼一串標籤進來、往前往後、刪除），或選到的標籤（也放進哪些分類）
const ucats = () => Q.data.ucats || [];
const curCat = () => ucats().find(c => c.id === Q.ucat) || null;

async function loadCat() {
  if (!ucats().some(c => c.id === Q.ucat)) Q.ucat = ucats()[0]?.id ?? null;
  const d = Q.ucat == null ? {items: []} : await get(`/api/mytags/cat?id=${Q.ucat}`).catch(() => ({items: []}));
  Q.catItems = d.items || [];
}

async function pickCat(id) {
  Q.ucat = id;
  Q.sel = null;
  Q.catMsg = "";
  await loadCat();
  redraw("all");
}

const catPost = body => post("/api/mytags/cat", body).catch(e => ({error: e.message}));

// 改了分類（名稱、裡面的標籤）：清單、張數、成員都重讀（在分類檢視時 loadTagTab 連目前分類的標籤一起讀）
async function reloadCats() {
  await loadTagTab();
  redraw("all");
}

function catTools() {
  const missing = Q.data.starter_missing || 0;
  return [
    h("div.tlcats", {role: "list", "data-view": "cats", "data-i18n-aria": "tlib.view.cats"}, ucats().map(c => h("button.chip", {
      type: "button", role: "listitem", "aria-pressed": String(c.id === Q.ucat), title: c.note || c.name, on: {click: () => pickCat(c.id)}},
      h("span", {text: c.name}), h("span.c", {text: ` ${c.count}`})))),
    h("button.pill", {type: "button", "data-i18n": "tlib.newCat", on: {click: () => { Q.sel = {newCat: true}; Q.catMsg = ""; redraw("sel"); }}}),
    missing ? h("button.pill", {type: "button", "data-i18n-title": "tlib.starterHint", text: t("tlib.starterBack", {n: missing}),
                                on: {click: async () => { await catPost({op: "starter"}); await reloadCats(); }}}) : null,
    h("p.dim.small", {"data-i18n": "tlib.catsHow"}),
  ].filter(Boolean);
}

function catGrid(grid) {
  grid.classList.add("tlgrid");
  grid.classList.remove("tlinbox");
  if (!ucats().length) { grid.replaceChildren(h("p.dim.aempty", {"data-i18n": "tlib.empty.cats"})); translate(grid); return; }
  const q = low(Q.q).trim();
  const list = (Q.catItems || []).filter(it => !q || low(it.name).includes(q.replace(/ /g, "_")) || low(it.zh).includes(q));
  grid.replaceChildren(...list.map(itemCard));
  if (!list.length) grid.append(h("p.dim.aempty", {text: t(Q.q ? "assets.noMatch" : "tlib.empty.catItems")}));
  translate(grid);
}

function itemCard(it) {
  const use = () => { toggleTag(it); if (Q.sel?.item === it.name) redraw("sel"); };
  return h("div.tlcard", {role: "option", tabindex: "0", "aria-selected": String(tagOn(it)), "data-sel": Q.sel?.item === it.name ? "1" : null,
                         title: `${label(it.name)}${it.zh ? `\n${it.zh}` : ""}\n${t("tlib.how")}`,
                         on: {click: use, contextmenu: e => { e.preventDefault(); pick({item: it.name}); },
                              keydown: e => keyed(e, use, () => pick({item: it.name}))}},
    h("span.dot", {"data-c": GROUP_OF[it.cat] || null}),
    h("span.tlname", {text: label(it.name)}),
    it.zh ? h("span.tlzh", {text: it.zh}) : null);
}

function catDetail() {
  if (Q.sel?.newCat) return newCatDetail();
  if (Q.sel?.item) {
    const it = (Q.catItems || []).find(x => x.name === Q.sel.item);
    if (it) return itemDetail(it);
  }
  const c = curCat();
  return c ? catEditor(c) : [h("p.dim", {"data-i18n": "tlib.hint.cats"})];
}

function newCatDetail() {
  const name = h("input.tlfield", {type: "text", "data-i18n-placeholder": "tlib.catNamePh", "data-i18n-aria": "tlib.catName"});
  const msg = h("p.small.tlcheckmsg");
  const go = async () => {
    const r = await catPost({op: "save", name: name.value});
    if (r.error) { msg.textContent = r.error; return; }
    Q.ucat = r.id;
    Q.sel = null;
    await reloadCats();
  };
  name.addEventListener("keydown", e => { if (e.key === "Enter") go(); });
  setTimeout(() => name.focus(), 0);
  return [
    h("h3.tltitle", {"data-i18n": "tlib.newCat"}),
    h("p.dim.small", {"data-i18n": "tlib.newCatHint"}),
    h("label.tllbl", {}, h("span", {"data-i18n": "tlib.catName"}), name),
    msg,
    h("div.vacts", {}, h("button.pill.primary", {type: "button", "data-i18n": "tlib.addCat", on: {click: go}})),
  ];
}

function catEditor(c) {
  const save = async patch => {
    const r = await catPost({op: "save", id: c.id, name: c.name, note: c.note, n: c.n, ...patch});
    Q.catMsg = r.error || "";
    await reloadCats();
  };
  const add = h("textarea.tltextarea", {"data-i18n-placeholder": "tlib.catAddPh", "data-i18n-aria": "tlib.catAdd", spellcheck: "false"});
  const addNow = async () => {
    const r = await catPost({op: "add", id: c.id, text: add.value});
    if (r.error) { Q.catMsg = r.error; redraw("sel"); return; }
    Q.catMsg = [t("tlib.catAdded", {n: r.added}), r.skipped ? t("tlib.catSkipped", {n: r.skipped}) : "",
                ...(r.renamed || []).map(([a, b]) => t("tlib.catRenamed", {from: label(a), to: label(b)}))].filter(Boolean).join(" · ");
    await reloadCats();
  };
  const move = step => async () => { await catPost({op: "move", id: c.id, step}); await reloadCats(); };
  return [
    h("h3.tltitle", {text: c.name}),
    h("p.dim.small", {text: t("tlib.catCount", {n: c.count})}),
    h("label.tllbl", {}, h("span", {"data-i18n": "tlib.catName"}),
      h("input.tlfield", {type: "text", value: c.name, "data-i18n-aria": "tlib.catName", on: {change: e => save({name: e.target.value})}})),
    h("label.tllbl", {}, h("span", {"data-i18n": "tlib.catN"}),
      h("input.tlfield.tlnum", {type: "number", min: "0", max: "20", value: String(c.n), "data-i18n-aria": "tlib.catN",
                                on: {change: e => save({n: Number(e.target.value)})}})),
    h("label.tllbl", {}, h("span", {"data-i18n": "tlib.catAdd"}), add),
    h("div.vacts", {},
      h("button.pill.primary", {type: "button", "data-i18n": "tlib.catAddBtn", on: {click: addNow}}),
      h("button.pill", {type: "button", "data-i18n": "tlib.fromPrompt", "data-i18n-title": "tlib.fromPromptHint",
                        on: {click: () => { add.value = prompt(); add.focus(); }}}),
      // 到內建標籤庫勾選，回來放進這個分類（那邊的「放進自訂分類」預設選這個）
      h("button.pill", {type: "button", "data-i18n": "tlib.fromBase", on: {click: () => { Q.btarget = c.id; switchView("base"); }}})),
    Q.catMsg ? h("p.small.tlcheckmsg", {text: Q.catMsg}) : null,
    h("label.tllbl", {}, h("span", {"data-i18n": "tlib.note"}),
      h("textarea.tlnote", {value: c.note || "", "data-i18n-placeholder": "tlib.notePh", "data-i18n-aria": "tlib.note",
                            on: {change: e => save({note: e.target.value})}})),
    h("div.vacts", {},
      h("button.pill", {type: "button", "data-i18n": "tlib.catUp", on: {click: move(-1)}}),
      h("button.pill", {type: "button", "data-i18n": "tlib.catDown", on: {click: move(1)}}),
      deleteButton("tlib.catDelete", "tlib.deleteSure", async () => {
        await catPost({op: "delete", id: c.id});
        Q.ucat = null;
        Q.sel = null;
        await reloadCats();
      })),
  ];
}

function itemDetail(it) {
  const on = tagOn(it);
  return [
    h("div.tltitle", {}, h("span.dot", {"data-c": GROUP_OF[it.cat] || null}), h("b", {text: label(it.name)})),
    it.zh ? h("p.dim.small", {text: it.zh}) : null,
    h("div.vacts", {},
      h("button.pill.primary", {type: "button", on: {click: () => { toggleTag(it); redraw("sel"); }}}, t(on ? "tlib.remove" : "tlib.add")),
      h("button.pill", {type: "button", "data-i18n": "tlib.catRemove", on: {click: async () => {
        await catPost({op: "remove", id: Q.ucat, names: [it.name]});
        Q.sel = null;
        await reloadCats();
      }}}),
      h("button.pill", {type: "button", "data-i18n": "tlib.findImages", on: {click: () => searchLibrary(label(it.name))}})),
    h("div.tllbl", {}, h("span", {"data-i18n": "tlib.inCats"}), memberBox(it.name)),
  ].filter(Boolean);
}

// ── 內建標籤庫（2026-11-13，使用者要求；server/prompts.tag_browse）──
// 照分類瀏覽 22 萬個內建標籤（分類與中文照 zh_TW.tsv 修正過的，跟標籤模式一樣），使用次數多的在前，一次 120 個、「載入更多」。
// 左上角的方框勾選（換分類也留著），右邊一次放進自訂分類；點卡片照樣加進提示詞，右鍵看詳細
const BROWSE_PAGE = 120;
let browseTimer = 0;

async function loadBrowse(more = false) {
  const off = more ? (Q.bdata?.items.length || 0) : 0;
  const q = Q.q.trim();
  const qs = new URLSearchParams({cat: Q.bcat, q, offset: String(off), limit: String(BROWSE_PAGE), zh: Q.bzh ? "1" : "0", sfw: Q.bsfw ? "1" : "0"});
  const d = await get(`/api/tags/browse?${qs}`).catch(() => null);
  if (!d || d.error) return;
  Q.bdata = more && Q.bdata ? {...d, items: [...Q.bdata.items, ...d.items], q} : {...d, q};
}

const reBrowse = async () => { await loadBrowse(); redraw("all"); };

function baseTools() {
  const flag = (key, label) => h("label.tlcheck", {}, h("input", {type: "checkbox", checked: Q[key], on: {change: e => { Q[key] = e.target.checked; reBrowse(); }}}),
    h("span", {"data-i18n": label}));
  return [
    flag("bzh", "tbase.zhOnly"),
    flag("bsfw", "tbase.sfw"),
    h("div.tlcats", {role: "list", "data-view": "base", "data-i18n-aria": "tlib.view.base"}, (Q.bdata?.cats || []).map(c => h("button.chip", {
      type: "button", role: "listitem", "aria-pressed": String(c.cat === Q.bcat), on: {click: () => { Q.bcat = c.cat; Q.sel = null; Q.bmsg = ""; reBrowse(); }}},
      h("span", {text: t(`tbase.cat.${c.cat}`)}), h("span.c", {text: ` ${c.n.toLocaleString(lang())}`})))),
    h("p.dim.small", {"data-i18n": "tbase.how"}),
  ];
}

function baseGrid(grid) {
  grid.classList.add("tlgrid");
  grid.classList.remove("tlinbox");
  // 搜尋框打字：停 0.25 秒再去問伺服器（在這個分類裡找）
  if (Q.bdata && Q.bdata.q !== Q.q.trim()) {
    clearTimeout(browseTimer);
    browseTimer = setTimeout(async () => { await loadBrowse(); redraw("grid"); }, 250);
  }
  if (!Q.bdata) { grid.replaceChildren(h("p.dim", {text: t("wall.loading")})); return; }
  const d = Q.bdata;
  grid.replaceChildren(
    h("p.tlsec", {text: d.total != null ? t("tbase.count", {n: d.total}) : ""}),
    ...d.items.map(baseItemCard));
  if (!d.items.length) grid.append(h("p.dim.aempty", {"data-i18n": "assets.noMatch"}));
  if (d.more) grid.append(h("button.pill.tlmore", {type: "button", "data-i18n": "tbase.more",
                                                   on: {click: async () => { await loadBrowse(true); redraw("grid"); }}}));
  translate(grid);
}

function baseItemCard(it) {
  const use = () => { toggleTag(it); if (Q.sel?.base === it.name) redraw("sel"); };
  const picked = Q.bsel.has(it.name);
  return h("div.tlcard.tlbase", {role: "option", tabindex: "0", "aria-selected": String(tagOn(it)), "data-sel": Q.sel?.base === it.name ? "1" : null,
                                 "data-picked": picked ? "1" : null,
                                 title: `${label(it.name)}${it.zh ? `\n${it.zh}` : ""}\n${t("tlib.how")}`,
                                 on: {click: use, contextmenu: e => { e.preventDefault(); Q.sel = {base: it.name, it}; Q.arm = null; redraw("sel"); },
                                      keydown: e => keyed(e, use, () => { Q.sel = {base: it.name, it}; redraw("sel"); })}},
    h("input.tlpick", {type: "checkbox", checked: picked, "aria-label": t("tbase.pick", {name: label(it.name)}),
                       on: {click: e => e.stopPropagation(), change: e => {
                         if (e.target.checked) Q.bsel.add(it.name); else Q.bsel.delete(it.name);
                         e.target.closest(".tlcard").toggleAttribute("data-picked", e.target.checked);
                         redraw("detail");
                       }}}),
    h("span.dot", {"data-c": GROUP_OF[it.cat] || null}),
    h("span.tlname", {text: label(it.name)}),
    it.zh ? h("span.tlzh", {text: it.zh}) : null);
}

function baseDetail() {
  if (Q.bsel.size) return pickedDetail();
  if (Q.sel?.base) return baseTagDetail(Q.sel.it);
  return [h("p.dim", {"data-i18n": "tbase.hint"}), Q.bmsg ? h("p.small.tlcheckmsg", {text: Q.bmsg}) : null].filter(Boolean);
}

// 勾了好幾個：一次放進一個自訂分類（預設是從自訂分類按「從內建標籤庫挑」過來的那個）
function pickedDetail() {
  const n = Q.bsel.size;
  if (!ucats().length) return [h("p.small", {text: t("tlib.selected", {n})}), h("p.dim.small", {"data-i18n": "tbase.noCats"})];
  const target = ucats().some(c => c.id === Q.btarget) ? Q.btarget : ucats()[0].id;
  const pickCat = h("select.chip", {"data-i18n-aria": "tbase.toCat", on: {change: e => { Q.btarget = Number(e.target.value); }}},
    ucats().map(c => h("option", {value: String(c.id), text: `${c.name}（${c.count}）`, selected: c.id === target})));
  return [
    h("p.small", {text: t("tlib.selected", {n})}),
    h("p.dim.small", {text: [...Q.bsel].slice(0, 30).map(label).join(", ") + (n > 30 ? " …" : "")}),
    h("label.tllbl", {}, h("span", {"data-i18n": "tbase.toCat"}), pickCat),
    h("div.vacts", {},
      h("button.pill.primary", {type: "button", "data-i18n": "tlib.catAddBtn", on: {click: async () => {
        const id = Number(pickCat.value);
        const r = await catPost({op: "add", id, names: [...Q.bsel]});
        if (r.error) { Q.bmsg = r.error; redraw("sel"); return; }
        Q.btarget = id;
        Q.bmsg = [t("tbase.added", {n: r.added, name: ucats().find(c => c.id === id)?.name || ""}),
                  r.skipped ? t("tlib.catSkipped", {n: r.skipped}) : ""].filter(Boolean).join(" · ");
        Q.bsel.clear();
        await loadTagTab();
        redraw("all");
      }}}),
      h("button.pill", {type: "button", "data-i18n": "tlib.selectNone", on: {click: () => { Q.bsel.clear(); redraw("all"); }}})),
  ];
}

function baseTagDetail(it) {
  const mine = Q.data.tags.find(x => x.name === it.name);
  return [
    h("div.tltitle", {}, h("span.dot", {"data-c": GROUP_OF[it.cat] || null}), h("b", {text: label(it.name)})),
    it.zh ? h("p.dim.small", {text: it.zh}) : null,
    h("p.dim.small", {text: t("tlib.isBase", {n: (it.posts || 0).toLocaleString(lang())})}),
    h("div.vacts", {},
      h("button.pill.primary", {type: "button", on: {click: () => { toggleTag(it); redraw("sel"); }}}, t(tagOn(it) ? "tlib.remove" : "tlib.add")),
      h("button.pill", {type: "button", "aria-pressed": String(!!mine?.fav), on: {click: async () => {
        await saveTag({name: it.name, fav: !mine?.fav});
        redraw("all");
      }}}, t(mine?.fav ? "tlib.unfav" : "tlib.fav")),
      h("button.pill", {type: "button", "data-i18n": "tlib.findImages", on: {click: () => searchLibrary(label(it.name))}})),
    ucats().length ? h("div.tllbl", {}, h("span", {"data-i18n": "tlib.inCats"}), memberBox(it.name)) : null,
  ].filter(Boolean);
}

// 這個標籤放在哪些分類（勾了就放進去、取消就拿出來）：分類裡跟「我的標籤」「收藏」的詳細欄都有
function memberBox(name) {
  const have = new Set(Q.data.member?.[name] || []);
  return h("div.tlmember", {}, ucats().map(c => h("label.tlcheck", {},
    h("input", {type: "checkbox", checked: have.has(c.id), on: {change: async e => {
      await catPost(e.target.checked ? {op: "add", id: c.id, names: [name]} : {op: "remove", id: c.id, names: [name]});
      await reloadCats();
    }}}),
    h("span", {text: c.name}))));
}
