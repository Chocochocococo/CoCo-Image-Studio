// 資源庫：模型、LoRA、VAE、文字編碼器、Embeddings。從生成台的資源格打開。
//
// 左邊是標題、分頁、搜尋與篩選（使用者筆記 #4：放上面太佔高度），中間是卡片牆，右邊是詳細欄。
// 點一張卡就是「用這個」：模型、VAE、編碼器直接換；LoRA 加進提示詞（再點一次拿掉），
// 卡片上可以直接調權重。提示詞是 LoRA 唯一的真相，這裡只是改那串文字。
// 右鍵（或 Shift+Enter）只選起來看詳細、不套用；正在用的另外排成牆上方的一列小圖，
// 牆本身的順序不跟著變（筆記 #3：以前用了就跳到第一格，要改資料得先找回來）。
// 右邊的詳細欄：大圖（可以換封面，筆記 #9）、觸發詞（點了加進提示詞）、個人備註、收藏、在圖庫看用過的圖；
// 模型另外有「品質標籤與預設負面」（生成時自動加上，見 server/presets.py）。
// Embeddings 跟 A1111 一樣是寫名字：點卡片加進生成台正在編輯的那一邊（正面或負面），再點一次拿掉。
// 放錯分頁的檔案可以在詳細欄改分類（server/resources.py 的 RES_KIND）。
// Recipe（recipelib.js）與標籤（taglib.js，你的標籤庫）不是檔案，工具列、牆、詳細欄都交給它們畫。
// 多視窗（sync.js）：⧉ 把資源庫開成獨立視窗（網址 #assets-種類，整頁模式），放在另一個螢幕常駐；
// 在那裡點卡片一樣改生成台的設定（經 generate.js 存檔、廣播給主視窗）。

import {get, post} from "./api.js";
import {$, h, stem} from "./dom.js";
import {editingField, genSettings, refreshPreset, reloadSettings, setField, setPromptText} from "./generate.js";
import {lang, t, translate} from "./i18n.js";
import {showInLibrary} from "./library.js";
import {ARCH_LABEL, addEmb, addLora, addTrigger, fmtWeight, hasEmb, hasLora, hasTrigger, loraTags, removeEmb, removeLora,
        setLoraWeight} from "./options.js";
import {closePop, openPop} from "./pop.js";
import {multiEnabled, on, openWindow, send} from "./sync.js";
import {info} from "./hint.js";
import {R as RCP} from "./recipes.js";
import {bindRecipeTab, loadRecipeTab, markRecipeSel, recipeDetail, recipeGrid, recipeInUse, recipeTools} from "./recipelib.js";
import {bindTagTab, loadTagTab, tagDetail, tagGrid, tagTools} from "./taglib.js";
import {keyedDelay} from "./inflight.js";
import {dirTree, indexTree} from "./dirtree.js";

const KINDS = ["model", "lora", "vae", "te", "embedding"];
const TABS = [...KINDS, "recipe", "tags"];
const isRecipe = () => A.kind === "recipe";
const isTags = () => A.kind === "tags";
const SIDES = ["PROMPT", "NEGATIVE"];
const SORTS = ["name", "recent", "uses", "size"];
// 架構代碼 → 顯示名稱。sd＝SD 系列通用（VAE、CLIP），qwenimage＝Anima 與 Krea 2 共用的 VAE，
// flux2＝FLUX.2 klein 4B、9B 與 MOSS-Image 共用的 VAE，flux1＝FLUX.1 的 LoRA（dev、schnell 共用），clipl＝CLIP-L（SD 系列與 FLUX.1），
// t5＝T5-XXL（FLUX.1 的文字編碼器），partial＝CoCo 還不能載入的單檔
const ARCH_NAME = {...ARCH_LABEL, sd: "SD", qwenimage: "Qwen Image", flux2: "FLUX.2", flux1: "FLUX.1", clipl: "CLIP-L", t5: "T5",
                   other: "other", partial: "partial"};
const FLUX1 = ["flux1", "flux1s", "kontext"];

// folders：資料夾篩選（樹，連子資料夾；選好幾個是任一個）；tags：自訂標籤篩選（tagMode：all 全部都要有、any 任一個）；
// allTags：各分頁共用的自訂標籤（/api/assets 的 allTags，加標籤時的自動完成）。docs/ASSETS_PLAN.md，使用者 2026-11-28
const A = {el: null, page: false, ui: null, kind: "model", data: {}, q: "", onlyOk: true, fav: false, folders: [], sort: "name",
           tags: [], tagMode: "all", allTags: [], openDirs: new Set(), idle: "", view: "", dupeSel: new Set(), dupeMsg: "",
           civitaiKey: false, cvJob: null, cvTimer: 0, cvArmed: 0, cvMsg: "", cvMsgKind: "",
           sel: null, back: null, presets: null};
// 到 Civitai 查詢（ASSETS_PLAN 的 F2，server/civitai.py）：Civitai 上有的種類（文字編碼器不算）
const CV_KINDS = ["model", "lora", "vae", "embedding"];
// 使用情況的篩選（ASSETS_PLAN 的 E）：超過幾天沒用（沒用過的也算）、從沒用過。最後一次用＝在 CoCo 點過（last）與用過它的最新一張圖（lastImg）取比較晚的
const IDLE = ["", "d30", "d90", "d180", "never"];
// 筆記與品質標籤：停 0.6 秒沒再打字才存，每個資源各排各的、分類與名稱在打字的當下就記住
// （以前共用一個計時器、送出時才讀目前的分類：改了模型的筆記馬上切到 LoRA，會存成同名 LoRA 的筆記；改另一個會取消前一個）
const later = keyedDelay(600);

const low = s => String(s || "").toLowerCase();
const samePath = (a, b) => !!a && !!b && low(a).replace(/\//g, "\\") === low(b).replace(/\//g, "\\");
const archNow = () => genSettings()?.MODEL_ARCH || "";

// 跟 server/assets.py 的 compatible() 同一條規則
function compatible(kind, a) {
  const m = archNow();
  if (!a || !m || kind === "model") return true;
  if (a === "sd" || a === "clipl") return m === "sdxl" || m === "sd15";
  if (a === "flux1" || a === "t5") return FLUX1.includes(m);          // FLUX.1 的 LoRA 大多 dev、schnell 都能套
  if (a === "qwenimage") return m === "anima" || m === "krea2";
  if (a === "flux2") return m === "klein4" || m === "klein9" || m === "moss";      // FLUX.2 的 VAE：klein 與 MOSS-Image 共用
  if (a === "zimage" && kind === "te") return m === "zimage" || m === "klein4";   // Qwen3-4B 兩個共用
  if (a === "zimage" && kind === "vae") return m === "zimage" || FLUX1.includes(m);  // ae.safetensors：Z-Image 與 FLUX.1 共用
  return a === m;
}

// ── 開關 ──
export function initAssets(ui) {
  A.ui = ui;
}

export async function openAssets(kind = "model") {
  closePop();
  A.back = document.activeElement;
  if (!A.el) build();
  A.el.hidden = false;
  document.body.classList.add("viewing");
  A.data = {};
  await switchKind(TABS.includes(kind) ? kind : "model", true);
  $("assetSearch")?.focus();
}

export function closeAssets() {
  later.flush();                       // 排著還沒存的筆記先送（獨立視窗馬上就關了，送的時候用 keepalive）
  if (A.page) { window.close(); return; }
  if (!A.el || A.el.hidden) return;
  A.el.hidden = true;
  document.body.classList.remove("viewing");
  A.back?.focus?.();
}

const isOpen = () => !!A.el && !A.el.hidden;

// ── 獨立視窗（整頁模式）──
// 每 2 秒說一次「我還開著」，主視窗點資源格時就叫這裡換分頁，不再開彈出視窗
export async function assetsPage(kind = "model") {
  A.page = true;
  build();
  document.title = `${t("assets.title")} · ${t("app.title")}`;
  const here = () => send("assets:here");
  here();
  setInterval(here, 2000);
  on("assets:ping", here);
  on("assets:show", ({kind: k}) => { if (TABS.includes(k) && k !== A.kind) switchKind(k); });
  addEventListener("pagehide", () => { later.flush(); send("assets:bye"); });
  await switchKind(TABS.includes(kind) ? kind : "model", true);
}

// 別的視窗改了設定：reload＝伺服器上的設定變了（模型、資料夾…），清單重抓；其他只重畫使用中的標記
export async function refreshAssets(why) {
  if (!isOpen()) return;
  if (why === "reload") {
    const keep = A.sel?.path;
    A.data = {};
    await switchKind(A.kind, true);
    const it = keep && (A.data[A.kind] || []).find(x => x.path === keep);
    if (it) select(it);
  } else {
    drawTools();
    drawAll();
  }
}

function popOut() {
  openWindow(`/#assets-${A.kind}`, "coco-assets");
  closeAssets();
}

function build() {
  A.el = h(A.page ? "div.assets.apage" : "div.assets",
           A.page ? {} : {role: "dialog", "aria-modal": "true", "aria-labelledby": "assetTitle", hidden: true},
    h("div.apanel.alib", {},
      // 頂端一列：標題、使用中（標籤分頁換成搜尋與篩選）、開到新視窗與關閉，三個高度對齊；下面才是三欄（使用者要求 2026-11-29）
      h("div.ahead", {},
        h("h2.title", {id: "assetTitle", "data-i18n": "assets.title"}),
        h("div.ainuse", {id: "assetInUse"}),
        h("div.acorner", {},
          !A.page && multiEnabled(A.ui?.multiwin)
            ? h("button.round", {type: "button", "data-i18n-aria": "assets.popout", "data-i18n-title": "assets.popout",
                                 on: {click: popOut}}, "⧉") : null,
          h("button.round", {type: "button", "data-i18n-aria": "view.close", "data-i18n-title": "view.close",
                             on: {click: closeAssets}}, "✕"))),
      h("aside.aside", {},
        h("div.atabs", {role: "tablist", "aria-orientation": "vertical", id: "assetTabs"}),
        h("div.atools", {id: "assetTools"})),
      h("div.amain", {},
        h("div.agrid", {id: "assetGrid", role: "listbox", "data-i18n-aria": "assets.title"})),
      h("aside.adetail", {id: "assetDetail"})));
  if (!A.page) A.el.addEventListener("click", e => { if (e.target === A.el) closeAssets(); });
  if (A.page) $("app").replaceChildren(A.el); else document.body.append(A.el);
  translate(A.el);
}

// 多視窗的開關改了：⧉ 要跟著出現或消失（下次打開時重建）
export function resetAssetsFrame() {
  if (A.page || !A.el || isOpen()) return;
  A.el.remove();
  A.el = null;
}

async function switchKind(kind, refresh = false) {
  A.kind = kind;
  $("assetGrid")?.classList.remove("tlgrid", "tlinbox");          // 標籤分頁的小卡片排法
  A.folders = [];
  A.tags = [];
  A.view = "";
  A.dupeMsg = "";
  A.cvArmed = 0;
  A.sel = null;
  if (kind === "recipe") {
    bindRecipeTab(what => {
      if (!isRecipe()) return;
      if (what === "grid") recipeGrid($("assetGrid"));
      else if (what === "sel") { markRecipeSel(); recipeDetail($("assetDetail")); }
      else { drawTabs(); recipeInUse($("assetInUse")); recipeGrid($("assetGrid")); recipeDetail($("assetDetail")); }
    });
    A.data.recipe = await loadRecipeTab();
    drawTabs();
    drawTools();
    drawAll();
    return;
  }
  if (kind === "tags") {
    bindTagTab(what => {
      if (!isTags()) return;
      if (what === "grid") tagGrid($("assetGrid"));
      else if (what === "sel") { tagGrid($("assetGrid")); tagDetail($("assetDetail")); }
      else if (what === "detail") tagDetail($("assetDetail"));     // 只換右邊（內建標籤庫勾方框：牆不用重畫）
      else if (what === "tools") tagTools($("assetTools"), $("assetInUse"));
      else if (what === "loading") $("assetGrid").replaceChildren(h("p.dim", {text: t("wall.loading")}));
      else { drawTabs(); tagTools($("assetTools"), $("assetInUse")); tagGrid($("assetGrid")); tagDetail($("assetDetail")); }
    });
    drawTabs();
    $("assetGrid").replaceChildren(h("p.dim", {text: t("wall.loading")}));
    const d = await loadTagTab();
    A.data.tags = [...d.tags, ...d.groups];
    drawTabs();
    drawTools();
    drawAll();
    return;
  }
  if (refresh || !A.data[kind]) {
    drawTabs();
    $("assetGrid").replaceChildren(h("p.dim", {text: t("wall.loading")}));
    try {
      const d = await get(`/api/assets?kind=${kind}`);
      if (d.error) throw new Error(d.error);
      A.data[kind] = d.items;
      A.allTags = d.allTags || A.allTags;
      A.civitaiKey = !!d.civitaiKey;
    } catch (e) {
      $("assetGrid").replaceChildren(h("p.dim", {text: t("assets.err", {msg: e.message || e})}));
      return;
    }
  }
  A.sel = (active()[0] && A.data[kind].find(it => isActive(it))) || null;
  drawTabs();
  drawTools();
  drawAll();
  // 另一個視窗（或關掉前）開始的「從 Civitai 查詢沒有資料的」還在跑：接著顯示進度
  if (CV_KINDS.includes(kind) && !A.cvTimer) {
    get("/api/assets/civitai/status").then(d => { if (d?.running) { A.cvJob = d; drawTools(); cvPoll(); } }).catch(() => {});
  }
}

function drawAll() {
  if (isTags()) {
    tagGrid($("assetGrid"));
    tagDetail($("assetDetail"));
    return;
  }
  if (isRecipe()) {
    recipeInUse($("assetInUse"));
    recipeGrid($("assetGrid"));
    recipeDetail($("assetDetail"));
    return;
  }
  drawInUse();
  drawGrid();
  drawDetail();
}

// ── 目前在用的 ──
function active() {
  const s = genSettings() || {}, a = archNow();
  if (A.kind === "model") return [s.MODEL].filter(Boolean);
  if (A.kind === "lora") return loraTags(s.PROMPT).map(x => x.name);
  if (A.kind === "embedding") return (A.data.embedding || []).filter(isActive).map(it => it.name);
  const key = A.kind === "vae" ? "VAE_OVERRIDE" : "TE_OVERRIDE";
  return [(s[key] || {})[a]].filter(Boolean);
}

// Embedding 寫在正面或負面的哪一邊（都沒有是空陣列）。檔名或觸發詞寫的都算（跟 server/assets.embedding_words 一樣）
const embWords = it => [it.name, ...(it.triggers || [])].map(w => String(w).trim()).filter(Boolean);
const embIn = (text, it) => embWords(it).some(w => hasEmb(text, w));
const embOut = (text, it) => embWords(it).reduce((p, w) => removeEmb(p, w), text);

function embSides(it) {
  const s = genSettings() || {};
  return SIDES.filter(k => embIn(s[k], it));
}

function isActive(it) {
  if (A.kind === "lora") return hasLora(genSettings()?.PROMPT, it.name);
  if (A.kind === "embedding") return embSides(it).length > 0;
  return active().some(p => samePath(p, it.path));
}

function loraWeight(it) {
  const tag = loraTags(genSettings()?.PROMPT).find(x => low(x.name) === low(it.name));
  return tag ? tag.weight : 1;
}

// ── 上方：分頁與工具列 ──
function drawTabs() {
  const tabs = $("assetTabs");
  tabs.replaceChildren(...TABS.map(k => h("button", {
    type: "button", role: "tab", "aria-selected": String(k === A.kind), "aria-pressed": String(k === A.kind),
    on: {click: () => switchKind(k)}},
    h("span", {text: t(`assets.kind.${k}`)}),
    (k === "recipe" ? RCP.list : A.data[k]) ? h("span.c.mono", {text: (k === "recipe" ? RCP.list : A.data[k]).length}) : null)));
}

// ── 資料夾樹（dirtree.js，跟圖庫的資料夾篩選同一套）：最上層是資源來源的資料夾，底下照名字排（數字照大小），個數含子資料夾 ──
const tail = p => String(p).replace(/[\\/]+$/, "").split(/[\\/]/).pop();
const dirOf = it => [String(it.root || "").replace(/[\\/]+$/, ""), ...String(it.rel || "").split(/[\\/]+/).filter(Boolean)].join("\\");
const inDir = (it, v) => { const d = low(dirOf(it)), x = low(v); return d === x || d.startsWith(`${x}\\`); };

function folderTops(items) {
  const tops = new Map();
  for (const it of items) {
    const root = String(it.root || "").replace(/[\\/]+$/, "");
    let node = tops.get(low(root));
    if (!node) tops.set(low(root), node = {v: root, name: tail(root) || root, c: 0, kids: new Map()});
    node.c += 1;
    let path = root;
    for (const part of String(it.rel || "").split(/[\\/]+/).filter(Boolean)) {
      path = `${path}\\${part}`;
      let kid = node.kids.get(low(part));
      if (!kid) node.kids.set(low(part), kid = {v: path, name: part, c: 0, kids: new Map()});
      kid.c += 1;
      node = kid;
    }
  }
  const byName = (a, b) => a.name.localeCompare(b.name, lang(), {numeric: true, sensitivity: "base"});
  const done = n => ({...n, kids: [...n.kids.values()].map(done).sort(byName)});
  return [...tops.values()].map(done);
}

function folderChip() {
  const tops = folderTops(A.data[A.kind] || []);
  const index = indexTree(tops);
  const text = () => (A.folders.length
    ? `${t("lib.folder")}：${index.get(A.folders[0])?.node.name || tail(A.folders[0])}${A.folders.length > 1 ? ` +${A.folders.length - 1}` : ""}`
    : `${t("lib.folder")} ▾`);
  const btn = h("button.chip", {type: "button", "aria-haspopup": "dialog", "aria-expanded": "false", "aria-pressed": String(A.folders.length > 0),
                                title: A.folders.join("\n"),
                                on: {click: e => openPop("popAssetDirs", e.currentTarget, () => {
                                  const [find, box] = dirTree({tops, index, label: n => n.name, open: A.openDirs, chosen: () => A.folders,
                                                               choose: list => { A.folders = list; paint(); drawGrid(); }});
                                  return [h("div.hd", {}, h("h3.title", {"data-i18n": "lib.folder"}), h("span.dim", {"data-i18n": "lib.folderHint"})),
                                          find, box];
                                })}}, text());
  const paint = () => {
    btn.textContent = text();
    btn.title = A.folders.join("\n");
    btn.setAttribute("aria-pressed", String(A.folders.length > 0));
  };
  return tops.length ? btn : null;
}

// ── 自訂標籤的篩選：這一頁用到的標籤（附個數），點了只看有這個標籤的；選兩個以上可以切「全部都要有／任一個」──
function tagCounts(items) {
  const count = new Map();
  for (const it of items) for (const x of it.tags || []) {
    const k = low(x);
    const cur = count.get(k) || {name: x, n: 0};
    cur.n += 1;
    count.set(k, cur);
  }
  return [...count.values()].sort((a, b) => b.n - a.n || a.name.localeCompare(b.name, lang()));
}

function tagFilter() {
  const list = tagCounts(A.data[A.kind] || []);
  if (!list.length && !A.allTags.length) return null;
  return h("div.atagf", {},
    h("div.atagh", {}, h("span.k", {"data-i18n": "assets.tags"}),
      A.tags.length > 1 ? h("div.seg", {role: "group", "data-i18n-aria": "lib.loraMode"}, ["all", "any"].map(m => h("button", {
        type: "button", "aria-pressed": String(A.tagMode === m), "data-i18n": `lib.loraMode.${m}`,
        on: {click: () => { A.tagMode = m; drawTools(); drawGrid(); }}}))) : null,
      h("span.sp"),
      A.allTags.length ? h("button.mini", {type: "button", "aria-haspopup": "dialog", "aria-expanded": "false", "data-i18n": "assets.tagManage",
                                           on: {click: e => openPop("popAssetTags", e.currentTarget, tagManagePop)}}) : null),
    list.length ? h("div.atagl", {}, list.map(x => h("button.chip", {
      type: "button", "aria-pressed": String(A.tags.includes(low(x.name))),
      on: {click: () => {
        const k = low(x.name);
        A.tags = A.tags.includes(k) ? A.tags.filter(y => y !== k) : [...A.tags, k];
        drawTools();
        drawGrid();
      }}}, x.name, h("span.c.mono", {text: String(x.n)}))))
      : h("p.dim.small", {"data-i18n": "assets.tagNone"}));
}

// 管理標籤：改名、刪除（每個資源上的這個標籤一起改，server/assets.rename_tag）
function tagManagePop() {
  const box = h("div.atagm");
  const draw = () => box.replaceChildren(...(A.allTags.length ? A.allTags.map(x => {
    const input = h("input.find", {type: "text", value: x.name, spellcheck: "false", "data-i18n-aria": "assets.tagRename"});
    const del = h("button.mini.danger", {type: "button", "data-i18n": "assets.tagDel"});
    let armed = false;
    del.addEventListener("click", () => {
      if (!armed) { armed = true; del.textContent = t("assets.tagDelSure"); return; }
      apply(x.name, "");
    });
    return h("div.atagrow", {}, input,
      h("button.mini", {type: "button", "data-i18n": "assets.tagRename", on: {click: () => { if (input.value.trim() && input.value.trim() !== x.name) apply(x.name, input.value); }}}),
      del, h("span.c.mono", {text: String(x.n)}));
  }) : [h("p.dim.small", {"data-i18n": "assets.tagNone"})]));
  const apply = async (from, to) => {
    const d = await post("/api/assets/tag", {from, to}).catch(e => ({error: e.message}));
    if (d.error) return;
    A.allTags = d.allTags || [];
    // 已經載入的分頁就地改，不用重抓
    const fl = low(from), now = String(to).split(/\s+/).filter(Boolean).join(" ").slice(0, 40);   // 跟 server/assets.clean_tags 一樣
    for (const items of Object.values(A.data)) if (Array.isArray(items)) for (const it of items) {
      if (!Array.isArray(it.tags) || !it.tags.some(y => low(y) === fl)) continue;
      const next = [];
      for (const y of it.tags) {
        const v = low(y) === fl ? now : y;
        if (v && !next.some(z => low(z) === low(v))) next.push(v);
      }
      it.tags = next;
    }
    A.tags = A.tags.filter(y => y !== fl);
    draw();
    translate(box);
    drawTools();
    drawGrid();
    if (A.sel) drawDetail();
  };
  draw();
  return [h("div.hd", {}, h("h3.title", {"data-i18n": "assets.tagManageTitle"})), h("p.hint", {"data-i18n": "assets.tagManageHint"}), box];
}

function drawTools() {
  if (isRecipe()) { recipeTools($("assetTools")); return; }
  if (isTags()) { tagTools($("assetTools"), $("assetInUse")); return; }
  const arch = ARCH_NAME[archNow()] || archNow() || "?";
  const box = $("assetTools");
  box.replaceChildren(...[
    h("input.find", {id: "assetSearch", type: "search", value: A.q, "data-i18n-placeholder": "assets.search",
                     "data-i18n-aria": "assets.search", autocomplete: "off", spellcheck: "false",
                     on: {input: e => { A.q = e.target.value; drawGrid(); }}}),
    A.kind !== "model" ? h("button.chip", {type: "button", "aria-pressed": String(A.onlyOk),
                                          on: {click: e => { A.onlyOk = !A.onlyOk; e.currentTarget.setAttribute("aria-pressed", String(A.onlyOk)); drawGrid(); }}},
      t("assets.onlyOk", {arch})) : null,
    h("button.chip", {type: "button", "aria-pressed": String(A.fav),
                      on: {click: e => { A.fav = !A.fav; e.currentTarget.setAttribute("aria-pressed", String(A.fav)); drawGrid(); }}},
      `★ ${t("assets.fav")}`),
    folderChip(),
    A.kind === "model" || A.kind === "lora" ? h("label.asort", {},
      h("span", {"data-i18n": "assets.idle"}),
      h("select.chip", {"data-i18n-aria": "assets.idle", on: {change: e => { A.idle = e.target.value; drawGrid(); }}},
        IDLE.map(k => h("option", {value: k, text: t(`assets.idle.${k || "any"}`), selected: A.idle === k})))) : null,
    h("button.chip", {type: "button", "aria-pressed": String(A.view === "dupes"),
                      on: {click: () => { A.view = A.view === "dupes" ? "" : "dupes"; A.dupeMsg = ""; drawTools(); drawGrid(); }}},
      t("assets.dupes")),
    cvBatch(),
    h("label.asort", {},
      h("span", {"data-i18n": "lib.sort"}),
      h("select.chip", {"data-i18n-aria": "lib.sort", on: {change: e => { A.sort = e.target.value; drawGrid(); }}},
        SORTS.map(k => h("option", {value: k, text: t(`assets.sort.${k}`), selected: A.sort === k})))),
    tagFilter(),
  ].filter(Boolean));
  translate(box);
}

// ── 卡片 ──
// 搜尋：名稱、資料夾、自訂標籤、觸發詞、備註、Civitai 的名稱與標籤
function matches(it, q) {
  const cv = it.civitai || {};
  return low(it.name).includes(q) || low(it.rel).includes(q) || (it.tags || []).some(x => low(x).includes(q))
    || it.triggers.some(x => low(x).includes(q)) || low(it.note).includes(q)
    || low(cv.name).includes(q) || (cv.tags || []).some(x => low(x).includes(q));
}

function tagged(it) {
  if (!A.tags.length) return true;
  const mine = (it.tags || []).map(low);
  return A.tagMode === "any" ? A.tags.some(x => mine.includes(x)) : A.tags.every(x => mine.includes(x));
}

function idleOk(it) {
  if (!A.idle || (A.kind !== "model" && A.kind !== "lora")) return true;
  const used = Math.max(it.last || 0, it.lastImg || 0);
  if (A.idle === "never") return !used;
  return !used || used < Date.now() / 1000 - Number(A.idle.slice(1)) * 86400;
}

function visible() {
  const q = low(A.q).trim();
  const list = (A.data[A.kind] || []).filter(it =>
    (!q || matches(it, q))
    && (!A.fav || it.fav) && (!A.folders.length || A.folders.some(v => inDir(it, v))) && tagged(it) && idleOk(it)
    && (!A.onlyOk || A.kind === "model" || compatible(A.kind, it.arch) || isActive(it)));
  const by = {
    name: (a, b) => a.name.localeCompare(b.name, lang()),
    recent: (a, b) => (b.last || 0) - (a.last || 0) || a.name.localeCompare(b.name, lang()),
    uses: (a, b) => (b.uses || 0) - (a.uses || 0) || a.name.localeCompare(b.name, lang()),
    size: (a, b) => (b.size || 0) - (a.size || 0),
  }[A.sort];
  // 使用中的不再排到最前面（上方另有一列小圖），牆的順序才不會一點就跳
  return list.sort(by);
}

function picOf(it) {
  const glyph = () => h("span.aglyph", {text: ARCH_NAME[it.arch] || "—"});
  const img = src => {
    const el = h("img", {src, alt: "", loading: "lazy", decoding: "async"});
    el.addEventListener("error", () => el.replaceWith(glyph()), {once: true});
    return el;
  };
  if (it.cover) {
    return img(`/api/res/cover?kind=${A.kind}&path=${encodeURIComponent(it.path)}&thumb=1` +
               (it.coverv ? `&v=${encodeURIComponent(it.coverv)}` : ""));
  }
  if (it.sample) {
    return h("span.asample", {}, img(`/api/thumb?id=${it.sample.id}&v=${encodeURIComponent(it.sample.v)}`),
      h("span.abadge", {"data-i18n": "assets.fromGallery"}));
  }
  return glyph();
}

function card(it) {
  const on = isActive(it), ok = compatible(A.kind, it.arch);
  const el = h("div.acard", {role: "option", tabindex: "0", "aria-selected": String(on),
                             "data-key": it.path, "data-off": ok ? null : "1", "data-sel": A.sel === it ? "1" : null,
                             title: `${it.name}\n${t("assets.how")}`,
                             on: {click: e => { if (!e.target.closest(".afav, .aweight")) use(it); },
                                  contextmenu: e => { e.preventDefault(); select(it); },
                                  keydown: e => {
                                    if (e.key === "Enter" && e.shiftKey) { e.preventDefault(); select(it); }
                                    else if (e.key === "Enter" || e.key === " ") { e.preventDefault(); use(it); }
                                  }}},
    h("div.acov", {}, picOf(it), on ? h("span.tape", {"data-i18n": "assets.inUse"}) : null,
      h("button.afav", {type: "button", "aria-pressed": String(!!it.fav), "data-i18n-aria": "assets.fav", "data-i18n-title": "assets.fav",
                        on: {click: () => setFav(it, !it.fav)}}, "★")),
    h("div.ainfo", {},
      h("b.aname", {text: it.name}),
      h("div.ameta", {},
        it.arch ? h("span.arch", {"data-arch": it.arch, text: it.arch === "partial" ? t("assets.partial") : (ARCH_NAME[it.arch] || it.arch)}) : null,
        !ok ? h("span.bad", {"data-i18n": "assets.incompatible"}) : null,
        it.uses ? h("span", {text: t("assets.uses", {n: it.uses.toLocaleString(lang())})}) : null,
        it.size ? h("span.mono", {text: `${it.size} GB`}) : null)),
    on && A.kind === "lora" ? weightRow(it) : null,
    on && A.kind === "embedding" ? h("div.aweight.aemb", {}, h("span", {text: embSides(it).map(k => t(`assets.side.${k}`)).join("＋")})) : null);
  return el;
}

// 內建選項：VAE、編碼器可以選「模型內建」（清掉這個架構的覆寫）
function builtinCard() {
  const on = !active().length;
  return h("div.acard.builtin", {role: "option", tabindex: "0", "aria-selected": String(on),
                                 on: {click: () => useBuiltin(), keydown: e => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); useBuiltin(); } }}},
    h("div.acov", {}, h("span.aglyph", {"data-i18n": "gen.slot.builtin"}), on ? h("span.tape", {"data-i18n": "assets.inUse"}) : null),
    h("div.ainfo", {}, h("b.aname", {"data-i18n": "gen.slot.builtin"}), h("div.ameta", {}, h("span", {"data-i18n": "assets.builtinHint"}))));
}

function weightRow(it) {
  const w = loraWeight(it);
  const out = h("span.mono.wv", {text: fmtWeight(w)});
  return h("div.aweight", {},
    h("input", {type: "range", min: "-1", max: "2", step: "0.05", value: String(w), "data-i18n-aria": "assets.weight",
                on: {input: e => { out.textContent = fmtWeight(e.target.value); },
                     change: e => setPromptText(setLoraWeight(genSettings().PROMPT, it.name, e.target.value))}}),
    out);
}

// ── 使用中：頂端一列的小圖（一直在，沒有就寫「（無）」）。點一下看它的詳細（LoRA 的 × 是拿掉） ──
// 標籤分頁的頂端是搜尋與篩選（taglib.js 的 tagTools 畫）
function drawInUse() {
  const box = $("assetInUse");
  if (!box) return;
  if (isRecipe()) { recipeInUse(box); return; }
  if (isTags()) return;
  const items = (A.data[A.kind] || []).filter(isActive);
  const builtin = (A.kind === "vae" || A.kind === "te") && !active().length;
  box.replaceChildren(
    h("span.k", {"data-i18n": "assets.inUse"}),
    ...(builtin ? [h("div.amini", {}, h("span.mpic", {}, h("span.aglyph", {text: "—"})), h("span.mname", {"data-i18n": "gen.slot.builtin"}))]
      : items.length ? items.map(mini) : [h("span.dim.anone", {"data-i18n": "assets.inUseNone"})]));
  translate(box);
}

function mini(it) {
  const lora = A.kind === "lora" || A.kind === "embedding";
  return h("div.amini", {role: "button", tabindex: "0", title: it.name, "data-key": it.path, "data-sel": A.sel === it ? "1" : null,
                         on: {click: e => { if (!e.target.closest(".mx")) select(it, true); },
                              keydown: e => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); select(it, true); } }}},
    h("span.mpic", {}, picOf(it)),
    h("span.mname", {text: it.name}),
    A.kind === "lora" ? h("span.mw.mono", {text: fmtWeight(loraWeight(it))}) : null,
    A.kind === "embedding" ? h("span.mw", {text: embSides(it).map(k => t(`assets.side.${k}`)).join("＋")}) : null,
    lora ? h("button.mx", {type: "button", title: t("assets.remove"), "aria-label": t("assets.remove"),
                           on: {click: () => (A.kind === "embedding" ? embToggle(it, null) : use(it))}}, "×") : null);
}

// 只選起來看詳細，不套用（右鍵、Shift+Enter、點使用中的小圖）
function select(it, reveal = false) {
  A.sel = it;
  for (const el of document.querySelectorAll("#assetGrid .acard[data-key], #assetInUse .amini")) {
    const on = el.dataset.key === it.path;
    el.toggleAttribute("data-sel", on);
    if (on && reveal && el.classList.contains("acard")) el.scrollIntoView({block: "nearest", behavior: "smooth"});
  }
  drawDetail();
}

function drawGrid() {
  if (isRecipe()) { recipeGrid($("assetGrid")); return; }
  if (isTags()) { tagGrid($("assetGrid")); return; }
  if (A.view === "dupes") { drawDupes(); return; }
  const grid = $("assetGrid");
  const list = visible();
  const extra = A.kind === "vae" || A.kind === "te" ? [builtinCard()] : [];
  grid.replaceChildren(...extra, ...list.map(card));
  if (!list.length) grid.append(h("p.dim.aempty", {text: t(A.q || A.fav || A.folders.length || A.tags.length || A.idle ? "assets.noMatch" : "assets.empty")}));
  translate(grid);
}

// ── 重複的檔案（ASSETS_PLAN 的 D；使用者 2026-11-28 決定可以丟進資源回收筒）──
// 內容一樣的分組列出，勾要丟的（每組至少留一個），按兩次丟進資源回收筒（連同預覽圖等資料檔，server/assets.trash_duplicates）。
// 同名但內容不同的另外列（CoCo 用檔名認，會當成同一個），只能在資料夾中顯示。比對在伺服器做：大小一樣、頭尾一樣才算整檔雜湊值
const fmtSize = b => (b >= 2 ** 30 ? `${(b / 2 ** 30).toFixed(2)} GB` : b >= 2 ** 20 ? `${Math.round(b / 2 ** 20)} MB`
  : `${Math.max(1, Math.round(b / 1024))} KB`);
const fmtWhen = s => new Date(s * 1000).toLocaleDateString(lang(), {dateStyle: "medium"});

async function drawDupes() {
  const grid = $("assetGrid"), kind = A.kind;
  grid.replaceChildren(h("div.adupes", {}, h("p.dim", {"data-i18n": "assets.dupesLoading"})));
  translate(grid);
  const d = await post("/api/assets/dupes", {kind}).catch(e => ({error: e.message}));
  if (A.view !== "dupes" || A.kind !== kind) return;
  A.dupeSel = new Set();
  const box = h("div.adupes");
  // 「回到全部」放在標題旁邊：右上角是資源庫的 ⧉、× 鈕（.acorner），放右邊會被蓋住
  const head = h("div.vsh", {}, h("h3", {"data-i18n": "assets.dupesTitle"}),
    h("button.mini", {type: "button", "data-i18n": "assets.dupesBack", on: {click: () => { A.view = ""; drawTools(); drawGrid(); }}}));
  if (d.error) {
    box.replaceChildren(head, h("p.hint", {text: d.error}));
    grid.replaceChildren(box);
    translate(grid);
    return;
  }
  const msg = h("p.hint", {role: "status", text: A.dupeMsg});
  const trash = h("button.pill.danger", {type: "button"});
  let armed = false;
  const keepsOne = () => d.same.every(g => g.files.some(f => !A.dupeSel.has(f.path)));
  const paint = () => {
    armed = false;
    const n = A.dupeSel.size;
    trash.textContent = t("assets.dupesTrash", {n});
    trash.disabled = !n || !keepsOne();
    msg.textContent = n && !keepsOne() ? t("assets.dupesKeepOne") : A.dupeMsg;
  };
  trash.addEventListener("click", async () => {
    if (!armed) { armed = true; trash.textContent = t("assets.dupesTrashSure", {n: A.dupeSel.size}); return; }
    trash.disabled = true;
    const r = await post("/api/assets/trash", {kind, paths: [...A.dupeSel]}).catch(e => ({error: e.message}));
    if (r.error) { A.dupeMsg = r.error; paint(); trash.disabled = false; return; }
    A.dupeMsg = [r.trashed.length ? t("assets.dupesDone", {n: r.trashed.length}) : "",
                 r.skipped.length ? t("assets.dupesSkipped", {n: r.skipped.length}) : ""].filter(Boolean).join(" ");
    const fresh = await get(`/api/assets?kind=${kind}`).catch(() => null);
    if (fresh?.items) A.data[kind] = fresh.items;
    drawTabs();
    if (A.view === "dupes" && A.kind === kind) drawDupes();
  });
  const row = (f, pick) => h("div.adrow", {},
    pick ? h("input", {type: "checkbox", "aria-label": f.name, on: {change: e => {
      if (e.target.checked) A.dupeSel.add(f.path); else A.dupeSel.delete(f.path);
      paint();
    }}}) : null,
    h("div.adname", {}, h("b", {text: f.name}), h("span.dim.small", {text: [f.root, f.rel].filter(Boolean).join("\\"), title: f.path})),
    h("span.dim.small", {text: f.uses ? t("assets.uses", {n: f.uses.toLocaleString(lang())}) : ""}),
    h("span.dim.small", {text: f.last ? t("assets.lastUsed", {when: fmtWhen(f.last)}) : t("assets.idle.never")}),
    h("button.mini", {type: "button", "data-i18n": "lib.reveal", on: {click: () => post("/api/assets/reveal", {kind, path: f.path}).catch(() => {})}}));
  box.replaceChildren(...[
    head,
    !d.same.length && !d.names.length ? h("p.dim", {"data-i18n": "assets.dupesNone"}) : null,
    d.same.length ? h("p.hint", {"data-i18n": "assets.dupesHint"}) : null,
    ...d.same.map(g => h("section.adgroup", {}, h("h4", {text: t("assets.dupesSame", {n: g.files.length, size: fmtSize(g.size)})}),
      ...g.files.map(f => row(f, true)))),
    d.same.length ? h("div.vacts", {}, trash) : null,
    msg,
    d.names.length ? h("section.adgroup", {}, h("h4", {"data-i18n": "assets.dupesNames"}), h("p.hint", {"data-i18n": "assets.dupesNamesHint"}),
      ...d.names.flatMap((g, i) => [i ? h("hr.adsep") : null, ...g.map(f => row(f, false))].filter(Boolean))) : null,
  ].filter(Boolean));
  paint();
  grid.replaceChildren(box);
  translate(grid);
}

// ── 用這個 ──
async function use(it) {
  A.sel = it;
  const kind = A.kind, s = genSettings();
  try {
    if (kind === "lora") {
      const on = isActive(it);
      setPromptText(on ? removeLora(s.PROMPT, it.name) : addLora(s.PROMPT, it.name, it.weight ?? 1));   // 建議權重（沒填是 1）
      if (!on) touch(it);
    } else if (kind === "embedding") {
      // 用了就拿掉（兩邊都拿）；沒用就加進生成台正在編輯的那一邊
      embToggle(it, isActive(it) ? null : editingField());
    } else if (kind === "model") {
      if (!samePath(s.MODEL, it.path)) {
        await post("/api/res/pick", {kind: "model", path: it.path});
        touch(it);
        await reloadSettings();
      }
    } else {
      const key = kind === "vae" ? "VAE_OVERRIDE" : "TE_OVERRIDE";
      const arch = archNow();
      if (!arch) return;
      await post("/api/settings", {[key]: {[arch]: it.path}});
      touch(it);
      await reloadSettings();
    }
  } finally {
    drawTools();
    drawAll();
  }
}

// side：加進 PROMPT / NEGATIVE；null＝兩邊都拿掉
function embToggle(it, side) {
  const s = genSettings();
  if (!s) return;
  if (side) {
    if (!embIn(s[side], it)) setField(side, addEmb(s[side], it.name));
    touch(it);
  } else {
    for (const k of SIDES) if (embIn(s[k], it)) setField(k, embOut(s[k], it));
  }
  drawTools();
  drawAll();
}

async function useBuiltin() {
  const key = A.kind === "vae" ? "VAE_OVERRIDE" : "TE_OVERRIDE";
  const arch = archNow();
  if (!arch) return;
  await post("/api/settings", {[key]: {[arch]: ""}});
  await reloadSettings();
  A.sel = null;
  drawAll();
}

function touch(it) {
  post("/api/assets/meta", {kind: A.kind, name: it.name, touch: true})
    .then(d => { if (d.meta) { it.last = d.meta.last || it.last; it.picks = d.meta.picks || it.picks; } })
    .catch(() => { /* 最近用過沒記到不影響使用 */ });
}

async function setFav(it, fav) {
  it.fav = fav;
  drawGrid();
  drawInUse();
  if (A.sel === it) drawDetail();
  await post("/api/assets/meta", {kind: A.kind, name: it.name, fav}).catch(() => {});
}

// ── 右邊的詳細欄 ──
function drawDetail() {
  if (isRecipe()) { recipeDetail($("assetDetail")); return; }
  if (isTags()) { tagDetail($("assetDetail")); return; }
  const box = $("assetDetail");
  const it = A.sel;
  if (!it) {
    box.replaceChildren(h("p.dim", {"data-i18n": A.kind === "lora" ? "assets.hintLora" : A.kind === "embedding" ? "assets.hintEmb" : "assets.hint"}));
    translate(box);
    return;
  }
  const on = isActive(it);
  const noteBox = h("textarea.anote", {rows: "4", value: it.note || "", "data-i18n-placeholder": "assets.notePh",
                                       "data-i18n-aria": "assets.note",
                                       on: {input: e => {
                                         it.note = e.target.value;
                                         const kind = A.kind, name = it.name;
                                         later.put(`note:${kind}:${name}`, () =>
                                           post("/api/assets/meta", {kind, name, note: it.note}, {keepalive: true}).catch(() => {}));
                                       }}});
  const prompt = genSettings()?.PROMPT || "";
  // 詳細欄不放大圖（使用者 2026-11-29：內容多時圖被擠扁、「更換封面」鈕也看不到；牆上的卡片就是封面），封面在動作列換
  box.replaceChildren(...[
    h("h3.title", {text: it.name}),
    h("p.dim.apath", {text: it.path}),
    h("div.ameta", {},
      it.arch ? h("span.arch", {"data-arch": it.arch, text: it.arch === "partial" ? t("assets.partial") : (ARCH_NAME[it.arch] || it.arch)}) : null,
      !compatible(A.kind, it.arch) ? h("span.bad", {text: t("assets.incompatibleWith", {arch: ARCH_NAME[archNow()] || archNow()})}) : null,
      it.size ? h("span.mono", {text: `${it.size} GB`}) : null),
    h("div.vacts", {},
      A.kind === "embedding"
        ? SIDES.map(k => {
          const here = embSides(it).includes(k);
          return h(`button.pill${k === "PROMPT" ? ".primary" : ""}`, {type: "button", on: {click: () => {
            const s = genSettings();
            if (here) { setField(k, embOut(s[k], it)); drawAll(); } else embToggle(it, k);
          }}}, t(here ? `assets.emb.remove.${k}` : `assets.emb.add.${k}`));
        })
        : h("button.pill.primary", {type: "button", on: {click: () => use(it)}},
          t(A.kind === "lora" ? (on ? "assets.remove" : "assets.add") : (on ? "assets.inUse" : "assets.use"))),
      h("button.pill", {type: "button", "aria-pressed": String(!!it.fav), on: {click: () => setFav(it, !it.fav)}},
        `${it.fav ? "★" : "☆"} ${t("assets.fav")}`),
      (A.kind === "lora" || A.kind === "model") && it.uses
        ? h("button.pill", {type: "button", on: {click: () => { closeAssets(); showInLibrary(A.kind, it.key); }}},
            t("assets.seeImages", {n: it.uses.toLocaleString(lang())}))
        : null,
      h("button.pill", {type: "button", "aria-haspopup": "dialog", "aria-expanded": "false", "data-i18n": "assets.cover",
                        on: {click: e => openPop("popCover", e.currentTarget, () => coverPop(it))}})),
    tagSection(it),
    A.kind === "lora" ? weightSection(it) : null,
    trigSection(it, prompt),
    A.kind === "model" ? presetSection(it) : null,
    h("section.vsec", {}, h("h3", {"data-i18n": "assets.note"}), noteBox),
    CV_KINDS.includes(A.kind) && !it.civitai ? civitaiLookup(it) : it.civitai ? civitaiSection(it) : null,
    kindSection(it),
    it.last ? h("p.dim.small", {text: t("assets.lastUsed", {when: new Date(it.last * 1000).toLocaleString(lang(), {dateStyle: "medium", timeStyle: "short"})})}) : null,
  ].filter(Boolean));
  translate(box);
}

// ── 自訂標籤（docs/ASSETS_PLAN.md 的 A）：打字按 Enter 加（自動完成各分頁用過的），✕ 拿掉；記在 asset_notes ──
async function saveTags(it, tags) {
  const kind = A.kind;
  const d = await post("/api/assets/meta", {kind, name: it.name, tags}).catch(e => ({error: e.message}));
  if (d.error) return false;
  it.tags = d.meta?.tags || [];
  if (d.allTags) A.allTags = d.allTags;
  drawTools();
  drawGrid();
  if (A.sel === it) drawDetail();
  return true;
}

function tagSection(it) {
  const tags = it.tags || [];
  const listId = "assetTagList";
  const input = h("input.find.atagin", {type: "text", list: listId, spellcheck: "false", "data-i18n-placeholder": "assets.tagAddPh",
                                        "data-i18n-aria": "assets.tagAddPh",
                                        on: {keydown: e => {
                                          if (e.key !== "Enter" || e.isComposing) return;
                                          e.preventDefault();
                                          const v = e.target.value.trim();
                                          if (v && !tags.some(x => low(x) === low(v))) saveTags(it, [...tags, v]);
                                        }}});
  return h("section.vsec.atagsec", {},
    h("h3", {"data-i18n": "assets.tags"}),
    tags.length ? h("div.atrig", {}, tags.map(x => h("span.echip", {},
      h("span", {text: x}),
      h("button.mini", {type: "button", "aria-label": t("assets.tagRemove"), title: t("assets.tagRemove"),
                        on: {click: () => saveTags(it, tags.filter(y => y !== x))}}, "✕")))) : null,
    input,
    h("datalist", {id: listId}, A.allTags.filter(x => !tags.some(y => low(y) === low(x.name))).map(x => h("option", {value: x.name}))));
}

// ── 建議權重（只有 LoRA，ASSETS_PLAN 的 B）：點卡片加進提示詞時用這個權重；空白＝1 ──
function weightSection(it) {
  const msg = h("p.hint", {role: "status"});
  const input = h("input.find.aweightin", {type: "number", step: "0.05", min: "-2", max: "3", placeholder: "1",
                                           value: it.weight ?? "", "data-i18n-aria": "assets.weightSuggest",
                                           on: {input: e => {
                                             const v = e.target.value, kind = A.kind, name = it.name;
                                             later.put(`weight:${kind}:${name}`, async () => {
                                               const d = await post("/api/assets/meta", {kind, name, weight: v}, {keepalive: true})
                                                 .catch(err => ({error: err.message}));
                                               msg.textContent = d.error || "";
                                               if (!d.error) it.weight = d.meta?.weight ?? null;
                                             });
                                           }}});
  const [btn, hint] = info("assets.weightSuggestHint");
  return h("section.vsec", {}, h("h3", {}, t("assets.weightSuggest"), btn), hint, input, msg);
}

// ── Civitai 的資料（ASSETS_PLAN 的 F1）：StabilityMatrix 放在旁邊的 .cm-info.json，不用連網。
// Civitai 的標籤跟自訂標籤分開，點一下加進自訂標籤（使用者 2026-11-28 決定）──
function civitaiSection(it) {
  const cv = it.civitai;
  const mine = (it.tags || []).map(low);
  return h("section.vsec.acivitai", {},
    h("div.vsh", {}, h("h3", {"data-i18n": "assets.civitai"}), h("span.sp"),
      cv.url ? h("a.mini", {href: cv.url, target: "_blank", rel: "noopener noreferrer", "data-i18n": "assets.civitaiOpen"}) : null),
    cv.name ? h("p", {}, h("b", {text: cv.name}), cv.version ? h("span.dim", {text: ` · ${cv.version}`}) : null) : null,
    h("div.ameta", {},
      cv.base ? h("span", {text: t("assets.civitaiBase", {name: cv.base})}) : null,
      cv.author ? h("span", {text: t("assets.civitaiBy", {name: cv.author})}) : null),
    cv.tags.length ? h("div.atrig", {}, cv.tags.map(x => h("button.chip", {
      type: "button", title: t("assets.civitaiTagHint"), "aria-pressed": String(mine.includes(low(x))),
      on: {click: () => { if (!mine.includes(low(x))) saveTags(it, [...(it.tags || []), x]); }}}, x))) : null,
    cv.desc ? h("details.adesc", {}, h("summary", {"data-i18n": "assets.civitaiDesc"}), h("p.small", {text: cv.desc})) : null,
    cv.src === "api" ? cvAgainRow(it) : null);
}

// ── 到 Civitai 查詢（ASSETS_PLAN 的 F2，server/civitai.py；使用者 2026-11-28：按了才查、用自己的 API 金鑰、預覽圖不下載）──
// 只送檔案的 SHA256；查到的記在 CoCo 自己的檔（不寫進模型資料夾）。查完重抓這一頁（觸發詞、搜尋都跟著用查到的）
async function cvLookup(it, btn, msg, label) {
  const kind = A.kind, path = it.path;
  btn.disabled = true;
  btn.textContent = t("assets.civitaiLooking");
  const d = await post("/api/assets/civitai", {kind, path}).catch(e => ({error: e.message}));
  if (d.error) {
    msg.textContent = d.error;
    btn.disabled = false;
    btn.textContent = t(label);
    return;
  }
  const fresh = await get(`/api/assets?kind=${kind}`).catch(() => null);
  if (fresh?.items) A.data[kind] = fresh.items;
  if (A.kind !== kind) return;
  A.sel = (A.data[kind] || []).find(x => x.path === path) || A.sel;
  drawTools();
  drawGrid();
  drawDetail();
}

function civitaiLookup(it) {
  const msg = h("p.hint", {role: "status"});
  const label = it.cvMiss ? "assets.civitaiAgain" : "assets.civitaiLookup";
  const btn = h("button.mini", {type: "button", disabled: !A.civitaiKey, "data-i18n": label});
  btn.addEventListener("click", () => cvLookup(it, btn, msg, label));
  const [ib, ih] = info("assets.civitaiLookHint");
  return h("section.vsec.acivitai", {},
    h("div.vsh", {}, h("h3", {}, t("assets.civitai"), ib), h("span.sp"), btn),
    ih,
    h("p.dim.small", {text: it.cvMiss ? t("assets.civitaiMiss", {when: fmtWhen(it.cvAt)}) : t("assets.civitaiNone")}),
    A.civitaiKey ? null : h("p.hint", {"data-i18n": "assets.civitaiNoKey"}),
    msg);
}

// 從 Civitai 查到的：查詢的時間與「再查一次」（StabilityMatrix 的資料不用查）
function cvAgainRow(it) {
  const msg = h("p.hint", {role: "status"});
  const btn = h("button.mini", {type: "button", disabled: !A.civitaiKey, "data-i18n": "assets.civitaiAgain"});
  btn.addEventListener("click", () => cvLookup(it, btn, msg, "assets.civitaiAgain"));
  return h("div", {},
    h("div.vsh", {}, h("span.dim.small", {text: t("assets.civitaiFrom", {when: fmtWhen(it.cvAt)})}), h("span.sp"), btn), msg);
}

// ── 從 Civitai 查詢這一頁所有沒有資料的：第一次按先說要查幾個，再按一次才在背景查（一個一個查，可以停止）──
function cvBatch() {
  if (!CV_KINDS.includes(A.kind)) return null;
  const job = A.cvJob;
  const mine = !!job?.running && job.kind === A.kind;
  const n = (A.data[A.kind] || []).filter(it => !it.civitai && !it.cvMiss).length;
  const msg = A.cvMsgKind === A.kind ? A.cvMsg : "";
  if (!mine && !n && !msg) return null;
  const box = h("div.acvb");
  if (mine) {
    box.append(h("span.dim.small", {role: "status", text: t("assets.civitaiBatchRun", {done: job.done, total: job.total})}),
      h("button.mini", {type: "button", "data-i18n": "assets.civitaiBatchStop",
                        on: {click: () => post("/api/assets/civitai/stop", {}).catch(() => {})}}));
  } else if (n) {
    box.append(h("button.chip", {type: "button", on: {click: cvBatchClick}},
      A.cvArmed ? t("assets.civitaiBatchSure", {n: A.cvArmed}) : t("assets.civitaiBatch")));
  }
  if (msg) box.append(h("p.hint", {role: "status", text: msg}));
  return box;
}

const cvSay = (kind, text) => { A.cvMsg = text; A.cvMsgKind = kind; };

async function cvBatchClick() {
  const kind = A.kind;
  if (!A.civitaiKey) { cvSay(kind, t("assets.civitaiNoKey")); drawTools(); return; }
  if (!A.cvArmed) {
    const d = await post("/api/assets/civitai/batch", {kind}).catch(e => ({error: e.message}));
    if (A.kind !== kind) return;
    cvSay(kind, d.error || "");
    A.cvArmed = d.error ? 0 : d.pending || 0;
    drawTools();
    return;
  }
  A.cvArmed = 0;
  const d = await post("/api/assets/civitai/batch", {kind, start: true}).catch(e => ({error: e.message}));
  cvSay(kind, d.error || "");
  if (!d.error) A.cvJob = d;
  drawTools();
  if (!d.error) cvPoll();
}

function cvPoll() {
  clearTimeout(A.cvTimer);
  A.cvTimer = setTimeout(async () => {
    const d = await get("/api/assets/civitai/status").catch(() => null);
    if (!d) { cvPoll(); return; }
    A.cvJob = d;
    if (d.running) {
      if (A.kind === d.kind) drawTools();
      cvPoll();
      return;
    }
    A.cvTimer = 0;
    cvSay(d.kind, [d.done ? t("assets.civitaiBatchDone", {found: d.found, missing: d.missing}) : "",
                   d.failed ? t("assets.civitaiBatchFailed", {n: d.failed}) : "", d.error || ""].filter(Boolean).join(" "));
    const fresh = await get(`/api/assets?kind=${d.kind}`).catch(() => null);
    if (fresh?.items) A.data[d.kind] = fresh.items;
    if (A.kind !== d.kind || !isOpen()) return;
    const keep = A.sel?.path;
    A.sel = (keep && (A.data[A.kind] || []).find(x => x.path === keep)) || null;
    drawTabs();
    drawTools();
    drawGrid();
    drawDetail();
  }, 1500);
}

// ── 觸發詞：點了加進提示詞；可以自己改（一行一個），改過的記在 asset_notes，模型旁的資料檔不動 ──
function trigSection(it, prompt) {
  const sec = h("section.vsec.atrigsec");
  const save = async body => {
    const d = await post("/api/assets/meta", {kind: A.kind, name: it.name, ...body}).catch(e => ({error: e.message}));
    if (d.error) return;
    it.triggers = body.resetTriggers ? (it.fileTriggers || []) : body.triggers;
    it.trigEdited = !body.resetTriggers;
    view();
  };
  const view = () => {
    sec.replaceChildren(
      h("div.vsh", {}, h("h3", {"data-i18n": "assets.triggers"}),
        it.trigEdited ? h("span.dim.small", {"data-i18n": "assets.trigEdited"}) : null,
        h("span.sp"),
        h("button.mini", {type: "button", "data-i18n": "assets.trigEdit", on: {click: edit}})),
      it.triggers.length ? h("div.atrig", {}, it.triggers.map(tr => h("button.chip", {
        type: "button", title: t("assets.addTrigger"), "aria-pressed": String(hasTrigger(prompt, tr)),
        on: {click: e => {
          const p = genSettings().PROMPT || "";
          if (hasTrigger(p, tr)) return;
          setPromptText(addTrigger(p, tr));
          e.currentTarget.setAttribute("aria-pressed", "true");
        }}}, tr)))
        : h("p.dim.small", {"data-i18n": "assets.trigNone"}));
    translate(sec);
  };
  const edit = () => {
    const ta = h("textarea.anote", {rows: String(Math.max(3, it.triggers.length + 1)), value: it.triggers.join("\n"),
                                    spellcheck: "false", "data-i18n-placeholder": "assets.trigPh", "data-i18n-aria": "assets.triggers"});
    sec.replaceChildren(
      h("div.vsh", {}, h("h3", {"data-i18n": "assets.triggers"})),
      ta,
      h("div.vacts", {},
        h("button.pill.primary", {type: "button", "data-i18n": "assets.trigSave",
                                  on: {click: () => save({triggers: ta.value.split(/\n/).map(x => x.trim()).filter(Boolean)})}}),
        h("button.pill", {type: "button", "data-i18n": "fb.cancel", on: {click: view}}),
        it.trigEdited ? h("button.pill", {type: "button", "data-i18n": "assets.trigReset", on: {click: () => save({resetTriggers: true})}})
          : null));
    translate(sec);
    ta.focus();
  };
  view();
  return sec;
}

// ── 改分類：放錯分頁的檔案（例如 LoRA 資料夾裡混了一個 embedding）──
function kindSection(it) {
  const pick = h("select.chip", {"data-i18n-aria": "assets.kindMove", on: {change: async e => {
    const kind = e.target.value;
    const d = await post("/api/res/kind", {path: it.path, kind: kind === A.kind && !it.moved ? "" : kind})
      .catch(err => ({error: err.message}));
    if (d.error) { msg.textContent = d.error; return; }
    A.data = {};                         // 兩個分頁的清單都變了
    await switchKind(A.kind, true);
  }}}, KINDS.map(k => h("option", {value: k, text: t(`assets.kind.${k}`), selected: k === A.kind})));
  const msg = h("p.hint", {role: "status"});
  const [btn, hint] = info("assets.kindHint");
  return h("section.vsec.akind", {},
    h("h3", {}, t("assets.kindMove"), btn),
    hint,
    h("div.row", {}, pick,
      it.moved ? h("button.mini", {type: "button", "data-i18n": "assets.kindReset", on: {click: async () => {
        await post("/api/res/kind", {path: it.path, kind: ""}).catch(() => {});
        A.data = {};
        await switchKind(A.kind, true);
      }}}) : null),
    it.moved ? h("p.hint", {"data-i18n": "assets.kindMoved"}) : null,
    msg);
}

// ── 自訂封面（筆記 #9）──
// 用過它的圖挑一張，或上傳一張（先在瀏覽器縮到 1024 再送）；存在 asset_notes，模型資料夾不動
function coverPop(it) {
  const kind = A.kind;
  const list = h("div.acovlist", {}, h("p.dim", {"data-i18n": "wall.loading"}));
  const file = h("input", {type: "file", accept: "image/*", hidden: true, on: {change: e => upload(e.target.files?.[0])}});
  const msg = h("p.hint.acovmsg", {role: "status"});
  const done = async body => {
    const d = await post("/api/assets/cover", {kind, name: it.name, ...body}).catch(e => ({error: e.message}));
    if (d.error) { msg.textContent = d.error; return; }
    it.custom = !body.clear;
    it.cover = it.custom || !!it.sidecar || !!it.cvCover;
    it.coverv = String(Date.now());
    closePop();
    drawAll();
  };
  const upload = async f => {
    if (!f) return;
    msg.textContent = t("assets.coverUploading");
    try { await done({data: await shrink(f)}); } catch { msg.textContent = t("assets.coverBad"); }
  };
  if (kind === "model" || kind === "lora") {
    get(`/api/assets/images?kind=${kind}&key=${encodeURIComponent(it.key)}`).then(d => {
      const items = d.items || [];
      list.replaceChildren(...(items.length ? items.map(x => h("button.acovpick", {
        type: "button", on: {click: () => done({id: x.id})}},
        h("img", {src: `/api/thumb?id=${x.id}&v=${encodeURIComponent(x.v)}`, alt: "", loading: "lazy"})))
        : [h("p.dim", {"data-i18n": "assets.coverNone"})]));
      translate(list);
    }).catch(() => list.replaceChildren(h("p.dim", {"data-i18n": "assets.coverNone"})));
  } else {
    list.replaceChildren(h("p.dim", {"data-i18n": "assets.coverOnlyUpload"}));
  }
  return [
    h("div.hd", {}, h("h3.title", {"data-i18n": "assets.cover"})),
    list,
    h("div.row.acovacts", {},
      h("button.pill", {type: "button", "data-i18n": "assets.coverUpload", on: {click: () => file.click()}}),
      it.custom ? h("button.pill", {type: "button", "data-i18n": "assets.coverReset", on: {click: () => done({clear: true})}}) : null,
      file),
    msg].filter(Boolean);
}

// 圖片檔 → 最長邊 1024 的 WebP data URL
function shrink(f) {
  return new Promise((ok, bad) => {
    const url = URL.createObjectURL(f), img = new Image();
    img.onload = () => {
      const k = Math.min(1, 1024 / Math.max(img.naturalWidth, img.naturalHeight));
      const c = h("canvas", {width: String(Math.round(img.naturalWidth * k)), height: String(Math.round(img.naturalHeight * k))});
      c.getContext("2d").drawImage(img, 0, 0, c.width, c.height);
      URL.revokeObjectURL(url);
      ok(c.toDataURL("image/webp", 0.9));
    };
    img.onerror = () => { URL.revokeObjectURL(url); bad(new Error("image")); };
    img.src = url;
  });
}

// ── 品質標籤與預設負面 ──
// 「用架構預設」時改的是那個架構所有模型共用的；「自訂」只給這個模型；「不加」就不加。
// 模型用 res_stem 對（小寫、不含資料夾與副檔名），跟 server/presets.py 一樣
const presetKey = it => stem(it.path).toLowerCase();
// 只拿來複製、不能直接改：以前沒有預設的架構都直接改這一個，Z-Image 打的字跑到 Krea 2、存進別的架構（R66）
const EMPTY = {quality: "", negative: "", position: "before"};

async function savePreset(body, redraw = false) {
  const d = await post("/api/presets", body, {keepalive: true}).catch(e => ({error: e.message}));      // 關視窗前 flush 的也送得到
  if (d.error) return;
  A.presets = {arch: d.arch, model: d.model};
  refreshPreset();                     // 生成台開關滑過時顯示的內容跟著變
  if (redraw) drawDetail();
}

function presetSection(it) {
  if (!A.presets) {
    get("/api/presets").then(d => { A.presets = d; if (A.sel === it) drawDetail(); }).catch(() => {});
    return h("section.vsec", {}, h("p.dim", {"data-i18n": "wall.loading"}));
  }
  const arch = it.arch && it.arch !== "partial" ? it.arch : "";
  const own = A.presets.model[presetKey(it)];
  const mode = own ? own.mode : "inherit";
  // 還沒有預設的架構各自建一份放進 A.presets：存好之前重畫也還看得到剛打的字
  const cur = mode === "custom" ? own : (A.presets.arch[arch] ||= {...EMPTY});
  const archName = ARCH_NAME[arch] || arch;
  // 改文字：存到自訂（這個模型）或架構預設（這個架構全部）
  const edit = patch => {
    Object.assign(cur, patch);
    later.put(mode === "custom" ? `preset:model:${it.path}` : `preset:arch:${arch}`, () => savePreset(mode === "custom"
      ? {scope: "model", key: it.path, mode: "custom", ...cur} : {scope: "arch", key: arch, ...cur}));
  };
  const field = (key, rows, label) => h("label.aprow", {},
    h("span.k", {"data-i18n": label}),
    h("textarea.anote", {rows: String(rows), value: cur[key] || "", spellcheck: "false", "data-i18n-aria": label,
                         on: {input: e => edit({[key]: e.target.value})}}));
  const pick = m => {
    if (m === mode) return;
    savePreset(m === "custom" ? {scope: "model", key: it.path, mode: "custom", ...(A.presets.arch[arch] || EMPTY)}
                              : {scope: "model", key: it.path, mode: m}, true);
  };
  const [btn, hint] = info("assets.presetHint");
  return h("section.vsec.apreset", {},
    h("h3", {}, t("assets.preset"), btn),
    hint,
    h("div.seg", {role: "group", "data-i18n-aria": "assets.preset"},
      h("button", {type: "button", "aria-pressed": String(mode === "inherit"), disabled: !arch,
                   on: {click: () => pick("inherit")}}, arch ? t("assets.preset.inherit", {arch: archName}) : t("assets.preset.noArch")),
      h("button", {type: "button", "aria-pressed": String(mode === "custom"), "data-i18n": "assets.preset.custom", on: {click: () => pick("custom")}}),
      h("button", {type: "button", "aria-pressed": String(mode === "none"), "data-i18n": "assets.preset.none", on: {click: () => pick("none")}})),
    mode === "none" ? h("p.dim.small", {"data-i18n": "assets.preset.noneHint"})
      : !arch && mode === "inherit" ? h("p.dim.small", {"data-i18n": "assets.preset.noArchHint"})
      : [
        mode === "inherit" ? h("p.dim.small", {text: t("assets.preset.shared", {arch: archName})}) : null,
        field("quality", 2, "assets.preset.quality"),
        h("div.seg.aprow", {role: "group", "data-i18n-aria": "assets.preset.where"}, ["before", "after"].map(pos => h("button", {
          type: "button", "aria-pressed": String((cur.position || "before") === pos), "data-i18n": `assets.preset.${pos}`,
          on: {click: e => {
            e.currentTarget.parentElement.querySelectorAll("button").forEach(b => b.setAttribute("aria-pressed", String(b === e.currentTarget)));
            edit({position: pos});
          }}}))),
        field("negative", 3, "assets.preset.negative"),
      ]);
}

document.addEventListener("keydown", e => {
  if (A.page || !isOpen() || e.defaultPrevented) return;
  if (e.key === "Escape") { e.preventDefault(); closeAssets(); }
});
