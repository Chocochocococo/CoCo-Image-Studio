// 讀取圖片（使用者 2026-11-30）：電腦裡或圖庫的圖 → 圖片內的生成參數（送至生成台、套用提示詞），
// 以及用打標台的模型分析這一張（WD14 標籤、JoyCaption 描述）加進提示詞。
// 入口：生成台提示詞下面的「讀圖」、把圖拖進生成台（#rail）、看大圖的「分析提示詞」。都開同一個小視窗。
// 電腦裡的圖只讀、不存進圖庫：伺服器暫存一份（server/readimg.py 的 store），分析時用回傳的 key；圖庫的圖用 id。
// 參數的欄位跟 /api/detail 一樣，「送至生成台」直接用看大圖那一套（viewer.js 的 sendToGen：LoRA、模型、取樣器的對應都一樣）
// 關掉再打開還是同一張、同一份分析結果（使用者要求 2026-11-30）：狀態留在 RI，只在這一頁開著時有效；
// 關著時還在讀、在分析的照樣收進來，下次打開看得到。換一張（拖進生成台、看大圖的「分析提示詞」、視窗裡換）才清掉

import {get, post} from "./api.js";
import {h} from "./dom.js";
import {genSettings, setPromptText} from "./generate.js";
import {t, translate} from "./i18n.js";
import {chooseFile, firstFile, hasFiles, readDataUrl} from "./openfile.js";
import {openPicker} from "./picker.js";
import {closePop} from "./pop.js";
import {addTags, appendParts} from "./prompttext.js";
import {info} from "./hint.js";
import {sendToGen} from "./viewer.js";

// src：{key}（電腦裡的圖）或 {id}（圖庫的圖）；pic：預覽的網址；d：圖片內的參數；mode：分析結果是標籤還是描述
// under：打開時已經有疊層（看大圖）開著，關掉時不能把「疊層開著」的標記一起拿掉
const RI = {el: null, back: null, under: false, src: null, pic: "", name: "", d: null, loading: false, busy: "", out: "", mode: "", msg: "",
            kind: "", tags: "", seq: 0};

// 沒給圖：照上次關掉時的樣子打開；給了圖：換成那一張
export function openReadImage({file = null, id = null} = {}) {
  closePop();
  if (!RI.el) build();
  draw();
  if (file) fromFile(file);
  else if (id != null) fromLibrary(id);
}

function build() {
  RI.back = document.activeElement;
  RI.under = document.body.classList.contains("viewing");
  RI.el = h("div.assets.confirm.riwrap", {role: "dialog", "aria-modal": "true", "aria-labelledby": "riTitle"});
  RI.el.addEventListener("click", e => { if (e.target === RI.el) closeReadImage(); });
  // 視窗開著時也可以把圖拖進來換一張
  RI.el.addEventListener("dragover", e => { if (hasFiles(e)) { e.preventDefault(); RI.el.dataset.drop = ""; } });
  RI.el.addEventListener("dragleave", e => { if (!RI.el.contains(e.relatedTarget)) delete RI.el.dataset.drop; });
  RI.el.addEventListener("drop", e => {
    if (!hasFiles(e)) return;
    e.preventDefault();
    delete RI.el.dataset.drop;
    fromFile(firstFile(e.dataTransfer.files));
  });
  addEventListener("keydown", onKey, true);
  document.body.append(RI.el);
  document.body.classList.add("viewing");
}

// 圖、參數、分析結果都留著（電腦裡的圖的預覽網址也留著，換一張時才收回）；上一則訊息不留
export function closeReadImage() {
  if (!RI.el) return;
  removeEventListener("keydown", onKey, true);
  RI.el.remove();
  RI.el = null;
  RI.msg = "";
  if (!RI.under) document.body.classList.remove("viewing");
  RI.back?.focus?.();
}

// 選圖、資料夾這類視窗蓋在上面時，Esc 是關它的
function onKey(e) {
  if (e.key === "Escape" && document.body.lastElementChild === RI.el) { e.preventDefault(); e.stopPropagation(); closeReadImage(); }
}

function say(text, kind = "ok") {
  RI.msg = text;
  RI.kind = kind;
  draw();
}

// ── 換一張圖 ──
async function fromFile(file) {
  if (!file) { say(t("imp.badType"), "err"); return; }
  const seq = ++RI.seq;
  if (RI.pic.startsWith("blob:")) URL.revokeObjectURL(RI.pic);
  Object.assign(RI, {src: null, pic: URL.createObjectURL(file), name: file.name, d: null, loading: true, out: "", mode: "", msg: "", tags: ""});
  draw();
  let r;
  try {
    r = await post("/api/import/read", {name: file.name, data: await readDataUrl(file)});
  } catch (e) {
    r = {error: e.message || String(e)};
  }
  if (seq !== RI.seq) return;                      // 已經換了一張
  RI.loading = false;
  if (r.error) { say(r.error, "err"); return; }
  RI.src = {key: r.key};
  RI.d = r.meta;
  draw();
}

async function fromLibrary(id) {
  const seq = ++RI.seq;
  if (RI.pic.startsWith("blob:")) URL.revokeObjectURL(RI.pic);
  Object.assign(RI, {src: null, pic: "", name: "", d: null, loading: true, out: "", mode: "", msg: "", tags: ""});
  draw();
  const d = await get(`/api/detail?id=${encodeURIComponent(id)}`).catch(e => ({error: e.message}));
  if (seq !== RI.seq) return;
  RI.loading = false;
  if (d.error) { say(d.error, "err"); return; }
  RI.src = {id: d.id};
  RI.pic = `/api/thumb?id=${d.id}&v=${encodeURIComponent(d.mtime || "")}`;
  RI.name = d.filename || "";
  d.has = !!(d.prompt || d.negative || d.model || d.seed != null || d.steps);
  RI.d = d;
  draw();
}

function pickFromLibrary() {
  openPicker({title: t("ri.fromLib"), single: true, onAdd: ids => fromLibrary(ids[0]), onFile: fromFile});
}

// ── 分析（打標台的模型）──
async function analyze(mode) {
  if (!RI.src || RI.busy) return;
  const seq = RI.seq;
  RI.busy = mode;
  RI.msg = "";
  draw();
  // 寫描述時把剛才的標籤一起給模型參考（打標台開著「把標籤當參考」時才用）
  const r = await post("/api/readimg/analyze", {...RI.src, mode, tags: RI.tags}).catch(e => ({error: e.message}));
  RI.busy = "";                                    // 分析中換了一張：結果不要，但按鈕要能再按
  if (seq !== RI.seq) { draw(); return; }
  if (r.error) { say(r.need ? `${r.error} ${t("ri.needModel")}` : r.error, "err"); return; }
  RI.out = r.text || "";
  RI.mode = mode;
  if (mode === "tags") RI.tags = RI.out;
  if (!RI.out) say(t("ri.empty"), "warn"); else draw();
}

function toPrompt(replace) {
  const text = String(RI.out || "").trim();
  if (!text) { say(t("ri.nothing"), "warn"); return; }
  const s = genSettings();
  if (!s) return;
  if (replace) setPromptText(text);
  // 標籤：已經有的不重複加；描述：整段接在最後面（註解、換行的處理跟「隨機」的加到後面一樣）
  else setPromptText(RI.mode === "tags" ? addTags(s.PROMPT, text.split(",")) : appendParts(s.PROMPT, [text]));
  say(t(replace ? "ri.replaced" : "ri.appended"));
}

async function copyOut() {
  if (!String(RI.out || "").trim()) { say(t("ri.nothing"), "warn"); return; }
  try { await navigator.clipboard.writeText(String(RI.out || "")); say(t("ri.copied")); }
  catch { say(t("view.copyFail"), "err"); }
}

async function send(btn, only) {
  await sendToGen(RI.d, btn, only);
  closeReadImage();
}

// ── 畫面 ──
function params(d) {
  const size = d.width && d.height ? `${d.width} × ${d.height}` : "";
  return [d.model ? d.model.split(/[\\/]/).pop() : "", size, d.seed != null && d.seed !== "" ? `${t("view.seed")} ${d.seed}` : "",
          d.steps ? `${t("gen.steps")} ${d.steps}` : "", d.cfg != null && d.cfg !== "" ? `CFG ${d.cfg}` : "", d.sampler || ""]
    .filter(Boolean).join(" · ");
}

function metaBox() {
  const d = RI.d;
  if (RI.loading) return h("p.dim", {"data-i18n": "wall.loading"});
  if (!d) return null;
  if (!d.has) return h("p.dim", {"data-i18n": "ri.noParams"});
  return h("div.rimeta", {},
    d.prompt ? h("div.rifield", {}, h("span.k", {"data-i18n": "gen.prompt"}), h("p.ritext", {text: d.prompt})) : null,
    d.negative ? h("div.rifield", {}, h("span.k", {"data-i18n": "gen.negative"}), h("p.ritext", {text: d.negative})) : null,
    params(d) ? h("p.dim.small", {text: params(d)}) : null,
    h("div.vacts", {},
      h("button.pill.primary", {type: "button", "data-i18n": "view.send", on: {click: e => send(e.currentTarget, false)}}),
      d.prompt ? h("button.pill", {type: "button", "data-i18n": "view.sendPrompt", on: {click: e => send(e.currentTarget, true)}}) : null));
}

function analyzeBox() {
  const ready = !!RI.src && !RI.loading;
  const out = h("textarea.anote.riout", {rows: "5", value: RI.out, "data-i18n-placeholder": "ri.resultPh", "data-i18n-aria": "ri.resultPh",
                                         on: {input: e => { RI.out = e.target.value; if (RI.mode === "tags") RI.tags = RI.out; }}});
  const btn = (mode, label) => h("button.pill", {type: "button", disabled: !ready || !!RI.busy, "aria-busy": String(RI.busy === mode),
                                                 on: {click: () => analyze(mode)}}, t(RI.busy === mode ? "ri.working" : label));
  const [ib, ih] = info("ri.analyzeHint");
  return h("section.risec", {},
    h("h3", {}, t("ri.analyze"), ib), ih,
    h("div.vacts", {}, btn("tags", "ri.tags"), btn("caption", "ri.caption")),
    out,
    h("div.vacts", {},
      h("button.pill", {type: "button", "data-i18n": "ri.append", on: {click: () => toPrompt(false)}}),
      h("button.pill", {type: "button", "data-i18n": "ri.replace", on: {click: () => toPrompt(true)}}),
      h("button.pill", {type: "button", "data-i18n": "ri.copy", on: {click: copyOut}})));
}

function draw() {
  if (!RI.el) return;
  const pic = RI.pic
    ? h("img", {src: RI.pic, alt: RI.name, decoding: "async"})
    : h("p.dim.riempty", {"data-i18n": "ri.emptyPic"});
  RI.el.replaceChildren(h("div.apanel.cfpanel.ripanel", {},
    h("div.ahd", {},
      h("h2.title", {id: "riTitle", "data-i18n": "ri.title"}),
      h("span.sp"),
      h("button.pill", {type: "button", "data-i18n": "pick.fromFile", on: {click: () => chooseFile(fromFile)}}),
      h("button.pill", {type: "button", "data-i18n": "ri.fromLib", on: {click: pickFromLibrary}}),
      h("button.round", {type: "button", "data-i18n-aria": "view.close", "data-i18n-title": "view.close", on: {click: closeReadImage}}, "✕")),
    h("div.ribody", {},
      h("div.ripic", {title: RI.name}, pic),
      h("div.riside", {},
        h("section.risec", {}, h("h3", {"data-i18n": "ri.params"}), metaBox() || h("p.dim", {"data-i18n": "ri.pickFirst"})),
        analyzeBox())),
    h("p.rimsg", {role: "status", "data-kind": RI.kind, text: RI.msg})));
  translate(RI.el);
}

// 把圖拖進生成台（左邊的 #rail）就打開；別的東西先接走的（參考圖格子之類）不管
document.addEventListener("dragover", e => {
  if (!e.defaultPrevented && hasFiles(e) && e.target.closest?.("#rail")) e.preventDefault();
});
document.addEventListener("drop", e => {
  if (e.defaultPrevented || !hasFiles(e) || !e.target.closest?.("#rail")) return;
  e.preventDefault();
  const f = firstFile(e.dataTransfer.files);
  if (!RI.el) openReadImage();
  fromFile(f);                                       // 不是圖片：說只能開哪幾種
});
