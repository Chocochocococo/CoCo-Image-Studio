// 分區提示詞：生成台提示詞上方「分區」鈕打開的視窗（使用者的點子，2026-11-17 做）。
// 在畫面上拖曳畫方框，每個方框寫自己的提示詞；生成台的提示詞是整張共用的（畫風、光線、背景、人數）。
// 方框拖曳可以移動、拖四角可以調整大小；上面有幾種常用的排法（左右兩格、三格、上下、四格）。
// 設定存在 settings.json 的 REGIONS（[{box: [x0, y0, x1, y1]（圖的比例 0～1）, prompt}]）與 REGIONS_ON（開關，關掉方框還留著）；
// 送出時（generate.js 的 buildBody）開著才帶。伺服器在 server/regions.py，生成在 core/regions.py（目前只有 SDXL）。

import {h, $} from "./dom.js";
import {t, translate} from "./i18n.js";
import {info} from "./hint.js";
import {attachAC} from "./chips.js";
import {drawRgBtn, genSettings, setGen} from "./generate.js";

export const MAX = 6;            // 跟 core/settings.REGIONS_MAX 一樣
const MIN = 0.03;                // 畫出來的方框最窄是圖的 3%（伺服器擋 2%：太小的畫不出東西）
const RP = {el: null, sel: -1, back: null, drag: null};

// 常用的排法：[x0, y0, x1, y1]
const LAYOUTS = {
  cols2: [[0, 0, 0.5, 1], [0.5, 0, 1, 1]],
  cols3: [[0, 0, 1 / 3, 1], [1 / 3, 0, 2 / 3, 1], [2 / 3, 0, 1, 1]],
  rows2: [[0, 0, 1, 0.5], [0, 0.5, 1, 1]],
  grid4: [[0, 0, 0.5, 0.5], [0.5, 0, 1, 0.5], [0, 0.5, 0.5, 1], [0.5, 0.5, 1, 1]],
};

// 構圖方式：together 一起畫、blend 混合、apart 分開（core/regions.py）
export const COMPOSE = ["together", "blend", "apart"];
export const composeOf = s => COMPOSE.includes(s?.REGIONS_COMPOSE) ? s.REGIONS_COMPOSE : "together";

const items = () => (genSettings()?.REGIONS || []).map(r => ({box: [...r.box], prompt: r.prompt || ""}));
const save = list => setGen("REGIONS", list);
const r4 = v => Math.round(v * 10000) / 10000;
const clamp01 = v => Math.min(1, Math.max(0, v));

// 生成時會不會用到：開著、而且至少有一個方框寫了提示詞（送出時只帶這些）
export function activeRegions(s) {
  if (!s || s.REGIONS_ON === false) return [];
  return (s.REGIONS || []).filter(r => String(r.prompt || "").trim());
}

export function openRegions() {
  RP.back = document.activeElement;
  if (!RP.el) {
    RP.el = h("div.assets", {role: "dialog", "aria-modal": "true", "aria-labelledby": "rgTitle"});
    RP.el.addEventListener("click", e => { if (e.target === RP.el) close(); });
    document.body.append(RP.el);
    document.body.classList.add("viewing");
    addEventListener("keydown", onKey, true);
  }
  RP.sel = Math.min(RP.sel, items().length - 1);
  draw();
}

function close() {
  if (!RP.el) return;
  removeEventListener("keydown", onKey, true);
  RP.el.remove();
  RP.el = null;
  RP.drag = null;
  document.body.classList.remove("viewing");
  drawRgBtn();
  // 打開的那顆鈕剛被換成新的：焦點回到新的那顆
  (RP.back?.isConnected ? RP.back : $("rgBtn"))?.focus?.();
}

function onKey(e) {
  if (e.defaultPrevented) return;
  const typing = e.target instanceof Element && e.target.closest("input, textarea, select");
  if (e.key === "Escape") {
    if ($("acList")) return;                     // 標籤建議開著：先關建議（chips.js 自己處理）
    e.preventDefault();
    e.stopPropagation();
    close();
  } else if ((e.key === "Delete" || e.key === "Backspace") && !typing && RP.sel >= 0) {
    e.preventDefault();
    remove(RP.sel);
  }
}

function remove(i) {
  const list = items();
  list.splice(i, 1);
  save(list);
  RP.sel = Math.min(RP.sel, list.length - 1);
  draw();
}

// ── 畫 ──
function draw() {
  if (!RP.el) return;
  const s = genSettings() || {}, list = items();
  const arch = s.MODEL_ARCH, on = s.REGIONS_ON !== false;
  const W = Number(s.WIDTH) || 1024, H = Number(s.HEIGHT) || 1024;
  RP.el.replaceChildren(h("div.apanel.rgpanel", {},
    h("div.ahd", {},
      h("h2.title", {id: "rgTitle", "data-i18n": "rg.title"}),
      ...info("rg.hint"),
      h("span.sp"),
      h("span.dim.small", {"data-i18n": "rg.use"}),
      h("button.switch", {type: "button", role: "switch", "aria-checked": String(on), "data-i18n-aria": "rg.use",
                          on: {click: () => { setGen("REGIONS_ON", !on); draw(); }}}, h("i")),
      h("button.round", {type: "button", "data-i18n-aria": "view.close", "data-i18n-title": "view.close", on: {click: close}}, "✕")),
    arch && arch !== "sdxl" ? h("p.hint.warn", {"data-i18n": "rg.notSdxl"}) : null,
    h("div.rgbody", {"data-off": on ? null : ""},
      h("div.rgleft", {},
        h("div.rgtools", {},
          h("span.dim.small", {"data-i18n": "rg.layouts"}),
          ...Object.keys(LAYOUTS).map(k => h("button.mini", {type: "button", "data-i18n": `rg.layout.${k}`, on: {click: () => layout(k)}})),
          h("span.sp"),
          list.length ? h("button.mini", {type: "button", "data-i18n": "rg.clear", on: {click: e => {
            const b = e.currentTarget;
            if (b.dataset.arm) { save([]); RP.sel = -1; draw(); }
            else { b.dataset.arm = "1"; b.textContent = t("rg.clearSure"); }
          }}}) : null),
        h("div.rgstage", {}, canvas(list, W, H)),
        h("p.hint", {text: t(list.length >= MAX ? "rg.full" : "rg.drawHint", {n: MAX})}),
        // 構圖方式（core/regions.area_forward）：一起畫（預設，最快、場景最自然）／混合（方框先各自構圖再跟整張融合）／
        // 分開（方框各自構圖，人數最準但像分格）。後兩種慢約三成，所以預設一起畫
        h("div.rgcompose", {},
          h("span.dim.small", {"data-i18n": "rg.compose"}),
          h("div.seg", {role: "group", "data-i18n-aria": "rg.compose"}, COMPOSE.map(k => h("button", {
            type: "button", "aria-pressed": String(composeOf(s) === k), "data-i18n": `rg.compose.${k}`,
            on: {click: () => { setGen("REGIONS_COMPOSE", k); draw(); }}}))),
          h("p.hint", {"data-i18n": `rg.compose.${composeOf(s)}Hint`}))),
      h("div.rgside", {},
        list.length ? h("div.rglist", {role: "list"}, list.map((r, i) => row(r, i)))
          : h("p.dim.small", {"data-i18n": "rg.empty"}),
        list.length < MAX ? h("button.pill.rgadd", {type: "button", "data-i18n": "rg.add", on: {click: () => {
          const l = items();
          const k = l.length * 0.06;
          l.push({box: [r4(0.3 + k), r4(0.2 + k), r4(Math.min(1, 0.7 + k)), r4(Math.min(1, 0.8 + k))], prompt: ""});
          save(l);
          RP.sel = l.length - 1;
          draw();
          focusRow(RP.sel);
        }}}) : null))));
  translate(RP.el);
}

function canvas(list, W, H) {
  const el = h("div.rgcanvas", {tabindex: "0", "data-i18n-aria": "rg.canvas",
                                style: `aspect-ratio: ${W} / ${H}; width: min(100cqw, calc(100cqh * ${W / H}));`,
                                on: {pointerdown: e => down(e, el)}},
    h("span.rgsize.dim.small", {text: `${W} × ${H}`}),
    list.map((r, i) => boxEl(r, i)));
  return el;
}

function boxEl(r, i) {
  return h("div.rgbox", {"data-i": String(i), "data-c": String(i % MAX), "aria-current": i === RP.sel ? "true" : null,
                         style: place(r.box)},
    h("span.rgnum", {text: String(i + 1)}),
    h("span.rgcap", {text: r.prompt.trim() || t("rg.noPrompt")}),
    ...["nw", "ne", "sw", "se"].map(c => h("span.rghandle", {"data-h": c})));
}

const place = b => `left:${b[0] * 100}%;top:${b[1] * 100}%;width:${(b[2] - b[0]) * 100}%;height:${(b[3] - b[1]) * 100}%`;

function row(r, i) {
  const ta = h("textarea.rgtext", {rows: "2", spellcheck: "false", value: r.prompt, "data-i18n-placeholder": "rg.placeholder",
                                   "aria-label": t("rg.boxN", {n: i + 1}),
                                   on: {focus: () => select(i), input: e => {
                                     const l = items();
                                     if (!l[i]) return;
                                     l[i].prompt = e.target.value;
                                     save(l);
                                     const cap = RP.el?.querySelector(`.rgbox[data-i="${i}"] .rgcap`);
                                     if (cap) cap.textContent = e.target.value.trim() || t("rg.noPrompt");
                                   }}});
  attachAC(ta, {mode: "text"});
  return h("div.rgitem", {role: "listitem", "data-c": String(i % MAX), "data-i": String(i), "aria-current": i === RP.sel ? "true" : null},
    h("span.rgnum", {text: String(i + 1)}),
    ta,
    h("button.mini", {type: "button", "aria-label": t("rg.remove", {n: i + 1}), title: t("rg.remove", {n: i + 1}),
                      on: {click: () => remove(i)}}, "✕"));
}

// 選中第 i 個：只換標記，不重畫（打字中的框不能失去焦點）
function select(i) {
  RP.sel = i;
  RP.el?.querySelectorAll(".rgbox, .rgitem").forEach(el => {
    if (Number(el.dataset.i) === i) el.setAttribute("aria-current", "true"); else el.removeAttribute("aria-current");
  });
}

function focusRow(i) {
  RP.el?.querySelector(`.rgitem[data-i="${i}"] textarea`)?.focus();
}

// 常用的排法：照順序換掉前幾個方框的位置（提示詞留著），不夠的補上空的；原本比較多的，多出來的那幾個不動
function layout(key) {
  const l = items();
  LAYOUTS[key].forEach((b, i) => {
    const box = b.map(r4);
    if (l[i]) l[i].box = box; else l.push({box, prompt: ""});
  });
  save(l.slice(0, MAX));
  RP.sel = 0;
  draw();
  focusRow(0);
}

// ── 拖曳：畫新的方框、移動、拖四角調整大小 ──
function at(e, el) {
  const r = el.getBoundingClientRect();
  return [clamp01((e.clientX - r.left) / r.width), clamp01((e.clientY - r.top) / r.height)];
}

function down(e, el) {
  if (e.button !== 0) return;
  const [x, y] = at(e, el);
  const boxDom = e.target.closest(".rgbox");
  const list = items();
  if (boxDom) {
    const i = Number(boxDom.dataset.i);
    const handle = e.target.closest(".rghandle")?.dataset.h;
    RP.drag = {mode: handle ? "size" : "move", i, handle, x, y, box: [...list[i].box], dom: boxDom};
    select(i);
  } else if (list.length < MAX) {
    const dom = h("div.rgbox", {"data-c": String(list.length % MAX), "aria-current": "true", style: place([x, y, x, y])},
      h("span.rgnum", {text: String(list.length + 1)}));
    el.append(dom);
    RP.drag = {mode: "new", x, y, box: [x, y, x, y], dom};
  } else {
    select(-1);
    return;
  }
  e.preventDefault();
  el.focus({preventScroll: true});
  el.setPointerCapture(e.pointerId);
  const move = ev => drag(ev, el);
  const up = ev => {
    el.removeEventListener("pointermove", move);
    el.removeEventListener("pointerup", up);
    el.removeEventListener("pointercancel", up);
    drop(ev, el);
  };
  el.addEventListener("pointermove", move);
  el.addEventListener("pointerup", up);
  el.addEventListener("pointercancel", up);
}

function drag(e, el) {
  const d = RP.drag;
  if (!d) return;
  const [x, y] = at(e, el);
  let [x0, y0, x1, y1] = d.box;
  if (d.mode === "new") {
    [x0, x1] = [Math.min(d.x, x), Math.max(d.x, x)];
    [y0, y1] = [Math.min(d.y, y), Math.max(d.y, y)];
  } else if (d.mode === "move") {
    const w = x1 - x0, hh = y1 - y0;
    x0 = Math.min(1 - w, Math.max(0, x0 + x - d.x));
    y0 = Math.min(1 - hh, Math.max(0, y0 + y - d.y));
    x1 = x0 + w;
    y1 = y0 + hh;
  } else {
    if (d.handle.includes("w")) x0 = Math.min(x, x1 - MIN);
    if (d.handle.includes("e")) x1 = Math.max(x, x0 + MIN);
    if (d.handle.includes("n")) y0 = Math.min(y, y1 - MIN);
    if (d.handle.includes("s")) y1 = Math.max(y, y0 + MIN);
    [x0, y0, x1, y1] = [clamp01(x0), clamp01(y0), clamp01(x1), clamp01(y1)];
  }
  d.now = [x0, y0, x1, y1];
  d.dom.setAttribute("style", place(d.now));
}

function drop(e, el) {
  const d = RP.drag;
  RP.drag = null;
  if (!d) return;
  const b = (d.now || d.box).map(r4);
  const list = items();
  if (d.mode === "new") {
    if (b[2] - b[0] < MIN || b[3] - b[1] < MIN) {          // 只是點一下：不算畫了一個
      d.dom.remove();
      select(-1);
      return;
    }
    list.push({box: b, prompt: ""});
    save(list);
    RP.sel = list.length - 1;
    draw();
    focusRow(RP.sel);
    return;
  }
  if (!d.now || !list[d.i]) return;                          // 點一下方框：只選中
  list[d.i].box = b;
  save(list);
}
