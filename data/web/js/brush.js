// 筆刷：06 輸出的圖層編輯器（editor.js）與精修的「手稿」（refine.js）共用
// （使用者要求 2026-11-16：手稿的畫筆照輸出頁——不透明度、硬度、筆壓、橡皮擦、滴管都一樣）。
//
// 一筆的畫法：筆觸先蓋在一張遮罩上（editops.stamp：圓形、硬度、筆壓），每動一下重新合成：
// 這一筆開始前的那層＋遮罩×（顏色／擦掉／模糊或銳利過的那一份）。不透明度是整筆一起算，同一筆來回塗不會越疊越深。
// 另外是兩邊一樣的介面零件：設定列的拉桿、筆壓的開關、滴管的放大鏡。
// 從 editor.js 原封搬過來（E.w、E.h 換成這一筆自己的寬高），輸出頁畫出來逐位元相同

import {h} from "./dom.js";
import {dabs, stamp} from "./editops.js";

// 筆刷大小的範圍（底圖的像素）與預設的筆刷；設定各自記在介面偏好（輸出頁 ebrush、手稿 rskbrush）
export const SIZE = [1, 500];
export const BRUSH = {color: "#d04848", size: 24, opacity: 100, hard: 80, pSize: true, pOpacity: false};

const canvasOf = (w, h) => { const c = document.createElement("canvas"); c.width = w; c.height = h; return c; };

// 繪圖筆的壓力 0～1；滑鼠、觸控當作 1
export const pressureOf = e => (e.pointerType === "pen" && e.pressure > 0 ? e.pressure : 1);

// 一筆開始。orig：這一筆開始前的那層（只拿來讀，留給復原）；out：畫到哪一張（跟 orig 一樣大，通常就是畫面上那張）；
// b：筆刷設定；fx：模糊、銳利、仿製印章要換上的那一份；sel：選取範圍（筆觸只留在裡面）；lock：鎖定透明（只改顏色）
export function startStroke({orig, out, tool, b, fx = null, sel = null, lock = false}) {
  const w = out.width, h = out.height;
  return {tool, orig, nc: out, fx, w, h, mask: canvasOf(w, h), md: new ImageData(w, h), dirty: null, tmp: canvasOf(w, h), b,
          last: null, lastPr: null, carry: 0, sel, lock, dyn: {size: !!b.pSize, opacity: !!b.pOpacity}};
}

export function dabTo(st, p, e) {
  const pr = pressureOf(e), p0 = st.lastPr ?? pr;
  const radius = q => Math.max(0.5, st.b.size * (st.dyn.size ? Math.max(0.1, q) : 1) / 2);
  // 模糊、銳利用軟邊，接縫才不明顯
  const hard = ["brush", "eraser", "clone"].includes(st.tool) ? st.b.hard / 100 : 0.3;
  const seg = st.last ? dabs(st.last, p, Math.max(1, radius(pr) * 0.3), st.carry) : {pts: [p], carry: 0};
  const len = st.last ? Math.hypot(p[0] - st.last[0], p[1] - st.last[1]) : 0;
  for (const q of seg.pts) {
    // 兩個回報點之間的筆壓照距離內插，粗細、濃淡才是漸變的
    const qp = len ? p0 + (pr - p0) * Math.hypot(q[0] - st.last[0], q[1] - st.last[1]) / len : pr;
    const box = stamp(st.md.data, st.w, st.h, q[0], q[1], radius(qp), hard, st.dyn.opacity ? qp : 1);
    if (box) st.dirty = st.dirty ? [Math.min(st.dirty[0], box[0]), Math.min(st.dirty[1], box[1]),
                                     Math.max(st.dirty[2], box[2]), Math.max(st.dirty[3], box[3])] : box;
  }
  st.carry = seg.carry;
  st.last = p;
  st.lastPr = pr;
}

// 遮罩改到的那塊寫回 canvas，再重新合成一次
export function flush(st) {
  if (!st.dirty) return;
  const [x0, y0, x1, y1] = st.dirty, m = st.mask.getContext("2d");
  m.putImageData(st.md, 0, 0, x0, y0, x1 - x0 + 1, y1 - y0 + 1);
  if (st.sel) {                                      // 有選取範圍：選取外面的筆觸切掉
    m.save();
    m.beginPath();
    m.rect(x0, y0, x1 - x0 + 1, y1 - y0 + 1);
    m.clip();
    m.globalCompositeOperation = "destination-in";
    m.drawImage(st.sel, 0, 0);
    m.restore();
  }
  st.dirty = null;
  recompose(st);
}

function recompose(st) {
  const ctx = st.nc.getContext("2d"), t0 = st.tmp.getContext("2d");
  ctx.globalCompositeOperation = "copy";
  ctx.globalAlpha = 1;
  ctx.drawImage(st.orig, 0, 0);
  ctx.globalCompositeOperation = "source-over";
  if (st.tool === "eraser") {
    ctx.globalCompositeOperation = "destination-out";
    ctx.globalAlpha = st.b.opacity / 100;
    ctx.drawImage(st.mask, 0, 0);
  } else {
    // 塗色：遮罩換成顏色；模糊／銳利：那一份只留遮罩塗到的地方
    t0.globalCompositeOperation = "copy";
    if (st.tool === "brush") {
      t0.drawImage(st.mask, 0, 0);
      t0.globalCompositeOperation = "source-in";
      t0.fillStyle = st.b.color;
      t0.fillRect(0, 0, st.w, st.h);
    } else {
      t0.drawImage(st.fx, 0, 0);
      t0.globalCompositeOperation = "destination-in";
      t0.drawImage(st.mask, 0, 0);
    }
    t0.globalCompositeOperation = "source-over";
    ctx.globalAlpha = st.tool === "brush" || st.tool === "clone" ? st.b.opacity / 100 : 1;
    if (st.lock) ctx.globalCompositeOperation = "source-atop";   // 鎖定透明：只改顏色，透明度照原本的
    ctx.drawImage(st.tmp, 0, 0);
  }
  ctx.globalAlpha = 1;
  ctx.globalCompositeOperation = "source-over";
}

// ── 設定列的零件 ──
// 拉桿：拖的時候只改數字，放開才存（set(值, 要不要存)）
export function slider(lab, min, max, val, unit, set, id) {
  const n = h("span.mono.rfnum", {text: `${val}${unit}`, id: id ? `${id}Num` : null});
  return h("label.rfbrush", {},
    h("span", {"data-i18n": lab}),
    h("input", {type: "range", min: String(min), max: String(max), step: "1", value: String(val), id, "data-i18n-aria": lab,
                on: {input: e => { n.textContent = `${e.target.value}${unit}`; set(Number(e.target.value), false); },
                     change: e => set(Number(e.target.value), true)}}),
    n);
}

// 筆壓控制哪幾項（大小、濃淡），按一下切換。get()：現在的筆刷設定；set(patch)：改了存起來
export function pressBox(get, set) {
  return h("span.rfbrush.edpress", {"data-i18n-title": "ed.pressHint"},
    h("span", {"data-i18n": "ed.press"}),
    ...[["pSize", "ed.pSize"], ["pOpacity", "ed.pOpacity"]].map(([k, key]) => h("button.pill", {
      type: "button", "aria-pressed": String(!!get()[k]), "data-i18n": key,
      on: {click: e => { set({[k]: !get()[k]}); e.currentTarget.setAttribute("aria-pressed", String(!!get()[k])); }}})));
}

// 色碼；完全透明（吸不到）是 ""
export const hexOf = d => (d[3] ? `#${[d[0], d[1], d[2]].map(v => v.toString(16).padStart(2, "0")).join("")}` : "");

// ── 滴管的放大鏡 ──
// 用滴管（或筆刷時按住 Alt）時，游標旁邊放大附近 11×11 個像素，中間框起來的那格就是點下去會吸到的顏色。
// 下面左半是那格的顏色（＋色碼），右半是現在筆刷的顏色，方便比較
export const LOUPE_N = 11, LOUPE_Z = 12, LOUPE_BAR = 24;
let loupeBuf = null;

export const loupeCanvas = id => h("canvas.edloupe", {id, width: String(LOUPE_N * LOUPE_Z), height: String(LOUPE_N * LOUPE_Z + LOUPE_BAR),
                                                      hidden: true});

// el：放大鏡；p：底圖的像素座標（w×h 外面就藏起來）；sample(ctx, x, y, n)：把 (x, y) 開始 n×n 那塊看得到的樣子畫進 ctx 的 (0, 0)
// （跟吸色取的一樣）；color：現在的筆刷顏色。放在游標右下，碰到邊就換到另一邊（以 el 的父元素為準）
export function drawLoupe(el, e, p, w, hh, sample, color) {
  const px = Math.floor(p[0]), py = Math.floor(p[1]), r = (LOUPE_N - 1) / 2;
  if (px < 0 || py < 0 || px >= w || py >= hh) { el.hidden = true; return; }
  loupeBuf ||= canvasOf(LOUPE_N, LOUPE_N);
  const sc = loupeBuf.getContext("2d", {willReadFrequently: true});
  sc.clearRect(0, 0, LOUPE_N, LOUPE_N);
  sample(sc, px - r, py - r, LOUPE_N);
  sc.globalAlpha = 1;
  const d = sc.getImageData(r, r, 1, 1).data;
  const S = LOUPE_N * LOUPE_Z, ctx = el.getContext("2d");
  for (let y = 0; y < S; y += 6) {                    // 透明的地方看得出來：棋盤格
    for (let x = 0; x < S; x += 6) {
      ctx.fillStyle = ((x + y) / 6) % 2 ? "#c8c8c8" : "#f0f0f0";
      ctx.fillRect(x, y, 6, 6);
    }
  }
  ctx.imageSmoothingEnabled = false;
  ctx.drawImage(loupeBuf, 0, 0, S, S);
  ctx.strokeStyle = "rgba(0, 0, 0, .12)";
  ctx.lineWidth = 1;
  ctx.beginPath();
  for (let k = 1; k < LOUPE_N; k++) {
    ctx.moveTo(k * LOUPE_Z + 0.5, 0); ctx.lineTo(k * LOUPE_Z + 0.5, S);
    ctx.moveTo(0, k * LOUPE_Z + 0.5); ctx.lineTo(S, k * LOUPE_Z + 0.5);
  }
  ctx.stroke();
  ctx.lineWidth = 2;
  ctx.strokeStyle = "#000";
  ctx.strokeRect(r * LOUPE_Z - 1, r * LOUPE_Z - 1, LOUPE_Z + 2, LOUPE_Z + 2);
  ctx.strokeStyle = "#fff";
  ctx.strokeRect(r * LOUPE_Z + 1, r * LOUPE_Z + 1, LOUPE_Z - 2, LOUPE_Z - 2);
  // 下面：吸到的顏色（全透明＝吸不到）｜現在的筆刷顏色
  const hex = hexOf(d);
  ctx.fillStyle = hex || "#808080";
  ctx.fillRect(0, S, S / 2, LOUPE_BAR);
  ctx.fillStyle = color;
  ctx.fillRect(S / 2, S, S / 2, LOUPE_BAR);
  const light = d[3] && (0.299 * d[0] + 0.587 * d[1] + 0.114 * d[2]) > 140;
  ctx.fillStyle = light ? "#000" : "#fff";
  ctx.font = "11px ui-monospace, monospace";
  ctx.textBaseline = "middle";
  ctx.fillText(hex || "—", 6, S + LOUPE_BAR / 2);
  // 放在游標右下；碰到邊就換到另一邊（藏起來時量不到大小，用畫布的大小算）
  const box = el.parentElement, br = box.getBoundingClientRect(), z = br.width / box.offsetWidth || 1;
  const cx = (e.clientX - br.left) / z, cy = (e.clientY - br.top) / z, gap = 20;
  const lx = cx + gap + S > box.offsetWidth ? cx - gap - S : cx + gap;
  const ly = cy + gap + (S + LOUPE_BAR) > box.offsetHeight ? cy - gap - (S + LOUPE_BAR) : cy + gap;
  el.style.left = `${Math.max(0, lx)}px`;
  el.style.top = `${Math.max(0, ly)}px`;
  el.hidden = false;
}
