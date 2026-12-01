// 挑一個資料集的視窗：蓋在畫面中間（使用者回饋：從動作列往上長的小視窗，資料集一多就超出畫面）。
// 上面是資料集清單（01 資料集的那些，有封面，多了在框裡捲），下面可以直接打路徑或瀏覽（不存在會建）。
// 圖庫的「加進資料集」與 02 打標的「搬移／複製到…」共用（使用者要求 2026-11-13：資料集之間挑圖搬移或複製）。

import {get} from "./api.js";
import {h} from "./dom.js";
import {t, translate} from "./i18n.js";
import {info} from "./hint.js";
import {closePop} from "./pop.js";
import {pickFolder} from "./setup.js";

// title：標題；hint：說明的鍵（標題旁的 ⓘ）；skip：不列的資料集（02 打標目前開著的那個）；
// modes：給 ["move", "copy"] 就多一排切換，mode 是一開始選哪個；runText(mode)：執行鈕上的字；
// onRun(dir, mode)：按了執行（視窗已經關掉）；onMode(mode)：切換了（記住下次用）
export function datasetDialog({title, hint, skip = "", modes = null, mode = null, runText, onRun, onMode = null}) {
  const back = document.activeElement;
  const el = h("div.assets.confirm", {role: "dialog", "aria-modal": "true", "aria-labelledby": "tdsTitle"});
  const close = () => {
    removeEventListener("keydown", onKey, true);
    el.remove();
    document.body.classList.remove("viewing");
    back?.focus?.();
  };
  // 「瀏覽…」開的資料夾視窗蓋在上面時，Esc 是關它的
  const onKey = e => {
    if (e.key === "Escape" && document.body.lastElementChild === el) { e.preventDefault(); e.stopPropagation(); close(); }
  };
  const input = h("input.find", {type: "text", "data-i18n-placeholder": "lib.dest", "data-i18n-aria": "lib.dest", spellcheck: "false",
                                 on: {input: () => mark()}});
  const list = h("div.tdslist", {role: "list"});
  const mark = () => {
    for (const b of list.children) b.setAttribute("aria-pressed", String(b.dataset.path === input.value.trim()));
  };
  const same = (a, b) => String(a).replace(/[\\/]+$/, "").toLowerCase() === String(b).replace(/[\\/]+$/, "").toLowerCase();
  get("/api/dataset/library").then(d => {
    const items = (d.items || []).filter(it => !it.missing && !(skip && same(it.path, skip)));
    if (!items.length) { list.replaceChildren(h("p.dim.small", {text: t("lib.noDatasets")})); return; }
    if (!input.value) input.value = items[0].path;
    list.replaceChildren(...items.map(it => h("button.tdsitem", {type: "button", title: it.path, "data-path": it.path,
      on: {click: () => { input.value = it.path; mark(); }, dblclick: () => run.click()}},
      h("span.tdscover", {}, it.cover
        ? h("img", {src: `/api/dataset/thumb?dir=${encodeURIComponent(it.path)}&path=${encodeURIComponent(it.cover)}&v=${it.cover_v}`,
                    alt: "", loading: "lazy"}) : null),
      h("span.tdsname", {}, h("b", {text: it.name}), h("span.small.dim", {text: t("dsl.count", {n: it.n, tagged: it.tagged})})),
      h("span.c.small.dim", {text: it.path}))));
    mark();
  }).catch(() => list.replaceChildren());
  let cur = modes ? (modes.includes(mode) ? mode : modes[0]) : null;
  const run = h("button.pill.primary", {type: "button", text: runText(cur), on: {click: () => {
    const dir = input.value.trim();
    if (!dir) { input.focus(); return; }
    close();
    onRun(dir, cur);
  }}});
  const seg = modes ? h("div.seg", {role: "group"}, modes.map(m => h("button", {
    type: "button", "aria-pressed": String(m === cur), "data-i18n": `lib.mode.${m}`,
    on: {click: e => {
      cur = m;
      e.currentTarget.parentElement.querySelectorAll("button").forEach(b => b.setAttribute("aria-pressed", String(b === e.currentTarget)));
      run.textContent = runText(cur);
      onMode?.(cur);
    }}}))) : null;
  const [hintBtn, hintBox] = info(hint);
  el.addEventListener("click", e => { if (e.target === el) close(); });
  el.append(h("div.apanel.cfpanel.tdspanel", {}, ...[
    h("div.rhd", {}, h("h2.title", {id: "tdsTitle", text: title}), hintBtn),
    hintBox,
    seg,
    list,
    h("div.newset", {}, input, h("button.pill", {type: "button", "data-i18n": "set.browse", on: {click: async () => {
      const got = await pickFolder(input.value.trim());
      if (got) { input.value = got; mark(); input.focus(); }
    }}})),
    h("div.sfoot", {}, h("span.sp"),
      h("button.pill", {type: "button", "data-i18n": "cf.cancel", on: {click: close}}), run)].filter(Boolean)));
  translate(el);
  addEventListener("keydown", onKey, true);
  closePop();
  document.body.append(el);
  document.body.classList.add("viewing");
  run.focus();
}
