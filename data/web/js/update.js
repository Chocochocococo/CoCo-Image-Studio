// 有新版時通知（server/updates.py）：開啟 CoCo 時問一次伺服器，有比較新的版本就在右上角放一個提示，
// 點了開 GitHub 的 Release 頁（下載、取代檔案還是使用者自己來）；× 略過這一版（記在介面偏好 updateSkip，出更新的版本會再提示）。
// ⚙ 設定 →「其他」關掉時伺服器不連線、這裡什麼都不放。⚙ 設定 →「關於」也寫（略過了也看得到）

import {get, post} from "./api.js";
import {h} from "./dom.js";
import {t} from "./i18n.js";

export const UPDATE = {latest: "", url: ""};

export async function checkUpdate() {
  try { Object.assign(UPDATE, await get("/api/update")); } catch { /* 查不到就不提示 */ }
  return UPDATE;
}

// 外部網站一律開新分頁（跟 about.js 一樣）
const link = (cls, text) => h(`a.${cls}`, {href: UPDATE.url, target: "_blank", rel: "noopener noreferrer"}, text, " ↗");

// 頂端列的提示；沒有新版或略過了是空的佔位（查完之後換掉同一個 id）。
// 「有新版本」幾個字在窄一點的視窗收起來（base.css 的 .updlong），只留版本號：1280 寬時整句會把模型名稱擠到只剩圓點
export function updateNotice(ui) {
  if (!UPDATE.latest || ui.updateSkip === UPDATE.latest) return h("span", {id: "stUpdate", hidden: true});
  const box = h("div.stat.upd", {id: "stUpdate", title: t("update.new", {v: UPDATE.latest})},
    link("updlink", [h("span.updlong", {text: `${t("update.label")} `}), `v${UPDATE.latest}`]),
    h("button.updx", {type: "button", "aria-label": t("update.skip"), title: t("update.skip"), on: {click: () => {
      ui.updateSkip = UPDATE.latest;
      post("/api/ui", {updateSkip: UPDATE.latest}).catch(() => { /* 只影響下次 */ });
      box.replaceWith(updateNotice(ui));
    }}}, "×"));
  return box;
}

// ⚙ 設定 →「關於」：版本號下面一行
export function updateLine() {
  return UPDATE.latest ? h("p.aboutupd", {}, link("pill.primary", t("about.update", {v: UPDATE.latest}))) : null;
}
