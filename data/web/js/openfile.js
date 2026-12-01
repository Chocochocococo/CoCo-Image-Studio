// 從電腦開啟圖庫外的圖（精修、輸出的「從電腦開啟…」，或把圖拖進來）：先把圖的內容複製一份進圖庫的
// imports 資料夾（server/imports.py），之後跟圖庫的圖一樣用 id 開。伺服器只收內容、不收路徑，原檔不動；
// 同一個檔再開一次用同一份，精修的版本、編輯到一半的工作檔都接得上。

import {post} from "./api.js";
import {h} from "./dom.js";
import {t} from "./i18n.js";

const TYPES = {"image/png": "png", "image/jpeg": "jpeg", "image/webp": "webp"};
const EXT = {png: "png", jpg: "jpeg", jpeg: "jpeg", webp: "webp"};
export const IMAGE_ACCEPT = Object.keys(TYPES).join(",");

const extOf = f => EXT[String(f?.name || "").split(".").pop().toLowerCase()] || "";
// 有些檔案瀏覽器不給類型（type 是空的）：看副檔名
const kindOf = f => TYPES[f?.type] || (!f?.type ? extOf(f) : "");
export const isImage = f => !!kindOf(f);
export const isKra = f => /\.kra$/i.test(f?.name || "");
// 拖進來的東西裡有沒有檔案（拖網頁上的字、圖庫的縮圖不算）
export const hasFiles = e => !!e.dataTransfer?.types?.includes("Files");
// 拖進來的第一個圖片檔（.kra 也算，accept 給的話）
export const firstFile = (list, ok = isImage) => [...(list || [])].find(ok) || null;

export function readDataUrl(file) {
  return new Promise((res, rej) => {
    const r = new FileReader();
    r.onload = () => res(r.result);
    r.onerror = () => rej(r.error);
    r.readAsDataURL(file);
  });
}

// 跳出選檔視窗（一次一個），選了才呼叫 onFile(file)；取消就什麼都不做
let input = null;
export function chooseFile(onFile, accept = IMAGE_ACCEPT) {
  input?.remove();
  const el = h("input", {type: "file", accept, hidden: true, on: {change: () => {
    const f = el.files?.[0];
    el.remove();
    if (input === el) input = null;
    if (f) onFile(f);
  }}});
  input = el;
  document.body.append(el);
  el.click();
}

// 存進圖庫：回傳 {id, filename, existed} 或 {error}
export async function importImage(file) {
  const kind = kindOf(file);
  if (!kind) return {error: t("imp.badType")};
  let data;
  try { data = await readDataUrl(file); } catch (e) { return {error: String(e?.message || e)}; }
  data = data.replace(/^data:[^,]*,/, `data:image/${kind};base64,`);    // 沒有類型的檔：照副檔名補（伺服器照實際內容再認一次）
  return post("/api/import/image", {name: file.name, data}).catch(e => ({error: e.message}));
}
