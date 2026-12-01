// facebox.js —— 修臉的框：拖曳移動、拖四個角調整大小（使用者 2026-12-01：偵測到的框不夠準時要能改）
// 座標跟找臉一樣是原圖的像素 [x0, y0, x1, y1]；伺服器照樣檢查（server/refine.clean_faces）。
// 這個檔不碰 DOM，測試直接用 node 跑（tests/test_faces.py）。

// part："move" 整個框移動；"nw"、"ne"、"sw"、"se" 拖那個角。dx、dy 是滑鼠從按下到現在移動的原圖像素
// 移動：大小不變，整個框留在圖裡；調整大小：拖的角不越過對角（至少留 min），也不拉出圖外
export function dragBox(box, part, dx, dy, [W, H], min = 8) {
  let [x0, y0, x1, y1] = box;
  if (part === "move") {
    const w = x1 - x0, h = y1 - y0;
    const nx = Math.max(0, Math.min(W - w, x0 + dx)), ny = Math.max(0, Math.min(H - h, y0 + dy));
    return [nx, ny, nx + w, ny + h].map(Math.round);
  }
  if (part.includes("w")) x0 = Math.max(0, Math.min(x1 - min, x0 + dx));
  if (part.includes("e")) x1 = Math.min(W, Math.max(x0 + min, x1 + dx));
  if (part.includes("n")) y0 = Math.max(0, Math.min(y1 - min, y0 + dy));
  if (part.includes("s")) y1 = Math.min(H, Math.max(y0 + min, y1 + dy));
  return [x0, y0, x1, y1].map(Math.round);
}

export const CORNERS = ["nw", "ne", "sw", "se"];
