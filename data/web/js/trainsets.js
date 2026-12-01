// 03 訓練一次練好幾個資料集（使用者要求）：設定的 datasets＝[{dir, repeats}]，每個資料集照自己的「每張重複次數」
// （就是 02 打標的資料集設定，server/train.py 的 clean_sets）。這裡只管清單，不碰畫面（node 測）。資料夾名稱比對不分大小寫（Windows）。

export const same = (a, b) => String(a || "").toLowerCase() === String(b || "").toLowerCase();

// 伺服器給的 {資料夾: 值}（每張重複次數、張數）裡這個資料夾的；沒有是 undefined
export function byDir(map, dir) {
  const m = map || {};
  return dir in m ? m[dir] : Object.entries(m).find(([k]) => same(k, dir))?.[1];
}

// 資料集設定的重複次數；沒設定是 0
export const repOf = (dsRepeats, dir) => Number(byDir(dsRepeats, dir)) || 0;

// 設定裡的資料集清單：以前的設定（設定檔、02 打標的訓練紀錄）只有一個 dataset＋repeats
export function setsOf(cfg) {
  if (Array.isArray(cfg?.datasets)) return cfg.datasets.filter(s => s?.dir).map(s => ({dir: s.dir, repeats: Number(s.repeats) || 0}));
  return cfg?.dataset ? [{dir: cfg.dataset, repeats: Number(cfg.repeats) || 0}] : [];
}

// 每次打開 03 訓練：有設定的照資料集現在的設定（在 02 改了，回 03 要是新的）；都沒有的用 fallback
export function withRepeats(sets, dsRepeats, fallback) {
  return sets.map(s => ({...s, repeats: repOf(dsRepeats, s.dir) || s.repeats || fallback}));
}

// 載入一整套設定（設定檔、02 打標的「用這組設定」）：那次的次數優先，沒記的照資料集設定，再沒有用 fallback
export function fillRepeats(sets, dsRepeats, fallback) {
  return sets.map(s => ({...s, repeats: s.repeats || repOf(dsRepeats, s.dir) || fallback}));
}

// 剛在 02 打標開的資料集：已經在清單裡就照舊（回去改其中一個的標籤再回來），不在就換成只練它
export function from02(sets, dir) {
  return !dir || sets.some(s => same(s.dir, dir)) ? sets : [{dir, repeats: 0}];
}

// 選資料集的視窗：點一下，選了的拿掉、沒選的加在最後（清單照點的順序）
export function toggle(pick, dir) {
  return pick.some(d => same(d, dir)) ? pick.filter(d => !same(d, dir)) : [...pick, dir];
}

// 按「使用」：照選的順序；原本就在清單裡的保留它的次數，新加的用 rep(dir)
export function applyPick(sets, pick, rep) {
  return pick.map(d => sets.find(s => same(s.dir, d)) || {dir: d, repeats: rep(d)});
}

// 試畫要加的觸發詞（伺服器的 trigger_words 同一條規則）：好幾個資料集照順序、不分大小寫去重；dsTriggers＝{資料夾: "a, b"}
export function triggersOf(sets, dsTriggers) {
  const out = [];
  for (const s of sets) {
    for (const w of String(byDir(dsTriggers, s.dir) || "").split(",").map(x => x.trim())) {
      if (w && !out.some(v => v.toLowerCase() === w.toLowerCase())) out.push(w);
    }
  }
  return out;
}

// 要寫回資料集設定的（次數跟資料集設定不一樣的）：[{dir, repeats}]
export function changedReps(sets, dsRepeats) {
  return sets.filter(s => s.repeats && repOf(dsRepeats, s.dir) !== s.repeats);
}
