// 可以收合的資料夾樹：圖庫的「資料夾」篩選（filters.js）與資源庫的資料夾篩選（assets.js）共用（使用者 2026-11-28）。
// 節點是 {v, name, c, kids}：v 是要記住的值、c 是含子資料夾的張數（個數）、kids 照要顯示的順序排好。
// 選了上層＝連子資料夾一起，所以上層選了，底下顯示成已包含、不能單獨點；選上層時拿掉底下已經選的。
// 打字是搜尋任何一層的名字，結果寫完整路徑（上層 › 這層）。展開的狀態放在呼叫的人給的 open（Set），重開時還記得。

import {h} from "./dom.js";
import {lang, t} from "./i18n.js";

const MATCH_MAX = 200;

// v → {node, up: [上層的 v…], trail: [上層的節點…]}
export function indexTree(tops) {
  const m = new Map();
  const walk = (nodes, up, trail) => nodes.forEach(n => {
    m.set(n.v, {node: n, up, trail});
    walk(n.kids || [], [...up, n.v], [...trail, n]);
  });
  walk(tops, [], []);
  return m;
}

// 完整路徑：outputs › 2026-11 › 角色A
export const treePath = (it, label) => [...it.trail, it.node].map(label).join(" › ");

// 選或取消一個：選上層時，底下已經選的拿掉（已經包含在裡面）
export function nextPick(chosen, v, index) {
  return chosen.includes(v) ? chosen.filter(x => x !== v) : [...chosen.filter(x => !index.get(x)?.up.includes(v)), v];
}

// tops：最上層的節點；index：indexTree(tops)；label(n)：顯示的名字；chosen()：現在選了哪些 v；
// choose(list)：換成這些；open：展開的 v（Set）。回傳 [搜尋框, 清單]
export function dirTree({tops, index, label, chosen, choose, open}) {
  for (const v of chosen()) for (const u of index.get(v)?.up || []) open.add(u);
  if (tops.length === 1) open.add(tops[0].v);
  const box = h("div.plist.ftree");
  let needle = "";
  const inherited = it => it.up.some(u => chosen().includes(u));
  const pick = (it, text) => {
    const inh = inherited(it);
    return h("button.fpick", {type: "button", "aria-pressed": String(inh || chosen().includes(it.node.v)),
                              "data-inherited": inh ? "" : null, "aria-disabled": inh ? "true" : null,
                              title: inh ? t("lib.folderInherited") : treePath(it, label),
                              on: {click: () => {
                                if (inh) return;
                                choose(nextPick(chosen(), it.node.v, index));
                                fill();                       // 上層選了或取消，底下的「已包含」跟著換
                              }}},
      h("span", {text}), h("span.c.mono", {text: it.node.c.toLocaleString(lang())}));
  };
  const tree = nodes => h("ul.etree", {}, nodes.map(n => {
    const it = index.get(n.v), has = (n.kids || []).length > 0, isOpen = has && open.has(n.v);
    return h("li", {},
      h("div.erow", {},
        has ? h("button.etog", {type: "button", "aria-expanded": String(isOpen), "aria-label": t(isOpen ? "lib.collapse" : "lib.expand"),
                                on: {click: () => { if (isOpen) open.delete(n.v); else open.add(n.v); fill(); }}},
                isOpen ? "▾" : "▸")
          : h("span.etog"),
        pick(it, label(n))),
      isOpen ? tree(n.kids) : null);
  }));
  const fill = () => {
    const top = box.scrollTop;
    if (needle) {
      const hits = [...index.values()].filter(it => label(it.node).toLowerCase().includes(needle)).slice(0, MATCH_MAX);
      box.replaceChildren(...(hits.length ? [h("ul.etree.eflat", {}, hits.map(it => h("li", {}, pick(it, treePath(it, label)))))]
        : [h("p.dim", {text: t("lib.noFolder")})]));
    } else {
      box.replaceChildren(tops.length ? tree(tops) : h("p.dim", {text: t("lib.noFolder")}));
    }
    box.scrollTop = top;
  };
  fill();
  const find = h("input.find", {type: "search", "data-i18n-placeholder": "lib.find", "data-i18n-aria": "lib.find",
                                on: {input: e => { needle = e.target.value.trim().toLowerCase(); fill(); }}});
  return [find, box];
}
