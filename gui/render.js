function render({ model, el }) {
  let selected = null, pending = null, flipped = false, lastGame = null;

  const style = document.createElement("style");
  style.textContent = `
  .ac-wrap{display:inline-block;font-family:sans-serif}
  .ac-menu{flex-direction:column;gap:10px;align-items:flex-start;padding:12px;min-width:300px}
  .ac-menu button{padding:8px 14px;cursor:pointer;font-size:14px}
  .ac-row{display:flex;gap:8px}
  .ac-hint{font-size:12px;opacity:.7;max-width:320px}
  .ac-board{display:grid;grid-template-columns:repeat(8,60px);grid-template-rows:repeat(8,60px);border:2px solid #444}
  .ac-sq{position:relative;display:flex;align-items:center;justify-content:center;cursor:pointer;user-select:none}
  .ac-sq svg{width:100%;height:100%;pointer-events:none}
  .ac-light{background:#f0d9b5}.ac-dark{background:#b58863}
  .ac-last{box-shadow:inset 0 0 0 30px rgba(255,235,59,.35)}
  .ac-boom{box-shadow:inset 0 0 0 30px rgba(255,60,0,.45)}
  .ac-sel{box-shadow:inset 0 0 0 30px rgba(80,200,80,.5)}
  .ac-dot::after{content:"";position:absolute;width:18px;height:18px;border-radius:50%;background:rgba(0,0,0,.28);pointer-events:none}
  .ac-cap::after{width:54px;height:54px;background:none;border:5px solid rgba(0,0,0,.3);box-sizing:border-box}
  .ac-coord{position:absolute;font-size:10px;color:rgba(0,0,0,.55);font-weight:bold;pointer-events:none}
  .ac-bar{margin-top:8px;display:flex;gap:8px;align-items:center;flex-wrap:wrap}
  .ac-bar button{padding:4px 10px;cursor:pointer}
  .ac-status{margin-top:6px;font-size:14px}
  .ac-promo{margin-top:6px;font-size:14px;display:flex;align-items:center;gap:4px}
  .ac-promo button{width:54px;height:54px;padding:0;cursor:pointer;background:#b58863;border:1px solid #444}
  .ac-promo button svg{width:100%;height:100%}
  `;

  const btn = (label, fn) => {
    const b = document.createElement("button");
    b.textContent = label; b.onclick = fn; return b;
  };

  const wrap = document.createElement("div"); wrap.className = "ac-wrap";
  const menuEl = document.createElement("div"); menuEl.className = "ac-menu";
  const gameEl = document.createElement("div");
  const boardEl = document.createElement("div"); boardEl.className = "ac-board";
  const promoEl = document.createElement("div"); promoEl.className = "ac-promo";
  const statusEl = document.createElement("div"); statusEl.className = "ac-status";
  const bar = document.createElement("div"); bar.className = "ac-bar";
  const retryBtn = btn("Retry AI", () => model.send({type: "retry"}));
  bar.append(
    btn("Undo", () => model.send({type: "undo"})),
    btn("Restart", () => model.send({type: "reset"})),
    btn("Flip board", () => { flipped = !flipped; draw(); }),
    btn("Menu", () => model.send({type: "menu"})),
    retryBtn
  );
  gameEl.append(boardEl, promoEl, statusEl, bar);
  wrap.append(style, menuEl, gameEl);
  el.appendChild(wrap);

  function parseFen(fen) {
    const map = {};
    fen.split(" ")[0].split("/").forEach((row, i) => {
      let f = 0;
      for (const ch of row) {
        if (/\d/.test(ch)) f += +ch;
        else { map["abcdefgh"[f] + (8 - i)] = ch; f++; }
      }
    });
    return map;
  }

  function drawMenu(s) {
    menuEl.innerHTML = "";
    const h = document.createElement("h3"); h.textContent = "Atomic chess"; h.style.margin = "0";
    const pvp = btn("Play against another player", () => model.send({type: "start", mode: "pvp"}));
    const aiTitle = document.createElement("div"); aiTitle.textContent = "Play against the AI as:";
    const row = document.createElement("div"); row.className = "ac-row";
    for (const [label, color] of [["White", "white"], ["Black", "black"], ["Random", "random"]]) {
      const b = btn(label, () => model.send({type: "start", mode: "ai", color}));
      b.disabled = !s.has_ai;
      row.appendChild(b);
    }
    menuEl.append(h, pvp, aiTitle, row);
    if (!s.has_ai) {
      const hint = document.createElement("div"); hint.className = "ac-hint";
      hint.textContent = "No AI defined. Create the widget with AtomicBoardWidget(ai=my_function) or assign w.ai = my_function.";
      menuEl.appendChild(hint);
    }
  }

  function send(uci) {
    selected = null; pending = null;
    model.send({type: "move", uci});
  }

  function onClick(sq) {
    const s = model.get("state");
    if (s.over || s.thinking || pending) return;
    const legal = s.legal;
    if (selected && (legal[selected] || []).includes(sq)) {
      const key = selected + sq;
      if (s.promos.includes(key)) { pending = key; draw(); }
      else send(key);
      return;
    }
    selected = (sq in legal && sq !== selected) ? sq : null;
    draw();
  }

  function draw() {
    const s = model.get("state");
    const svgs = model.get("pieces");
    if (!s || !s.fen || !svgs) return;

    const inMenu = s.mode === "menu";
    menuEl.style.display = inMenu ? "flex" : "none";
    gameEl.style.display = inMenu ? "none" : "block";
    if (inMenu) { drawMenu(s); return; }

    if (s.game_id !== lastGame) {
      lastGame = s.game_id;
      flipped = (s.mode === "ai" && s.human === "black");
    }
    retryBtn.style.display = s.error ? "inline-block" : "none";

    const pieces = parseFen(s.fen);
    const targets = selected ? (s.legal[selected] || []) : [];
    boardEl.innerHTML = "";
    for (let i = 0; i < 8; i++) for (let j = 0; j < 8; j++) {
      const rank = flipped ? i + 1 : 8 - i;
      const file = flipped ? 7 - j : j;
      const sq = "abcdefgh"[file] + rank;
      const d = document.createElement("div");
      d.className = "ac-sq " + ((file + rank) % 2 === 1 ? "ac-light" : "ac-dark");
      if (s.last.includes(sq)) d.classList.add("ac-last");
      if (s.boom.includes(sq)) d.classList.add("ac-boom");
      if (sq === selected) d.classList.add("ac-sel");
      if (targets.includes(sq)) {
        d.classList.add("ac-dot");
        if (pieces[sq]) d.classList.add("ac-cap");
      }
      const p = pieces[sq];
      if (p) d.insertAdjacentHTML("beforeend", svgs[p]);
      if (j === 0) { const c = document.createElement("span"); c.className = "ac-coord"; c.style.cssText = "top:1px;left:2px"; c.textContent = rank; d.appendChild(c); }
      if (i === 7) { const c = document.createElement("span"); c.className = "ac-coord"; c.style.cssText = "bottom:1px;right:3px"; c.textContent = "abcdefgh"[file]; d.appendChild(c); }
      d.onclick = () => onClick(sq);
      boardEl.appendChild(d);
    }
    promoEl.innerHTML = "";
    if (pending) {
      promoEl.append("Promote to: ");
      const white = s.turn === "white";
      for (const l of ["q", "r", "b", "n"]) {
        const b = document.createElement("button");
        b.innerHTML = svgs[white ? l.toUpperCase() : l];
        b.onclick = () => send(pending + l);
        promoEl.appendChild(b);
      }
    }
    statusEl.textContent = s.status;
  }

  model.on("change:state", () => { selected = null; pending = null; draw(); });
  model.on("change:pieces", draw);
  draw();
}
export default { render };

