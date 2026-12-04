// The Map page of the Pools tab: the serving pool on one page, from GET pool. It uses pool.js's helpers.
const MAP_COLORS = ["#34d399", "#60a5fa", "#fbbf24", "#a78bfa", "#f472b6", "#22d3ee", "#fb923c", "#a3e635"];
const MAP_CARD = 158;
const MAP_GAP = 86;
const MAP_KINDS = {lan: ["LAN", "solid"], direct: ["Internet", "dotted"], relayed: ["Relayed", "dashed"]};
const MAP_LINES = {good: "var(--ln-good)", slow: "var(--ln-slow)", none: "var(--ln-none)", bad: "var(--ln-bad)"};
const MAP_ARROW = `<svg class="ah" viewBox="0 0 10 12" aria-hidden="true"><path d="M0 0L10 6L0 12Z"/></svg>`;
const MAP_ARROW_BACK = MAP_ARROW.replace('class="ah"', 'class="ah back"');
const MAP_CUT = `<svg class="cut" viewBox="0 0 24 24" aria-hidden="true"><path d="M6 6L18 18M18 6L6 18" stroke="currentColor" stroke-width="2"/></svg>`;
const MAP_NETS = ["var(--net-1)", "var(--net-2)", "var(--net-3)"];
const MAP_BACK = `<button class="panel__back" type="button" data-choose="">Back to the pool</button>`;
let mapView = null, mapWidth = 0, mapIds = [], mapHover = null, mapSize = null, mapChosen = null, mapFold = {}, mapInvite = "";

/**
 * Draws the Map from one GET pool answer: the head with the model and Add PCs, the totals, the invite, the chain with
 * its network outlines, the delay line and the layer strip, the shelf and the panel, lit up again for the PC or link
 * under the pointer or chosen. Rows or Stops is the one chosen last.
 */
function drawMap(p) {
  const {pool, model} = servingOf(p), rows = mapRows(p), el = $("pool-map-chain");
  mapView ||= store.get("poolMap", "rows") === "stops" ? "stops" : "rows";
  mapIds = rows.map((r) => r.id);
  $("pool-map-head").innerHTML = `<h2 class="card-title" id="pool-map-title">${esc((pool && pool.name) || POOL_SERVING)}</h2>
    ${model.name ? `<button class="model-btn" type="button" data-choose="model" title="${modelText(model.name, model)}">${esc(model.name)}</button>` : ""}
    <div class="seg map-view" role="radiogroup" aria-label="Chain">${[["rows", "Rows"], ["stops", "Stops"]].map(([k, text]) =>
      `<button type="button" role="radio" data-view="${k}" aria-checked="${k === mapView}">${text}</button>`).join("")}</div>
    ${p.invite ? "" : `<button class="st-btn st-btn--secondary pool-btn-sm" type="button" data-act="invite" aria-disabled="${memberBlocked("invite")}">+ Add PCs</button>`}`;
  $("pool-map-totals").innerHTML = totalsHtml(p, model);
  drawMapInvite(p);
  el.innerHTML = mapView === "stops" ? stopsHtml(p, rows) : rowsHtml(p, rows, perRow(rows.length, el.clientWidth || 0));
  $("pool-map-delay").innerHTML = delayHtml(p, rows) + legendHtml(p, rows);
  $("pool-map-strip").innerHTML = stripHtml(rows, model.layers);
  drawNets(el.querySelector(".chain"), mapNets(p.links || [], mapIds));
  drawShelf(p);
  drawSide(p);
  mapFocus();
  mapWidth = el.clientWidth;
  mapSize ||= new ResizeObserver(() => el.clientWidth !== mapWidth && mapAgain());
  mapSize.observe(el);
  $("pool-page-map").onclick = mapClick;
  $("pool-shelf-q").oninput = () => drawShelf(poolState);
}

/**
 * Handles a click on the Map page: Rows or Stops, the actions (the older pages' own: tests, the benchmark, members
 * and the invite, empty for the server's own address), the sheet's buttons, and choosing a PC, a link or the model.
 */
function mapClick(e) {
  const t = e.target, view = t.closest("[data-view]"), test = t.closest("[data-check]"), act = t.closest("[data-act]");
  const pick = t.closest("[data-choose], #pool-mapcard [data-k]");
  if (view) {
    mapView = view.dataset.view;
    store.set("poolMap", mapView);
    drawMap(poolState);
  } else if (test) {
    startPoolCheck(JSON.parse(test.dataset.check), test);
  } else if (t.closest("[data-bench]")) {
    openOneBench();
  } else if (t.closest("#pool-map-copy")) {
    copyPoolText($("pool-map-line").textContent, $("pool-map-copied"));
  } else if (act && act.dataset.act === "invite") {
    if (!memberBlocked("invite")) sendMembers({invite: {}});
  } else if (act) {
    membersClick(e);
  } else if (t.closest("#pool-sheet-toggle")) {
    openSheet(!$("pool-map-panel").classList.contains("open"));
  } else if (t.closest("#pool-sheet-close")) {
    mapChoose(null);
  } else if (pick) {
    mapChoose((pick.dataset.choose ?? pick.dataset.k).replace(/^seg:/, "pc:"));
  }
}

/**
 * Chooses a PC, a link or the model ("pc:ID", "link:ID", "model") for the panel and keeps its part of the Map lit; the
 * one chosen already, or nothing, lets go.
 */
function mapChoose(key) {
  mapChosen = key && key !== mapChosen ? key : null;
  drawSide(poolState);
  mapFocus();
  showPoolCheck(poolState.check);
  openSheet(Boolean(mapChosen));
}

/** Opens or closes the panel's sheet on a phone, and scrolls the chosen card into sight above it. */
function openSheet(open) {
  $("pool-map-panel").classList.toggle("open", open);
  $("pool-map-work").classList.toggle("sheet-open", open);
  $("pool-sheet-toggle").setAttribute("aria-expanded", String(open));
  if (open && matchMedia("(max-width: 900px)").matches) $("pool-page-map").querySelector(".on")?.scrollIntoView({block: "start"});
}

addEventListener("keydown", (e) => {
  if (poolShown !== "map" || document.querySelector("dialog[open]")) return;
  const card = ["Enter", " "].includes(e.key) && e.target.closest?.("#pool-mapcard [data-k][tabindex]");
  if (card) {
    e.preventDefault();
    mapChoose(card.dataset.k);
  } else if (e.key === "Escape" && mapChosen) {
    mapChoose(null);
  }
});
addEventListener("toggle", (e) => {
  if (e.target.matches?.("#pool-shelf .group") && !$("pool-shelf-q").value.trim()) mapFold[e.target.dataset.group] = e.target.open;
}, true);

/**
 * Draws the shelf: the PCs of the pool that are not in the chain, in groups that fold (open by default below eight PCs)
 * and are left out when empty, with the search field from eight PCs on. Nothing when every PC is in the chain.
 */
function drawShelf(p) {
  const waiting = p.waiting || [], off = p.pcs.filter((pc) => pc.approved && !mapIds.includes(pc.id));
  const many = p.pcs.length + waiting.length >= 8, q = many ? $("pool-shelf-q").value.trim().toLowerCase() : "";
  const named = (list) => list.filter((pc) => pc.name.toLowerCase().includes(q));
  const groups = [["wait", "Waiting for approval", named(waiting)], ["ready", "On standby", named(off.filter((pc) => !mapDown(pc)))],
                  ["down", "Not answering", named(off.filter(mapDown))]].filter(([, , list]) => list.length);
  $("pool-shelf").hidden = !waiting.length && !off.length;
  $("pool-shelf-find").hidden = !many;
  $("pool-shelf-groups").innerHTML = groups.map(([key, title, list]) => `<details class="group" data-group="${key}"${(mapFold[key] ?? !many) || q ? " open" : ""}>
      <summary>${icon("chevron", "st-icon st-icon--sm st-chev")}${title} <span class="count">${list.length}</span></summary>
      <div class="chips">${list.map((pc) => chipHtml(p, pc, key)).join("")}</div></details>`).join("") || `<p class="empty">No PC by that name.</p>`;
}

/**
 * Returns one PC on the shelf: its name, which opens its panel, and by group the id to compare with Approve and Refuse,
 * Try again, or its room (one short line when it holds no layer).
 */
function chipHtml(p, pc, group) {
  const i = p.pcs.indexOf(pc), name = `<button class="chip__name" type="button" data-choose="pc:${esc(pc.id)}">${esc(pc.name)}</button>`;
  const room = group === "ready" && Number.isInteger(pc.room) ? pc.room : null;
  const body = group === "wait" ? `<span class="small muted">Id it printed</span><code class="code">${esc(pc.id)}</code>
      <div class="chip__acts">${memberButtonHtml("approve", pc, "Approve", true)}${memberButtonHtml("refuse", pc, "Refuse")}</div>`
    : group === "down" ? `<div class="chip__acts">${tryHtml(pc)}</div>` : room === 0 ? `<span class="chip__why bad">No room for a layer</span>` : "";
  return `<div class="chip"${i < 0 ? "" : ` style="--c:${MAP_COLORS[i % MAP_COLORS.length]}"`}>
    <div class="chip__top">${name}${room ? `<span class="muted small right">room ${room}</span>` : ""}</div>${body}</div>`;
}

/** Returns Try again for a PC that does not answer: the PCs page's test of it and its links, which reads it again. */
function tryHtml(pc) {
  return checkButtonHtml("Try again", {pcs: [pc.id]}, `Try ${pc.name} again`);
}

/**
 * Draws the panel beside the Map (a sheet on a phone): the chosen PC, link or model, else the pool. A choice that is no
 * longer on the page lets go.
 */
function drawSide(p) {
  const [kind, id] = (mapChosen || "").split(":"), {pool, model} = servingOf(p);
  const pc = kind === "pc" && [...p.pcs, ...(p.waiting || [])].find((x) => x.id === id), link = kind === "link" && mapIds.indexOf(id) > 0;
  if (!pc && !link && kind !== "model") mapChosen = null;
  $("pool-map-side").innerHTML = pc ? pcSide(p, pc) : link ? linkSide(p, id) : mapChosen ? modelSide(p) : poolSide(p);
  $("pool-sheet-title").textContent = pc ? pc.name : link ? "Link" : mapChosen ? model.name : (pool && pool.name) || POOL_SERVING;
}

/**
 * Returns the pool's panel: prose as measured while serving, else as estimated, the five figures and this layout's
 * totals behind a closed "All figures", and Benchmark when the pool can be benchmarked.
 */
function poolSide(p) {
  const {pool, model} = servingOf(p);
  if (!pool) return "";
  const serving = {applied: true, ...pool}, names = Object.fromEntries(p.pcs.map((pc) => [pc.id, pc.name]));
  const seen = (pool.measured || {}).prose_tok_s, est = pool.estimate && pool.estimate.ok && pool.estimate.prose_tok_s;
  const stat = seen != null ? [fmt(seen, 1), "tok/s prose"] : est ? [rangeText(est, 1), "tok/s prose, estimated"] : null;
  return `<h2>${esc(pool.name || POOL_SERVING)}</h2>
    ${stat ? `<div class="stat"><strong>${stat[0]}</strong><span class="muted">${stat[1]}</span></div>` : ""}
    <details class="more"><summary>All figures</summary>${poolFiguresHtml(serving, noEstimateText(p, serving), names, benchOf(p, serving))}
      <p class="small muted">This layout: ${totalsHtml({...p, pcs: mapRows(p).map((r) => r.pc)}, model)}</p></details>
    ${benchRefusal(p, pool) ? "" : `<div class="btns"><button class="st-btn st-btn--secondary pool-btn-sm" type="button" data-bench
      aria-disabled="${poolBenching() || poolBenchSending}">Benchmark</button></div>`}`;
}

/**
 * Returns a PC's panel: its state, its facts (cards, RAM, room and what limits it, its layers, its link from the PC
 * before it, or from this PC when it is not in the chain) and its actions. A waiting PC shows its id to compare.
 */
function pcSide(p, pc) {
  const {model} = servingOf(p), rows = mapRows(p), i = mapIds.indexOf(pc.id), here = pc.id === p.self;
  const waiting = (p.waiting || []).includes(pc), down = !waiting && mapDown(pc);
  const [tone, state] = waiting ? ["queued", "Waiting for approval"] : down ? ["error", "Not answering"]
    : i >= 0 ? ["generating", "Serving"] : ["", "On standby"];
  const prev = i > 0 ? rows[i - 1].pc : i < 0 && !here && !waiting ? pcOf(p.pcs, p.self) : null;
  const facts = waiting ? [["Joined", esc(clock(pc.at))]] : [
    ["Cards", (pc.gpus || []).map(gpuText).join(" + ") || "Unknown"], ["RAM", pc.ram_mib ? gbText(pc.ram_mib) : "Unknown"],
    ["Room", roomText(pc.room, model.layers)], ...(i >= 0 && rows[i].n != null ? [["Layers", `${rows[i].a} to ${rows[i].b}`]] : []),
    ...(prev ? [[`Link from ${esc(prev.name)}`, linkText(p, prev, pc)]] : [])];
  const acts = waiting ? memberButtonHtml("approve", pc, "Approve", true) + memberButtonHtml("refuse", pc, "Refuse")
    : (down ? tryHtml(pc) : "") + (here ? "" : memberButtonHtml("remove", pc, "Remove"));
  return `${MAP_BACK}<h2>${esc(pc.name)}${here ? ` <span class="muted small">this PC</span>` : ""}</h2>
    <span class="st-badge${tone && ` st-badge--${tone}`}">${state}</span>
    ${waiting ? `<div class="need">Approve if it printed<code class="big-code">${esc(pc.id)}</code></div>` : ""}
    ${pc.room === 0 ? `<p class="need bad">Its RAM holds no layer of ${esc(model.name)}.</p>` : ""}
    <dl class="pool-specs">${facts.map(([k, v]) => `<dt>${k}</dt><dd>${v}</dd>`).join("")}</dl>
    ${acts && `<div class="btns">${acts}</div>`}`;
}

/** Returns a PC's room in layers and what sets it: the whole model, else its RAM. */
function roomText(room, layers) {
  if (room == null) return "Unknown";
  return room ? `${room} layers, ${room >= layers ? "the whole model" : "set by its RAM"}` : "None";
}

/** Returns the link between two PCs in a few words: broken, not tested, or its kind and ping. */
function linkText(p, a, b) {
  const k = mapLink(p, {id: a.id, pc: a}, {id: b.id, pc: b});
  return k.down ? "Broken" : !k.tested ? "Not tested" : `${k.kind}, ${fmt(k.l.ping_ms, 1)} ms`;
}

/** Returns a link's panel: its state and kind, its test result, and Test again (the PCs page's test of that pair). */
function linkSide(p, id) {
  const rows = mapRows(p), i = mapIds.indexOf(id), a = rows[i - 1], b = rows[i], k = mapLink(p, a, b), l = k.l;
  const [tone, word] = k.down ? ["error", "Broken"] : !k.tested ? ["", "Not tested"] : [l.kind === "lan" ? "generating" : "queued", k.kind];
  const down = [a, b].find((r) => mapDown(r.pc));
  return `${MAP_BACK}<h2>${esc(a.pc.name)} and ${esc(b.pc.name)}</h2>
    <span class="st-badge${tone && ` st-badge--${tone}`}">${word}</span>
    ${down ? `<p class="need bad">${esc(down.pc.name)} is not answering.</p>` : ""}
    ${k.tested && !k.down ? `<dl class="pool-specs"><dt>Ping</dt><dd>${fmt(l.ping_ms, 1)} ms there and back</dd>
      <dt>Each way</dt><dd>${mbitText(l.mbit || []) || "Not measured"}</dd><dt>Tested</dt><dd>${esc(clock(l.tested_at))} ${badgeHtml(l.state)}</dd></dl>` : ""}
    <div class="btns">${checkButtonHtml(k.tested ? "Test again" : "Test", {pair: [a.id, b.id]}, `Test the link from ${a.pc.name} to ${b.pc.name}`)}</div>`;
}

/** Returns the model's panel: its size, its layers and a layer's size, and the room each counted PC has against what it needs. */
function modelSide(p) {
  const {model} = servingOf(p), pcs = mapCounted(p), room = pcs.reduce((sum, pc) => sum + (pc.room || 0), 0);
  return `${MAP_BACK}<h2>${esc(model.name)}</h2>
    <dl class="pool-specs"><dt>Size</dt><dd>${model.bytes ? `${gb(model.bytes, 0)} GB` : "Unknown"}</dd><dt>Layers</dt><dd>${model.layers ?? "Unknown"}</dd>
      ${model.bytes && model.layers ? `<dt>A layer</dt><dd>About ${gb(model.bytes / model.layers, 1)} GB</dd>` : ""}</dl>
    <h3>Room ${room} · needs ${model.layers ?? "?"}</h3>
    <dl class="rooms">${pcs.map((pc) => `<dt>${esc(pc.name)}</dt><dd>${pc.room ?? "?"}</dd>`).join("")}</dl>`;
}

/**
 * Draws the Add PCs box while an invite is open: the join command to copy while the Map holds the invite (it is shown
 * once, as text only), else until when it is open; Close cancels it. Drawn only when that changes, so Copy keeps focus.
 */
function drawMapInvite(p) {
  const open = p && p.invite, text = open && poolInvite && poolShown === "map" ? poolInvite.text : "", key = JSON.stringify([open, text]);
  if (key === mapInvite) return;
  mapInvite = key;
  $("pool-map-invite").innerHTML = !open ? "" : `<div class="joinbox"><div class="join-top"><h3>Add a PC</h3>
      <span class="pool-trust m">Open until ${esc(clock(open.until))}</span>
      <button class="st-btn st-btn--secondary pool-btn-sm" type="button" data-act="cancel" aria-label="Close the invite">Close</button></div>
    ${text ? `<div class="join-line"><code id="pool-map-line"></code>
      <button class="st-btn st-btn--secondary pool-btn-sm" type="button" id="pool-map-copy">Copy</button></div>
      <p class="small muted">On the new PC, in its terminal folder. One PC per invite. <span id="pool-map-copied" role="status"></span></p>`
      : `<p class="small muted">Shown once: close it and add again for a new line.</p>`}</div>`;
  if (text) $("pool-map-line").textContent = `python tools/stage_join.py join ${text}`;
}

/** Draws the Map again while it is shown, when the chain's width changes or once the page's font has loaded. */
const mapAgain = () => poolState && poolShown === "map" && drawMap(poolState);
document.fonts?.ready.then(mapAgain);

/**
 * Returns the runs of neighbouring PCs in the chain that are on one network, PCs joined by LAN links being one network,
 * each with its network's number in chain order: a chain that leaves a network and comes back has one run per visit.
 * None when the whole chain is one network.
 */
function mapNets(links, ids) {
  const up = {}, top = (id) => (up[id] ? top(up[id]) : id);
  for (const l of links.filter((l) => l.kind === "lan")) {
    const a = top(l.a), b = top(l.b);
    if (a !== b) up[a] = b;
  }
  const nets = ids.map(top), order = [...new Set(nets)];
  if (order.length < 2) return [];
  return ids.reduce((runs, id, i) => {
    if (i && nets[i] === nets[i - 1]) runs[runs.length - 1].ids.push(id);
    else runs.push({net: order.indexOf(nets[i]), ids: [id]});
    return runs;
  }, []);
}

/**
 * Draws one rounded outline around each run of PCs on one network, around their cards and the links between them, with
 * the network's name on its edge where no link's words are. Each two neighbours get an outer and an inner box, so the
 * boxes of a run merge into one outline, also around a turn of the path. Nothing while the chain is hidden: it has no size.
 */
function drawNets(el, runs) {
  if (!runs.length || !el?.offsetParent) return;
  const box = el.getBoundingClientRect(), pad = 9, line = 2, spots = [];
  const rectOf = (id) => {
    const r = el.querySelector(`[data-stop="${CSS.escape(id)}"], .pc[data-id="${CSS.escape(id)}"]`).getBoundingClientRect();
    return {x: r.left - box.left, y: r.top - box.top, r: r.right - box.left, b: r.bottom - box.top};
  };
  const both = (p, q) => ({x: Math.min(p.x, q.x), y: Math.min(p.y, q.y), r: Math.max(p.r, q.r), b: Math.max(p.b, q.b)});
  const grow = (q, d, rx) => `x="${q.x - d}" y="${q.y - d}" width="${q.r - q.x + 2 * d}" height="${q.b - q.y + 2 * d}" rx="${rx}"`;
  const shapes = runs.map(({net, ids}) => {
    const boxes = ids.map(rectOf), parts = boxes.length === 1 ? boxes : boxes.slice(1).map((q, i) => both(boxes[i], q));
    const top = parts.reduce((a, q) => (q.y < a.y || (q.y === a.y && q.x < a.x) ? q : a));
    const low = parts.reduce((a, q) => (q.b > a.b || (q.b === a.b && q.x < a.x) ? q : a));
    const at = [[top.x - pad + 12, top.y - pad + 1, 0], [top.r + pad - 12, top.y - pad + 1, 1],
                [low.x - pad + 12, low.b + pad - 1, 0], [low.r + pad - 12, low.b + pad - 1, 1]];
    spots.push(mapView === "stops" ? at.slice(1) : at);
    return `<g style="--net:${MAP_NETS[net % MAP_NETS.length]}" data-net="${net}" data-pcs="${ids.join(",")}">${parts.map((q) =>
      `<rect class="o" ${grow(q, pad, 14)}/>`).join("")}${parts.map((q) => `<rect class="i" ${grow(q, pad - line, 12)}/>`).join("")}</g>`;
  });
  el.insertAdjacentHTML("afterbegin", `<svg class="nets" width="${el.scrollWidth}" height="${el.scrollHeight}" aria-hidden="true">${shapes.join("")}</svg>${runs.map(({net}) =>
    `<span class="net-tag" style="--net:${MAP_NETS[net % MAP_NETS.length]}">Network ${net + 1}</span>`).join("")}`);
  const words = [...el.querySelectorAll(".lk .ln, .lk .lab")].map((n) => n.getBoundingClientRect()).filter((r) => r.width > 4);
  el.querySelectorAll(".net-tag").forEach((tag, i) => {
    const w = tag.offsetWidth, h = tag.offsetHeight;
    const clear = ([x, y, right]) => {
      const left = box.left + x - (right ? w : 0), top = box.top + y - h / 2;
      return !words.some((r) => r.left < left + w + 6 && r.right > left - 6 && r.top < top + h + 2 && r.bottom > top - 2);
    };
    const [x, y, right] = spots[i].find(clear) || spots[i][0];
    Object.assign(tag.style, {left: `${x - (right ? w : 0)}px`, top: `${y}px`});
  });
}

/**
 * Returns what a PC or link lights up, as data-k keys: a PC, or its part of the strip, its two links, its neighbours and
 * its part; a link its two PCs and their parts. Null for anything else, and in a chain of one.
 */
function mapLit(key, ids) {
  const [kind, id] = (key || "").split(":"), i = ids.indexOf(id);
  if (i < 0 || ids.length < 2 || !["pc", "seg", "link"].includes(kind) || (kind === "link" && i === 0)) return null;
  if (kind === "link") return new Set([`link:${id}`, `pc:${id}`, `pc:${ids[i - 1]}`, `seg:${id}`, `seg:${ids[i - 1]}`]);
  const lit = new Set([`pc:${id}`, `seg:${id}`]);
  if (i > 0) lit.add(`link:${id}`).add(`pc:${ids[i - 1]}`);
  if (i < ids.length - 1) lit.add(`link:${ids[i + 1]}`).add(`pc:${ids[i + 1]}`);
  return lit;
}

/**
 * Lights up what belongs to the PC or link under the pointer or in focus, else to the one chosen, and greys the rest of
 * the Map. The chosen PC, link or model is marked wherever it shows.
 */
function mapFocus() {
  const card = $("pool-mapcard"), lit = mapLit(mapHover || mapChosen, mapIds);
  card.classList.toggle("focus", Boolean(lit));
  card.querySelectorAll("[data-k]").forEach((e) => e.classList.toggle("lit", Boolean(lit) && lit.has(e.dataset.k)));
  $("pool-page-map").querySelectorAll("[data-k], [data-choose]").forEach((e) => {
    e.classList.toggle("on", (e.dataset.choose ?? e.dataset.k) === mapChosen);
    if (e.dataset.choose) e.setAttribute("aria-pressed", String(e.dataset.choose === mapChosen));
  });
}

/** Follows the pointer and the keyboard focus over the Map. */
function mapPoint(e) {
  const k = e.target.closest?.("#pool-mapcard [data-k]")?.dataset.k || null;
  if (k !== mapHover) {
    mapHover = k;
    mapFocus();
  }
}
addEventListener("mouseover", mapPoint);
addEventListener("focusin", mapPoint);

/**
 * Returns the serving pool's approved PCs in chain order, each with its colour and its layers (first, last, count),
 * the layers null when the cuts do not match the PCs.
 */
function mapRows(p) {
  const {pool} = servingOf(p);
  if (!pool) return [];
  const ids = poolLinks(pool, p.pcs, "chain").ok, ranges = layerRanges(pool, p.models || [], ids);
  return ids.map((id, i) => {
    const r = ranges[i];
    return {id, pc: pcOf(p.pcs, id), c: MAP_COLORS[p.pcs.findIndex((pc) => pc.id === id) % MAP_COLORS.length],
            a: r ? r[0] : null, b: r ? r[1] : null, n: r ? r[1] - r[0] + 1 : null};
  });
}

/** Returns whether a PC of GET pool is not answering. */
function mapDown(pc) {
  return pc.online === false;
}

/**
 * Returns the link between two neighbours as the map draws it: broken when either PC is not answering, not tested
 * without a result, else its kind's line, thicker for faster by its slower way, coloured good on a LAN and slow otherwise.
 */
function mapLink(p, prev, row) {
  const l = linkBetween(p.links || [], prev.id, row.id), down = mapDown(prev.pc) || mapDown(row.pc);
  const tested = Boolean(l) && l.why !== "never" && l.ping_ms != null;
  const [kind, ls] = (tested && lookup(MAP_KINDS, l.kind)) || ["", "solid"];
  const speeds = (tested && l.mbit) || [], slow = speeds.length ? Math.min(...speeds.map((v) => v ?? 0)) : 0;
  const g = down ? "bad" : !tested ? "none" : l.kind === "lan" ? "good" : "slow";
  return {l, down, tested, kind, g, ls: down ? "dashed" : ls, lc: lookup(MAP_LINES, g),
          w: down || !tested ? 3 : slow >= 900 ? 7 : slow >= 150 ? 5 : 3};
}

/** Returns the PCs counted in the pool: approved and answering. */
function mapCounted(p) {
  return p.pcs.filter((pc) => pc.approved && !mapDown(pc));
}

/** Returns the pool's totals in one line: PCs, VRAM, RAM, both, and the room its PCs have against what the model needs. */
function totalsHtml(p, model) {
  const pcs = mapCounted(p), down = p.pcs.filter((pc) => pc.approved && mapDown(pc)).map((pc) => esc(pc.name));
  const vram = pcs.reduce((sum, pc) => sum + (pc.gpus || []).reduce((s, g) => s + (g.vram_mib || 0), 0), 0);
  const ram = pcs.reduce((sum, pc) => sum + (pc.ram_mib || 0), 0);
  const rooms = pcs.filter((pc) => Number.isInteger(pc.room)), room = rooms.reduce((sum, pc) => sum + pc.room, 0);
  const parts = [`${pcs.length} PC${pcs.length === 1 ? "" : "s"}`, vram ? `${gbText(vram)} VRAM` : "", ram ? `${gbText(ram)} RAM` : "",
                 vram && ram ? `${gbText(vram + ram)} in all` : "", rooms.length ? `room ${room}` : "",
                 Number.isInteger(model.layers) ? `needs ${model.layers}` : ""];
  return `<span data-pcs="${pcs.length}" data-vram="${vram}" data-ram="${ram}" data-room="${rooms.length ? room : ""}"${down.length
    ? ` title="${down.join(", ")} not answering, not counted"` : ""}>${parts.filter(Boolean).join(" · ")}</span>`;
}

/** Returns how many PCs fit on one row of the chain in a box this wide: one on a phone. */
function perRow(count, width) {
  if (matchMedia("(max-width: 640px)").matches) return 1;
  return Math.max(1, Math.min(count, Math.floor((width - 76 + MAP_GAP) / (MAP_CARD + MAP_GAP))));
}

/**
 * Returns one PC in the chain: its order, name, layers, how full it is ("N of ROOM" when GET pool gives its room, else
 * the layer count), and a status only when it is not answering. In Stops the layers are also a bar.
 */
function pcCard(row, i, rows, dir, stop) {
  const {pc, a, b, n} = row, alone = rows.length === 1, room = Number.isInteger(pc.room) ? pc.room : null, down = mapDown(pc);
  const over = !alone && room != null && n > room;
  const full = Math.min(100, Math.round((n / Math.max(room || 1, 1)) * 100));
  const hold = alone || n == null ? "" : room == null ? `<span class="hold">${n} layers</span>`
    : `<span class="hold${over ? " over" : ""}" title="Holds ${n} of the ${room} layers it has room for"><span class="hold__bar"><i style="width:${full}%"></i></span>${over ? `over by ${n - room}` : `${n} of ${room}`}</span>`;
  const total = rows.reduce((sum, r) => sum + (r.n || 0), 0);
  const gantt = stop && n != null ? `<span class="gantt" aria-hidden="true"><i style="left:${(a / total) * 100}%;width:${(n / total) * 100}%"></i></span>` : "";
  return `<div class="pc${stop ? " pc--stop" : ""}" tabindex="0" role="button" style="--c:${row.c}" data-k="pc:${esc(row.id)}" data-id="${esc(row.id)}" data-i="${i}" data-dir="${dir}"
      data-n="${n ?? ""}" data-over="${over}" data-down="${down}">
    <div class="pc__top">${stop ? "" : `<span class="ord" aria-hidden="true">${i + 1}</span>`}<span class="pc__name">${esc(pc.name)}</span></div>
    ${n == null ? "" : `<span class="pc__layers">Layers ${a} to ${b}</span>`}${gantt}${hold}
    ${down ? `<span class="pc__st bad">Not answering</span>` : ""}</div>`;
}

/**
 * Returns the link from the PC before into this one: a line with a head at both ends, since the answer comes back along
 * it, its kind above (a LAN link does not name its kind) and its ping below, which is a round trip.
 */
function linkEl(p, prev, row, i, orient, side, pos, one) {
  const k = mapLink(p, prev, row), {l} = k;
  const top = k.down ? "Broken" : !k.tested ? "Not tested" : l.kind === "lan" ? "" : k.kind;
  const bottom = !k.down && k.tested ? `${fmt(l.ping_ms, 1)} ms` : "";
  const down = [prev, row].find((r) => mapDown(r.pc));
  const full = down ? `Broken: ${esc(down.pc.name)} is not answering` : !k.tested ? "Not tested"
    : [linkKindText(l), `ping ${fmt(l.ping_ms, 1)} ms there and back`, mbitText(l.mbit || [])].filter(Boolean).join(" · ");
  const bar = k.down ? `<i class="bar"></i>${MAP_CUT}<i class="bar"></i>` : `${MAP_ARROW_BACK}<i class="bar"></i>${MAP_ARROW}`;
  const lab = orient === "h" ? `<span class="lab">${top || "&nbsp;"}</span><span class="ln">${bar}</span><span class="lab">${bottom || "&nbsp;"}</span>`
    : `<span class="ln">${bar}</span><span class="lab">${[top, bottom].filter(Boolean).join(one ? " " : "<br>")}</span>`;
  return `<div class="lk ${orient} ${side}${k.down ? " broken" : ""}" data-k="link:${esc(row.id)}" data-ping="${!k.down && k.tested ? fmt(l.ping_ms, 1) : ""}"
    style="${pos}--w:${k.w}px;--ls:${k.ls};--lc:${k.lc}" title="${full}" role="button" tabindex="0"
    aria-label="Link ${i} of the chain, ${esc(prev.pc.name)} and ${esc(row.pc.name)}, both ways: ${full}">${lab}</div>`;
}

/**
 * Returns the chain on rows: one path that runs left to right, turns down at the edge and runs back, so a second row is
 * never a second chain. A PC alone keeps the normal card size.
 */
function rowsHtml(p, rows, k) {
  const one = k === 1, alone = rows.length === 1 && !matchMedia("(max-width: 640px)").matches;
  const columns = alone ? `${MAP_CARD}px` : one ? "minmax(0, 1fr)" : `repeat(${k - 1}, ${MAP_CARD}px ${MAP_GAP}px) ${MAP_CARD}px`;
  return `<div class="chain rows${one ? " one" : ""}" style="grid-template-columns:${columns}">${rows.map((row, i) => {
    const line = Math.floor(i / k), at = i % k, back = line % 2 === 1, slot = back ? k - 1 - at : at, gridRow = 2 * line + 1;
    let link = "";
    if (i && at) link = linkEl(p, rows[i - 1], row, i, "h", back ? "l" : "r", `grid-row:${gridRow};grid-column:${back ? 2 * slot + 2 : 2 * slot};`, false);
    else if (i) {
      const edge = (line - 1) % 2 ? 0 : k - 1;
      link = linkEl(p, rows[i - 1], row, i, "v", edge === 0 ? "right" : "left", `grid-row:${gridRow - 1};grid-column:${2 * edge + 1};`, one);
    }
    return `${link}<div class="cell" style="grid-row:${gridRow};grid-column:${2 * slot + 1}">${pcCard(row, i, rows, one ? "d" : back ? "l" : "r", false)}</div>`;
  }).join("")}</div>`;
}

/** Returns the chain as one line of stops, as on a metro line: no wrap at all, the layers as a bar beside each stop. */
function stopsHtml(p, rows) {
  return `<div class="chain stops one">${rows.map((row, i) => {
    const into = i ? mapLink(p, rows[i - 1], row) : null, out = rows[i + 1] ? mapLink(p, row, rows[i + 1]) : null;
    const rail = (into ? `--iw:${into.w}px;--is:${into.ls};--ic:${into.lc};` : "") + (out ? `--ow:${out.w}px;--os:${out.ls};--oc:${out.lc};` : "");
    const link = i ? linkEl(p, rows[i - 1], row, i, "v", "right", "", true) : "";
    return `${link}<div class="stop" data-k="pc:${esc(row.id)}" data-stop="${esc(row.id)}" style="--c:${row.c};${rail}">
      <span class="dot" aria-hidden="true">${i + 1}</span>${pcCard(row, i, rows, "d", true)}</div>`;
  }).join("")}</div>`;
}

/**
 * Returns the one line with the links' delay in all: one way from PC 1 to the last, and there and back. Each ping is a
 * round trip, so there and back is the sum of the pings as shown on the links, and one way is half of it.
 */
function delayHtml(p, rows) {
  if (rows.length < 2) return "";
  const links = rows.slice(1).map((row, i) => mapLink(p, rows[i], row)), to = `1 to ${rows.length}`;
  if (!links.every((k) => k.tested && !k.down)) {
    return `<p class="delay">${icon("gauge")}<span>${to}: ${links.some((k) => k.down) ? "a link is broken" : "not tested yet"}</span></p>`;
  }
  const t = links.reduce((sum, k) => sum + Math.round(k.l.ping_ms * 10), 0);
  return `<p class="delay" data-total="${fmt(t / 10, 1)}" title="Each link's ping is a round trip. There and back is their sum, one way is half of it. The PCs' own work is not in it.">${icon("gauge")}<span>${to}: <b>${fmt(Math.ceil(t / 2) / 10, 1)} ms</b> · there and back <b>${fmt(t / 10, 1)} ms</b> · links only</span></p>`;
}

/** Returns the marks of the link kinds the chain uses, one word each, once two PCs are linked by a tested link. */
function legendHtml(p, rows) {
  const kinds = new Set(rows.slice(1).map((row, i) => mapLink(p, rows[i], row)).filter((k) => k.tested && !k.down).map((k) => k.l.kind));
  const marks = Object.entries(MAP_KINDS).filter(([kind]) => kinds.has(kind)).map(([kind, [word, ls]]) =>
    `<span><span class="ln" style="--w:${kind === "lan" ? 7 : 3}px;--ls:${ls};--lc:${MAP_LINES[kind === "lan" ? "good" : "slow"]}">${MAP_ARROW_BACK}<i class="bar"></i>${MAP_ARROW}</span>${word}</span>`);
  return marks.length ? `<div class="legend" aria-label="Link kinds">${marks.join("")}</div>` : "";
}

/** Returns the strip of the model's layers in chain order with each PC's part, or nothing while the cuts do not match the PCs. */
function stripHtml(rows, total) {
  if (!rows.length || !Number.isInteger(total) || rows.some((r) => r.n == null)) return "";
  const ticks = [0, 0.25, 0.5, 0.75].map((f) => Math.round(f * total)).concat(total - 1);
  return `<div class="strip" style="--layers:${total}" role="img" aria-label="${total} layers in chain order: ${rows.map((r, i) => `${i + 1}. ${esc(r.pc.name)} ${r.a} to ${r.b}`).join(", ")}">
      ${rows.map((r, i) => `<span style="--c:${r.c};width:${(r.n / total) * 100}%" data-k="seg:${esc(r.id)}" data-n="${r.n}" title="${i + 1}. ${esc(r.pc.name)}, layers ${r.a} to ${r.b}">${i + 1} ${esc(r.pc.name)}</span>`).join("")}</div>
    <div class="axis" aria-hidden="true">${ticks.map((t) => `<span>${t}</span>`).join("")}</div>`;
}
