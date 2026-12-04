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
let mapView = null, mapWidth = 0, mapIds = [], mapHover = null, mapSize = null;

/**
 * Draws the Map from one GET pool answer: the head, the totals, the chain with its network outlines, the delay line and
 * the layer strip, lit up again for the PC or link under the pointer. Rows or Stops is the one chosen last.
 */
function drawMap(p) {
  const {pool, model} = servingOf(p), rows = mapRows(p), el = $("pool-map-chain");
  mapView ||= store.get("poolMap", "rows") === "stops" ? "stops" : "rows";
  mapIds = rows.map((r) => r.id);
  $("pool-map-head").innerHTML = `<h2 class="card-title" id="pool-map-title">${esc((pool && pool.name) || POOL_SERVING)}</h2>
    <span class="muted small" title="${modelText(model.name, model)}">${esc(model.name || "")}</span>
    <div class="seg map-view" role="radiogroup" aria-label="Chain">${[["rows", "Rows"], ["stops", "Stops"]].map(([k, text]) =>
      `<button type="button" role="radio" data-view="${k}" aria-checked="${k === mapView}">${text}</button>`).join("")}</div>`;
  $("pool-map-totals").innerHTML = totalsHtml(p, model);
  el.innerHTML = mapView === "stops" ? stopsHtml(p, rows) : rowsHtml(p, rows, perRow(rows.length, el.clientWidth || 0));
  $("pool-map-delay").innerHTML = delayHtml(p, rows) + legendHtml(p, rows);
  $("pool-map-strip").innerHTML = stripHtml(rows, model.layers);
  drawNets(el.querySelector(".chain"), mapNets(p.links || [], mapIds));
  if (mapHover) mapFocus();
  mapWidth = el.clientWidth;
  mapSize ||= new ResizeObserver(() => el.clientWidth !== mapWidth && mapAgain());
  mapSize.observe(el);
  $("pool-mapcard").onclick = (e) => {
    const view = e.target.closest("[data-view]");
    if (view) {
      mapView = view.dataset.view;
      store.set("poolMap", mapView);
      drawMap(poolState);
    }
  };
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

/** Lights up what belongs to the PC or link under the pointer or in focus, and greys the rest of the Map. */
function mapFocus() {
  const card = $("pool-mapcard"), lit = mapLit(mapHover, mapIds);
  card.classList.toggle("focus", Boolean(lit));
  card.querySelectorAll("[data-k]").forEach((e) => e.classList.toggle("lit", Boolean(lit) && lit.has(e.dataset.k)));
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
  return `<div class="pc${stop ? " pc--stop" : ""}" tabindex="0" style="--c:${row.c}" data-k="pc:${esc(row.id)}" data-id="${esc(row.id)}" data-i="${i}" data-dir="${dir}"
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
    style="${pos}--w:${k.w}px;--ls:${k.ls};--lc:${k.lc}" title="${full}" role="img" tabindex="0"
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
