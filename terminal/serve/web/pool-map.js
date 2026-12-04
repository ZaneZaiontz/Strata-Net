// The Map page of the Pools tab: the serving pool on one page, from GET pool. It uses pool.js's helpers.
const MAP_COLORS = ["#34d399", "#60a5fa", "#fbbf24", "#a78bfa", "#f472b6", "#22d3ee", "#fb923c", "#a3e635"];
const MAP_CARD = 158;
const MAP_GAP = 86;
const MAP_KINDS = {lan: ["LAN", "solid"], direct: ["Internet", "dotted"], relayed: ["Relayed", "dashed"]};
const MAP_LINES = {good: "var(--ln-good)", slow: "var(--ln-slow)", none: "var(--ln-none)", bad: "var(--ln-bad)"};
const MAP_ARROW = `<svg class="ah" viewBox="0 0 10 12" aria-hidden="true"><path d="M0 0L10 6L0 12Z"/></svg>`;
const MAP_ARROW_BACK = MAP_ARROW.replace('class="ah"', 'class="ah back"');
const MAP_CUT = `<svg class="cut" viewBox="0 0 24 24" aria-hidden="true"><path d="M6 6L18 18M18 6L6 18" stroke="currentColor" stroke-width="2"/></svg>`;
let mapView = "rows", mapWidth = 0;

/** Draws the Map from one GET pool answer: the head, the totals, the chain, the delay line and the layer strip. */
function drawMap(p) {
  const {pool, model} = servingOf(p), rows = mapRows(p), el = $("pool-map-chain");
  mapWidth = innerWidth;
  $("pool-map-head").innerHTML = `<h2 class="card-title" id="pool-map-title">${esc((pool && pool.name) || POOL_SERVING)}</h2>
    <span class="muted small" title="${modelText(model.name, model)}">${esc(model.name || "")}</span>
    <div class="seg map-view" role="radiogroup" aria-label="Chain">${[["rows", "Rows"], ["stops", "Stops"]].map(([k, text]) =>
      `<button type="button" role="radio" data-view="${k}" aria-checked="${k === mapView}">${text}</button>`).join("")}</div>`;
  $("pool-map-totals").innerHTML = totalsHtml(p, model);
  el.innerHTML = mapView === "stops" ? stopsHtml(p, rows) : rowsHtml(p, rows, perRow(rows.length, el.clientWidth || 0));
  $("pool-map-delay").innerHTML = delayHtml(p, rows) + legendHtml(p, rows);
  $("pool-map-strip").innerHTML = stripHtml(rows, model.layers);
  $("pool-mapcard").onclick = (e) => {
    const view = e.target.closest("[data-view]");
    if (view) {
      mapView = view.dataset.view;
      drawMap(poolState);
    }
  };
}

addEventListener("resize", () => {
  if (innerWidth !== mapWidth && poolState && poolShown === "map") drawMap(poolState);
});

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
  return `<div class="pc${stop ? " pc--stop" : ""}" style="--c:${row.c}" data-k="pc:${esc(row.id)}" data-id="${esc(row.id)}" data-i="${i}" data-dir="${dir}"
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
    style="${pos}--w:${k.w}px;--ls:${k.ls};--lc:${k.lc}" title="${full}" role="img"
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
