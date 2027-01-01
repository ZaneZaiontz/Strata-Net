const HERE_STATE = {generating: ["st-badge--generating", "Generating"], reading: ["st-badge--reading", "Reading prompt"],
                    idle: ["", "Idle"], unloaded: ["", "Unloaded"]};

// Each PC of the pool as a row: name, GPU memory in bytes, GPU load, temperature and power (a worker's cards as one,
// cardsAsOne), CPU load, RAM in bytes, layers, state badge, its link to the next PC, and the Monitor's figures: own
// layers' ms a window, since when the link has its state, reconnects, expert cache and last error. This PC's figures
// come from the tiles. A worker goes by its PC's name from GET /pool, never by its host name or address; `label` is
// what the Monitor names it by when no pool holds it (GPU, else host, else address). `key` stays with the PC while
// the page is open.
function poolPCs(m) {
  const s = m.stages, ws = (s && s.workers) || [], hw = m.hardware || {}, eng = m.engine || {};
  const [cls, text] = HERE_STATE[(m.live || {}).state] || HERE_STATE.idle;
  const here = {key: "here", name: "Main PC", label: "This PC", sub: "", card: (m.hardware_static || {}).gpu_name,
                used: hw.gpu_mem_used, total: hw.gpu_mem_total,
                util: hw.gpu_util, temp: hw.gpu_temp, power: hw.gpu_power, cpu: hw.cpu, ramUsed: hw.ram_used,
                ramTotal: hw.ram_total, layers: s ? s.local_layers : null, own: s ? s.gap_ms : null, cls, text,
                slots: eng.expert_slots, cache_gib: eng.expert_cache_mib ? eng.expert_cache_mib / 1024 : null};
  const stages = ws.map((w, i) => {
    const g = w.gpu || {}, ram = w.ram || {};
    const [c, t, tip] = WK_STATE[w.state] || WK_STATE.unknown;
    return {key: w.address, name: stageName(i + 1, ws.length), label: g.name || w.host || w.address,
            state: w.state, agentOk: w.agent ? w.agent.ok : null,
            sub: w.version ? `v${w.version}` : "", ...cardsAsOne(w.gpus && w.gpus.length ? w.gpus : [g]), cpu: w.cpu_load,
            ramUsed: ram.total_mib && ram.available_mib != null ? (ram.total_mib - ram.available_mib) * MIB : null,
            ramTotal: ram.total_mib ? ram.total_mib * MIB : null, layers: w.layers, cls: c, text: t, tip,
            own: w.state === "connected" ? w.own_ms : null, since: w.since, reconnects: w.reconnects,
            provisional: s.provisional, slots: w.cache_slots, cache_gib: w.cache_gib, error: w.error};
  });
  return [here, ...stages].map((pc, i) => ({...pc, link: ws[i] && ws[i].state === "connected" ? ws[i].round_trip_ms : null,
                                         work: ws[i] ? ws[i].worker_ms : null, net: ws[i] ? ws[i].link_ms : null}));
}

/**
 * Returns a PC's cards in use as one, as this PC's tiles show several: their names, VRAM used and in all in bytes
 * (in all of the cards that report their use, when any does), the mean load, the hottest card and the total power,
 * with the cards themselves (`cards`) when there are two or more.
 */
function cardsAsOne(gs) {
  const has = (k) => gs.filter((g) => g[k] != null), sum = (k) => has(k).reduce((a, g) => a + g[k], 0);
  const size = (has("used_mib").length ? has("used_mib") : gs).reduce((a, g) => a + (g.vram_mib || 0), 0);
  return {card: gs.map((g) => g.name).filter(Boolean).join(" + "), cards: gs.length > 1 ? gs : null,
          used: has("used_mib").length ? sum("used_mib") * MIB : null, total: size ? size * MIB : null,
          util: has("util").length ? sum("util") / has("util").length : null,
          temp: has("temp").length ? Math.max(...has("temp").map((g) => g.temp)) : null, power: has("power").length ? sum("power") : null};
}

/**
 * Returns the GET pool name of the PC that runs stage i (0 is this PC) of the serving pool, out of n workers.
 * Stages get names only when the pool's approved PCs match them one to one, else each reads "Worker PC".
 */
function stageName(i, n) {
  const pool = poolState && servingOf(poolState).pool;
  const ok = pool ? poolLinks(pool, poolState.pcs, "chain").ok : [];
  const id = ok.length === n + 1 && ok[i];
  return id ? pcOf(poolState.pcs, id).name : "Worker PC";
}

const MON_POOL_UNREAD = "Could not read the pool, so only this PC is shown.";
const MON_WORKER = {gone: "No worker", silent: "Not answering"};
const MON_KINDS = {
  link: ["bad", "Link down", (p) => (p.value === "down" ? "Link down" : p.value === "idle" ? "Link closed and not back yet"
    : "Link not connected yet")],
  agent: ["bad", "Not answering", () => "Agent not answering"],
  worker: ["bad", "No worker", () => "No worker running"],
  hot: ["warn", "Hot", (p) => `Card at ${fmt(p.value)} °C`],
  vram: ["warn", "VRAM nearly full", (p) => `Only ${fmt(p.value)} MiB of VRAM free`],
  ram: ["warn", "RAM nearly full", (p) => `Only ${fmt(p.value)} MiB of RAM available`]};
const MON_KEEP_S = 300;
const MON_COLS = 13;
const MON_STALE_MS = 10000;
const MON_COMPACT = 24;
const MON_LOG_EVERY_MS = 15000;
const MON_LOG_STEP = 10;
const MON_CHECK_STALE_S = 45;
let monLog = null, monLogN = MON_LOG_STEP, monLogAt = 0;
let monOpen = null, monScreen = false, monSeen = new Map(), monSeenAt = null, monSparks = [], monLastAt = 0, monTimer = null;

/** Asks for GET pool (with live=1: its PCs on standby asked) and the problem log from the Monitor tab, unless the server already answered that it has no pool (a 404 leaves poolText null). */
function loadMonitorPool() {
  if (poolText !== null) loadPoolState(true);
  if (poolText !== null) loadMonitorLog();
}

/**
 * Asks for the newest monLogN entries of GET pool/log at most every MON_LOG_EVERY_MS, or at once with `more`, which
 * shows MON_LOG_STEP more. An answer for another N than the page's by the time it comes is dropped, so a slow timed
 * one cannot undo Show older. A 404 (no pool) hides the Log card; any other failure keeps it.
 */
async function loadMonitorLog(more = false) {
  if (!more && Date.now() - monLogAt < MON_LOG_EVERY_MS) return;
  monLogAt = Date.now();
  if (more) monLogN += MON_LOG_STEP;
  const n = monLogN;
  try {
    const r = await fetch(`pool/log?n=${n}`, {headers: headers()});
    if (n !== monLogN) return;
    if (r.status === 404) monLog = null;
    else if (r.ok) monLog = await r.json();
  } catch (e) {
    console.error(e);
  }
  drawMonitorLog(typeof lastMetrics === "undefined" ? null : lastMetrics);
}

/**
 * Draws the Log card by the server's clock (m.time, as the card on top): newest first, each problem's mark (Over once
 * it ended), PC, what, when it started and ended ("now" while it lasts; a note when it ended while the server was down)
 * and how long, then Show older while older entries are kept.
 */
function drawMonitorLog(m) {
  $("mon-log").hidden = !monLog;
  if (!monLog) return;
  const now = (m && m.time) || Date.now() / 1000, more = monLog.older;
  const name = (e) => (poolState && e.id && poolState.pcs.some((pc) => pc.id === e.id) ? pcOf(poolState.pcs, e.id).name : e.name || (e.pc === 0 ? "Main PC" : "Unknown PC"));
  const body = monLog.entries.map((e) => {
    const over = e.end != null, [tone, word, what] = MON_KINDS[e.kind] || ["warn", e.kind, () => ""];
    return `<tr class="mon-log__row${over ? " mon-log__row--over" : ""}"><td>${over ? markHtml("off", "Over") : markHtml(tone, word)}</td>
      <td><span class="wk-name mon-clip" title="${esc(name(e))}">${esc(name(e))}</span></td><td class="mon-log__what">${esc(what(e))}</td>
      <td class="mon-log__when">${esc(clock(e.start))}</td>
      <td class="mon-log__when">${over ? `${esc(clock(e.end))}${e.down ? ' <span class="muted small">server was down</span>' : ""}` : "now"}</td>
      <td class="num mon-log__when">${ageText({since: e.start}, {time: over ? e.end : now})}</td></tr>`;
  }).join("");
  setHtml($("mon-log"), `<div class="req-head"><span class="card-title">Log</span><span class="muted small">Problems in the last 7 days, newest first</span></div>
    ${monLog.entries.length ? `<div class="table-wrap"><table class="st-table mon-log__table"><thead><tr><th></th><th>PC</th><th>What</th><th>Started</th><th>Ended</th>
      <th class="num">How long</th></tr></thead><tbody>${body}</tbody></table></div>` : `<p class="muted small wk-note">No problems in the last 7 days.</p>`}
    ${more ? `<div><button class="st-btn st-btn--secondary pool-btn-sm" type="button" data-older>Show older</button></div>` : ""}`);
  $("mon-log").onclick = (e) => {
    if (e.target.closest?.("[data-older]")) loadMonitorLog(true);
  };
}
/**
 * Turns the screen view on or off. Adds or removes "screen" in the page's address and keeps the rest, so a display
 * can bookmark it. While on, checks every second whether the server has not answered for MON_STALE_MS.
 */
function screenView(on) {
  monScreen = on;
  document.documentElement.classList.toggle("mon-screen", on);
  const q = new URLSearchParams(location.search);
  if (on) q.set("screen", ""); else q.delete("screen");
  history.replaceState(null, "", `${location.pathname}${q.size ? `?${q}` : ""}#monitor`);
  clearInterval(monTimer);
  monTimer = on ? setInterval(monStale, 1000) : null;
  if (!on) monStale();
}
if (new URLSearchParams(location.search).has("screen")) screenView(true);
addEventListener("keydown", (e) => {
  if (e.key !== "Escape" || !monScreen) return;
  screenView(false);
  if (lastMetrics) renderMonitorPools(lastMetrics);
});

/** In the screen view, shows since when the server has not answered and dims what is shown. */
function monStale() {
  const stale = monScreen && monLastAt > 0 && Date.now() - monLastAt > MON_STALE_MS;
  document.documentElement.classList.toggle("mon-stale", stale);
  $("mon-gone").hidden = !stale;
  $("mon-gone").textContent = stale ? `No answer from the server since ${clock(monLastAt / 1000)}. Showing its last figures.` : "";
}

/**
 * Sets el's markup only when it changed, keeping the focus on a control the person is on and the sideways scroll of
 * its tables.
 */
function setHtml(el, html) {
  if (el.monHtml === html) return;
  const a = document.activeElement, name = a && el.contains(a) ? ["data-open", "data-screen", "data-map", "data-older"].find((n) => a.hasAttribute(n)) : null;
  const scrolls = [...el.querySelectorAll(".table-wrap")].map((w) => w.scrollLeft);
  el.innerHTML = html;
  el.monHtml = html;
  el.querySelectorAll(".table-wrap").forEach((w, i) => { w.scrollLeft = scrolls[i] || 0; });
  if (name) el.querySelector(`[${name}="${CSS.escape(a.getAttribute(name))}"]`)?.focus();
}

/**
 * Fills the Monitor from the last GET pool answer and m, GET metrics?workers=1: the count and the problems the server
 * found on top, the pool's line, what it does now (app.js's Model state row, moved here) and where a step's time goes,
 * then its table, with a row the person opened showing that PC's cards (this PC's are app.js's metric cards, moved in),
 * and in the screen view a tile per PC. Hidden while GET pool has not answered for a remote stage.
 */
function renderMonitorPools(m) {
  const sections = monitorSections(m), card = $("mon-pool-card"), body = $("mon-pool-body"), cards = $("metrics");
  monLastAt = Date.now();
  if (monScreen) monStale();
  card.hidden = $("mon-health").hidden = !sections;
  if (!sections) return;
  keepSeen(m, sections);
  monOpen ||= new Set(sections[0].rows.length === 1 && !sections[0].standby.length ? ["here"] : []);
  const row = $("state-label").parentNode;
  if (row && row.parentNode !== $("mon-now")) $("mon-now").append($("state-badges"), row, $("state-progress"));
  setHtml($("mon-pool-head"), poolLineHtml(sections[0], m));
  $("mon-now").hidden = Boolean(sections[0].line);
  setHtml($("mon-steps"), stepsHtml(sections[0].rows));
  monSparks = [];
  const html = sections.map((x, i) => `${i ? `<span class="wk-name">${esc(x.name)}</span>` : ""}${monitorTable(x, m)}${x.notes}`).join("");
  if (body.monHtml !== html && body.contains(cards)) card.parentNode.append(cards);
  setHtml(body, html);
  const slot = body.querySelector("[data-cards]");
  if (slot && !slot.contains(cards)) slot.append(cards);
  for (const [id, values, max] of monSparks) spark(id, values, max);
  body.onclick = (e) => {
    const b = e.target.closest?.("[data-open]");
    if (!b) return;
    if (!monOpen.delete(b.dataset.open)) monOpen.add(b.dataset.open);
    renderMonitorPools(lastMetrics);
  };
  setHtml($("mon-health"), healthHtml(sections, m));
  drawMonitorLog(m);
  $("mon-health").onclick = (e) => {
    if (!e.target.closest?.("[data-screen]")) return;
    screenView(true);
    renderMonitorPools(lastMetrics);
  };
  $("mon-tiles").hidden = !monScreen;
  const tiles = [...sections[0].rows, ...sections[0].standby];
  $("mon-tiles").classList.toggle("mon-tiles--compact", tiles.length > MON_COMPACT);
  if (monScreen) setHtml($("mon-tiles"), tiles.map((r) => tileHtml(r, m)).join(""));
}

/**
 * Returns the Monitor's sections: the pool that serves (one PC alone included, with its PCs on standby), a remote
 * stage that no pool holds (its stages do not match the serving pool's PCs one to one, or there is no pool; left out
 * while an apply runs, as GET metrics can see its new engine before GET pool names its layout), or else
 * this PC alone. Each has its rows in chain order, with `at` the PC's place in poolPCs (null without live figures), `id` its id in the
 * pool, the server's problems for it (by id, else by place) and its status, then the PCs on standby. While the
 * server's own check is late (monCheckStale) no row has problems and none counts as fine. Null while GET pool has not
 * answered (a 404 leaves poolText null), so a pool still being asked for is neither called missing nor drawn as this
 * PC alone; after a failed answer (not a 404) with no pool known, this PC alone with a line that says so.
 */
function monitorSections(m) {
  const p = poolState, pools = p ? shownPools(p).filter((x) => x.applied) : [];
  const s = m.stages, live = poolPCs(m);
  const fits = Boolean(s) && pools.length > 0 && poolLinks(pools[0], p.pcs, "chain").ok.length === live.length;
  const out = pools.slice(0, 1).map((pool) => poolSection(p, pool, live, fits ? s : null, m));
  if (s && !fits && (p || poolText === null) && !poolApplying()) out.push(stageSection(s, live, m));
  if (!out.length && !(poolFailed && !p) && (s || (!p && poolText !== null))) return null;
  if (!out.length) out.push({...stageSection(null, live.slice(0, 1), m), notes: poolFailed && !p ? `<p class="muted small wk-note">${MON_POOL_UNREAD}</p>` : ""});
  const stale = monCheckStale(m);
  for (const r of out.flatMap((x) => [...x.rows, ...x.standby])) {
    r.probs = stale ? [] : (m.problems || []).filter((x) => (r.id != null && x.id === r.id) || (r.at != null && x.pc === r.at && (x.id == null || r.id == null)));
    const kinds = r.probs.map((x) => MON_KINDS[x.kind]?.[0]);
    r.status = kinds.includes("bad") ? "bad" : kinds.length ? "warn" : r.standby ? (r.off === "Offline" ? "off" : r.why ? "unknown" : "ok")
      : r.at !== 0 && (r.at == null || r.gone || r.pc.state === "unknown" || r.pc.agentOk === false) ? "unknown" : "ok";
    if (stale && r.status !== "off") r.status = "unknown";
  }
  return out;
}

/** Returns whether the server's own check is late: GET metrics names when it last ran (checked_at), and that is null or more than MON_CHECK_STALE_S before its time. */
function monCheckStale(m) {
  return m.checked_at !== undefined && (m.checked_at === null || m.time - m.checked_at > MON_CHECK_STALE_S);
}

/**
 * Returns the badge of what serves, as the line under it says: loading, testing or not serving while the Pools tab
 * says so, loading or unloading the model (app.js's modelOp and busy), queued, else the model's state now.
 */
function poolBadge(p, live) {
  const op = typeof modelOp === "undefined" ? null : modelOp, waiting = typeof busy !== "undefined" && busy != null;
  if ((p && poolApplying()) || op === "load" || (live.state === "unloaded" && waiting)) return ["st-badge--reading", "Loading"];
  if (p && (poolBenching() || fastRunning(p))) return ["st-badge--queued", "Testing"];
  if (p && (servesNothing(p) || workerGone(p))) return ["st-badge--error", "Not serving"];
  if (op === "unload") return ["", "Unloading"];
  if (live.queued > 0) return ["st-badge--queued", "Queued"];
  return HERE_STATE[live.state] || HERE_STATE.idle;
}

/**
 * Returns a pool's section: its PCs in chain order, each with its live figures when s (GET metrics' stages) matches
 * them one to one, else only this PC's; its PCs on standby with the figures GET pool read from their agents ("now",
 * the cards in use as one, cardsAsOne), offline when neither the pool's read nor its /live answered; its rate,
 * measured else estimated; and its notes.
 */
function poolSection(p, pool, live, s, m) {
  const sv = p.serving || {}, {ok} = poolLinks(pool, p.pcs, "chain"), ranges = layerRanges(pool, p.models || [], ok);
  const rows = ok.map((id, i) => {
    const at = i === 0 || s ? i : null, pc = at == null ? {} : live[at];
    return {key: i ? id : "here", id, at, name: pcOf(p.pcs, id).name, layers: ranges[i], pc, prev: (s && live[i - 1]) || {},
            gone: MON_WORKER[(sv.workers || {})[id]], link: i ? pc.text || "Unknown" : ""};
  });
  const others = p.pcs.filter((pc) => !pool.pcs.includes(pc.id)), g = (pc) => (pc.gpus || [])[0] || {};
  const standby = others.filter((pc) => (p.on_standby || []).includes(pc.id)).map((pc) => {
    const n = pc.now || {}, ram = n.ram || {}, total = ram.total_mib || pc.ram_mib;
    const why = n.error ? (n.error === "HTTP 404" ? "Its agent is too old to send live figures." : `Its agent sent no live figures (${n.error}).`)
      : pc.now ? "" : "No live figures from its agent yet.";
    const gs = n.gpus && n.gpus.length ? n.gpus.map((x) => ({...((pc.cards || []).find((c) => c.index === x.index) || g(pc)), ...x})) : [{...g(pc), ...n}];
    return {key: pc.id, id: pc.id, at: null, name: pc.name, standby: true, off: pc.online || pc.now ? "On standby" : "Offline", prev: {}, why,
            pc: {...cardsAsOne(gs), cpu: n.cpu_load, ramTotal: total ? total * MIB : null,
                 ramUsed: ram.total_mib && ram.available_mib != null ? (ram.total_mib - ram.available_mib) * MIB : null}};
  });
  const out = andList(others.filter((pc) => pc.off).map((pc) => esc(pc.name)));
  const seen = (pool.measured || {}).prose_tok_s, est = pool.estimate && pool.estimate.ok && pool.estimate.prose_tok_s;
  return {name: pool.name, model: pool.model, badge: poolBadge(p, m.live || {}), rows, standby, map: true,
          line: servesNothing(p) || workerGone(p) ? sv.line : null,
          rate: seen != null ? [fmt(seen, 1), "tok/s prose"] : est ? [rangeText(est, 1), "tok/s prose, estimated"] : null,
          sub: [`${ok.length} PC${ok.length === 1 ? "" : "s"}`, standby.length && `${standby.length} on standby`, s && s.rows && `hand-off rows ${esc(s.rows)}`],
          notes: (s ? monitorNotes(s) : "") + (out ? `<p class="muted small wk-note">Out of use: ${out}.</p>` : "")};
}

/** Returns the section of a remote stage that no pool holds (s, its PCs named by GPU, else host, else address), or of this PC alone (s null). */
function stageSection(s, live, m) {
  return {name: s ? "Workers set in the run config, not in a pool" : "This PC", model: (m.engine || {}).model,
          badge: poolBadge(null, m.live || {}), standby: [], line: null, rate: null,
          rows: live.map((pc, i) => ({key: pc.key, id: null, at: i, name: pc.label, layers: pc.layers, pc, prev: live[i - 1] || {}, link: i ? pc.text : ""})),
          sub: [s && (live.length > 1 ? `${live.length} PCs` : "No worker yet"), s && s.rows && `hand-off rows ${esc(s.rows)}`],
          notes: s ? monitorNotes(s) : ""};
}

/** Keeps each PC's figures of m for the graphs of an opened row, once per answer, for the last MON_KEEP_S seconds. */
function keepSeen(m, sections) {
  if (m.time == null || m.time === monSeenAt) return;
  monSeenAt = m.time;
  for (const r of sections.flatMap((x) => [...x.rows, ...x.standby]).filter((x) => x.at != null || x.status !== "off" && x.standby)) {
    const {pc, prev} = r, kept = (monSeen.get(r.key) || []).filter((x) => m.time - x.t < MON_KEEP_S && x.t !== m.time);
    kept.push({t: m.time, util: pc.util, used: pc.used, temp: pc.temp, power: pc.power, cpu: pc.cpu, ram: pc.ramUsed,
               own: pc.own, link: prev.net ?? prev.link});
    monSeen.set(r.key, kept);
  }
}

/** Returns how long a problem has lasted by the server's clock (m.time), such as "40 s", "6 min" or "2 h 5 min". */
function ageText(p, m) {
  const s = Math.max(0, (m.time || Date.now() / 1000) - p.since);
  return s < 60 ? `${fmt(s)} s` : s < 3600 ? `${Math.floor(s / 60)} min` : `${Math.floor(s / 3600)} h ${Math.floor((s % 3600) / 60)} min`;
}

/** Returns a mark: a shape and a word, never colour alone. */
function markHtml(tone, word) {
  return `<span class="mon-mk mon-mk--${tone}">${esc(word)}</span>`;
}

/** Returns a row's worst problem: one of a PC that does not answer first. */
function worstOf(r) {
  return (r.probs || []).find((x) => MON_KINDS[x.kind]?.[0] === "bad") || (r.probs || [])[0];
}

/** Returns a row's mark: its worst problem's, Unknown, On standby or Offline, else OK. */
function markOf(r) {
  const p = worstOf(r), k = p && (MON_KINDS[p.kind] || ["warn", p.kind]);
  return k ? markHtml(k[0], k[1]) : r.status === "unknown" ? markHtml("unknown", "Unknown") : r.off ? markHtml("off", r.off) : markHtml("ok", "OK");
}

/** Returns a row's mark with, for a problem, how long it has lasted. */
function rowMark(r, m) {
  const p = worstOf(r);
  return markOf(r) + (p ? ` <span class="mon-for">for ${ageText(p, m)}</span>` : "");
}

/** Returns the figure of a row's worst problem in a few words, its time for a PC that does not answer; "" without one. */
function problemFigure(r, m) {
  const p = worstOf(r);
  if (!p) return "";
  return {hot: () => `${fmt(p.value)} °C`, vram: () => `${fmt(p.value)} MiB free`, ram: () => `${fmt(p.value)} MiB free`}[p.kind]?.() || ageText(p, m);
}

/**
 * Returns the card on top: how many PCs of the chain and on standby are fine and how many need a look or are unknown,
 * then the PCs on standby that are offline (not counted), the button to the screen view, then the server's problems,
 * or one line when there is none.
 */
function healthHtml(sections, m) {
  const all = [...sections[0].rows, ...sections[0].standby], counted = all.filter((r) => r.status !== "off"), probs = m.problems || [];
  const n = (status) => counted.filter((r) => r.status === status).length, look = n("bad") + n("warn"), unknown = counted.filter((r) => r.status === "unknown");
  const offline = all.length - counted.length;
  const rows = sections.flatMap((x) => [...x.rows, ...x.standby]);
  const name = (p) => (rows.find((r) => r.probs.includes(p)) || (p.name && p) || poolPCs(m)[p.pc] || {name: "Unknown PC"}).name;
  const count = monCheckStale(m) ? (m.checked_at ? `Last checked ${esc(clock(m.checked_at))}` : "Not checked yet")
    : [`${n("ok")} of ${counted.length} PC${counted.length === 1 ? "" : "s"} fine`, look && `<span class="mon-t--${n("bad") ? "bad" : "warn"}">${look} need${look === 1 ? "s" : ""} a look</span>`,
       unknown.length && `${unknown.length} unknown`, offline && `${offline} offline`].filter(Boolean).join(" · ");
  const list = monCheckStale(m) ? "" : probs.map((p) => {
    const [tone, word, what] = MON_KINDS[p.kind] || ["warn", p.kind, () => ""];
    return `<li class="mon-prob mon-prob--${tone}">${markHtml(tone, word)}<b class="mon-clip" title="${esc(name(p))}">${esc(name(p))}</b>
      <span>${esc(what(p))}</span><span class="mon-since">since ${esc(clock(p.since))} · ${ageText(p, m)}</span></li>`;
  }).join("");
  const calm = monCheckStale(m) ? `<p class="mon-unknown">No check since then, so no PC counts as fine.</p>`
    : unknown.length ? `<p class="mon-unknown">No problems found. Unknown: ${andList(unknown.map((r) => esc(r.name)))}.</p>`
    : `<p class="mon-fine">${counted.length > 1 ? "Every PC is fine." : "This PC is fine."}</p>`;
  return `<div class="mon-health__head"><span class="mon-count">${count}</span>
      <button class="st-btn st-btn--secondary pool-btn-sm mon-screen-btn" type="button" data-screen title="For a display left on. Press Esc to leave.">Screen view</button></div>
    ${list ? `<ul class="mon-probs">${list}</ul>` : calm}`;
}

/** Returns a section's line: its name, the model's state, model and PCs, its problems, its speed, and the server's line while it does not serve. */
function poolLineHtml(x, m) {
  const live = m.live || {}, all = [...x.rows, ...x.standby], n = all.reduce((a, r) => a + r.probs.length, 0);
  const rate = live.state === "generating" && live.tok_s != null ? [fmt(live.tok_s, 1), "tok/s"] : x.rate;
  const health = n ? markHtml(all.some((r) => r.status === "bad") ? "bad" : "warn", `${n} problem${n === 1 ? "" : "s"}`)
    : all.some((r) => r.status === "unknown") ? markHtml("unknown", "Some unknown") : markHtml("ok", "All fine");
  return `<div class="mon-line"><span class="mon-name">${esc(x.name)}</span><span class="st-badge ${x.badge[0]}">${x.badge[1]}</span>
      <span class="muted small">${[x.model && esc(x.model), ...x.sub].filter(Boolean).join(" · ")}</span>${health}
      <span class="mon-rate">${rate ? `<b>${rate[0]}</b> ${rate[1]}` : ""}</span>
      ${x.map ? `<a class="small" href="#pool/map" data-map>Open the Map</a>` : ""}</div>
    ${x.line ? `<p class="pool-banner down">${esc(x.line)}</p>` : ""}`;
}

/**
 * Returns where a step's time goes: one block per PC in chain order by its own layers' ms, the slowest marked, and the
 * link to the second PC when there are only two (past it, the page has only round trips that hold the next PC's own
 * work, so with three or more PCs the links are left out). A PC whose own time is not known gets no block and is named.
 */
function stepsHtml(rows) {
  const chain = rows.filter((r) => r.at != null), known = chain.filter((r) => r.pc.own != null);
  if (chain.length < 2 || known.length < 2) return "";
  const slow = known.reduce((a, b) => (b.pc.own > a.pc.own ? b : a)), net = chain.length === 2 ? chain[1].prev.net : null;
  const block = (cls, ms, title) => `<span class="mon-step${cls}" style="flex:${ms}" title="${esc(title)}"></span>`;
  const key = (cls, text) => `<span class="mon-keyed">${cls == null ? "" : `<span class="mon-key${cls}"></span>`}${text}</span>`;
  const missing = andList(chain.filter((r) => r.pc.own == null).map((r) => esc(r.name)));
  return `<div class="mon-steps__head"><span>Where a step's time goes</span><span class="muted small">mean of the last 64 steps</span></div>
    <div class="mon-steps__bar">${known.map((r) => block(r === slow ? " mon-step--slow" : "", r.pc.own, `${r.name}: ${fmt(r.pc.own, 1)} ms`)).join("")}${net != null ? block(" mon-step--link", net, `Link: ${fmt(net, 1)} ms`) : ""}</div>
    <div class="mon-steps__keys small">${key(" mon-key--slow", `<b>Slowest: ${esc(slow.name)} ${fmt(slow.pc.own, 1)} ms</b>`)}${key("", "one block per PC, in chain order")}
      ${net != null ? key(" mon-key--link", `link ${fmt(net, 1)} ms`) : chain.length > 2 ? key(null, "links not shown with 3 or more PCs") : ""}
      ${missing ? key(null, `no figure from ${missing}`) : ""}</div>`;
}

/** Returns a row's figure for a narrow screen: its worst problem's figure, nothing for a PC not known, else its card's temperature, else its VRAM in use. */
function worstText(r, m) {
  const pc = r.pc;
  if (r.probs && r.probs.length) return problemFigure(r, m);
  if (r.status === "unknown") return "–";
  if (pc.temp != null) return `Temp ${fmt(pc.temp)} °C`;
  return pc.used != null && pc.total ? `VRAM ${fmt((100 * pc.used) / pc.total)}%` : "–";
}

/** Returns a layer range as text, such as "26–47", or "–". */
function monLayers(l) {
  return l ? `${esc(l[0])}–${esc(l[1])}` : "–";
}

/**
 * Returns a section's table: one line per PC in chain order, then its PCs on standby, dimmed, then the totals of the
 * PCs that report each figure. A row opened shows its PC's cards under it; a worker's last error gets a line of its own.
 */
function monitorTable(x, m) {
  const body = [...x.rows, ...x.standby].map((r, n) => {
    const pc = r.pc, prev = r.prev, kinds = (r.probs || []).map((p) => p.kind), open = monOpen.has(r.key);
    const pct = pc.total && pc.used != null ? Math.min(100, (100 * pc.used) / pc.total) : null;
    const split = prev.work != null && prev.net != null;
    const link = r.gone ? `<span class="mon-t--bad">${r.gone}</span>` : prev.link != null ? `<span title="${split ? `${fmt(prev.work, 1)} ms on this PC + ${fmt(prev.net, 1)} ms network` : `${fmt(prev.link, 1)} ms a window, this PC's work included`}">${fmt(split ? prev.net : prev.link, 1)} ms</span>`
      : r.link && r.link !== "Connected" ? `<span class="muted"${pc.tip ? ` title="${esc(pc.tip)}"` : ""}>${esc(r.link)}</span>` : "–";
    const tone = {bad: " mon-row--bad", warn: " mon-row--warn", off: " mon-row--off", unknown: " mon-row--unknown"}[r.status] || (r.standby ? " mon-row--off" : "");
    const err = pc.error ? `<tr class="wk-err"><td colspan="${MON_COLS}"><div class="wk-err__text">${icon("error", "st-icon st-icon--sm")}<span>${esc(clock(pc.error.at))}${pc.error.at ? " · " : ""}${esc(pc.error.text || "")}</span></div></td></tr>` : "";
    return `<tr class="mon-row${tone}${open ? " mon-row--open" : ""}">
      <td><button class="mon-pc" type="button" data-open="${esc(r.key)}" aria-expanded="${open}" title="${esc(r.name)}">${icon("chevron", "st-icon st-icon--sm")}<span class="wk-name mon-clip">${esc(r.name)}</span></button></td>
      <td class="mon-wide">${monLayers(r.layers)}</td><td>${rowMark(r, m)}</td>
      <td class="num mon-wide">${pc.own == null ? "–" : `${fmt(pc.own, 1)} ms`}</td><td class="num mon-wide">${link}</td>
      <td class="num mon-wide">${pc.util == null ? "–" : `${fmt(pc.util)}%`}</td>
      <td class="mon-wide"><span class="mon-vram${kinds.includes("vram") ? " mon-t--warn" : ""}">${pc.total ? `${pc.used == null ? "–" : gb(pc.used)} / ${gb(pc.total, 0)} GB` : "–"}${pct == null ? "" : `<span class="st-progress"${kinds.includes("vram") ? ' data-tone="warn"' : ""}><span class="st-progress__bar" style="width:${pct}%"></span></span>`}</span></td>
      <td class="num mon-wide${kinds.includes("hot") ? " mon-t--warn" : ""}">${pc.temp == null ? "–" : `${fmt(pc.temp)} °C`}</td>
      <td class="num mon-wide">${pc.power == null ? "–" : `${fmt(pc.power)} W`}</td>
      <td class="num mon-wide">${pc.cpu == null ? "–" : `${fmt(pc.cpu)}%`}</td>
      <td class="num mon-wide${kinds.includes("ram") ? " mon-t--warn" : ""}">${pc.ramTotal ? `${pc.ramUsed == null ? "–" : gb(pc.ramUsed)} / ${gb(pc.ramTotal, 0)} GB` : "–"}</td>
      <td class="num mon-wide">${pc.slots == null ? "–" : `${fmt(pc.slots)}${pc.cache_gib ? ` · ${fmt(pc.cache_gib, 1)} GB` : ""}`}</td>
      <td class="num mon-worst">${esc(worstText(r, m))}</td></tr>${err}${open ? openHtml(r, n, m) : ""}`;
  }).join("");
  return `<div class="table-wrap"><table class="st-table mon-table"><thead><tr><th>PC</th><th class="mon-wide">Layers</th><th>State</th>
    <th class="num mon-wide" title="Time per verify window of this PC's layers and the head, or of a worker's own layers from its log (mean of the last 64 windows)">Own layers</th>
    <th class="num mon-wide" title="Network time per window to this PC, or the whole round trip when the split is not known">Link</th>
    <th class="num mon-wide" title="GPU load. For this PC with several cards: the mean load, the hottest card and the total power, as on its cards. A worker with several cards: the same, with VRAM summed">GPU</th>
    <th class="mon-wide">VRAM</th><th class="num mon-wide">Temp</th><th class="num mon-wide">Power</th><th class="num mon-wide">CPU</th>
    <th class="num mon-wide">RAM</th><th class="num mon-wide" title="Expert cache slots on the PC's GPU, and their size">Expert cache</th><th class="mon-worst"></th></tr></thead>
    <tbody>${body}${monTotalsHtml(x.rows)}</tbody></table></div>`;
}

/** Returns the totals row of the PCs that report each figure: mean GPU load, VRAM, the hottest card, power, RAM and expert cache. */
function monTotalsHtml(rows) {
  const r = rows.filter((x) => x.at != null);
  if (rows.length < 2) return "";
  const has = (...k) => r.filter((x) => k.every((key) => x.pc[key] != null));
  const sum = (list, k) => list.reduce((a, x) => a + x.pc[k], 0), note = (t) => ` <span class="muted small">${t}</span>`;
  const util = has("util"), vram = has("used", "total"), heat = has("temp"), power = has("power"), ram = has("ramUsed", "ramTotal"), cache = has("slots");
  const hot = heat.reduce((a, x) => (!a || x.pc.temp > a.pc.temp ? x : a), null);
  const pct = vram.length ? (100 * sum(vram, "used")) / sum(vram, "total") : null;
  return `<tr class="mon-total"><td><span class="wk-name">Pool</span></td><td class="mon-wide">${rows.length} PCs</td><td></td><td class="mon-wide"></td><td class="mon-wide"></td>
    <td class="num mon-wide">${util.length ? `${fmt(sum(util, "util") / util.length)}%${note(`mean of ${util.length}`)}` : "–"}</td>
    <td class="mon-wide">${vram.length ? `<span class="mon-vram">${gb(sum(vram, "used"))} / ${gb(sum(vram, "total"), 0)} GB<span class="st-progress"><span class="st-progress__bar" style="width:${pct}%"></span></span></span>` : "–"}</td>
    <td class="num mon-wide">${hot ? `${fmt(hot.pc.temp)} °C${note(`hottest, ${esc(hot.name)}`)}` : "–"}</td>
    <td class="num mon-wide">${power.length ? `${fmt(sum(power, "power"))} W${note(`${power.length} PC${power.length === 1 ? "" : "s"}`)}` : "–"}</td><td class="mon-wide"></td>
    <td class="num mon-wide">${ram.length ? `${gb(sum(ram, "ramUsed"))} / ${gb(sum(ram, "ramTotal"), 0)} GB` : "–"}</td>
    <td class="num mon-wide">${cache.length ? fmt(sum(cache, "slots")) : "–"}</td><td class="mon-worst"></td></tr>`;
}

/**
 * Returns an opened row: the PC's name, mark, card and layers (with each graphics card's part when GET pool's "cards"
 * split them or one only holds experts, cardRuns), then this PC's own metric cards (app.js moves them into the slot) or
 * a worker's cards with graphs of the figures this page kept while open. A PC on standby has none.
 */
function openHtml(r, n, m) {
  const pc = r.pc, prev = r.prev, kept = monSeen.get(r.key) || [];
  const runs = r.id && poolState ? cardRuns(pcOf(poolState.pcs, r.id)) : [];
  const parts = runs.length ? ` (${runs.map((g) => `GPU ${g.index} ${g.experts ? "experts only" : monLayers([g.layers[0], g.layers[1] - 1])}`).join(", ")})` : "";
  const head = `<div class="mon-open__head"><span class="wk-name">${esc(r.name)}</span>${rowMark(r, m)}
    <span class="muted small">${[pc.card && esc(pc.card), r.layers && `layers ${monLayers(r.layers)}${parts}`, pc.sub && esc(pc.sub)].filter(Boolean).join(" · ")}</span></div>`;
  if (r.at === 0) return `<tr class="mon-open"><td colspan="${MON_COLS}">${head}<div class="mon-cards" data-cards></div></td></tr>`;
  if (r.status === "off") return `<tr class="mon-open"><td colspan="${MON_COLS}">${head}<p class="muted small wk-note">Offline. Its agent is not answering.</p></td></tr>`;
  if (r.standby && r.why) return `<tr class="mon-open"><td colspan="${MON_COLS}">${head}<p class="muted small wk-note">${esc(r.why)}</p></td></tr>`;
  if (r.at == null && !r.standby) return `<tr class="mon-open"><td colspan="${MON_COLS}">${head}<p class="muted small wk-note">No live figures. They come only from PCs in the chain whose agent answers.</p></td></tr>`;
  const card = (key, label, ic, value, unit, sub, max, tone = "") => {
    const id = `msp-${n}-${key}`;
    monSparks.push([id, kept.map((x) => x[key]).filter((x) => x != null), max]);
    return `<div class="st-card metric-card"><div class="st-metric"><span class="st-metric__label">${icon(ic, "st-icon st-icon--sm")}${label}</span>
      <span class="st-metric__value">${value == null ? "–" : `${value}<small>${unit}</small>`}</span><span class="st-metric__sub">${sub}</span>
      <svg class="st-metric__spark" id="${id}" viewBox="0 0 100 32" preserveAspectRatio="none"${tone}><path class="area" fill="currentColor" opacity=".12"/><path class="line" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linejoin="round" stroke-linecap="round" vector-effect="non-scaling-stroke"/></svg></div></div>`;
  };
  const linkMs = prev.net ?? prev.link;
  const per = (f) => (pc.cards ? pc.cards.map((g) => `<span>GPU ${g.index} ${f(g)}</span>`).join(" · ") : "");
  return `<tr class="mon-open"><td colspan="${MON_COLS}">${head}<div class="metrics mon-cards">
    ${card("util", "GPU load", "gpu", pc.util == null ? null : fmt(pc.util), "%", per((g) => (g.util == null ? "–" : `${fmt(g.util)}%`)) || esc(pc.card || ""), 100)}
    ${card("used", "VRAM", "layers", pc.used == null ? null : gb(pc.used), pc.total ? `/ ${gb(pc.total, 0)} GB` : "GB", per((g) => (g.used_mib == null ? "–" : `${gb(g.used_mib * MIB)} GB`))
      || (pc.slots == null ? "" : `${fmt(pc.slots)} experts cached${pc.cache_gib ? ` · ${fmt(pc.cache_gib, 1)} GB` : ""}`), pc.total)}
    ${card("temp", "GPU temp", "thermometer", pc.temp == null ? null : fmt(pc.temp), "°C", per((g) => (g.temp == null ? "–" : `${fmt(g.temp)}°`)), 90, ' data-tone="warn"')}
    ${card("power", "Power", "bolt", pc.power == null ? null : fmt(pc.power), "W", per((g) => (g.power == null ? "–" : `${fmt(g.power)} W`)))}
    ${card("cpu", "CPU", "cpu", pc.cpu == null ? null : fmt(pc.cpu), "%", "", 100)}
    ${card("ram", "RAM", "layers", pc.ramUsed == null ? null : gb(pc.ramUsed), pc.ramTotal ? `/ ${gb(pc.ramTotal, 0)} GB` : "GB", "")}
    ${card("own", "Own layers", "gauge", pc.own == null ? null : fmt(pc.own, 1), "ms", r.layers ? `layers ${monLayers(r.layers)}` : "")}
    ${card("link", "Link", "link", linkMs == null ? null : fmt(linkMs, 1), "ms", [esc(r.gone || r.link || ""), pc.since && `since ${esc(clock(pc.since))}`, pc.provisional && "catching up", pc.reconnects > 0 && `${pc.provisional ? "≥ " : ""}${fmt(pc.reconnects)} reconnect${pc.reconnects === 1 ? "" : "s"}`].filter(Boolean).join(" · "), null, ' data-tone="info"')}
    </div><p class="muted small wk-note">Graphs cover the last 5 minutes this page was open.</p></td></tr>`;
}

/**
 * Returns a PC's tile for the screen view: its name and mark, then the figure of its problem, or its temperature and
 * VRAM. A PC that does not answer, or is unknown, shows no figures.
 */
function tileHtml(r, m) {
  const pc = r.pc, quiet = r.status === "bad" || r.status === "unknown";
  const pct = !quiet && pc.total && pc.used != null ? (100 * pc.used) / pc.total : null;
  const fig = problemFigure(r, m);
  const temp = fig || quiet || pc.temp == null ? "" : `<span class="mon-tile__fig">${fmt(pc.temp)} °C</span>`;
  return `<div class="mon-tile mon-tile--${r.status}"><span class="mon-tile__name mon-clip" title="${esc(r.name)}">${esc(r.name)}</span>
    <span class="mon-tile__figs">${markOf(r)}${temp}</span>
    ${fig ? `<span class="mon-tile__fig mon-t--${r.status} mon-clip">${esc(fig)}</span>`
      : `<span class="mon-vram mon-tile__vram">${pct == null ? `<span class="st-progress"></span>–` : `<span class="st-progress"><span class="st-progress__bar" style="width:${pct}%"></span></span>${fmt(pct)}%`}</span>`}</div>`;
}

/** Returns a remote stage's two note lines (the settings it lacks, the node agents' note) under the Monitor's table, each only when it says something. */
function monitorNotes(s) {
  return stageNotes(s, "Own layers, GPU, VRAM, CPU, RAM, Expert cache and engine version").filter(Boolean)
    .map((line) => `<p class="muted small wk-note">${esc(line)}</p>`).join("");
}

const MIB = 1048576;
const POOL_PAGES = ["map", "results", "security"];
const BADGES = {m: "Measured", e: "Estimated", n: "Needs test"};
const LINK_KINDS = {lan: "Direct, LAN", direct: "Direct, internet", relayed: "Relayed"};
const POOL_FIGURES = [["prose_tok_s", "Prose", "tok/s", 1], ["code_tok_s", "Code", "tok/s", 1],
                      ["first_token_s", "First token", "s", 2], ["prompt_4k_s", "4K prompt", "s", 1],
                      ["prompt_30k_s", "30K prompt", "s", 1]];
const ASSUMED = {"prose counts":
                   "Prose uses reference counts: the pool has served fewer than 200 windows of prose.",
                 "code counts": "Code uses reference counts: the pool has served fewer than 200 windows of code.",
                 rows: "The rows per window are outside the range the PCs were measured at.",
                 cut: "A PC holds a different number of layers than it was measured with.",
                 "first token": "The first token is priced as a prompt chunk, not measured.",
                 "cold experts": "Prompt times may read low until the benchmark has measured them: the main PC needs longer for experts not in VRAM, which it copies to the GPU or computes on its processor.",
                 "one prompt": "A prompt time was measured only once. If a PC was busy then, run the benchmark twice more.",
                 "long prompts": "Prompts past 15K tokens were not measured, so the 30K prompt may read about 9% low.",
                 "same GPU": "A PC that has not served yet takes its GPU time from a measured PC with the same GPU.",
                 "typed link": "A typed-in link stands in for a tested one.",
                 "near cut": "The planner searched only within 3 layers of the cut the main was measured with. A wider search was not tried."};
const POOL_NO_ESTIMATE = "No estimate yet. Press Benchmark, or keep this page open while the pool serves requests.";
const POOL_TEST_FIRST = "No estimate yet. Press Test links first.";
const POOL_NOT_MEASURED = "No estimate yet. This build does not measure a pool of three or more PCs while it serves, so it cannot work one out.";
const POOL_DRAFT_WAIT = "No estimate yet. A draft's estimate is worked out while no request is being served.";
const POOL_SERVING = "Serving now";
const POOL_NOT_SERVING = "Not serving now";
const BENCH_BUSY = "A benchmark is running. Try again when it ends.";
const POOL_BUSY = {check_running: "A check is already running.", request_running: "A request is being served. Try again in a moment.",
                   bench_running: BENCH_BUSY, fastest_running: "The fastest setup is being found. Try again when that ends."};
const POOL_CANT = "Could not start the test.";
const WHAT_MAX_PCS = 8;
const WHAT_BUSY = {request_running: "The pool is serving a request. Try again when it is idle.",
                   estimate_running: "Another estimate is running. Try again in a moment."};
const WHAT_NO_POOL = "No pool data: the server has no pool to estimate for.";
const WHAT_NO_ANSWER = "No answer from the server.";
const WHAT_NEEDS_TEST = "No estimate: something it needs has not been measured yet.";
let poolState = null, poolPage = "map", poolAskedAt = 0, poolAsking = false, poolText, poolRunning = false, poolWatched = false;
let poolFailed = false;
let poolShown = null;

/**
 * Asks for GET pool (with live, from the Monitor: pool?live=1, which also asks its PCs on standby for /live) at most
 * every 5 s while the Pools tab is open, and every second while a check, an apply or a
 * benchmark runs (a check on a LAN takes about a second), one request at a time. The pages are drawn again only when
 * something other than the check, the apply or the benchmark changed, so focus and selection survive them, which only
 * update their lines. On a 404 the tab stays as it was, and any other failure keeps the last answer on the page, says
 * on the Security page that its lines may be out of date and on the Map that the server is not reachable (showMapLost),
 * and goes back to the 5 s pace (a running apply keeps the 1 s
 * pace). An answer to a request sent before this page's apply or benchmark started keeps the page's own apply and
 * benchmark state, so it cannot show the old one again, and an answer to a request sent before the last members answer
 * came is dropped, so it cannot draw the members as they were before that action.
 */
async function loadPoolState(live = false) {
  const busy = poolRunning || poolApplying() || poolBenching() || Boolean(poolState && fastRunning(poolState));
  if (poolAsking || Date.now() - poolAskedAt < (busy ? 1000 : 5000)) return;
  poolAsking = true;
  const asked = ++poolPolls;
  poolAskedAt = Date.now();
  try {
    const r = await fetch(live ? "pool?live=1" : "pool", {headers: headers(), signal: AbortSignal.timeout(5000)});
    if (asked <= poolMemAt) return;
    poolFailed = !r.ok && r.status !== 404;
    if (poolFailed) {
      poolRunning = false;
      $("pool-sec-stale").hidden = false;
      showMapLost(true);
      return;
    }
    const text = r.ok ? await r.text() : null;
    const p = text === null ? null : JSON.parse(text);
    $("pool-sec-stale").hidden = true;
    showMapLost(false);
    if (p && poolState && asked <= poolPollsAtStart) Object.assign(p, {apply: poolState.apply, bench: poolState.bench});
    const key = p && typeof p === "object"
      ? JSON.stringify({...p, check: null, apply: null, bench: null, fastest_run: p.fastest_run && {...p.fastest_run, seconds: null}, down: servesNothing(p)}) : text;
    if (key !== poolText) {
      poolText = key;
      renderPoolState(p);
    } else if (poolState && p) {
      poolState.check = p.check;
      poolState.apply = p.apply;
      poolState.bench = p.bench;
      poolState.fastest_run = p.fastest_run;
    }
    showPoolCheck(poolState && poolState.check);
    showPoolApply(poolState && poolState.apply);
    showPoolBench(poolState && poolState.bench);
    if (poolState) drawRun(poolState);
  } catch (e) {
    poolRunning = false;
    poolFailed = true;
    $("pool-sec-stale").hidden = false;
    showMapLost(true);
    console.error(e);
  } finally {
    poolAsking = false;
  }
}

/**
 * Shows one page of the Pools tab (the Map unless another is named, none while there is no pool data), scrolls
 * a newly shown page's tab into view, and returns the tab's place for the address. The Map is drawn each time it is shown.
 * Tests and results asks for the history and starts Compare over each time it is shown after another page. Leaving a page forgets the invite it showed (the Map and Members show one).
 */
function showPoolPage(page = poolPage) {
  poolPage = POOL_PAGES.includes(page) ? page : "map";
  const shown = poolState ? poolPage : null;
  for (const name of POOL_PAGES) {
    $(`pool-btn-${name}`).setAttribute("aria-selected", String(name === shown));
    $(`pool-page-${name}`).hidden = name !== shown;
  }
  if (shown === "map") drawMap(poolState);
  if (shown && shown !== poolShown) $(`pool-btn-${shown}`).scrollIntoView?.({block: "nearest", inline: "nearest"});
  if (shown !== poolShown) forgetInvite();
  if (shown === "results" && poolShown !== "results") {
    startCompare();
    askHistory();
  }
  poolShown = shown;
  return poolPage === "map" ? "pool" : `pool/${poolPage}`;
}

/**
 * Draws the pages of the Pools tab from one GET pool answer (the loading line goes), or only the card without a pool
 * when there is none. An answer without a PC list throws before anything on the page changes, so the last draw stays.
 * An invite the page holds is forgotten once GET pool no longer has it open. The first pool data asks for the history
 * once, so the serving card has its benchmark on any page (Tests and results asks for it itself when it is shown).
 * Opened by a name or by an address outside the LAN, the card without a pool gives the tunnel to the main PC
 * (tunnelHtml) in place of Start.
 */
function renderPoolState(p) {
  if (p && !Array.isArray(p.pcs)) throw new TypeError("GET pool gave no PC list");
  const first = Boolean(p) && !poolState;
  const away = !MEM_HERE.test(location.hostname);
  poolState = p;
  $("pool-loading").hidden = true;
  $("pool-none").hidden = Boolean(p);
  $("pool-none-here").hidden = away;
  $("pool-none-away").hidden = !away;
  $("pool-none-away").innerHTML = away ? tunnelHtml("A pool is started on the main PC, or from its LAN by its IP address.") : "";
  $("pool-start").onclick = startPool;
  $("pool-pages").hidden = !p;
  showPoolPage();
  if (!p) return;
  if (first && poolShown !== "results") askHistory();
  if (poolInvite && (!p.invite || p.invite.until !== poolInvite.until)) poolInvite = null;
  drawMapInvite(p);
  drawSecurity(p);
  drawBoard(p);
  drawHistory();
  drawCompare();
}

/** Returns GET pool's estimates as one text, to tell when the server worked one out again from new measurements. */
function estimatesOf(p) {
  return JSON.stringify(p ? [p.serving && p.serving.estimate, ...(p.pools || []).map((x) => x.estimate)] : null);
}

/** Returns a button that asks POST pool/check for the test body, followed by the place for its short answer. */
function checkButtonHtml(text, body, label) {
  return `<button class="st-btn st-btn--secondary pool-btn-sm" type="button" data-check="${esc(JSON.stringify(body))}" aria-label="${esc(label)}">${text}</button><span class="pool-check-note small" role="status"></span>`;
}

/**
 * Returns the line for a check: the round a running one is on, else how the last one ended (it stopped, or it
 * finished and how many of its links could not be tested), shown only when this page saw it run. A check with no pairs
 * (the empty one a restarted server answers) has no outcome line.
 */
function poolCheckText(c) {
  if (!c) return "";
  if (c.running) return c.rounds ? `Testing links: round ${Math.min(c.round + 1, c.rounds)} of ${c.rounds}` : "Testing links: reading the PCs";
  if (!poolWatched || !(c.pairs > 0)) return "";
  if (c.error) return "The test stopped.";
  return c.failed ? `Test finished. ${c.failed} of ${c.pairs} links could not be tested.` : "Test finished.";
}

/** Empties the short line after every test button. */
function clearPoolNotes() {
  for (const note of document.querySelectorAll(".pool-check-note")) note.textContent = "";
}

/**
 * Shows how far a check is, and marks every test button disabled while one runs. They stay focusable (aria-disabled),
 * so a pressed button keeps the keyboard focus. When a check starts, the buttons' old short lines are cleared. When it
 * starts or ends the Map's shelf is drawn again, since a new PC shows there while its link is tested.
 */
function showPoolCheck(c) {
  const running = Boolean(c && c.running), changed = running !== poolRunning;
  if (running && !poolRunning) clearPoolNotes();
  poolRunning = running;
  poolWatched ||= running;
  $("pool-map-check").textContent = poolCheckText(c);
  for (const b of document.querySelectorAll("[data-check]")) b.setAttribute("aria-disabled", String(poolRunning));
  if (changed && poolState && poolShown === "map") drawShelf(poolState);
}

/**
 * Asks POST pool/check for one test, unless one runs. Once it runs, the polls show its rounds; otherwise the short line
 * after the button says why not: a check already running, a request being served, nothing to test, or that it could
 * not start.
 */
async function startPoolCheck(body, button) {
  if (poolRunning) return;
  const note = button.nextElementSibling;
  clearPoolNotes();
  try {
    const r = await fetch("pool/check", {method: "POST", headers: headers(true), body: JSON.stringify(body), signal: AbortSignal.timeout(10000)});
    const answer = await r.json().catch(() => ({}));
    if (r.ok && answer.pairs) {
      showPoolCheck({running: true, round: 0, rounds: 0, error: null});
      poolAskedAt = 0;
      loadPoolState();
      return;
    }
    note.textContent = r.ok ? "Nothing to test." : (r.status === 409 && lookup(POOL_BUSY, (answer.error || {}).type)) || POOL_CANT;
  } catch (e) {
    console.error(e);
    note.textContent = POOL_CANT;
  }
}

/** Returns the badge that says how far a number can be trusted: measured, estimated or needs test. Any other key shows Needs test. */
function badgeHtml(key) {
  const k = Object.hasOwn(BADGES, key) ? key : "n";
  return `<span class="pool-trust ${k}">${BADGES[k]}</span>`;
}

/** Returns the value of key in a lookup table, or undefined when key is not one of the table's own keys. */
function lookup(table, key) {
  return Object.hasOwn(table, key) ? table[key] : undefined;
}

/** Returns a size given in MiB as GB, the way the page shows memory. */
function gbText(mib, digits = 0) {
  return `${gb(mib * MIB, digits)} GB`;
}

/** Returns one GPU as its name and VRAM, such as "RTX 3080 10 GB". */
function gpuText(g) {
  return `${esc(g.name || "GPU")}${g.vram_mib ? ` ${gbText(g.vram_mib)}` : ""}`;
}

/** Returns the link between two PCs with its speeds turned to read from the first PC to the second, or nothing. */
function linkBetween(links, a, b) {
  const link = links.find((l) => (l.a === a && l.b === b) || (l.a === b && l.b === a));
  return link && link.a === b && link.mbit ? {...link, mbit: [...link.mbit].reverse()} : link;
}

/** Returns a link's ping and its speed each way, such as "0.4 ms · 949 / 952 Mbit/s". */
function linkSpeedText(l) {
  return [l.ping_ms != null ? `${fmt(l.ping_ms, 1)} ms` : "", mbitText(l.mbit || [])].filter(Boolean).join(" · ");
}

/**
 * Returns a link's speed each way, such as "949 / 952 Mbit/s". A way that could not be measured reads "not measured",
 * as in "934 Mbit/s / not measured", and a link with neither way measured has no speed.
 */
function mbitText(mbit) {
  if (mbit.every((v) => v == null)) return "";
  if (mbit.every((v) => v != null)) return `${mbit.map((v) => fmt(v)).join(" / ")} Mbit/s`;
  return mbit.map((v) => (v == null ? "not measured" : `${fmt(v)} Mbit/s`)).join(" / ");
}

/** Returns a link's kind and loss, such as "Direct, LAN · 0% loss". */
function linkKindText(l) {
  const kind = lookup(LINK_KINDS, l.kind);
  return [kind ? `${kind}${l.region ? ` via ${esc(l.region)}` : ""}` : "",
          l.loss != null ? `${+(l.loss * 100).toFixed(1)}% loss` : ""].filter(Boolean).join(" · ");
}

/**
 * Returns the first and last layer of each PC in ids, from the pool's cuts and its model's layer count. A PC whose
 * ends are not whole numbers gets null, and there are no ranges at all when the cuts do not match the PCs.
 */
function layerRanges(pool, models, ids) {
  const model = models.find((m) => m.name === pool.model);
  const bounds = [0, ...(pool.cuts || []), model?.layers ?? NaN].map(Number);
  if (bounds.length !== ids.length + 1) return [];
  return ids.map((_, i) => (Number.isInteger(bounds[i]) && Number.isInteger(bounds[i + 1]) ? [bounds[i], bounds[i + 1] - 1] : null));
}

/** Returns a PC of GET pool by its id, or a stand-in called "Unknown PC" that is marked missing and is not approved. */
function pcOf(pcs, id) {
  return pcs.find((pc) => pc.id === id) || {id, name: "Unknown PC", missing: true};
}

/** Returns a pool's approved PCs in order and the pairs of them that hold a data link: neighbours, plus last to head in a ring. */
function poolLinks(pool, pcs, path) {
  const ok = pool.pcs.filter((id) => pcOf(pcs, id).approved);
  const pairs = ok.slice(1).map((id, i) => [ok[i], id]);
  return {ok, pairs: path === "ring" && ok.length > 2 ? [...pairs, [ok.at(-1), ok[0]]] : pairs};
}

/** Returns the newest real benchmark of a pool's layout (its approved PCs and cuts) in the history the page last read that is not old and has a figure, or null. */
function benchOf(p, pool) {
  const shape = JSON.stringify([poolLinks(pool, p.pcs, "chain").ok, pool.cuts || []]);
  return ((poolHistory && poolHistory.rows) || []).find((r) => r.type === "bench" && !r.old && r.layout
    && JSON.stringify([r.layout.pcs, r.layout.cuts]) === shape && POOL_FIGURES.some(([k]) => (r.measured || {})[k] != null)) || null;
}

/**
 * Returns the line for a pool with no estimate yet or one that needs a test: a serving pool of three or more PCs (the
 * PCs that serve, as GET pool's serving lists them) is never measured; else test the links first while one is
 * untested; for a draft, that it waits for an idle server (no estimate at all) or that something is not measured; else
 * keep the page open while the pool serves.
 */
function noEstimateText(p, pool) {
  if (pool.applied && (p.serving || pool).pcs.length > 2) return POOL_NOT_MEASURED;
  if (poolLinks(pool, p.pcs, "chain").pairs.some(([a, b]) => (linkBetween(p.links || [], a, b) || {}).ping_ms == null)) return POOL_TEST_FIRST;
  if (pool.applied) return POOL_NO_ESTIMATE;
  return pool.estimate ? WHAT_NEEDS_TEST : POOL_DRAFT_WAIT;
}

/**
 * Returns a pool's five figures as rows, the estimate (a range when it has one) beside what the pool measured, each
 * with its badge, then why there is no estimate and what the estimate assumed. With no estimate yet, or one that
 * needs a test, the line is none (noEstimateText's); any other reason shows PC names from names instead of ids. With
 * no estimate and nothing measured only that line is left. A
 * benchmark row adds its column, each figure with its difference to the estimate, and when it ran. The measured column
 * holds what the pool measured while serving unless served is false (a benchmark's figures in History).
 */
function poolFiguresHtml(pool, none, names, bench = null, served = true) {
  const est = pool.estimate, seen = pool.measured;
  const known = Boolean(est && est.ok);
  const why = known ? "" : !est || !est.why || est.why === "needs test" ? none : whyText(est.why, names);
  const note = why ? `<p class="muted small wk-note">${why}</p>` : "";
  if (!est && !seen && !bench) return note;
  if (!known && !bench && !POOL_FIGURES.some(([key]) => seen && seen[key] != null)) return note;
  const rows = POOL_FIGURES.map(([key, name, unit, d]) => {
    const e = known && Array.isArray(est[key]) ? `${rangeText(est[key], d)} ${unit} ${badgeHtml("e")}`
      : `<span class="muted">No estimate</span>`;
    const m = seen && seen[key] != null ? `${fmt(seen[key], d)} ${unit} ${badgeHtml("m")}`
      : served ? `<span class="muted">None yet</span>` : `Not measured yet ${badgeHtml("n")}`;
    const b = !bench ? "" : bench.measured[key] == null ? `<td class="num">${notRunHtml(bench)}</td>`
      : `<td class="num">${fmt(bench.measured[key], d)} ${unit} ${badgeHtml("m")}${(bench.diff || {})[key] == null ? "" : `<span class="wk-sub muted small">${diffText(bench.diff[key])}</span>`}</td>`;
    return `<tr><td>${name}</td><td class="num">${e}</td><td class="num">${m}</td>${b}</tr>`;
  });
  return `<div class="table-wrap"><table class="st-table pool-figures">
      <thead><tr><th></th><th class="num">Estimated</th><th class="num">${served ? "While serving" : "Measured"}</th>${bench ? `<th class="num">Benchmark</th>` : ""}</tr></thead>
      <tbody>${rows.join("")}</tbody></table></div>
    ${bench ? `<p class="muted small wk-note">Benchmark: the real benchmark at ${esc(clock(bench.at))}, with its difference to the estimate.</p>` : ""}
    ${note}
    ${assumedHtml(est, names)}`;
}

const LEFT_OUT = "The 30K prompt is sent only when every link between neighbouring PCs is a LAN and the engine's context holds it.";

/**
 * Returns what a benchmark row shows for a figure it has none of: "Left out" when every request it sent finished, since
 * only the 30K prompt is left out then, on purpose (a link that is not a LAN, or too small a context); else "Not run".
 */
function notRunHtml(r) {
  return r.result === "ok" ? `<span class="muted" title="${LEFT_OUT}">Left out</span>` : `Not run ${badgeHtml("n")}`;
}

/** Returns names as one list, such as "A, B and C" ("" for none). */
function andList(names) {
  return names.length > 1 ? `${names.slice(0, -1).join(", ")} and ${names.at(-1)}` : names[0] || "";
}

/** Returns a difference in percent with its sign, such as "+2.5%" or "-4.1%". */
function diffText(d) {
  return `${d > 0 ? "+" : ""}${fmt(d, 1)}%`;
}

/** Returns a figure's [low, high] as one number, or as "low to high" when the two differ once shown. */
function rangeText([lo, hi], d) {
  return fmt(lo, d) === fmt(hi, d) ? fmt(lo, d) : `${fmt(lo, d)} to ${fmt(hi, d)}`;
}

/** Returns what an estimate assumed as a list of sentences (an unknown word as it is), or nothing. Same GPU names each PC and the PC it takes its GPU time from when the working says ("like"), with names from names. */
function assumedHtml(est, names = {}) {
  const name = (id) => esc(Object.hasOwn(names, id) ? names[id] : "Unknown PC");
  const like = ((est && est.working) || []).filter((x) => x.like).map((x) => `${name(x.pc)} has no measured GPU time yet, so it takes it from ${name(x.like)} (same GPU).`);
  const items = ((est && est.assumed) || []).map((w) => `<li>${w === "same GPU" && like.length ? like.join(" ") : lookup(ASSUMED, w) || esc(w)}</li>`).join("");
  return items ? `<ul class="pool-list">${items}</ul>` : "";
}

/** Returns a model as its name, size and layers, such as "Model A · 88 GB · 48 layers", leaving out what is not known. */
function modelText(name, model) {
  return [name ? esc(name) : "", model && model.bytes ? `${gb(model.bytes, 0)} GB` : "",
          model && Number.isInteger(model.layers) ? `${model.layers} layers` : ""].filter(Boolean).join(" · ");
}

/**
 * Returns the pools of GET pool to draw: what serves first when no saved pool is applied (named as not serving while
 * nothing serves), then the saved pools.
 */
function shownPools(p) {
  const shown = p.serving && !(p.pools || []).some((x) => x.applied) ? [{...p.serving, name: servingWord(p), applied: true}] : [];
  return [...shown, ...(p.pools || [])];
}

/** Returns the name of what serves when it has none of its own: "Not serving now" while nothing serves or cannot answer, else "Serving now". */
function servingWord(p) {
  return servesNothing(p) || workerGone(p) ? POOL_NOT_SERVING : POOL_SERVING;
}

/**
 * Returns whether nothing serves though GET pool's serving and applied, read from the files, still name the old
 * layout: while an apply has gone past waiting for requests, and after one ended "down" (also a cut-off one).
 */
function servesNothing(p) {
  const a = p.apply || {};
  return a.running ? Boolean(a.step) && a.step !== "waiting" : a.result === "down";
}

/**
 * Returns whether what serves cannot answer while no apply says so already: GET pool's serving knows a worker of it to be
 * gone (its agent answers and runs none on its port), or says requests are refused (a PC of it does not answer).
 */
function workerGone(p) {
  const s = p.serving || {};
  return !servesNothing(p) && (s.not_serving === true || Object.values(s.workers || {}).includes("gone"));
}

/** Returns the pool that serves (the applied one, else GET pool's serving when there is one) and its model, the first model when there is no such pool. */
function servingOf(p) {
  const pool = (p.pools || []).find((x) => x.applied) || p.serving;
  const models = p.models || [];
  return {pool, model: models.find((m) => pool && m.name === pool.model) || models[0] || {}};
}

/**
 * Returns the line for the main PC alone (ids) when GET pool's "memory" of it is not known or short of what the model
 * needs in RAM: about how many GiB it holds and that the rest is read from its drive, which is slower; when off, why
 * the server refuses it instead (its NO_RAM and NO_DRIVE). With its "drive_never" (the engine never reads the drive) it
 * is always the server's NO_RAM or NO_TIER. Else "".
 */
function driveLine(p, ids, off = false) {
  const pc = ids.length === 1 && ids[0] === p.self && pcOf(p.pcs, p.self), m = pc && pc.memory;
  if (!pc || (m && m[0] >= m[1])) return "";
  if (!m) return off || pc.drive_never ? `${esc(pc.name)}'s RAM is not known yet, so the fit cannot be checked: run a link test first.`
    : `${esc(pc.name)}'s RAM is not known yet. If the model does not fit, the rest is read from its drive, which is slower.`;
  const holds = `${esc(pc.name)}'s RAM holds about ${Math.floor(m[0] / 2 ** 30)} of the ${Math.round(m[1] / 2 ** 30)} GiB the model needs there`;
  if (pc.drive_never) return `${holds}, and this model's engine cannot read the rest from the drive: add a PC to this layout.`;
  return `${holds}. ${off
    ? `Turn on &quot;${MAP_DRIVE}&quot; in its panel to apply this layout.` : "The rest is read from its drive, which is slower."}`;
}

/** Returns why the server refuses the main PC alone (ids) while its drive switch is off, else "". */
function driveRefusal(p, ids) {
  return pcOf(p.pcs, p.self).drive_read === false ? driveLine(p, ids, true) : "";
}

/** Returns the cuts a layout of n PCs starts with: the serving layout's when it has n PCs, else an even split of the model's layers. */
function whatIfCuts(p, n) {
  const {pool, model} = servingOf(p);
  if (n > 1 && pool && (pool.cuts || []).length === n - 1 && poolLinks(pool, p.pcs, "chain").ok.length === n) return [...pool.cuts];
  return Array.from({length: Math.max(0, n - 1)}, (_, i) => Math.round(((model.layers || 0) * (i + 1)) / n));
}

/** Returns the line for a POST pool/estimate that gave no estimates: the pool busy, the form refused (with the server's message), no pool data (with the server's reason when it gives one other than "no pool data"), or any other status. */
function whatIfError(status, answer) {
  const e = (answer && answer.error) || {};
  if (status === 409) return lookup(WHAT_BUSY, e.type) || WHAT_BUSY.request_running;
  if (status === 400) return `The server refused the form: ${esc(e.message || "no reason given")}`;
  if (status === 404) return e.message && e.message !== "no pool data" ? `No pool data: ${esc(e.message)}` : WHAT_NO_POOL;
  return `The server could not work out an estimate (status ${status}).`;
}

/** Returns why an estimate has no figures: the fixed "needs test" as a sentence, else the reason with PC ids replaced by names. */
function whyText(why, names) {
  if (!why || why === "needs test") return WHAT_NEEDS_TEST;
  const ids = Object.keys(names).filter(Boolean).sort((a, b) => b.length - a.length).map((id) => id.replace(/[.*+?^${}()|[\]\\]/g, "\\$&"));
  const named = ids.length ? String(why).replace(new RegExp(ids.join("|"), "g"), (id) => names[id]) : String(why);
  return `No estimate: ${esc(named)}`;
}

/** Returns a layout's PCs with their layers, such as "Server 1 layers 0–29, Server 2 layers 30–47". */
function layersText(ids, cuts, model, names) {
  const ranges = layerRanges({model: model.name, cuts}, [model], ids);
  return ids.map((id, i) => `${esc(Object.hasOwn(names, id) ? names[id] : "Unknown PC")}${ranges[i] ? ` layers ${ranges[i][0]}–${ranges[i][1]}` : ""}`).join(", ");
}

const LAY_DELAY = 600;
const LAY_RETRY = 5000;
const LAY_RING = "Ring preview: the estimate is for a ring, which the engine does not have yet. A ring can never be applied.";
const LAY_FULL = `A pool holds at most ${WHAT_MAX_PCS} PCs.`;
const LAY_NOT_SAVED = "The draft could not be saved.";
const LAY_STALE = "The pool changed since this page read it. Reload the page and try again.";
const LAY_APPLYING = "An apply is running. Try again when it ends.";
const LAY_TESTING = "A link test is running. Apply when it ends.";
const LAY_SAVING = "The draft is being saved. Apply when it is saved.";
const APPLY_STATUS = {400: "The server could not read the request. Reload the page and try again.",
                      404: "The server has no saved pool of that name. Reload the page and try again."};
const APPLY_NO_ANSWER = "No answer from the server. It may still start the apply: its progress shows here if it does.";
const APPLY_STEPS = {waiting: "waiting for a running request", stopping: "stopping the engines", back: "putting the old layout back"};
let poolSaving = false, poolSending = false, poolPolls = 0, poolPollsAtStart = 0, poolApplyLine = "";

/** Returns the model that serves. */
function layoutModel() {
  return servingOf(poolState).model;
}

/** Returns a pool's cuts as whatIfCuts gives them for its approved PCs. */
function layoutCuts(pool) {
  return whatIfCuts(poolState, poolLinks(pool, poolState.pcs, "chain").ok.length);
}

/** Returns why the cuts of pool cannot be estimated or saved (a start that is not a whole number, not above the one before, or outside the model), or "". */
function cutsReason(pool) {
  const top = (layoutModel().layers || 0) - 1, cuts = pool.cuts.map(Number);
  const bad = cuts.some((c, i) => !Number.isInteger(c) || c < 1 || (top > 0 && c > top) || (i > 0 && c <= cuts[i - 1]));
  if (!bad) return "";
  return top > 0 ? `Each start must be higher than the one before and at most ${top}.` : "Each start must be higher than the one before.";
}

/** Returns why a pool can never be applied as it is (its head is not this PC, a ring) as lines, none when it can be. */
function neverLines(p, pool) {
  const ok = poolLinks(pool, p.pcs, "chain").ok;
  const head = ok.length && ok[0] !== p.self
    ? `This pool can be saved but never applied: its first PC must be ${esc(pcOf(p.pcs, p.self).name)}, which holds the first layers.` : "";
  return [head, pool.path === "ring" && ok.length > 2 ? LAY_RING : ""].filter(Boolean);
}

/**
 * Sends one POST pool/layout with body, marking the save in flight meanwhile, and returns "" once it is saved, else the
 * line to show: the reload line when stale, the server's own line for another 409 or a 400, else that it was not saved.
 */
async function postLayout(body) {
  poolSaving = true;
  memberButtons();
  let line = LAY_NOT_SAVED;
  try {
    const r = await fetch("pool/layout", {method: "POST", headers: headers(true), body: JSON.stringify(body), signal: AbortSignal.timeout(10000)});
    const got = await r.json().catch(() => ({}));
    if (r.ok) line = "";
    else if (r.status === 409) line = (got.error || {}).type === "layout_stale" ? LAY_STALE : esc((got.error || {}).message || LAY_STALE);
    else if (r.status === 400) line = `The server refused the layout: ${esc((got.error || {}).message || "no reason given")}`;
  } catch (e) {
    console.error(e);
  }
  poolSaving = false;
  memberButtons();
  return line;
}

/** Returns whether an apply runs, as the last GET pool says, whichever browser started it. */
function poolApplying() {
  return Boolean(poolState && poolState.apply && poolState.apply.running);
}

/** Returns why no apply can start now (a benchmark, an apply, a link test or a save in flight), else "". */
function applyBusy() {
  return poolBenching() ? BENCH_BUSY : poolApplying() ? LAY_APPLYING : poolRunning ? LAY_TESTING : poolSaving ? LAY_SAVING : "";
}

/**
 * Sends POST pool/apply once for a saved pool. 202 shows the progress; any other answer goes to say with its line
 * (nothing was changed), and every button is usable again. With no answer the server may still start it after its
 * checks, so GET pool is asked at once. Returns that line, "" once the apply started.
 */
async function sendApply(pool, say) {
  if (poolSending || poolApplying()) return LAY_APPLYING;
  poolSending = true;
  memberButtons();
  let line = APPLY_NO_ANSWER, answered = false;
  try {
    const r = await fetch("pool/apply", {method: "POST", headers: headers(true), body: JSON.stringify({name: pool.name, pcs: pool.pcs, cuts: pool.cuts}),
                                         signal: AbortSignal.timeout(120000)});
    const got = await r.json().catch(() => ({}));
    line = r.status === 202 ? "" : applyError(r.status, got);
    answered = true;
  } catch (e) {
    console.error(e);
  }
  poolSending = false;
  if (line) say(line);
  if (!line) {
    poolState.apply = {running: true, pool: pool.name, pcs: pool.pcs, cuts: pool.cuts, from: (poolState.serving || {}).pcs || [], step: null};
    poolPollsAtStart = poolPolls;
  }
  showPoolApply(poolState.apply);
  if (line && answered) return line;
  poolAskedAt = 0;
  await loadPoolState();
  return line;
}

/**
 * Returns the line for a POST pool/apply that did not start: a 409's line from the server (the page's reload line when
 * its pool is stale), else a plain line per status.
 */
function applyError(status, answer) {
  const e = (answer && answer.error) || {};
  if (status === 409) return e.type === "layout_stale" ? LAY_STALE : esc(e.message || "The server refused the apply.");
  return lookup(APPLY_STATUS, status) || `The server could not start the apply (status ${status}).`;
}

/**
 * Returns the line of GET pool's apply and the seconds beside it, [line, seconds]: while it runs, the pool, its step in
 * words and the step's count, then the seconds spent in it; after it, when it ended and the server's fixed line as it
 * comes (also the one a server shows after a cut-off apply), since the server keeps that line until the next apply or
 * its restart.
 */
function applyText(a, p) {
  if (!a) return ["", ""];
  if (!a.running) return [a.line ? `${a.at ? `At ${esc(clock(a.at))}: ` : ""}${esc(a.line)}` : "", ""];
  const step = a.step === "worker" ? `starting ${esc(a.pc)}` : a.step === "copying" ? `copying layers to ${esc(a.pc)}`
    : a.step === "main" ? `starting ${esc(pcOf(p.pcs, p.self).name)}` : lookup(APPLY_STEPS, a.step);
  return step ? [`Applying ${esc(a.pool)}: ${step} (step ${Math.min(a.done + 1, a.steps)} of ${a.steps})`, ` · ${fmt(a.step_s || 0)} s`]
    : [`Applying ${esc(a.pool)}…`, ""];
}

/**
 * Shows an apply's progress or result as the Map's banner, coloured by its result, and marks the buttons. The line is a live region written only when it changes, so a screen reader reads each step once; the
 * seconds tick beside it, outside the region. The apply of a comparison's or the fastest setup's turn shows nothing
 * (applyOfCompare), nor an ended one while what serves cannot answer (workerGone), so no old "serves now" stays beside
 * that.
 */
function showPoolApply(a) {
  const shown = applyOfCompare(poolState) || (a && !a.running && workerGone(poolState)) ? null : a;
  const [line, seconds] = applyText(shown, poolState), tone = shown && !shown.running && shown.result ? ` ${shown.result}` : "", fresh = line !== poolApplyLine;
  poolApplyLine = line;
  if (fresh) $("pool-apply-map-line").innerHTML = line;
  $("pool-apply-map-time").textContent = seconds;
  $("pool-apply-map").hidden = !line;
  $("pool-apply-map").className = `pool-banner${tone}`;
  memberButtons();
}

/**
 * Returns whether GET pool's apply is a comparison's or the fastest setup's turn: one runs, or the last one ended no
 * earlier than that apply ended. An apply that left nothing serving (down, also a cut-off one) is taken for a
 * comparison's only when the comparison ended down too, since its banner then says the same; the fastest setup's run
 * card always says it.
 */
function applyOfCompare(p) {
  const b = (p && p.bench) || {}, a = (p && p.apply) || {}, f = (p && p.fastest_run) || {};
  if (f.running || (a.at != null && f.at != null && a.at <= f.at)) return true;
  return b.kind === "compare" && (Boolean(b.running) || ((a.result !== "down" || b.result === "down") && a.at != null && b.at != null && a.at <= b.at));
}

const BENCH_STEPS = {apply: "applying it", restore: "putting it back"};
const BENCH_TONES = {failed: "back", capped: "back", "not restored": "down", down: "down", "cut off": "down"};
const BENCH_CANCELLING = {apply: "a layout that is being applied is finished first", bench: "the request that runs stops now",
                          restore: "the layout that served is already being put back"};
const BENCH_BANNERS = ["pool-bench-res", "pool-bench-map"];
let poolBenchLine = "", poolBenchWas = false, poolBenchSeen = false, poolBenchStopping = false;

/** Returns a number of seconds as "45 s" or "6 min 40 s". */
function durationText(s) {
  return s < 60 ? `${fmt(s)} s` : `${Math.floor(s / 60)} min ${fmt(s % 60)} s`;
}

/**
 * Returns the line of GET pool's bench and the time beside it, [line, time]: while it runs, which layout of how many
 * (only "starting" before an answer has the counts) and its step, or the request it is on, then the time since it
 * started; after it, when it ended and the server's line, shown only when this page saw it run, unless it is a warning
 * or an error (BENCH_TONES).
 */
function benchText(b) {
  if (!b) return ["", ""];
  if (!b.running) return [b.line && (poolBenchSeen || lookup(BENCH_TONES, b.result)) ? `${b.at ? `At ${esc(clock(b.at))}: ` : ""}${esc(b.line)}` : "", ""];
  const pool = b.pool ? esc(b.pool) : "", request = `request ${b.request} of ${b.requests}`;
  const line = b.kind !== "compare" ? `Benchmark${pool ? ` of ${pool}` : ""}: ${b.step === "bench" ? request : "starting"}`
    : b.step === "restore" ? `Comparison: putting ${pool} back`
      : !b.layouts ? "Comparison: starting"
        : `Comparison, layout ${b.layout} of ${b.layouts}${pool ? `, ${pool}` : ""}: ${b.step === "bench" ? `benchmarking, ${request}` : lookup(BENCH_STEPS, b.step) || "starting"}`;
  return [line, b.seconds == null ? "" : ` · ${durationText(b.seconds)} so far`];
}

/**
 * Shows a benchmark's progress or result on the Map and Tests and results, coloured by its result, with Cancel while it
 * runs. The line is a live region written only when it changes; the time ticks beside it. A run that ends
 * while this page watches asks for the history again; Compare is drawn again when one starts or ends. A running
 * benchmark closes the benchmark dialog unless its own request is still out.
 */
function showPoolBench(b) {
  const running = Boolean(b && b.running), [line, time] = benchText(b), fresh = line !== poolBenchLine;
  const tone = b && !running && b.result ? lookup(BENCH_TONES, b.result) : "";
  if (poolBenchWas && !running) askHistory();
  if (poolBenchWas !== running) drawCompare();
  poolBenchWas = running;
  poolBenchSeen ||= running;
  if (!running) poolBenchStopping = false;
  poolBenchLine = line;
  for (const id of BENCH_BANNERS) {
    if (fresh) $(`${id}-line`).innerHTML = line;
    $(`${id}-time`).textContent = time;
    $(id).hidden = !line;
    $(id).className = `pool-banner${tone ? ` ${tone}` : ""}`;
    $(`${id}-stop`).hidden = !running;
    $(`${id}-stop`).setAttribute("aria-disabled", String(poolBenchStopping));
    $(`${id}-stop`).onclick = cancelBench;
    if (!running) $(`${id}-note`).innerHTML = "";
  }
  if (running && !poolBenchSending && $("pool-bench").open) $("pool-bench").close();
  benchButtons();
}

/**
 * Returns what a cancel does in the step bench is in: an apply is finished first, a request stops now, a put back goes
 * on; then, in a comparison before its last layout (the one that served), that layout is put back.
 */
function cancellingText(b) {
  const now = lookup(BENCH_CANCELLING, b.step) || "nothing has started yet, so it stops now";
  const back = b.kind === "compare" && b.step !== "restore" && b.layout < b.layouts;
  return `Cancelling: ${now}${back ? ", then the layout that served is put back" : ""}.`;
}

/** Sends POST pool/bench/cancel once and says beside Cancel what happens next, or the server's line when it refuses; Cancel then waits until the run ends. */
async function cancelBench() {
  if (poolBenchStopping) return;
  poolBenchStopping = true;
  showPoolBench(poolState.bench);
  let line = WHAT_NO_ANSWER, ok = false;
  try {
    const r = await fetch("pool/bench/cancel", {method: "POST", headers: headers(true), body: "{}", signal: AbortSignal.timeout(10000)});
    const got = await r.json().catch(() => ({}));
    ok = r.ok;
    line = ok ? cancellingText(poolState.bench)
      : esc((got.error || {}).message || `The server could not cancel it (status ${r.status}).`);
  } catch (e) {
    console.error(e);
  }
  poolBenchStopping = ok;
  showPoolBench(poolState.bench);
  for (const id of BENCH_BANNERS) $(`${id}-note`).innerHTML = line;
}

/**
 * Draws the top of Tests and results from GET pool's "fastest": its prose figure with the setup's name and time, Test
 * again or, while the test runs, what it does and the way to the Map, the other figures in one line, then every setup
 * it measured, fastest first. Without a result, one line and the button. Under the top, the server's line when the last
 * test did not finish, and "Back to the fastest setup" (the Map's own) when that setup does not serve.
 */
function drawBoard(p) {
  const f = p.fastest, r = p.fastest_run || {}, ready = fastReady(p), list = f ? setupsTried(p) : [], rows = fastRows(p);
  const act = r.running ? `<p class="res-now" role="status">Finding the fastest setup${r.doing ? `: ${esc(r.doing)}` : ""}. <a href="#pool">Open the Map</a></p>`
    : `<button class="st-btn st-btn--primary" type="button" data-again aria-disabled="${!ready}" title="${ready ? "Test and find the fastest setup" : MAP_FEW}">${f ? "Test again" : "Test and find the fastest setup"}</button>${fewHtml(ready)}`;
  const end = !r.running && r.result && r.result !== "ok" && r.line
    ? `<p class="res-end">The last test did not finish${r.at ? ` (${esc(clock(r.at))})` : ""}. ${esc(r.line)}</p>` : "";
  const back = !r.running && rows && mapEditable(p) && JSON.stringify(rows) !== JSON.stringify(mapLive(p))
    ? `<p class="res-end">The fastest setup does not serve now. <button class="st-btn st-btn--secondary pool-btn-sm" type="button" data-back>Back to the fastest setup</button></p>` : "";
  $("pool-res-board").innerHTML = !f ? `<div class="res-top"><p class="muted">${end ? "No result yet." : "No test yet."}</p>${act}</div>${end}`
    : `<div class="res-top"><span class="stat"><strong>${fmt(f.measured.prose_tok_s, 1)}</strong><span class="muted">tok/s · ${esc(setupName(p, f.setup))} · ${esc(clock(f.at))}</span></span>${act}</div>
      ${end}${back}${figsHtml(f.measured, POOL_FIGURES.slice(1))}
      ${list.length ? `<h2 class="card-title">Setups tried</h2><ol class="res-board">${list.map((x, i) => triedHtml(p, x, i, list[0].prose_tok_s || 1)).join("")}</ol>` : ""}`;
  $("pool-res-board").onclick = (e) => (e.target.closest("[data-again]") ? testAgain() : e.target.closest("[data-back]") && backToFastest());
}

/** Opens the Map with "Back to the fastest setup" pressed there: its confirm step, with Apply now in focus. */
function backToFastest() {
  showTab("pool/map");
  mapFastClick("back");
}

/** Returns the setups the last test measured, the layout from before first, each once, fastest first, marked when it serves now. */
function setupsTried(p) {
  const f = p.fastest, now = p.serving ? shapeOf(p.serving) : "", seen = new Map();
  for (const x of [...(f.before ? [f.before] : []), ...f.tried]) if (!seen.has(shapeOf(x))) seen.set(shapeOf(x), {...x, serving: shapeOf(x) === now});
  return [...seen.values()].sort((a, b) => (b.prose_tok_s || 0) - (a.prose_tok_s || 0));
}

/** Returns a setup's name: the saved pool's with the same PCs and cuts, else its cuts, else its one PC's name. */
function setupName(p, x) {
  const pool = (p.pools || []).find((y) => shapeOf(y) === shapeOf(x));
  return pool ? pool.name : x.cuts.length ? `Cut at ${x.cuts.join(", ")}` : pcOf(p.pcs, x.pcs[0]).name;
}

/**
 * Returns one setup of the scoreboard: its place, name and strip, a bar against top, how much slower it is in percent
 * (in words for a screen reader), its prose figure, and Serving on the one that serves now.
 */
function triedHtml(p, x, i, top) {
  const v = x.prose_tok_s, slower = v != null && v < top ? ((top - v) / top) * 100 : null;
  return `<li${x.serving ? ' class="on"' : ""}><span class="rank" aria-hidden="true">${i + 1}</span><span class="name">${esc(setupName(p, x))}${miniHtml(p, x)}</span>
    <span class="meter"><i style="width:${Math.round(((v || 0) / top) * 100)}%"></i></span>
    <span class="score">${x.serving ? '<span class="tag">Serving</span>' : ""}${slower == null ? ""
      : `<span class="muted small" aria-hidden="true">−${fmt(slower, 1)}%</span><span class="sr">${fmt(slower, 1)}% slower</span>`}<b>${fmt(v, 1)}</b></span></li>`;
}

/** Returns a setup as a small strip of its PCs in their Map colours, each as wide as its layers, or nothing while those are not known. */
function miniHtml(p, x) {
  const {model} = servingOf(p), ranges = layerRanges({model: model.name, cuts: x.cuts}, [model], x.pcs);
  if (!ranges.length || ranges.includes(null)) return "";
  const text = layersText(x.pcs, x.cuts, model, Object.fromEntries(p.pcs.map((pc) => [pc.id, pc.name])));
  return `<span class="mini" role="img" aria-label="${text}" title="${text}">${ranges.map(([a, b], k) =>
    `<span style="--c:${mapColor(p, x.pcs[k])};width:${((b - a + 1) / model.layers) * 100}%">${esc(pcOf(p.pcs, x.pcs[k]).name)}</span>`).join("")}</span>`;
}

/** Returns the figures a run has, of figures, as one quiet line. */
function figsHtml(m, figures = POOL_FIGURES) {
  return `<p class="res-figs">${figures.filter(([k]) => m[k] != null).map(([k, label, unit, d]) => `<span>${label} <b>${fmt(m[k], d)} ${unit}</b></span>`).join("")}</p>`;
}

/** Opens the Map with the confirm step of "Test and find the fastest setup", as the Map's own Test again does, and focuses its Start. */
function testAgain() {
  if (!fastReady(poolState) || fastRunning(poolState)) return;
  showTab("pool/map");
  mapFastClick("again");
  $("pool-page-map").querySelector('[data-fast="go"]')?.focus();
}

const HIST_TYPES = {bench: "Real benchmark", served: "Served requests", link: "Quick test"};
const HIST_EMPTY = "No tests or benchmarks yet.";
const HIST_FAILED = "The history could not be read from the server.";
let poolHistory = null, poolOpen = new Set();

/** Asks GET pool/history once, keeps its rows (none after a failed call) with every row's figures closed, and draws the pages again. */
async function askHistory() {
  let rows = null;
  try {
    const r = await fetch("pool/history", {headers: headers(), signal: AbortSignal.timeout(10000)});
    const got = r.ok ? await r.json() : null;
    if (got && Array.isArray(got.rows)) rows = got.rows;
  } catch (e) {
    console.error(e);
  }
  poolHistory = {rows};
  poolOpen = new Set();
  if (poolState) renderPoolState(poolState);
}

/**
 * Draws History from poolHistory: nothing before the first answer, a line when the call failed or there is no row, else
 * one line per row, newest first, with a bar against the fastest prose in it. A focused button hands its focus to the
 * same row's button of that kind, else to any of that row's.
 */
function drawHistory() {
  const h = poolHistory, p = poolState, box = $("pool-hist"), a = document.activeElement;
  const at = a && a.dataset && box.contains(a) ? a.dataset.at : null, kind = a && a.dataset && a.dataset.fig ? "fig" : "share";
  const best = h && h.rows ? Math.max(1, ...h.rows.map((r) => (r.type === "link" ? 0 : (r.measured || {}).prose_tok_s || 0))) : 1;
  box.innerHTML = !h ? "" : !h.rows ? `<p class="pool-est-note">${HIST_FAILED}</p>`
    : !h.rows.length ? `<p class="muted small wk-note">${HIST_EMPTY}</p>`
      : `<ol class="res-line" aria-label="Newest first">${historyLines(h.rows).map((line) => historyLineHtml(p, line, best)).join("")}</ol>`;
  box.onclick = historyClick;
  if (at) (box.querySelector(`[data-${kind}][data-at="${CSS.escape(at)}"]`) || box.querySelector(`[data-at="${CSS.escape(at)}"]`))?.focus();
}

/** Returns the rows of the history as lines, {i, rows}: one per row, the quick tests of one time together, i the first row's place. */
function historyLines(rows) {
  const lines = [];
  rows.forEach((r, i) => {
    const last = lines.at(-1);
    if (r.type === "link" && last && last.rows[0].type === "link" && last.rows[0].at === r.at) last.rows.push(r);
    else lines.push({i, rows: [r]});
  });
  return lines;
}

/**
 * Returns one line of History: when, what (a benchmark with its pool, quick tests with how many links), a bar against
 * best, and its figure (prose tok/s, or the slowest ping); an old row is muted and marked. Opened, under it each link's
 * result, or the model and layout, a benchmark's links and estimate, the figures, its server line and its file to share.
 * PCs go by their names now.
 */
function historyLineHtml(p, {i, rows}, best) {
  const r = rows[0], link = r.type === "link", bench = r.type === "bench", open = poolOpen.has(i), at = esc(String(r.at));
  const v = link ? null : (r.measured || {}).prose_tok_s, pings = rows.filter((l) => l.ping_ms != null).map((l) => l.ping_ms);
  const what = link ? `${HIST_TYPES.link} · ${rows.length} link${rows.length > 1 ? "s" : ""}` : `${lookup(HIST_TYPES, r.type) || esc(r.type)}${bench ? ` · ${esc(r.pool)}` : ""}`;
  const fig = link ? (pings.length ? `${fmt(Math.max(...pings), 1)} <small>ms</small>` : "–") : v == null ? "–" : `${fmt(v, 1)} <small>tok/s</small>`;
  const bar = v == null ? "<span></span>" : `<span class="meter"><i style="width:${Math.round((v / best) * 100)}%"></i></span>`;
  const more = link ? rows.map((l) => `${esc(pcOf(p.pcs, l.a).name)} to ${esc(pcOf(p.pcs, l.b).name)}: ${l.error ? `Test failed: ${esc(l.error)}`
    : [lookup(LINK_KINDS, l.kind), linkSpeedText(l)].filter(Boolean).join(" · ")}`).join("<br>") : runMoreHtml(p, r, i);
  return `<li class="${r.type}${r.old ? " old" : ""}"><button class="res-hl" type="button" data-at="${at}" data-fig="${i}" aria-expanded="${open}">
      <span class="when">${esc(clock(r.at))}</span><span class="what">${what}${r.old ? ' <span class="pool-ex">Old</span>' : ""}</span>${bar}<span class="fig">${fig}</span></button>
    ${open ? `<div class="res-more">${more}</div>` : ""}</li>`;
}

/** Returns what an opened line of a benchmark or of served requests shows: model and layout, a benchmark's links and estimate, the figures, its line and its file to share. */
function runMoreHtml(p, r, i) {
  const names = Object.fromEntries(p.pcs.map((pc) => [pc.id, pc.name])), bench = r.type === "bench", layout = r.layout || {}, pcs = layout.pcs || [];
  const model = bench ? r.model || {} : (p.models || []).find((m) => m.name === r.model) || {name: r.model};
  const est = bench && r.estimate && r.estimate.ok ? r.estimate.prose_tok_s : null, d = bench && r.diff ? r.diff.prose_tok_s : null;
  const links = pcs.slice(1).map((id, k) => {
    const l = linkBetween(r.links || [], pcs[k], id) || {};
    return [lookup(LINK_KINDS, l.kind), linkSpeedText(l)].filter(Boolean).join(" · ") || "Not tested";
  });
  return `<p>${esc(model.name || "–")}: ${layersText(pcs, layout.cuts || [], model, names)}</p>
    ${bench && links.length ? `<p>${links.join("<br>")}</p>` : ""}
    ${Array.isArray(est) ? `<p>Estimated ${rangeText(est, 1)} tok/s${d == null ? "" : ` · difference ${diffText(d)}`}</p>` : ""}
    ${figsHtml(r.measured || {})}${bench && r.line ? `<p>${esc(r.line)}</p>` : ""}
    ${bench ? `<div><button class="st-btn st-btn--secondary pool-btn-sm" type="button" data-at="${esc(String(r.at))}" data-share="${i}">Show the file to share</button></div>` : ""}`;
}

/** Opens or closes the History line whose button was pressed (drawHistory keeps focus on it), or asks for a benchmark's result file. */
function historyClick(e) {
  const b = e.target.closest("[data-fig], [data-share]");
  if (!b) return;
  if (b.dataset.share) return askShare(poolHistory.rows[Number(b.dataset.share)]);
  const i = Number(b.dataset.fig);
  if (poolOpen.has(i)) poolOpen.delete(i);
  else poolOpen.add(i);
  drawHistory();
}

const SHARE_LEFT = {engine: "the engine's release", "model.name": "the model's name"};

/**
 * Asks GET pool/share for the result file of a benchmark row and shows it whole, set as text, with what was left out in
 * words, whose hardware it shows (and that an old row's may have changed since), and its Save button; focus goes to the
 * file. When there is none, the server's line or a plain one says why.
 */
async function askShare(row) {
  let line = WHAT_NO_ANSWER, file = null;
  try {
    const r = await fetch(`pool/share?at=${encodeURIComponent(row.at)}`, {headers: headers(), signal: AbortSignal.timeout(10000)});
    const got = await r.json().catch(() => ({}));
    if (r.ok) file = got;
    else line = esc((got.error || {}).message || `The server could not build the file (status ${r.status}).`);
  } catch (e) {
    console.error(e);
  }
  $("pool-share-note").innerHTML = file ? "" : line;
  $("pool-share-out").hidden = !file;
  $("pool-share-hint").hidden = Boolean(file);
  if (!file) return;
  const left = (file.left_out || []).map(leftText);
  $("pool-share-left").innerHTML = !left.length ? "Nothing was left out."
    : `Left out, because it could not be proved to hold nothing personal: ${andList(left)}.`;
  $("pool-share-hw").textContent = `The hardware in it is what the PCs report now, not what they had when this benchmark ran.${row.old ? " This benchmark is old, so the hardware may have changed since." : ""}`;
  $("pool-share-text").textContent = JSON.stringify(file, null, 2);
  $("pool-share-save").onclick = saveShare;
  $("pool-share-text").focus();
}

/** Returns a field of left_out in words: the engine's release, the model's name, a PC's GPU name, else the field's path as it is. */
function leftText(path) {
  const gpu = /^layout\.(\d+)\.gpus\.(\d+)\.name$/.exec(path);
  return lookup(SHARE_LEFT, path) || (gpu ? `the name of GPU ${Number(gpu[2]) + 1} of PC ${Number(gpu[1]) + 1}` : esc(path));
}

/** Saves the shown result file as strata-net-result.json through the browser's own download, with no request. */
function saveShare() {
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([$("pool-share-text").textContent], {type: "application/json"}));
  a.download = "strata-net-result.json";
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 0);
}

const BENCH_ONE_PC = "One PC alone is not benchmarked in this build.";
const BENCH_NOT_SERVING = "A benchmark runs only while the pool serves.";
const BENCH_NO_ANSWER = "No answer from the server. It may still start: its progress shows here if it does.";
const BENCH_WAIT_MIN = {main: 5, worker: 11, run: 15};
let poolBenchSending = false, poolBenchGo = "";

/** Returns whether a benchmark or a comparison runs, as the last GET pool says, whichever browser started it. */
function poolBenching() {
  return Boolean(poolState && poolState.bench && poolState.bench.running);
}

/** Returns why the page offers no benchmark of the serving pool: it does not read as serving, or it is one PC alone; else "". */
function benchRefusal(p, pool) {
  if (!pool || servesNothing(p) || workerGone(p)) return BENCH_NOT_SERVING;
  return poolLinks(pool, p.pcs, "chain").ok.length < 2 ? BENCH_ONE_PC : "";
}

/** Opens the dialog of one benchmark of the layout that serves, named as the server names it, unless one runs or is being sent. */
function openOneBench() {
  if (poolBenching() || poolBenchSending) return;
  const name = esc(servingOf(poolState).pool.name || POOL_SERVING);
  openBench(`#pool-page-${poolShown} [data-bench]`, `Run a real benchmark of ${name}?`, `<p>The pool answers a fixed set of test requests one after
    another: prose, code, short questions and a long prompt. Meanwhile every other request gets "try again in a few minutes".
    It takes a few minutes and stops after ${BENCH_WAIT_MIN.run} minutes at most.</p><p>Nothing is stopped or applied.</p>`, "Run benchmark", {});
}

/**
 * Opens the benchmark dialog with its title and text (HTML) and the button go, which sends body once (sendBench). Escape
 * and Cancel close it, except while its request is out, and focus goes back to the element the selector back finds, or
 * to the progress line's Cancel on Tests and results when a run that started took that element away.
 */
function openBench(back, title, html, go, body) {
  const dialog = $("pool-bench");
  $("pool-bench-title").innerHTML = title;
  $("pool-bench-text").innerHTML = html;
  $("pool-bench-note").innerHTML = "";
  poolBenchGo = go;
  dialog.oncancel = (e) => {
    if (poolBenchSending) e.preventDefault();
  };
  dialog.onclose = () => (document.querySelector(back) || $("pool-bench-res-stop")).focus();
  $("pool-bench-cancel").onclick = () => poolBenchSending || dialog.close();
  $("pool-bench-go").onclick = () => sendBench(body);
  dialog.showModal();
  benchButtons();
}

/**
 * Sends POST pool/bench once, with no time limit, since a comparison's checks can keep the answer a minute or two per
 * layout. 202 closes the dialog and the progress shows; any other answer shows the server's line in the dialog (opened
 * again if it was closed meanwhile), and every button is usable again. With no answer the server may still start, so GET
 * pool is asked at once.
 */
async function sendBench(body) {
  if (poolBenchSending || poolBenching()) return;
  poolBenchSending = true;
  $("pool-bench-note").innerHTML = "";
  benchButtons();
  let line = BENCH_NO_ANSWER, answered = false;
  try {
    const r = await fetch("pool/bench", {method: "POST", headers: headers(true), body: JSON.stringify(body)});
    const got = await r.json().catch(() => ({}));
    line = r.status === 202 ? "" : esc((got.error || {}).message || `The server could not start the benchmark (status ${r.status}).`);
    answered = true;
  } catch (e) {
    console.error(e);
  }
  poolBenchSending = false;
  $("pool-bench-note").innerHTML = line;
  if (!line) {
    poolState.bench = {running: true, kind: body.layouts ? "compare" : "one", step: null};
    poolPollsAtStart = poolPolls;
    $("pool-bench").close();
  } else if (!$("pool-bench").open) {
    $("pool-bench").showModal();
  }
  showPoolBench(poolState.bench);
  if (line && answered) return;
  poolAskedAt = 0;
  await loadPoolState();
}

/** Marks every button that starts a benchmark, and the dialog's, disabled while one runs or is being sent, and the dialog's Cancel while its request is out. */
function benchButtons() {
  const busy = poolBenching() || poolBenchSending;
  for (const b of document.querySelectorAll("[data-bench]")) b.setAttribute("aria-disabled", String(busy));
  $("pool-bench-go").setAttribute("aria-disabled", String(busy));
  $("pool-bench-go").textContent = poolBenchSending ? "Checking…" : poolBenchGo;
  $("pool-bench-cancel").setAttribute("aria-disabled", String(poolBenchSending));
}

const CMP_MAX = 4;
const CMP_BEST = "Planner's best";
const CMP_FULL = "A comparison takes at most four layouts.";
const CMP_TWICE = "That layout is already in the list.";
const CMP_ONE_MORE = "Pick at least one more layout to compare with the one that serves.";
const CMP_ASKING = "Asking the planner for the best cuts…";
const CMP_BEST_CUTS = "The planner's best cuts for these PCs are filled in.";
const CMP_EVEN = "The planner has no best cuts for these PCs yet. Check the cuts, then press Add.";
let poolCompare = null;

/** Returns a layout's PCs and cuts as one text, to tell two layouts apart. */
function shapeOf(x) {
  return JSON.stringify([x.pcs, (x.cuts || []).map(Number)]);
}

/** Returns the layout that serves as the server names it in a comparison (the saved pool equal to it, else "Serving now"), {name, pcs, cuts}. */
function servingLayout(p) {
  const {pool} = servingOf(p), now = p.serving || {pcs: poolLinks(pool, p.pcs, "chain").ok, cuts: pool.cuts};
  return {name: pool.name || POOL_SERVING, pcs: now.pcs, cuts: now.cuts};
}

/**
 * Starts Compare over for the layout that serves: its PCs ticked and its cuts in the fields of another layout, nothing
 * picked or added, and the planner's best asked for its PCs.
 */
function startCompare() {
  const p = poolState, {pool} = servingOf(p), c = {key: "", best: null, added: [], picked: new Set(), pcs: [], cuts: [], hint: "", line: ""};
  poolCompare = c;
  if (!benchRefusal(p, pool)) {
    const now = servingLayout(p);
    Object.assign(c, {key: shapeOf(now), pcs: now.pcs.slice(1), cuts: [...now.cuts]});
    askCompareBest(c, poolLinks(pool, p.pcs, "chain").ok);
  }
  drawCompare();
}

/** Returns the planner's best layout of the PCs ids from POST pool/estimate when it has figures, else null (also when the call fails). */
async function plannerBest(ids) {
  try {
    const r = await fetch("pool/estimate", {method: "POST", headers: headers(true), body: JSON.stringify({rows: [{pcs: ids, cuts: "best"}]}),
                                            signal: AbortSignal.timeout(60000)});
    const got = await r.json().catch(() => ({}));
    const best = r.ok && Array.isArray(got.estimates) ? got.estimates[0] : null;
    return best && best.ok && best.layout ? best.layout : null;
  } catch (e) {
    console.error(e);
    return null;
  }
}

/** Asks for the planner's best layout of the serving PCs and keeps it; nothing is offered when there is none. */
async function askCompareBest(c, ids) {
  c.best = await plannerBest(ids);
  if (poolCompare === c) drawCompare();
}

/**
 * Fills the cuts of another layout for its ticked PCs: the serving cuts for the serving PCs, else an even split at
 * once and the planner's best when it has one for those PCs, with a line that says which.
 */
async function fillCompareCuts(c) {
  const p = poolState, ids = [p.self, ...c.pcs], now = servingLayout(p), key = ids.join();
  const same = key === now.pcs.join();
  c.cuts = same ? [...now.cuts] : whatIfCuts(p, ids.length);
  c.hint = same || ids.length < 2 ? "" : CMP_ASKING;
  drawCompare();
  if (same || ids.length < 2) return;
  const best = await plannerBest(ids);
  if (poolCompare !== c || [p.self, ...c.pcs].join() !== key) return;
  if (best && best.pcs.join() === key) c.cuts = [...best.cuts];
  c.hint = best && best.pcs.join() === key ? CMP_BEST_CUTS : CMP_EVEN;
  drawCompare();
}

/**
 * Returns what Compare lists, in the order a comparison runs them: the planner's best, each saved pool of the serving
 * model whose head is this PC and that runs as a chain of two PCs or more (as Apply takes it), the layouts that were
 * added, then the layout that serves, always in and last. Each is {name, pcs, cuts, on}, with "added" for an added one and
 * "now" for the serving one; no layout is listed twice and every name is used once, a number after a name taken before.
 */
function compareList(p, c) {
  const now = servingLayout(p), model = servingOf(p).model.name, taken = new Set(), keys = new Set([shapeOf(now)]);
  const unique = (name) => {
    let n = name;
    for (let k = 2; taken.has(n); k++) n = `${name.slice(0, 27)} (${k})`;
    taken.add(n);
    return n;
  };
  const serving = {...now, name: unique(now.name), on: true, now: true};
  const saved = (p.pools || []).filter((x) => !x.applied && x.model === model && !neverLines(p, x).length
    && x.cuts.length === poolLinks(x, p.pcs, "chain").ok.length - 1 && x.cuts.length > 0);
  const offers = [...(c.best ? [{name: CMP_BEST, ...c.best}] : []), ...saved.map(({name, pcs, cuts}) => ({name, pcs, cuts})),
                  ...c.added.map((x, added) => ({...x, added}))].filter((x) => {
    const fresh = x.pcs.length > 1 && !keys.has(shapeOf(x));
    keys.add(shapeOf(x));
    return fresh;
  });
  return [...offers.map((x) => ({...x, name: unique(x.name), on: x.added != null || c.picked.has(shapeOf(x)), now: false})), serving];
}

/**
 * Draws the Compare card from poolCompare (nothing before Tests and results was first shown; started over when the
 * layout that serves changed, unless a benchmark runs), its line, and the last comparison. A ticked PC that is no
 * longer approved (or gone) is unticked and the cuts filled in again. The focused box or button keeps focus across the
 * draw.
 */
function drawCompare() {
  const p = poolState, c = poolCompare, box = $("pool-cmp"), a = document.activeElement;
  if (!c) return;
  if (!poolBenching() && !benchRefusal(p, servingOf(p).pool) && c.key !== shapeOf(servingLayout(p))) return startCompare();
  const kept = c.pcs.filter((id) => pcOf(p.pcs, id).approved);
  if (kept.length < c.pcs.length) {
    c.pcs = kept;
    return fillCompareCuts(c);
  }
  const focus = a && a.dataset && box.contains(a) ? Object.entries(a.dataset)[0] : null;
  box.innerHTML = compareHtml(p, c);
  box.onclick = compareClick;
  box.oninput = compareInput;
  $("pool-cmp-note").innerHTML = c.line;
  $("pool-cmp-run").innerHTML = compareRunHtml(p);
  if (focus) (box.querySelector(`[data-${focus[0]}="${CSS.escape(focus[1])}"]`) || box.querySelector('[data-cmp="add"]'))?.focus();
}

/**
 * Returns the Compare card: why there is none while a benchmark runs, the pool does not serve or is one PC alone; else
 * every layout it lists with its layers (a box to pick each, the serving one always picked, Remove for an added one),
 * then another layout to add: a box for each approved PC after this PC, a field per cut of the ticked PCs, and Add; and
 * the button that opens the dialog. At four layouts the boxes not picked and Add are disabled, and Add is while the
 * planner is asked.
 */
function compareHtml(p, c) {
  const why = poolBenching() ? BENCH_BUSY : benchRefusal(p, servingOf(p).pool);
  if (why) return `<span class="card-title">Compare</span><p class="muted small wk-note">${why}</p>`;
  const list = compareList(p, c), full = list.filter((x) => x.on).length >= CMP_MAX, model = layoutModel();
  const names = Object.fromEntries(p.pcs.map((pc) => [pc.id, pc.name]));
  const picks = list.map((x, i) => {
    const what = `<span><b>${esc(x.name)}</b> <span class="muted">${layersText(x.pcs, x.cuts, model, names)}</span>${x.now ? ` <span class="pool-ex">Serves now: always in, measured last</span>` : ""}</span>`;
    return x.added != null ? `<div class="pool-pick">${what}<button class="st-btn st-btn--secondary pool-btn-sm" type="button" data-cmp="remove" data-i="${x.added}" aria-label="Remove ${esc(x.name)}">Remove</button></div>`
      : `<label class="pool-pick"><input type="checkbox" data-pick="${i}"${x.on ? " checked" : ""}${x.now || (full && !x.on) ? " disabled" : ""}>${what}</label>`;
  });
  const top = model.layers ? ` max="${model.layers - 1}"` : "";
  const cuts = c.pcs.map((id, j) => `<label class="st-field">${esc(pcOf(p.pcs, id).name)} starts at layer
    <input class="st-input pool-num" type="number" min="1"${top} step="1" data-cut="${j}" value="${esc(c.cuts[j] ?? "")}"></label>`);
  const members = p.pcs.filter((pc) => pc.approved && pc.id !== p.self).map((pc) => `<label class="pool-pick"><input type="checkbox"
    data-member="${esc(pc.id)}"${c.pcs.includes(pc.id) ? " checked" : ""}><span>${esc(pc.name)}</span></label>`);
  return `<div class="req-head"><span class="card-title">Compare</span>
      <button class="st-btn st-btn--primary pool-btn-sm" type="button" data-cmp="run" data-bench aria-disabled="${poolBenching() || poolBenchSending}">Compare in turn</button></div>
    <p class="muted small wk-note">Pick up to four layouts of ${modelText(model.name, model)}. Each is applied and benchmarked in turn, and the layout that serves goes last, so it serves again at the end. The planner's best shows when it differs from what serves.</p>
    <div class="pool-stack">${picks.join("")}</div>
    <span class="pool-cell-main">Add another layout</span>
    <p class="muted small wk-note">${esc(pcOf(p.pcs, p.self).name)} goes first, then the PCs you tick, in the order you tick them.</p>
    <div class="pool-stack">${members.join("")}</div>
    <div class="pool-lay-head pool-cmp-cuts">${cuts.join("")}<button class="st-btn st-btn--secondary pool-btn-sm" type="button" data-cmp="add" aria-disabled="${full || c.hint === CMP_ASKING}">Add</button></div>
    ${c.hint ? `<p class="muted small wk-note">${c.hint}</p>` : ""}`;
}

/** Keeps a typed cut in poolCompare, ticks or unticks a PC of another layout (fillCompareCuts), or picks or drops a listed layout (never past four) and draws the card again. */
function compareInput(e) {
  const t = e.target, c = poolCompare;
  if (t.dataset.cut) {
    c.cuts[Number(t.dataset.cut)] = t.value;
    return;
  }
  if (t.dataset.member) {
    c.pcs = t.checked ? [...c.pcs, t.dataset.member] : c.pcs.filter((id) => id !== t.dataset.member);
    c.line = "";
    return fillCompareCuts(c);
  }
  if (!t.dataset.pick) return;
  const list = compareList(poolState, c), key = shapeOf(list[Number(t.dataset.pick)]);
  if (!t.checked) c.picked.delete(key);
  else if (list.filter((x) => x.on).length < CMP_MAX) c.picked.add(key);
  c.line = "";
  drawCompare();
}

/** Handles Compare's buttons: Remove takes an added layout away, Add adds the ticked PCs and typed cuts as a layout (addCompareCut; nothing while the planner is asked), and Compare in turn opens the dialog. */
function compareClick(e) {
  const b = e.target.closest("[data-cmp]"), c = poolCompare;
  if (!b) return;
  const list = compareList(poolState, c), on = list.filter((x) => x.on);
  if (b.dataset.cmp === "run") return openCompare(on);
  if (b.dataset.cmp === "add" && c.hint === CMP_ASKING) return;
  c.line = b.dataset.cmp === "add" ? addCompareCut(c, list, on.length) : "";
  if (b.dataset.cmp === "add" && !c.line) c.hint = "";
  if (b.dataset.cmp === "remove") c.added.splice(Number(b.dataset.i), 1);
  drawCompare();
}

/**
 * Adds this PC and the ticked PCs with the typed cuts as a layout and returns "", or returns why not: four layouts
 * already, one PC alone, cuts that do not fit the model, or a layout already listed. It is called "Cut at N" with the
 * serving PCs, else after the PCs that follow this PC. A name past the server's 32 characters leaves its last cuts out
 * ("…"), and is cut short when that is not enough.
 */
function addCompareCut(c, list, n) {
  const p = poolState, cuts = c.cuts.map(Number), reason = cutsReason({cuts}), pcs = [p.self, ...c.pcs];
  if (n >= CMP_MAX) return CMP_FULL;
  if (pcs.length < 2) return BENCH_ONE_PC;
  if (reason) return reason;
  if (list.some((x) => shapeOf(x) === shapeOf({pcs, cuts}))) return CMP_TWICE;
  const head = pcs.join() === list.at(-1).pcs.join() ? "Cut at" : `${c.pcs.map((id) => pcOf(p.pcs, id).name).join(" + ")}, cut at`;
  let shown = cuts.length, name = `${head} ${cuts.join(", ")}`;
  while (name.length > 32 && shown > 1) name = `${head} ${cuts.slice(0, --shown).join(", ")}, …`;
  c.added.push({name: name.length > 32 ? `${name.slice(0, 31)}…` : name, pcs, cuts});
  return "";
}

/**
 * Opens the dialog of a comparison of the picked layouts in the order they run, or says that one more is needed. It names
 * every layout with its layers, says that the checks come first, that the pool is down while each is applied and answers
 * no client until the end, how long that usually takes and the longest the server's waits allow (BENCH_WAIT_MIN), and
 * that the layout serving now is put back last.
 */
function openCompare(on) {
  if (poolBenching() || poolBenchSending) return;
  if (on.length < 2) {
    poolCompare.line = CMP_ONE_MORE;
    return drawCompare();
  }
  const names = Object.fromEntries(poolState.pcs.map((pc) => [pc.id, pc.name])), model = layoutModel(), now = esc(on.at(-1).name);
  const {main, worker, run} = BENCH_WAIT_MIN, longest = (k) => (k - 1) * worker + main + run, most = Math.max(...on.map((x) => x.pcs.length));
  openBench('[data-cmp="run"]', `Compare ${on.length} layouts?`, `<ol class="pool-list">${on.map((x) => `<li><b>${esc(x.name)}</b>: ${layersText(x.pcs, x.cuts, model, names)}</li>`).join("")}</ol>
    <p>Before anything stops, the server checks every layout with each PC's agent, which can take a minute or two per layout.
    Then each layout in turn is applied, which stops and starts the engines, and benchmarked. The pool is down while each layout
    is applied and answers no client until the comparison ends: requests get "try again".</p>
    <p>Usually an apply takes a minute or two and a benchmark a few minutes. A PC that is slow to start, one that loads the
    model from a USB drive say, can stretch that: the server waits up to ${main} minutes for ${esc(pcOf(poolState.pcs, poolState.self).name)}'s
    engine to start and up to ${worker} minutes for each other PC, and a benchmark stops after ${run} minutes. So one layout of
    ${most} PCs can take up to ${longest(most)} minutes, and these ${on.length} layouts up to
    ${on.reduce((sum, x) => sum + longest(x.pcs.length), 0)} minutes in all, longer still if a PC is slow to stop or a start
    fails and the layout before it is started again.</p>${most > 2 ? `<p>${CHAIN_CERTS}</p>` : ""}
    <p>${now} is measured last, so the layout serving now is put back at the end.</p>`, "Compare", {layouts: on.map(({name, pcs, cuts}) => ({name, pcs, cuts}))});
}

/**
 * Returns the last comparison: the rows of the newest run with more than one benchmark row, side by side in the order
 * they ran, each layout's PCs and layers and its five figures, and the server's line of each that has one (a layout
 * without figures shows only its line); nothing when there is none.
 */
function compareRunHtml(p) {
  const rows = ((poolHistory && poolHistory.rows) || []).filter((r) => r.type === "bench");
  const last = rows.find((r) => rows.filter((x) => x.run === r.run).length > 1);
  if (!last) return "";
  const cols = rows.filter((r) => r.run === last.run).reverse(), names = Object.fromEntries(p.pcs.map((pc) => [pc.id, pc.name]));
  const some = (r) => POOL_FIGURES.some(([k]) => (r.measured || {})[k] != null);
  const cells = (f) => cols.map((r) => `<td class="num">${f(r)}</td>`).join("");
  const figures = POOL_FIGURES.map(([key, label, unit, d]) => `<tr><td>${label}</td>${cells((r) => (!some(r) ? "–"
    : r.measured[key] == null ? notRunHtml(r) : `${fmt(r.measured[key], d)} ${unit} ${badgeHtml("m")}`))}</tr>`);
  const lines = cols.some((r) => r.line) ? `<tr><td>Result</td>${cells((r) => esc(r.line || ""))}</tr>` : "";
  return `<span class="pool-cell-main">Last comparison, ${esc(clock(last.run))}</span>
    <div class="table-wrap"><table class="st-table pool-cmp-table"><thead><tr><th></th>${cols.map((r) => `<th class="num">${esc(r.pool)}</th>`).join("")}</tr></thead>
      <tbody><tr><td>Layout</td>${cells((r) => layersText((r.layout || {}).pcs || [], (r.layout || {}).cuts || [], r.model || {}, names))}</tr>
        ${figures.join("")}${lines}</tbody></table></div>`;
}

const MEM_TESTING = "A link test is running. Try again when it ends.";
const MEM_ONLY_HERE = "Members are managed on the main PC or from its LAN: open this page on the main PC, from its LAN by its IP address, or through an ssh tunnel.";
const MEM_ONLY_MAIN = "Members are managed on the main PC itself: open this page there (localhost) or through an ssh tunnel.";
const MEM_NO_ANSWER = "No answer from the server. The change may still have been made: the lists below show what is true now.";
const MEM_HERE = /^(localhost|127\.0\.0\.1|\[::1\]|10(\.\d{1,3}){3}|192\.168(\.\d{1,3}){2}|172\.(1[6-9]|2\d|3[01])(\.\d{1,3}){2}|169\.254(\.\d{1,3}){2}|\[(f[cd]|fe[89ab])[0-9a-f]*:[0-9a-f:.]*\])$/i;
let poolInvite = null, poolMemSending = false, poolMemAt = 0;
addEventListener("pagehide", forgetInvite);
addEventListener("click", (e) => {
  const copy = e.target.closest?.("[data-tunnel]");
  if (copy) copyPoolText(copy.closest(".pool-stack").querySelector("code").textContent, copy.nextElementSibling);
});

/**
 * Returns how to reach the main PC's own page from another PC, after the line first when given: the ssh tunnel to copy,
 * with the port and host of this page's address and USER for the person to fill, then the local address to open.
 */
function tunnelHtml(first = "") {
  const port = location.port || (location.protocol === "https:" ? "443" : "80"), host = location.hostname.replace(/^\[|\]$/g, "");
  const local = `${location.protocol}//localhost:8081/#pool`;
  return `<span class="pool-stack">${first && `<span>${first}</span>`}<span>To reach it from this PC, run this, with your user name on the main PC for USER:</span>
    <code class="pool-invite">ssh -N -L 8081:127.0.0.1:${esc(port)} USER@${esc(host)}</code>
    <span class="pool-lay-head"><button class="st-btn st-btn--secondary pool-btn-sm" type="button" data-tunnel>Copy</button><span class="muted small" role="status"></span></span>
    <span>Then open <a href="${local}">${local}</a></span></span>`;
}

/** Forgets the invite the Map shows, and takes it off the page: on leaving the page or the Pools tab, and when the browser hides the page. */
function forgetInvite() {
  if (!poolInvite) return;
  poolInvite = null;
  drawMapInvite(poolState, false);
}

/** Returns a selector for the members button that does the same action for the same PC as button b. */
function memberSelector(b) {
  return `[data-act="${b.dataset.act}"][data-id="${CSS.escape(b.dataset.id || "")}"]`;
}

/** Returns a members button that does act for a member or a waiting PC, marked as memberBlocked says. */
function memberButtonHtml(act, pc, text, primary = false) {
  return `<button class="st-btn st-btn--${primary ? "primary" : "secondary"} pool-btn-sm" type="button" data-act="${act}" data-id="${esc(pc.id)}"
    aria-label="${text} ${esc(pc.name)}" aria-disabled="${memberBlocked(act)}">${text}</button>`;
}

/** Returns why the server refuses every members action but Cancel invite now (a benchmark, the fastest setup's test, an apply or a link test runs), or "". */
function membersRefusal() {
  return poolBenching() ? BENCH_BUSY : poolState?.fastest_run?.running ? POOL_BUSY.fastest_running : poolApplying() ? LAY_APPLYING
    : poolRunning ? MEM_TESTING : "";
}

/** Returns whether a members button that does act is disabled: while a members request is out, and while the pool is busy unless it closes the invite or adds time to it. */
function memberBlocked(act) {
  return poolMemSending || (!["cancel", "more"].includes(act) && Boolean(membersRefusal()));
}

/** Marks the Map's buttons and the dialog's as memberBlocked says. */
function memberButtons() {
  for (const b of $("pool-page-map").querySelectorAll("[data-act]")) b.setAttribute("aria-disabled", String(memberBlocked(b.dataset.act)));
  $("pool-mem-go").setAttribute("aria-disabled", String(memberBlocked("go")));
  $("pool-mem-cancel").setAttribute("aria-disabled", String(poolMemSending));
}

/**
 * Handles a click on a members button: Refuse and Cancel invite send at once, and Refuse then gives focus back as the
 * dialog does (focusAfter); Remove and Rename open the dialog first. A disabled button, or one for a PC no
 * longer in the lists, does nothing.
 */
function membersClick(e) {
  const b = e.target.closest("[data-act]"), act = b && b.dataset.act;
  if (!act || memberBlocked(act)) return;
  const pc = [...poolState.pcs, ...(poolState.waiting || [])].find((x) => x.id === b.dataset.id);
  if (act === "cancel") sendMembers({cancel: true});
  else if (act === "refuse" && pc) sendMembers({refuse: pc.id}).then(() => focusAfter(b));
  else if (pc) openMemberDialog(b, ...memberDialog(act, pc));
}

/**
 * Gives focus back to the members button b, or to its copy on the page shown when a redraw replaced it, else to that
 * page's tab, without scrolling the answer line away.
 */
function focusAfter(b) {
  const same = b.isConnected ? b : $(`pool-page-${poolShown}`).querySelector(memberSelector(b));
  (same || $(`pool-btn-${poolShown}`)).focus({preventScroll: true});
}

/**
 * Returns the dialog of an action on one PC as [title, text, its button, the request body]: Remove with what it takes
 * away and what may still trust the PC, or Rename with the new name's field.
 */
function memberDialog(act, pc) {
  const name = esc(pc.name);
  if (act === "remove") {
    return [`Remove ${name}?`, `<p>This PC stops trusting ${name}: its certificate leaves this PC's key folder, its entry leaves the cluster file,
      and the other members are told to drop it from their link tests.</p>
      <p>Engines started before now still accept it until they restart, and a member that does not answer or keeps a copy made by hand
      may still trust it: this page lists those after the removal.</p>`, "Remove", () => ({remove: pc.id})];
  }
  return [`Rename ${name}`, `<label class="st-field">New name<input class="st-input" id="pool-mem-name" maxlength="32" value="${name}" autocomplete="off"></label>
    <p>A name is 1 to 32 letters, digits, spaces, dots, dashes or underscores.</p>`, "Rename", () => ({rename: pc.id, name: $("pool-mem-name").value.trim()})];
}

/** Returns the body that approves the waiting PC id with the code GET pool shows for it now: the server refuses it once that PC joined again. */
function approveBody(id) {
  return {approve: id, code: (poolState.waiting || []).find((w) => w.id === id)?.code ?? null};
}

/**
 * Opens the members dialog with its title and text (HTML) and the button go (red for Remove), which sends body() once
 * (or says why the pool refuses it now) and closes the dialog when the answer came, which shows on the page. A fresh
 * Enter in its field presses go; a held one (repeat) or one that ends a composition does not. Escape and Cancel close
 * it, except while its request is out, and focus goes back to the button that opened it, or to that button's copy when
 * a redraw replaced it, else to the page's tab.
 */
function openMemberDialog(opener, title, html, go, body) {
  const dialog = $("pool-mem-dialog");
  $("pool-mem-title").innerHTML = title;
  $("pool-mem-text").innerHTML = html;
  $("pool-mem-go").textContent = go;
  $("pool-mem-go").className = `st-btn ${go === "Remove" ? "st-btn--danger" : "st-btn--primary"} pool-btn-sm`;
  $("pool-mem-why").textContent = "";
  dialog.oncancel = (e) => {
    if (poolMemSending) e.preventDefault();
  };
  dialog.onclose = () => focusAfter(opener);
  dialog.onkeydown = (e) => {
    if (e.key === "Enter" && !e.repeat && !e.isComposing && e.target.id === "pool-mem-name") $("pool-mem-go").onclick();
  };
  $("pool-mem-cancel").onclick = () => poolMemSending || dialog.close();
  $("pool-mem-go").onclick = async () => {
    if (poolMemSending) return;
    $("pool-mem-why").textContent = membersRefusal();
    if (membersRefusal()) return;
    await sendMembers(body());
    dialog.close();
  };
  dialog.showModal();
  memberButtons();
}

/**
 * Sends one POST pool/members (none while one is out) and shows its answer on the Map until the next action: the
 * server's message with a removal's still lines under it, else the server's line (membersError), or a plain line when no
 * answer came. A new invite is kept in the page's memory only, "+30 min" moves its end, and Copy takes the focus
 * from the hidden form. Every button waits until a GET pool asked after the answer was drawn, so no button of the old
 * lists can send again. The answer is then scrolled into view, since the button pressed may sit far below it.
 */
async function sendMembers(body) {
  if (poolMemSending) return;
  poolMemSending = true;
  membersNote("", true);
  memberButtons();
  let line = MEM_NO_ANSWER, ok = false;
  try {
    const r = await fetch("pool/members", {method: "POST", headers: headers(true), body: JSON.stringify(body), signal: AbortSignal.timeout(120000)});
    const got = await r.json().catch(() => ({}));
    const still = r.ok && Array.isArray(got.still) ? got.still : [];
    ok = r.ok && !still.length;
    line = r.ok ? esc(got.message || "") + (still.length ? `<ul class="pool-list">${still.map((x) => `<li>${esc(x)}</li>`).join("")}</ul>` : "")
      : membersError(r.status, got);
    if (r.ok && poolState && "more" in body && poolState.invite) {
      poolState.invite.until = got.until;
      if (poolInvite) poolInvite.until = got.until;
    } else if (r.ok && poolState && ("invite" in body || "cancel" in body)) {
      poolInvite = got.invite ? {text: String(got.invite), until: got.until} : null;
      poolState.invite = got.invite ? {until: got.until, many: Boolean(body.invite.minutes), joined: 0} : null;
    }
  } catch (e) {
    console.error(e);
  }
  poolMemAt = poolPolls;
  membersNote(line, ok);
  drawMapInvite(poolState);
  if (poolInvite && body.invite) $("pool-map-copy").focus();
  await pollPoolAgain();
  $("pool-map-note").scrollIntoView({block: "nearest"});
  poolMemSending = false;
  memberButtons();
}

/** Waits for the GET pool that is out, if one is, then asks it once more and waits for that answer to be drawn. */
async function pollPoolAgain() {
  while (poolAsking) await new Promise((r) => setTimeout(r, 50));
  poolAskedAt = 0;
  await loadPoolState();
}

/**
 * Returns the line for a POST pool/members that failed: the server's line, else one with the status. The members
 * guard's 403 is followed by the tunnel that opens the page on the main PC (tunnelHtml); it is told by its type and
 * its fixed lines, since the Host check's 403 has the same type. The line that asks for the main PC's IP address has no
 * tunnel.
 */
function membersError(status, answer) {
  const e = (answer && answer.error) || {}, line = esc(e.message || `The server could not do it (status ${status}).`);
  return status === 403 && e.type === "forbidden" && [MEM_ONLY_HERE, MEM_ONLY_MAIN].includes(e.message) ? `${line}${tunnelHtml()}` : line;
}

/**
 * Shows a members answer line (HTML: any server text in it is escaped) on the Map, as a warning unless ok.
 */
function membersNote(html, ok) {
  const note = $("pool-map-note");
  note.innerHTML = html;
  note.className = ok ? "muted small" : "pool-est-note";
}

/** Copies text to the clipboard and says in the element status whether that worked. */
async function copyPoolText(text, status) {
  let line = "Copied.";
  try {
    await navigator.clipboard.writeText(text);
  } catch (e) {
    line = "Could not copy: select the text and copy it by hand.";
  }
  status.textContent = line;
}

const CHAIN_CERTS = "When this is started on the main PC or from its LAN, the main PC gives each worker in the chain its chain neighbours' certificates. From then on those neighbours can drive that worker's engine, until they are removed from the pool.";
const SEC_YES = {
  tls: "Every link between the pool's PCs, the engines' links and the calls to each PC's agent, uses TLS 1.3. Each end accepts only a certificate that its own trust list names, checked by its fingerprint, and the Pools tab's calls to a member accept only that member's own. No setting turns this off: an engine or an agent without its key folder does not start.",
  control: ["Only this PC, through this server, and each member itself can start, stop or load a model on a member. Whoever may use this server's pool routes uses this PC's part: see what the server's callers can do, below.",
            "This PC's agent takes orders from this PC alone. Every member reports that only it and this PC drive its agent and that its engine accepts no other PC as its main PC. An engine a member started before its trust list last changed keeps the old list until it restarts."],
  invite: ["A PC that joins with an invite waits until an admin approves it on the Map, and until then no PC of the pool trusts it. The join is TLS 1.3 too: the new PC checks this PC's certificate against the invite, and this PC checks the invite's one-time code.",
           "A removed PC is trusted by no member, and this PC holds none of its certificates: every member answered and takes orders from this PC, none reports holding its certificate, and each was seen with no worker of its agent running since the removal. This PC's own engine, if it started before the removal, still accepts the removed PC as a stage until it restarts."],
  relay: "A link is direct or relayed: the page marks it relayed when Tailscale on one of its two PCs says so, and cannot see any other hop on the way. A relay, like any other hop, only passes the encrypted data on: it cannot read or change it, but it sees which two PCs talk, when data moves and how much, and it can delay or cut the link.",
  api_key: "Requests to this server need its API key. Open without one: the web pages and their files, /health, generated pictures by their random file name, and browsers' CORS checks. /v1/telemetry also opens with the telemetry key, when one is set."};
const SEC_NO = {
  control: "Not confirmed: only this PC and each member itself can start, stop or load a model on a member. It holds when this PC can read its key folder and members.json, its key folder has an overseers/ folder that names no other PC, and every member answers with an agent new enough to say whom it trusts and has overseers/ and peers/ folders that name only this PC. The Map marks a member that does not answer. When a layout of three or more PCs is applied or compared from this PC or its LAN, this PC gives each member in the chain its neighbours' certificates for its peers/ folder, so this does not hold from then on, until those neighbours are removed from the pool.",
  invite: ["Not confirmed: a removed PC is trusted by no member. It holds when this PC can read its key folder and members.json, every member answers with an agent new enough to say whom it trusts and has this PC in its overseers/ folder, no PC holds a removed PC's certificate, and, once a PC was removed, each member has been seen with no worker of its agent running since then and since this server started.",
           "Even then, this PC's own engine, if it started before the removal, accepts the removed PC as a stage until it restarts. The Map marks a member that does not answer, and a removal lists who may still trust the PC."],
  api_key: `Not confirmed: requests to this server need an API key. This server was started without one: set "api_key" in its run config, or start it with --api-key, then restart it.`};
const SEC_NONE = "The server confirms none of these for this pool right now.";
const SEC_WHO = {open: "This server has no API key, so anyone who can reach its port", key: "Whoever holds this server's API key"};
const SEC_CAN = [
  " can do everything this page does, but manage members only from this PC or its LAN. They can read the pool's data (the PCs' names, ids, hardware and links), the Monitor, the answer being written and, while the API monitor is on, the last 100 prompts and answers. They can load or unload the model, switch it while model switching is on, change the VRAM reserve, the settings and the saved conversations the server keeps, run link tests, save layouts and apply one, which stops and starts the pool's engines.",
  "They can use the model and any MCP tools this server runs, which act with the rights of the user that runs Strata and so may read and change files on this PC, and have the model read any picture file on this PC or fetch any web address from it. For managing members, a tunnel or port forwarder on this PC counts as this PC, and \"pool_lan\": false in the run config keeps it to this PC alone. But a tool that writes files on this PC can change whom it trusts."];
const SEC_NOT = [
  "Members are trusted. This PC reads every prompt and answer, and every stage gets the tokens of each prompt and answer, which the model's tokenizer turns back into the text, and the numbers passed between layers.",
  "A stage set up to keep session files writes its part of a conversation to its own disk. Encryption keeps outsiders off the links between PCs; it does not hide a chat from the pool's own PCs.",
  "Any PC whose certificate is in a member's peers/ folder can use that member's engine as its own stage. A PC in this PC's peers/ folder is accepted by this PC's engine as a stage, so it gets a stage's data if it answers at a stage's address.",
  "A PC with no overseers/ folder lets every PC it trusts run its whole agent: start and stop engines, write files and read its logs.",
  "Whoever can read a PC's key folder can act as that PC, and whoever can write in it chooses whom that PC trusts. Keep it readable only by the user who runs Strata (and the administrators), as --stage-keygen makes it.",
  "The engine's, the agent's and an open invite's ports take connections from anyone who reaches them. On the engine's and the agent's ports, a caller without a certificate the PC trusts gets no further than the TLS handshake, where it sees the PC's certificate; on an open invite's port anyone gets through TLS, and every wrong code gets the same refusal. Anyone can still open connections and keep them busy, so open these ports only to the pool's PCs.",
  "A PC's certificate holds the PC's host name, or the name given to --stage-keygen when its key was made, so whoever reaches one of these ports sees that name in the TLS handshake.",
  "The Monitor tab's Pools card reads each worker's agent with any certificate this PC trusts, not only that member's own. It only reads a worker's facts and log, from the addresses in this server's run config.",
  "An invite is a secret until it is used, closed or runs out: after 30 minutes for one from the Map (+30 min adds time), after an hour for one from stage_join.py invite. Whoever holds it can join and wait for approval. It holds this PC's address, its certificate's fingerprint and a one-time code. Approve a PC only when the short code on its screen matches the one the Map shows.",
  "This server's own page and API are plain HTTP, not TLS: from another PC, prompts, answers and the API key cross the network readable, unless that connection is encrypted some other way, such as an ssh tunnel."];

/**
 * Draws the Security page from GET pool's protection keys, with the page's fixed sentences only: one for each key it
 * holds, each key this build can leave out and does not hold under its own heading with what would make it true, and
 * what the protection does not cover, first what the server's callers can do: anyone who reaches it when it has no API
 * key, else every holder of its API key.
 */
function drawSecurity(p) {
  const keys = p.protection || [];
  const items = (lines) => lines.map((x) => `<li>${x}</li>`).join("");
  const yes = Object.keys(SEC_YES).filter((k) => keys.includes(k)).flatMap((k) => SEC_YES[k]);
  const no = Object.keys(SEC_NO).filter((k) => !keys.includes(k)).flatMap((k) => SEC_NO[k]);
  $("pool-sec-yes").innerHTML = items(yes.length ? yes : [SEC_NONE]);
  $("pool-sec-no").innerHTML = items(no);
  $("pool-sec-maybe").hidden = !no.length;
  $("pool-sec-not").innerHTML = items([SEC_WHO[keys.includes("api_key") ? "key" : "open"] + SEC_CAN[0], ...SEC_CAN.slice(1), ...SEC_NOT]);
}

/**
 * Starts a pool of this PC alone (POST pool/start), then asks for GET pool and shows the new pool's Map, where PCs
 * are added, with the server's line on whether the run config keeps the pool (a warning when
 * it does not). A refusal's line, or a line for no answer, stays on the card.
 */
async function startPool() {
  const line = $("pool-start-line");
  $("pool-start").disabled = true;
  line.textContent = "Starting the pool…";
  try {
    const r = await fetch("pool/start", {method: "POST", headers: headers(true), body: "{}", signal: AbortSignal.timeout(120000)});
    const answer = await r.json().catch(() => ({}));
    if (!r.ok) {
      line.textContent = (answer.error && answer.error.message) || `The pool could not be started (status ${r.status}).`;
      return;
    }
    line.textContent = "";
    poolPage = "map";
    poolAskedAt = 0;
    await loadPoolState();
    membersNote(esc(answer.line || ""), answer.saved);
  } catch (e) {
    line.textContent = WHAT_NO_ANSWER;
  } finally {
    $("pool-start").disabled = false;
  }
}
