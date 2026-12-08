// The Pool tab (read-only): the pool's PCs in layer order, this PC (the overseer and the head) and then each remote
// stage's worker, from the same "stages" of GET /metrics?workers=1 as the Monitor's Pools card. No "stages" is a one-PC pool.
const POOL_COLORS = ["var(--st-accent)", "var(--st-info)", "var(--st-warn)", "var(--st-danger)"];
const HERE_STATE = {generating: ["st-badge--generating", "Generating"], reading: ["st-badge--reading", "Reading prompt"],
                    idle: ["", "Idle"], unloaded: ["", "Unloaded"]};
const poolColor = (i) => POOL_COLORS[i] || "var(--st-ink-muted)";
const POOL_MAX_LAYERS = 256;

// Each PC of the pool as a row: name, role, GPU and its memory in bytes, layers, state badge, its link to the next PC,
// and the Monitor's figures: own layers' ms a window, since when the link has its state, reconnects, expert cache and
// last error. A worker goes by its PC's name from GET /pool, never by its host name or address; `label` is what the
// Monitor names it by when no pool holds it (GPU, else host, else address).
function poolPCs(m) {
  const s = m.stages, ws = (s && s.workers) || [], hw = m.hardware || {}, st = m.hardware_static || {};
  const [cls, text] = HERE_STATE[(m.live || {}).state] || HERE_STATE.idle;
  const here = {name: "Main PC", label: "This PC", sub: "", role: s ? "overseer + head" : "overseer + every layer",
                gpu: st.gpu_name, used: hw.gpu_mem_used, total: hw.gpu_mem_total, layers: s ? s.local_layers : null,
                own: s ? s.gap_ms : null, cls, text};
  const stages = ws.map((w, i) => {
    const g = w.gpu || {};
    const [c, t, tip] = WK_STATE[w.state] || WK_STATE.unknown;
    return {name: stageName(i + 1, ws.length), label: g.name || w.host || w.address, sub: w.version ? `v${w.version}` : "",
            role: "stage", gpu: g.name, used: g.used_mib == null ? null : g.used_mib * 1048576,
            total: g.vram_mib ? g.vram_mib * 1048576 : null, layers: w.layers, cls: c, text: t, tip,
            own: w.state === "connected" ? w.own_ms : null, since: w.since, reconnects: w.reconnects,
            provisional: s.provisional, slots: w.cache_slots, cache_gib: w.cache_gib, error: w.error};
  });
  return [here, ...stages].map((pc, i) => ({...pc, link: ws[i] && ws[i].state === "connected" ? ws[i].round_trip_ms : null,
                                         work: ws[i] ? ws[i].worker_ms : null, net: ws[i] ? ws[i].link_ms : null,
                                         kind: ws[i] ? ws[i].link_kind : null}));
}

// A PC's link to the next one: the engine's round trip per window holds the next PC's work, so it is split into the
// work on the next PC and the network, or said to include that work when the split is not known.
function linkToNext(pc) {
  if (pc.link == null) return "–";
  return pc.work != null && pc.net != null ? `${fmt(pc.work, 1)} ms on the next PC + ${fmt(pc.net, 1)} ms network`
    : `${fmt(pc.link, 1)} ms a window, the next PC's work included`;
}

// A tailnet link's kind from this PC's Tailscale: direct, or relayed through a DERP server (slow).
function linkKind(k) {
  if (k.kind === "direct") return `<span class="muted small wk-sub">Tailscale: direct</span>`;
  return `<span class="small wk-sub" title="Tailscale relays this link through its DERP servers, which are slow">Tailscale: relayed${k.region ? ` via ${esc(k.region)}` : ""}</span>`;
}

// Fills the Pool tab: the summary and speeds, the layer map, the average decode window's split, and the PCs table.
// The layer total is the last worker's last layer + 1, read from another PC's log, so it is used only up to
// POOL_MAX_LAYERS: the remote stage runs a 48-layer model (docs/REMOTE_STAGE.md, layers 26-47 on the worker), and
// 256 leaves room for a larger one while keeping the map a few hundred cells. Past it the map and shares stay empty.
function renderPool(m) {
  const s = m.stages, ws = (s && s.workers) || [], pcs = poolPCs(m), t = m.totals || {};
  const tail = ws.length ? ws[ws.length - 1].layers : null;
  const total = tail && Number.isInteger(tail[1]) && tail[1] >= 0 && tail[1] < POOL_MAX_LAYERS ? tail[1] + 1 : null;
  const span = (l) => (l ? `${l[0]}–${l[1]}` : "–");
  const share = (pc) => (!s ? 100 : total && pc.layers ? (100 * (pc.layers[1] - pc.layers[0] + 1)) / total : null);
  const tenth = (v) => Math.round(v * 10) / 10;
  const pct = (v) => (v == null ? "–" : `${fmt(tenth(v), Number.isInteger(tenth(v)) ? 0 : 1)}%`);
  $("pool-sum").textContent = s ? `${pcs.length} PCs${total ? ` · ${total} layers` : ""}` : "The main PC runs every layer";
  const read = (t.prompt_tokens || 0) - (t.reused || 0);
  const speeds = [t.decode_ms > 0 && t.output_tokens > 0 ? `decode ${fmt(t.output_tokens / (t.decode_ms / 1000), 1)} tok/s` : "",
                  t.prompt_ms > 0 && read > 0 ? `prompt ${fmt(read / (t.prompt_ms / 1000))} tok/s` : ""].filter(Boolean);
  $("pool-speed").textContent = speeds.length ? `Average since ${clock(t.since)}: ${speeds.join(" · ")}` : "No requests yet: the speeds show after the first answer.";
  $("pool-map").hidden = !total;
  $("pool-map").innerHTML = total ? Array.from({length: total}, (_, l) => {
    const i = pcs.findIndex((pc) => pc.layers && l >= pc.layers[0] && l <= pc.layers[1]);
    return `<span data-node="${i < 0 ? "" : i}" title="layer ${l}${i < 0 ? "" : ` · ${esc(pcs[i].name)}`}"></span>`;
  }).join("") : "";
  $("pool-legend").innerHTML = pcs.map((pc, i) =>
    `<span><i style="background:${poolColor(i)}"></i>${esc(pc.name)} · ${s ? `layers ${span(pc.layers)}` : "every layer"} · ${pct(share(pc))}</span>`).join("");
  const w0 = ws[0];
  const split = w0 && w0.state === "connected" && s.gap_ms != null && w0.worker_ms != null && w0.link_ms != null
    ? [["Main PC", s.gap_ms, poolColor(0)], [ws.length > 1 ? "The other PCs" : "The other PC", w0.worker_ms, poolColor(1)],
       ["Network", w0.link_ms, "var(--st-ink-muted)"]] : null;
  $("pool-split-card").hidden = !split;
  if (split) {
    $("pool-split-sum").textContent = `${fmt(split.reduce((a, p) => a + p[1], 0), 1)} ms a window`;
    $("pool-split").innerHTML = split.map(([, v, c]) => `<span style="flex-grow:${v};background:${c}"></span>`).join("");
    $("pool-split-legend").innerHTML = split.map(([n, v, c]) => `<span><i style="background:${c}"></i>${n} ${fmt(v, 1)} ms</span>`).join("");
  }
  $("pool-body").innerHTML = pcs.map((pc) => `<tr>
      <td><span class="wk-name">${esc(pc.name)}</span>${pc.sub ? `<span class="muted small wk-sub">${esc(pc.sub)}</span>` : ""}</td>
      <td>${pc.role}</td>
      <td>${esc(pc.gpu || "–")}${pc.total ? `<span class="muted small wk-sub">${gb(pc.used)} / ${gb(pc.total, 0)} GB</span>` : ""}</td>
      <td>${s ? span(pc.layers) : "all"}</td>
      <td class="num">${pct(share(pc))}</td>
      <td><span class="st-badge ${pc.cls}"${pc.tip ? ` title="${esc(pc.tip)}"` : ""}>${pc.text}</span></td>
      <td>${linkToNext(pc)}${pc.kind ? linkKind(pc.kind) : ""}</td></tr>`).join("");
  const [hint, note] = s ? stageNotes(s, "workers' GPU and VRAM figures") : ["", ""];
  const silent = ws.map((w, i) => (s.agents && w.agent && w.agent.ok === false
    ? `No node agent answered on ${pcs[i + 1].name}. See the Monitor tab's Pools card for why.` : ""));
  $("pool-note").textContent = [hint, s && !s.agents ? note : "", ...silent].filter(Boolean).join(" ");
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

const MON_WORKER = {gone: "No worker", silent: "Not answering"};

/** Asks for GET pool from the Monitor tab, unless the server already answered that it has no pool (a 404 leaves poolText null). */
function loadMonitorPool() {
  if (poolText !== null) loadPoolState();
}

/**
 * Fills the Monitor's Pools card from the last GET pool answer and m, GET metrics?workers=1: one block for each pool that
 * serves with more than this PC in it, and a plain block for a remote stage that no pool's block took (its stages do
 * not match the serving pool's PCs one to one, or there is no pool). The plain block waits until GET pool has answered
 * (a 404 leaves poolText null), so a pool still being asked for is not called missing. With neither the card is hidden.
 */
function renderMonitorPools(m) {
  const p = poolState, pools = p ? overviewPools(p).filter((x) => x.applied && x.pcs.length > 1) : [];
  const s = m.stages, live = poolPCs(m);
  const fits = Boolean(s) && pools.length > 0 && poolLinks(pools[0], p.pcs, "chain").ok.length === live.length;
  const plain = s && !fits && (p || poolText === null) ? monitorStageHtml(s, live) : "";
  $("mon-pool-card").hidden = !pools.length && !plain;
  $("mon-pool-body").innerHTML = pools.map((pool, i) => monitorPoolHtml(p, pool, live, i === 0 && fits ? s : null)).join("") + plain;
}

/**
 * Returns one pool's block on the Monitor: its name, state badge, model and a link to the Map, the server's line while it
 * does not serve, its PCs, rate and hand-off rows, one row per PC in chain order, the stage's notes, and the PCs on
 * standby or out of use. s is GET metrics' stages when they match this pool's PCs one to one, else null: then only this
 * PC's row has live figures.
 */
function monitorPoolHtml(p, pool, live, s) {
  const [tone, word] = poolApplying() ? ["reading", "Loading"] : poolBenching() || fastRunning(p) ? ["queued", "Testing"]
    : servesNothing(p) || workerGone(p) ? ["error", "Not serving"] : ["generating", "Serving"];
  const sv = p.serving || {}, {ok} = poolLinks(pool, p.pcs, "chain"), ranges = layerRanges(pool, p.models || [], ok);
  const seen = (pool.measured || {}).prose_tok_s, est = pool.estimate && pool.estimate.ok && pool.estimate.prose_tok_s;
  const rate = seen != null ? ` · ${fmt(seen, 1)} tok/s prose` : est ? ` · ${rangeText(est, 1)} tok/s prose, estimated` : "";
  const rows = ok.map((id, i) => {
    const pc = (i === 0 || s ? live[i] : null) || {}, gone = MON_WORKER[(sv.workers || {})[id]];
    const badge = i === 0 ? ["", "This PC"] : gone ? ["st-badge--error", gone] : [pc.cls || "", pc.text || "Unknown", pc.tip];
    return [pcOf(p.pcs, id).name, ranges[i] ? `${ranges[i][0]}–${ranges[i][1]}` : "–", badge, pc, (s && live[i - 1]) || {}];
  });
  const others = p.pcs.filter((pc) => !pool.pcs.includes(pc.id));
  const names = (off) => andList(others.filter((pc) => Boolean(pc.off) === off).map((pc) => esc(pc.name)));
  const foot = [names(false) && `On standby: ${names(false)}.`, names(true) && `Out of use: ${names(true)}.`].filter(Boolean).join(" ");
  return `<div class="wk-card">
    <div class="req-head"><div><span class="wk-name">${esc(pool.name)}</span> <span class="st-badge st-badge--${tone}">${word}</span>
      <span class="muted small">${esc(pool.model || "")}</span></div><a class="small" href="#pool/map">Open the Map</a></div>
    ${word === "Not serving" && sv.line ? `<p class="pool-banner down">${esc(sv.line)}</p>` : ""}
    <p class="muted small wk-note">${ok.length} PCs${rate}${s && s.rows ? ` · hand-off rows ${esc(s.rows)}` : ""}</p>
    ${monitorTable(rows)}${s ? monitorNotes(s) : ""}
    ${foot ? `<p class="muted small wk-note">${foot}</p>` : ""}</div>`;
}

/**
 * Returns the Monitor's block for a remote stage that no pool holds (a server started with --remote-stage by hand):
 * this PC, then each worker named by its GPU, else its host, else its address, in the pool block's table.
 */
function monitorStageHtml(s, live) {
  const span = (l) => (l ? `${l[0]}–${l[1]}` : "–");
  const rows = live.map((pc, i) => [pc.label, span(pc.layers), [pc.cls, pc.text, pc.tip], pc, live[i - 1] || {}]);
  return `<div class="wk-card">
    <span class="wk-name">Workers set in the run config, not in a pool</span>
    <p class="muted small wk-note">${live.length > 1 ? `${live.length} PCs` : "No worker yet"}${s.rows ? ` · hand-off rows ${esc(s.rows)}` : ""}</p>
    ${monitorTable(rows)}${monitorNotes(s)}</div>`;
}

/**
 * Returns the Monitor's table of PCs from rows of [name, layers, [badge class, word, title], pc, prev]: pc holds the
 * PC's live figures from poolPCs (empty without them) and prev the PC before it, whose round trip holds the link to
 * this PC and this PC's work. A worker's last error gets a row of its own under it.
 */
function monitorTable(rows) {
  const sub = (text, title = "") => `<span class="muted small wk-sub"${title ? ` title="${esc(title)}"` : ""}>${text}</span>`;
  const body = rows.map(([name, layers, [cls, text, tip], pc, prev]) => {
    const pct = pc.total ? Math.min(100, (100 * pc.used) / pc.total) : 0;
    const split = prev.work != null && prev.net != null;
    const since = pc.since ? sub(esc(clock(pc.since)), `${pc.text} since ${new Date(pc.since * 1000).toLocaleString()}`) : "";
    const again = pc.reconnects > 0 ? sub(`${pc.provisional ? "≥ " : ""}${fmt(pc.reconnects)} reconnect${pc.reconnects === 1 ? "" : "s"}`,
      pc.provisional ? "Still counting: the log is read on at each look" : "Links made again since this server started (an engine restart makes one too)") : "";
    const catching = pc.provisional ? sub("catching up", "The log is still being read: this state is as of the part read so far") : "";
    const err = pc.error ? `<tr class="wk-err"><td colspan="7"><div class="wk-err__text">${icon("error", "st-icon st-icon--sm")}<span>${esc(clock(pc.error.at))}${pc.error.at ? " · " : ""}${esc(pc.error.text || "")}</span></div></td></tr>` : "";
    return `<tr${err ? ' class="wk-has-err"' : ""}><td><span class="wk-name">${esc(name)}</span>${pc.sub ? sub(esc(pc.sub)) : ""}</td><td>${layers}</td>
      <td><span class="st-badge ${cls}"${tip ? ` title="${esc(tip)}"` : ""}>${text}</span>${since}${again}${catching}</td>
      <td class="num">${pc.own == null ? "–" : `${fmt(pc.own, 1)} ms`}</td>
      <td class="num">${prev.link == null ? "–" : `<span title="${split ? `${fmt(prev.work, 1)} ms on this PC + ${fmt(prev.net, 1)} ms network` : `${fmt(prev.link, 1)} ms a window, this PC's work included`}">${fmt(split ? prev.net : prev.link, 1)} ms</span>`}</td>
      <td>${pc.total ? `${gb(pc.used)} / ${gb(pc.total, 0)} GB<div class="st-progress"${pct > 95 ? ' data-tone="danger"' : ""}><div class="st-progress__bar" style="width:${pct}%"></div></div>` : "–"}</td>
      <td class="num">${fmt(pc.slots)}${pc.cache_gib ? sub(`${fmt(pc.cache_gib, 1)} GB`) : ""}</td></tr>${err}`;
  }).join("");
  return `<div class="table-wrap"><table class="st-table"><thead><tr><th>PC</th><th>Layers</th><th>State</th>
    <th class="num" title="Time per verify window of this PC's layers and the head, or of a worker's own layers from its log (mean of the last 64 windows)">Own layers</th>
    <th class="num" title="Network time per window to this PC, or the whole round trip when the split is not known">Link</th><th>VRAM</th>
    <th class="num" title="Expert cache slots on the worker's GPU, and their size">Expert cache</th></tr></thead><tbody>${body}</tbody></table></div>`;
}

/** Returns a remote stage's two note lines (the settings it lacks, the node agents' note) under the Monitor's table, each only when it says something. */
function monitorNotes(s) {
  return stageNotes(s, "Own layers, VRAM, Expert cache and engine version").filter(Boolean)
    .map((line) => `<p class="muted small wk-note">${esc(line)}</p>`).join("");
}

const MIB = 1048576;
const POOL_PAGES = ["map", "overview", "pcs", "layout", "estimator", "results", "members", "security"];
const BADGES = {m: "Measured", e: "Estimated", n: "Needs test"};
const DRIVE_KINDS = {nvme: "NVMe", sata: "SATA SSD", usb: "USB drive", hdd: "Hard disk"};
const LINK_KINDS = {lan: "Direct, LAN", direct: "Direct, internet", relayed: "Relayed"};
const KIND_WORDS = {lan: "LAN", direct: "direct", relayed: "relayed"};
const PC_WHY = {never: "Never tested", age: "Older than 7 days", hardware: "Hardware, driver or engine changed since the test"};
const POOL_FIGURES = [["prose_tok_s", "Prose", "tok/s", 1], ["code_tok_s", "Code", "tok/s", 1],
                      ["first_token_s", "First token", "s", 2], ["prompt_4k_s", "4K prompt", "s", 1],
                      ["prompt_30k_s", "30K prompt", "s", 1]];
const ASSUMED = {"prose counts":
                   "Prose uses reference counts: the pool has served fewer than 200 windows of prose.",
                 "code counts": "Code uses reference counts: the pool has served fewer than 200 windows of code.",
                 rows: "The rows per window are outside the range the PCs were measured at.",
                 cut: "A PC holds a different number of layers than it was measured with.",
                 "first token": "The first token is priced as a prompt chunk, not measured.",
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
const POOL_OFF = "Not serving now: see the line above";
const POOL_ALONE = `This pool is only this PC. To add a PC, open the <a href="#pool/map">Map</a> and press + Add PCs.`;
const POOL_MAP_MAX = 8;
const BENCH_BUSY = "A benchmark is running. Try again when it ends.";
const POOL_BUSY = {check_running: "A check is already running.", request_running: "A request is being served. Try again in a moment.",
                   bench_running: BENCH_BUSY, fastest_running: "The fastest setup is being found. Try again when that ends."};
const POOL_CANT = "Could not start the test.";
const POOL_BOX = [116, 44];
const POOL_OVERSEER = [96, 32];
const WHAT_MAX_PCS = 8;
const WHAT_MAX_NEW = 7;
const WHAT_BUSY = {request_running: "The pool is serving a request. Try again when it is idle.",
                   estimate_running: "Another estimate is running. Try again in a moment."};
const WHAT_NO_POOL = "No pool data: the server has no pool to estimate for.";
const WHAT_NO_ANSWER = "No answer from the server.";
const WHAT_NEEDS_TEST = "No estimate: something it needs has not been measured yet.";
const WHAT_PARTS = {gpu: "GPU work", network: "Network wait", drive: "Drive wait"};
const poolPaths = new Map();
let poolState = null, poolPage = "map", poolAskedAt = 0, poolAsking = false, poolText, poolRunning = false, poolWatched = false;
let poolWhat = null, poolLayout = null, poolShown = null;

/**
 * Asks for GET pool at most every 5 s while the Pools tab is open, and every second while a check, an apply or a
 * benchmark runs (a check on a LAN takes about a second), one request at a time. The pages are drawn again only when
 * something other than the check, the apply or the benchmark changed, so focus and selection survive them, which only
 * update their lines. On a 404 the tab stays as it was, and any other failure keeps the last answer on the page, says
 * on the Security page that its lines may be out of date and on the Map that the server is not reachable (showMapLost),
 * and goes back to the 5 s pace (a running apply keeps the 1 s
 * pace). An answer to a request sent before this page's apply or benchmark started keeps the page's own apply and
 * benchmark state, so it cannot show the old one again, and an answer to a request sent before the last members answer
 * came is dropped, so it cannot draw the members as they were before that action.
 */
async function loadPoolState() {
  const busy = poolRunning || poolApplying() || poolBenching() || Boolean(poolState && fastRunning(poolState));
  if (poolAsking || Date.now() - poolAskedAt < (busy ? 1000 : 5000)) return;
  poolAsking = true;
  const asked = ++poolPolls;
  poolAskedAt = Date.now();
  try {
    const r = await fetch("pool", {headers: headers(), signal: AbortSignal.timeout(5000)});
    if (asked <= poolMemAt) return;
    if (!r.ok && r.status !== 404) {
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
 * The Estimator starts over each time it is shown after another page. The Layout keeps its draft: shown after another
 * page it is drawn again and asks for its estimate again. Tests and results asks for the history and starts Compare over
 * each time it is shown after another page. Leaving a page forgets the invite it showed (the Map and Members show one).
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
  if (shown !== "estimator") poolWhat = null;
  else if (!poolWhat) startWhatIf();
  if (shown === "layout" && poolShown !== "layout") {
    if (poolLayout) {
      drawLayout();
      askLayoutSoon();
    } else {
      startLayout();
    }
  }
  if (shown === "results" && poolShown !== "results") {
    startCompare();
    askHistory();
  }
  poolShown = shown;
  return poolPage === "map" ? "pool" : `pool/${poolPage}`;
}

/** Returns a selector for the focused button of the PCs page (a Test link or a Details button), or null. */
function focusedPoolButton() {
  const a = document.activeElement;
  if (!a || !$("pool-page-pcs").contains(a)) return null;
  if (a.dataset.check) return `[data-check="${CSS.escape(a.dataset.check)}"]`;
  return a.dataset.pc ? `[data-pc="${CSS.escape(a.dataset.pc)}"]` : null;
}

/**
 * Draws the pages of the Pools tab from one GET pool answer (the loading line goes), or only the card without a pool
 * when there is none. All the HTML is built before anything on the page changes, so an answer that cannot be drawn
 * leaves the last draw as it was.
 * A focused button of the PCs page hands its focus to its new copy. The Overview's counts line says how many PCs wait
 * for approval, with a link to the Map. While the Layout is shown, an answer whose estimates changed (the
 * server worked them out again from new measurements) makes it ask for its own estimate again, so its figures and the
 * server's come from the same measurements. The first pool data asks for the history once, so the serving card has its
 * benchmark on any page (Tests and results asks for it itself when it is shown). Opened by a name or by an address
 * outside the LAN, the card without a pool gives the tunnel to the main PC (tunnelHtml) in place of Start.
 */
function renderPoolState(p) {
  const focused = focusedPoolButton(), first = Boolean(p) && !poolState;
  const fresh = Boolean(p && poolLayout && poolShown === "layout") && estimatesOf(p) !== estimatesOf(poolState);
  const models = (p && p.models) || [];
  const cards = p ? overviewPools(p) : [];
  const maps = p ? cards.map((pool, i) => poolCardHtml(p, pool, i)).join("") + standbyHtml(p) : "";
  const waiting = (p && p.waiting) || [];
  const table = p ? `<thead><tr><th>PC</th><th>GPU · VRAM</th><th>RAM</th><th>CPU</th><th>Drive · read rate</th>
    ${models.map((m) => `<th>${esc(m.name)}: in memory / from drive</th>`).join("")}<th>Speed alone, prose</th><th>Last tested</th><th></th></tr></thead>
    <tbody>${p.pcs.map((pc) => pcRowHtml(pc, models)).join("")}</tbody>` : "";
  const matrix = p ? matrixHtml(p.pcs, p.links || []) : "";
  const away = !MEM_HERE.test(location.hostname);
  poolState = p;
  $("pool-loading").hidden = true;
  $("pool-none").hidden = Boolean(p);
  $("pool-none-here").hidden = away;
  $("pool-none-away").hidden = !away;
  $("pool-none-away").innerHTML = away ? tunnelHtml("A pool is started on the main PC, or from its LAN by its IP address.") : "";
  $("pool-start").onclick = startPool;
  $("pool-pages").hidden = !p;
  $("pool-maps").innerHTML = maps;
  $("pool-wait").innerHTML = waiting.length ? ` · <a href="#pool/map">${waiting.length} waiting</a>` : "";
  showPoolPage();
  if (!p) return;
  if (first && poolShown !== "results") askHistory();
  $("pool-maps").onclick = (e) => {
    if (e.target.closest("[data-bench]")) return openOneBench();
    const button = e.target.closest("[data-path]");
    if (!button) return;
    const card = button.closest("[data-pool]");
    const pool = cards[Number(card.dataset.pool)];
    poolPaths.set(pool.pcs.join(), button.dataset.path);
    for (const b of button.parentNode.children) b.setAttribute("aria-checked", String(b === button));
    card.querySelector("[data-draw]").innerHTML = poolDrawHtml(p, pool, button.dataset.path);
  };
  $("pool-pcs").innerHTML = table;
  $("pool-links").innerHTML = matrix;
  if (focused) $("pool-page-pcs").querySelector(focused)?.focus();
  $("pool-page-pcs").onclick = (e) => {
    const button = e.target.closest("[data-pc]");
    if (button) showPc(button.dataset.pc);
    const test = e.target.closest("[data-check]");
    if (test) startPoolCheck(JSON.parse(test.dataset.check), test);
  };
  drawMembers();
  drawSecurity(p);
  drawBoard(p);
  drawHistory();
  drawCompare();
  if (fresh) askLayoutSoon();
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
  $("pool-check").textContent = $("pool-map-check").textContent = poolCheckText(c);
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

/** Returns the CPU's model and its cores, or "Unknown" when an older agent did not say. */
function cpuText(c) {
  return c && c.model ? `${esc(c.model)}${c.cores ? ` · ${esc(c.cores)} cores` : ""}` : "Unknown";
}

/** Returns the drive's kind in words, such as "NVMe PCIe 4.0", or "Unknown". */
function driveText(d) {
  if (!d || !d.kind) return "Unknown";
  const kind = lookup(DRIVE_KINDS, d.kind) || esc(d.kind);
  return d.kind === "nvme" && d.pcie_gen ? `${kind} PCIe ${esc(d.pcie_gen)}.0` : kind;
}

/** Returns the drive's read rate with its badge. Only a measured or estimated rate is shown, never buffered reads. */
function readRateText(d) {
  return (d.read === "m" || d.read === "e") && d.read_mb_s != null ? `${fmt(d.read_mb_s / 1000, 1)} GB/s ${badgeHtml(d.read)}`
    : `Read rate ${badgeHtml("n")}`;
}

/** Returns a PC's GPU, VRAM, RAM and CPU as the rows of a list of specs. */
function specsHtml(pc) {
  const gpus = pc.gpus || [];
  const vram = gpus.reduce((sum, g) => sum + (g.vram_mib || 0), 0);
  const split = gpus.length > 1 ? ` (${gpus.map((g) => gb((g.vram_mib || 0) * MIB, 0)).join(" + ")})` : "";
  return [["GPU", gpus.map((g) => esc(g.name || "GPU")).join("<br>") || "Unknown"],
          ["VRAM", vram ? `${gbText(vram)}${split}` : "Unknown"],
          ["RAM", pc.ram_mib ? gbText(pc.ram_mib) : "Unknown"],
          ["CPU", cpuText(pc.cpu)]].map(([name, value]) => `<dt>${name}</dt><dd>${value}</dd>`).join("");
}

/** Returns how a PC would run one model alone: [in memory / from drive, prose speed], each with its badge, the speed "Not served yet" without one since only serving measures it. */
function soloHtml(pc, model) {
  const s = (pc.solo || []).find((x) => x.model === model.name);
  const none = badgeHtml("n"), unserved = `<span class="muted">Not served yet</span>`;
  if (!s) return [none, unserved];
  const sizes = s.drive_mib == null ? `${gbText(s.memory_mib, 1)} / Unknown` : `${gb(s.memory_mib * MIB)} / ${gbText(s.drive_mib, 1)}`;
  return [s.memory_mib != null ? `${sizes} ${badgeHtml(s.state)}` : none,
          s.prose_tok_s != null ? `${fmt(s.prose_tok_s, 1)} tok/s ${badgeHtml(s.state)}` : unserved];
}

/** Returns one row of the PCs table. */
function pcRowHtml(pc, models) {
  const [first, ...more] = pc.gpus || [];
  const gpus = first ? gpuText(first) + more.map((g) => `<span class="wk-sub muted">+ ${gpuText(g)}</span>`).join("") : "Unknown";
  const solo = models.map((m) => soloHtml(pc, m));
  const speed = models.map((m, i) => `<span class="wk-sub">${esc(m.name)}: ${solo[i][1]}</span>`).join("") || badgeHtml("n");
  const tested = pc.state === "n" ? `${badgeHtml("n")}<span class="wk-sub muted small">${lookup(PC_WHY, pc.why) || ""}</span>`
                                  : esc(clock(pc.tested_at)) || "–";
  return `<tr><td><span class="wk-name">${esc(pc.name)}</span></td><td>${gpus}</td><td>${pc.ram_mib ? gbText(pc.ram_mib) : "Unknown"}</td>
    <td>${cpuText(pc.cpu)}</td><td>${pc.drive ? `${driveText(pc.drive)}<span class="wk-sub">${readRateText(pc.drive)}</span>` : "Unknown"}</td>
    ${solo.map(([memory]) => `<td>${memory}</td>`).join("")}<td>${speed}</td><td>${tested}</td>
    <td><button class="st-btn st-btn--secondary pool-btn-sm" type="button" data-pc="${esc(pc.id)}" aria-label="Details of ${esc(pc.name)}">Details</button></td></tr>`;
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

/** Returns the lines shown for a link: its speeds, its kind or how the kind changed, and when it was tested. */
function linkLines(l) {
  if (!l || l.why === "never") return [badgeHtml("n"), l && l.error ? `Test failed: ${esc(l.error)}` : "Never tested"];
  const speed = linkSpeedText(l);
  const [was, now] = [lookup(KIND_WORDS, l.kind), lookup(KIND_WORDS, l.kind_now)];
  const kind = l.why === "kind" && was && now ? `Was ${was}, now ${now}` : linkKindText(l);
  return [speed ? `<span class="pool-cell-main${l.state === "n" ? " muted" : ""}">${speed}</span>` : "", kind,
          `${esc(clock(l.tested_at))} ${badgeHtml(l.state)}`.trim()].filter(Boolean);
}

/**
 * Returns one cell of the links matrix: the result from PC a to PC b, or that it needs a test, and a button that
 * tests the pair when both PCs are approved.
 */
function linkCellHtml(l, a, b) {
  const cls = !l || l.why === "never" ? "pool-todo" : l.state === "n" ? "pool-stale" : "";
  const test = a.approved && b.approved ? checkButtonHtml("Test link", {pair: [a.id, b.id]}, `Test the link from ${a.name} to ${b.name}`) : "";
  return `<td${cls ? ` class="${cls}"` : ""}>${[...linkLines(l), test].filter(Boolean).join("<br>")}</td>`;
}

/** Returns the matrix of links between every two PCs: the upper half holds the results, the lower half points to them. */
function matrixHtml(pcs, links) {
  const head = `<thead><tr><th></th>${pcs.map((pc) => `<th>${esc(pc.name)}</th>`).join("")}</tr></thead>`;
  const rows = pcs.map((pc, i) => `<tr><th>${esc(pc.name)}</th>${pcs.map((other, j) =>
    i === j ? `<td class="pool-self"></td>`
      : i > j ? `<td class="pool-mirror">Same as ${esc(other.name)} to ${esc(pc.name)}</td>`
        : linkCellHtml(linkBetween(links, pc.id, other.id), pc, other)).join("")}</tr>`).join("");
  return `${head}<tbody>${rows}</tbody>`;
}

/**
 * Returns where a PC sits now (head or stage of what serves with its layers, not approved yet, or on standby with no
 * layers), then the draft that holds it, if one does, marked as a draft. While nothing serves, the layout the files
 * still hold is marked as not serving.
 */
function placeText(p, id) {
  const serving = servingOf(p).pool, draft = (p.pools || []).find((x) => !x.applied && x.pcs.includes(id)), off = servesNothing(p);
  const role = serving && serving.pcs.includes(id) && roleText(p, {name: off ? POOL_NOT_SERVING : POOL_SERVING, ...serving}, id);
  const now = !role ? "On standby, holds no layers" : off && serving.name ? `${role} (not serving now)` : role;
  return draft ? `${now}. ${roleText(p, draft, id)} (draft, not applied)` : now;
}

/** Returns a PC's place in one pool: head or stage with its layers, or not approved yet. */
function roleText(p, pool, id) {
  const {ok} = poolLinks(pool, p.pcs, "chain");
  const i = ok.indexOf(id);
  if (i < 0) return `Not approved yet · ${esc(pool.name)}`;
  const range = layerRanges(pool, p.models || [], ok)[i];
  return `${i ? "Stage" : "Head"} of ${esc(pool.name)}${range ? ` · layers ${range[0]}–${range[1]}` : ""}`;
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

/** Returns the point where a line from the centre p of a box towards q leaves that box. */
function poolEdge(p, q, halfW, halfH) {
  const dx = q[0] - p[0];
  const dy = q[1] - p[1];
  const t = Math.min(halfW / Math.abs(dx || 1e-9), halfH / Math.abs(dy || 1e-9));
  return [Math.round(p[0] + dx * t), Math.round(p[1] + dy * t)];
}

/**
 * Returns the SVG map of one pool: its approved PCs round an ellipse with the head on the left, the
 * overseer in the middle with a control line to each, data links between neighbours only with their ping in the colour
 * of the link's test state (and a lock when the build lists tls in protection), and a PC that is not approved outside
 * the outline with no link. Past POOL_MAP_MAX PCs it returns "" and the pool's links list stands alone.
 */
function poolMapSvg(pool, pcs, links, path, models = [], protection = []) {
  const {ok, pairs} = poolLinks(pool, pcs, path);
  const n = ok.length;
  if (!n || pool.pcs.length > POOL_MAP_MAX) return "";
  const ring = path === "ring" && n > 2;
  const ranges = layerRanges(pool, models, ok);
  const waiting = pool.pcs.filter((id) => !ok.includes(id));
  const [w, h] = POOL_BOX;
  const [ow, oh] = POOL_OVERSEER;
  const [rx, ry] = n === 1 ? [0, 0] : n === 2 ? [150, 0] : n === 4 ? [190, 120] : n > 5 ? [290, 155] : [200, 120];
  const at = Object.fromEntries(ok.map((id, i) => {
    const angle = Math.PI + (2 * Math.PI * i) / n;
    return [id, [Math.round(rx * Math.cos(angle)), Math.round(ry * Math.sin(angle))]];
  }));
  const ov = n > 2 ? [0, 0] : [0, 78];
  const points = Object.values(at);
  const left = Math.min(...points.map((q) => q[0])) - w / 2 - 18;
  const right = Math.max(...points.map((q) => q[0])) + w / 2 + 18;
  const top = Math.min(...points.map((q) => q[1])) - h / 2 - 22;
  const bottom = Math.max(...points.map((q) => q[1] + h / 2), ov[1] + oh / 2) + 18;
  const side = waiting.map((_, k) => [right - w / 2 - k * (w + 12), bottom + 14 + h / 2]);
  const named = (id) => String(pcOf(pcs, id).name);
  const lock = protection.includes("tls");
  const short = (s) => esc(s.length > 15 ? `${s.slice(0, 14)}…` : s);
  const range = (i, sep, to) => (ranges[i] ? `${sep}${ranges[i][0]}${to}${ranges[i][1]}` : "");

  const box = ([x, y], id, sub, color, wait) => {
    const l = x - w / 2;
    const t = y - h / 2;
    return `<g${wait ? ' class="pool-map-wait"' : ""}><title>${esc(named(id))}</title><rect class="pool-map-box" x="${l}" y="${t}" width="${w}" height="${h}" rx="8"/><rect x="${l + 4}" y="${t + 7}" width="4" height="${h - 14}" rx="2" style="fill:${color}"/><text class="pool-map-name" x="${l + 14}" y="${t + 18}">${short(named(id))}</text><text class="pool-map-sub" x="${l + 14}" y="${t + 34}">${sub}</text><use href="#pool-shield" x="${l + w - 18}" y="${t + 5}" width="13" height="13" class="${wait ? "pool-map-amber" : "pool-map-ok"}"/></g>`;
  };
  const control = points.map((q) => {
    const [x1, y1] = poolEdge(ov, q, ow / 2, oh / 2);
    const [x2, y2] = poolEdge(q, ov, w / 2, h / 2);
    return `<line class="pool-map-ctl" x1="${x1}" y1="${y1}" x2="${x2}" y2="${y2}"/>`;
  });
  const data = pairs.map(([a, b]) => {
    const l = linkBetween(links, a, b);
    const relay = l && l.kind === "relayed" ? " pool-map-relay" : "";
    const arrow = `url(#pool-arrow${relay ? "-relay" : ""})`;
    const text = l && l.ping_ms != null ? `${fmt(l.ping_ms, 1)} ms` : "Needs test";
    const state = l && l.ping_ms != null && l.state === "m" ? "m" : "n";
    const pad = lock ? 20 : 9;
    const [x1, y1] = poolEdge(at[a], at[b], w / 2 + 5, h / 2 + 5);
    const [x2, y2] = poolEdge(at[b], at[a], w / 2 + 5, h / 2 + 5);
    const pw = Math.round(text.length * 5.6 + pad + 8);
    const px = (x1 + x2) / 2 - pw / 2;
    const py = (y1 + y2) / 2;
    return `<line class="pool-map-data${relay}" x1="${x1}" y1="${y1}" x2="${x2}" y2="${y2}" marker-end="${arrow}"${ring ? "" : ` marker-start="${arrow}"`}/><g class="pool-map-pill ${state}"><rect class="pool-map-bg" x="${px}" y="${py - 9}" width="${pw}" height="18" rx="9"/><rect class="pool-map-tint" x="${px}" y="${py - 9}" width="${pw}" height="18" rx="9"/>${lock ? `<use href="#pool-lock" x="${px + 7}" y="${py - 5}" width="10" height="10"/>` : ""}<text x="${px + pad}" y="${py + 3.5}">${esc(text)}</text></g>`;
  });
  const boxes = ok.map((id, i) => box(at[id], id, `${i ? "Stage" : "Head"}${range(i, " · ", "–")}`, poolColor(i)));
  const outside = waiting.map((id, k) => box(side[k], id, pcOf(pcs, id).missing ? "Not in the PC list" : "Not approved yet", "var(--st-ink-muted)", true));
  const roles = ok.map((id, i) => `${named(id)}, ${i ? "stage" : "head"}${range(i, ", layers ", " to ")}`).join("; ");
  const aria = `${pool.name}: ${n} PC${n === 1 ? "" : "s"} in a ${ring ? "ring, a preview" : "chain"}. ${roles}. ${pairs.length} data link${pairs.length === 1 ? "" : "s"}, between neighbours only. The overseer has a control connection to every PC.${waiting.map((id) => ` ${named(id)} ${pcOf(pcs, id).missing ? "is not in the PC list" : "waits for approval"} and has no link.`).join("")}`;
  const label = String(pool.name);
  const x0 = Math.min(left, ...side.map((q) => q[0] - w / 2)) - 2;
  const y0 = top - 10;
  const width = right + 2 - x0;
  const height = (side.length ? side[0][1] + h / 2 : bottom) + 2 - y0;
  return `<svg viewBox="${x0} ${y0} ${width} ${height}" style="max-width:${Math.round(width * 1.25)}px" role="img" aria-label="${esc(aria)}">
    <rect class="pool-map-out" x="${left}" y="${top}" width="${right - left}" height="${bottom - top}" rx="18"/>
    ${control.join("")}${data.join("")}
    <rect class="pool-map-box" x="${ov[0] - ow / 2}" y="${ov[1] - oh / 2}" width="${ow}" height="${oh}" rx="8"/><use href="#pool-key" class="pool-map-key" x="${ov[0] - ow / 2 + 10}" y="${ov[1] - 7}" width="14" height="14"/><text class="pool-map-name" x="${ov[0] - ow / 2 + 30}" y="${ov[1] + 4.5}">Overseer</text>
    ${boxes.join("")}${outside.join("")}
    <rect class="pool-map-bg" x="${left + 12}" y="${top - 8}" width="${Math.round(label.length * 5.7 + 12)}" height="16"/><text class="pool-map-label" x="${left + 18}" y="${top + 4}">${esc(label)}</text>
  </svg>`;
}

/** Returns the one-line protection summary under a pool map, made only from the keys this build lists in protection. */
function protectText(keys, pcs, links, relayed) {
  const count = (n, word) => `${n} ${word}${n === 1 ? "" : "s"}`;
  const words = {invite: `${count(pcs, "PC")} approved`, tls: links ? count(links, "encrypted link") : "",
                 relay: relayed ? "the relay only passes encrypted data on" : "",
                 neighbours: "each PC takes model data only from its neighbours", control: "members take orders only from this PC and themselves",
                 pools_apart: "no links to other pools", api_key: "requests need an API key"};
  const text = Object.keys(words).filter((k) => keys.includes(k) && words[k]).map((k) => words[k]).join(" · ");
  return text.charAt(0).toUpperCase() + text.slice(1);
}

/** Returns a pool's protection line for its approved PCs (or `approved` PCs when given) and the data links between them on path. */
function poolProtect(p, pool, path, approved) {
  const links = p.links || [], {ok, pairs} = poolLinks(pool, p.pcs, path);
  const relayed = pairs.some(([a, b]) => (linkBetween(links, a, b) || {}).kind === "relayed");
  return protectText(p.protection || [], approved ?? ok.length, pairs.length, relayed);
}

/** Returns what sits under a pool's switch: the map with the ring's preview note, the protection line and, for an applied pool, Run a real benchmark or why not, then the figures beside the pool's links in full. */
function poolDrawHtml(p, pool, path) {
  const [map, links] = poolMapParts(p, pool, path);
  const names = Object.fromEntries(p.pcs.map((pc) => [pc.id, pc.name]));
  const why = pool.applied && benchRefusal(p, pool);
  const bench = !pool.applied ? "" : why ? `<p class="muted small wk-note">${why}</p>`
    : `<div><button class="st-btn st-btn--primary pool-btn-sm" type="button" data-bench aria-disabled="${poolBenching() || poolBenchSending}">Run a real benchmark</button></div>`;
  return `<div class="pool-stack">${map}${bench}</div>
    <div class="pool-stack">${poolFiguresHtml(pool, noEstimateText(p, pool), names, benchOf(p, pool))}
      ${links}</div>`;
}

/** Returns the newest real benchmark of a pool's layout (its approved PCs and cuts) in the history the page last read that is not old and has a figure, or null. */
function benchOf(p, pool) {
  const shape = JSON.stringify([poolLinks(pool, p.pcs, "chain").ok, pool.cuts || []]);
  return ((poolHistory && poolHistory.rows) || []).find((r) => r.type === "bench" && !r.old && r.layout
    && JSON.stringify([r.layout.pcs, r.layout.cuts]) === shape && POOL_FIGURES.some(([k]) => (r.measured || {})[k] != null)) || null;
}

/** Returns a pool's map, the ring's preview note and the protection line (every approved PC counted) as one block, and the table of its links in full. */
function poolMapParts(p, pool, path) {
  const links = p.links || [];
  const {ok, pairs} = poolLinks(pool, p.pcs, path);
  const svg = poolMapSvg(pool, p.pcs, links, path, p.models || [], p.protection || []);
  const protect = poolProtect(p, pool, path, p.pcs.filter((pc) => pc.approved).length);
  const name = (id) => esc(pcOf(p.pcs, id).name);
  const rows = pairs.map(([a, b]) => `<tr><td>${name(a)} to ${name(b)}</td><td>${linkLines(linkBetween(links, a, b)).join(" · ")}</td></tr>`);
  return [`<div class="pool-stack${ok.length > 5 ? " pool-wide" : ""}">${svg ?`<div class="pool-drawing">${svg}</div>` : ""}
      ${path === "ring" && ok.length > 2 ? `<p class="muted small wk-note">Ring preview: the engine has only the chain, so the pool still runs as a chain.</p>` : ""}
      <p class="muted small wk-note">${protect} <a href="#pool/security">What this means</a></p></div>`,
          `<div class="table-wrap"><table class="st-table"><tbody>${rows.join("")}</tbody></table></div>`];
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

/** Returns the chain / ring switch with path picked. */
function pathPickHtml(path) {
  return `<div class="seg pool-path" role="radiogroup" aria-label="Path">${[["chain", "Chain"], ["ring", "Ring (preview)"]].map(([k, text]) =>
    `<button type="button" role="radio" data-path="${k}" aria-checked="${k === path}">${text}</button>`).join("")}</div>`;
}

/**
 * Returns the pools the Overview draws: what serves first when no saved pool is applied (named as not serving while
 * nothing serves), then the saved pools.
 */
function overviewPools(p) {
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

/**
 * Returns the Overview's card of one pool: its name (the layout's name in the comparison while a comparison benchmarks
 * it; marked when it is a draft, or when it is the applied saved pool while nothing serves or a worker of it is gone) and model, the chain / ring switch for three or more PCs, the
 * server's line about the workers of what serves (unless an apply's line says it already), that the main PC alone reads
 * from its drive (driveLine), why a draft can never be
 * applied in the Layout page's words, its map, and where to add a PC when it is only this PC.
 */
function poolCardHtml(p, pool, i) {
  const model = (p.models || []).find((m) => m.name === pool.model);
  const path = poolPaths.get(pool.pcs.join()) || (pool.path === "ring" ? "ring" : "chain");
  const about = modelText(pool.model, model);
  const pick = poolLinks(pool, p.pcs, path).ok.length > 2 ? pathPickHtml(path) : "";
  const never = pool.applied ? [] : neverLines(p, pool);
  const saved = (p.pools || []).includes(pool);
  const mark = !pool.applied ? "Draft, not applied" : servesNothing(p) && saved ? POOL_OFF : workerGone(p) && saved ? POOL_NOT_SERVING : "";
  const line = pool.applied && !servesNothing(p) && p.serving && p.serving.line;
  const drive = pool.applied && !servesNothing(p) ? driveLine(p, poolLinks(pool, p.pcs, "chain").ok) : "";
  const b = p.bench || {}, title = pool.applied && b.running && b.kind === "compare" && b.step === "bench" ? b.pool : pool.name;
  return `<div class="st-card wk-card" data-pool="${i}">
    <div class="req-head"><div><span class="card-title">${esc(title)}</span>${mark ? ` <span class="pool-ex">${mark}</span>` : ""} <span class="muted small">${about}</span></div>${pick}</div>
    ${line ? `<p class="pool-est-note">${esc(line)}</p>` : ""}${drive ? `<p class="muted small wk-note">${drive}</p>` : ""}
    ${never.map((x) => `<p class="muted small wk-note">${x}</p>`).join("")}
    <div class="pool-cols2" data-draw>${poolDrawHtml(p, pool, path)}</div>${pool.applied && p.pcs.length < 2 ? `<p class="muted small wk-note">${POOL_ALONE}</p>` : ""}</div>`;
}

/**
 * Returns the card of the PCs on standby (they hold no layers): every PC that is neither in what serves nor in a saved
 * pool, each with its GPUs and RAM, or nothing when there is none.
 */
function standbyHtml(p) {
  const placed = new Set([...((p.serving || {}).pcs || []), ...(p.pools || []).flatMap((x) => x.pcs)]);
  const rows = p.pcs.filter((pc) => !placed.has(pc.id)).map((pc) => {
    const specs = pcSpecsText(pc);
    return `<div class="pool-standby"><div><span class="wk-name">${esc(pc.name)}</span>${specs ? `<span class="wk-sub muted small">${specs}</span>` : ""}</div>
      <span>${pc.state === "n" ? badgeHtml("n") : ""}${pc.approved ? "" : ` <span class="muted small">Waiting for approval</span>`}</span></div>`;
  });
  return rows.length ? `<div class="st-card wk-card"><div class="req-head"><span class="card-title">Standby</span>
    <span class="muted small">Joined, not in a pool, holds no layers</span></div>${rows.join("")}</div>` : "";
}

/** Returns a PC's GPUs and RAM on one line, such as "RTX 3080 10 GB + RTX 3070 8 GB · 62 GB RAM". */
function pcSpecsText(pc) {
  return [(pc.gpus || []).map(gpuText).join(" + "), pc.ram_mib ? `${gbText(pc.ram_mib)} RAM` : ""].filter(Boolean).join(" · ");
}

/**
 * Opens the details panel of one PC: its hardware, its drive, how it would run each model alone, and its links. On
 * closing, focus goes back to the button that opened it, or to that PC's Details button on the page now if a redraw
 * replaced the opener.
 */
function showPc(id) {
  const p = poolState, from = document.activeElement;
  const pc = p && p.pcs.find((x) => x.id === id);
  if (!pc) return;
  const d = pc.drive;
  const storage = d ? `<dt>Drive</dt><dd>${driveText(d)}</dd><dt>Writable</dt><dd>${d.writable ? "Yes" : "No"}</dd>
    <dt>Read rate</dt><dd>${readRateText(d)}</dd>` : `<dt>Drive</dt><dd>Unknown</dd>`;
  const solo = (p.models || []).map((m) => `<tr><td>${esc(m.name)}</td>${soloHtml(pc, m).map((v) => `<td>${v}</td>`).join("")}</tr>`).join("");
  const links = p.pcs.filter((o) => o.id !== id)
    .map((o) => `<tr><td>${esc(o.name)}</td><td>${linkLines(linkBetween(p.links || [], id, o.id)).join(" · ")}</td></tr>`).join("");
  const panel = $("pc-panel");
  panel.innerHTML = `<div class="pool-panel__body"><div class="req-head"><span class="card-title" id="pc-panel-name">${esc(pc.name)}</span>
      <form method="dialog"><button class="st-btn st-btn--secondary pool-btn-sm">Close</button></form></div>
    <p class="muted">${placeText(p, id)}</p>
    ${pc.approved ? `<div>${checkButtonHtml("Test system", {pcs: [id]}, `Test ${pc.name} and its links`)}</div>` : ""}
    <div class="pool-panel__part"><b>Hardware</b><dl class="pool-specs">${specsHtml(pc)}</dl></div>
    <div class="pool-panel__part"><b>Storage</b><dl class="pool-specs">${storage}</dl>
      <p class="muted small">The drive is used only when the main PC serves alone and the model does not fit in its memory, which is slower.</p></div>
    <div class="pool-panel__part"><b>This PC alone</b>
      <table class="st-table pool-solo"><thead><tr><th>Model</th><th>In memory / from drive</th><th>Prose</th></tr></thead><tbody>${solo}</tbody></table></div>
    <div class="pool-panel__part"><b>Links to the other PCs</b><table class="st-table"><tbody>${links}</tbody></table></div></div>`;
  panel.onclick = (e) => {
    if (e.target === panel) panel.close();
    const test = e.target.closest("[data-check]");
    if (test) startPoolCheck(JSON.parse(test.dataset.check), test);
  };
  panel.onclose = () => {
    const opener = from && from.isConnected ? from : document.querySelector(`[data-pc="${CSS.escape(id)}"]`);
    if (opener) opener.focus();
  };
  panel.showModal();
  showPoolCheck(p.check);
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
 * the server refuses it instead (its NO_RAM and NO_DRIVE). Else "".
 */
function driveLine(p, ids, off = false) {
  const pc = ids.length === 1 && ids[0] === p.self && pcOf(p.pcs, p.self), m = pc && pc.memory;
  if (!pc || (m && m[0] >= m[1])) return "";
  if (!m) return off ? `${esc(pc.name)}'s RAM is not known yet, so the fit cannot be checked: run a link test first.`
    : `${esc(pc.name)}'s RAM is not known yet. If the model does not fit, the rest is read from its drive, which is slower.`;
  return `${esc(pc.name)}'s RAM holds about ${Math.floor(m[0] / 2 ** 30)} of the ${Math.round(m[1] / 2 ** 30)} GiB the model needs there. ${off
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

/**
 * Starts the Estimator over from GET pool: the serving pool's approved PCs ticked in their order, then the other
 * approved PCs, nothing typed and no result.
 */
function startWhatIf() {
  const {pool} = servingOf(poolState);
  const on = pool ? poolLinks(pool, poolState.pcs, "chain").ok : [];
  const ids = [...on, ...poolState.pcs.filter((pc) => pc.approved && !on.includes(pc.id)).map((pc) => pc.id)];
  poolWhat = {pcs: ids.map((id) => ({id, name: pcOf(poolState.pcs, id).name, on: on.includes(id)})), cuts: [], links: {}, made: 0, busy: false};
  $("pool-est-note").innerHTML = "";
  $("pool-est-out").innerHTML = `<div class="st-card wk-card"><span class="card-title">Estimate</span>
    <p class="muted small wk-note">Tick the PCs, check the layers and links, then press Estimate.</p></div>`;
  const form = $("pool-est-form");
  form.onsubmit = (e) => {
    e.preventDefault();
    askWhatIf();
  };
  form.oninput = whatIfInput;
  form.onclick = whatIfClick;
  drawWhatIf();
}

/** Draws the Estimator's form from poolWhat and focuses the element matching the selector focus, if given. The cuts start over when the number of ticked PCs changed. */
function drawWhatIf(focus) {
  const w = poolWhat, n = w.pcs.filter((pc) => pc.on).length;
  if (w.cuts.length !== Math.max(0, n - 1)) w.cuts = whatIfCuts(poolState, n);
  $("pool-est-form").innerHTML = whatIfFormHtml(w, poolState);
  if (focus) $("pool-est-form").querySelector(focus).focus();
}

/** Returns the Estimator's form: the serving model, the PCs to tick and the made-up ones, a field per cut, a row per pair of ticked PCs, and the button. */
function whatIfFormHtml(w, p) {
  const {pool, model} = servingOf(p);
  const on = w.pcs.filter((pc) => pc.on);
  const full = on.length >= WHAT_MAX_PCS;
  const pcs = w.pcs.map((pc) => {
    const i = on.indexOf(pc);
    const box = (label) => `<input type="checkbox" data-on="${esc(pc.id)}"${pc.on ? " checked" : ""}${full && !pc.on ? " disabled" : ""}${label}>`;
    const style = ` style="--c:${i < 0 ? "var(--st-line)" : poolColor(i)}"`;
    const head = i === 0 ? ` <span class="muted small">(head)</span>` : "";
    if (!pc.made) return `<label class="pool-pick"${style}>${box("")}<span><b>${esc(pc.name)}</b>${head} <span class="muted">${pcSpecsText(pcOf(p.pcs, pc.id))}</span></span></label>`;
    const field = (key, label, more) => `<label class="st-field">${label}<input class="st-input" name="${key}" data-made="${esc(pc.id)}" value="${esc(pc[key])}"${pc.on ? " required" : " disabled"} ${more}></label>`;
    const size = 'type="number" min="0.1" step="any"';
    return `<div class="pool-pick pool-made"${style}>${box(` aria-label="Use ${esc(pc.name)}"`)}<div class="pool-stack pool-grow">
      <span><b>${esc(pc.name)}</b>${head} <span class="pool-ex">Made up</span></span>
      <div class="pool-grid">${field("gpu", "GPU", 'maxlength="64" pattern=".*\\S.*"')}${field("vram", "VRAM (GB)", size)}${field("ram", "RAM (GB)", size)}</div></div>
      <button class="st-btn st-btn--secondary pool-btn-sm" type="button" data-remove="${esc(pc.id)}" aria-label="Remove ${esc(pc.name)}">Remove</button></div>`;
  });
  const top = model.layers ? ` max="${model.layers - 1}"` : "";
  const alone = on.length && (on[0].id !== p.self ? `${esc(on[0].name)} cannot serve alone: the main PC runs the first and last part of the model.`
    : driveLine(p, [on[0].id]) || `${esc(on[0].name)} holds every layer.`);
  const cuts = on.length < 2 ? `<p class="muted small wk-note">${alone || "Tick at least one PC."}</p>`
    : `<div class="pool-grid">${on.slice(1).map((pc, i) => `<label class="st-field">${esc(pc.name)} starts at layer
        <input class="st-input" type="number" min="1"${top} step="1" required data-cut="${i}" value="${esc(w.cuts[i])}"></label>`).join("")}</div>
      <p class="muted small wk-note">Filled in from the serving layout when it has as many PCs, else split evenly. Each start must be higher than the one before.</p>`;
  const pairs = on.flatMap((a, i) => on.slice(i + 1).map((b) => [a, b]));
  const links = pairs.map(([a, b]) => {
    const key = esc(`${a.id} ${b.id}`), l = whatIfLink(w, p, a, b);
    const num = (k, min, label) => `<input class="st-input pool-num" type="number" min="${min}" step="any" required name="${k}" data-pair="${key}" value="${esc(l[k])}" aria-label="${esc(label)}">`;
    const kinds = Object.entries(LINK_KINDS).map(([k, text]) => `<option value="${k}"${k === l.kind ? " selected" : ""}>${text}</option>`).join("");
    return `<tr><td>${esc(a.name)} and ${esc(b.name)}</td><td class="num">${num("ping", 0, `Ping between ${a.name} and ${b.name} in ms`)}</td>
      <td class="num pool-speeds">${num("ab", 0.01, `Speed from ${a.name} to ${b.name} in Mbit/s`)} / ${num("ba", 0.01, `Speed from ${b.name} to ${a.name} in Mbit/s`)}</td>
      <td><select class="st-input" name="kind" data-pair="${key}" aria-label="${esc(`Kind of link between ${a.name} and ${b.name}`)}">${kinds}</select></td>
      <td data-source>${l.typed ? "Typed in" : "Last test"}</td></tr>`;
  });
  return `<div class="st-card wk-card"><span class="card-title">1. Model</span><span class="pool-cell-main">${modelText(pool ? pool.model : model.name, model) || "Unknown"}</span>
      <p class="muted small wk-note">Estimates are for the model the pool serves.</p></div>
    <div class="st-card wk-card"><div class="req-head"><span class="card-title">2. PCs</span>
      <button class="st-btn st-btn--secondary pool-btn-sm" type="button" data-add${w.pcs.filter((pc) => pc.made).length >= WHAT_MAX_NEW ? " disabled" : ""}>Add a made-up PC</button></div>
      ${pcs.join("")}
      <p class="muted small wk-note">Ticked PCs run in this order, the first as the head. Up to ${WHAT_MAX_PCS} PCs, at most ${WHAT_MAX_NEW} of them made up.</p></div>
    <div class="st-card wk-card"><span class="card-title">3. Layers</span>${cuts}</div>
    ${pairs.length ? `<div class="st-card wk-card"><span class="card-title">4. Links</span>
      <div class="table-wrap"><table class="st-table pool-est-links"><thead><tr><th>Between</th><th class="num">Ping (ms)</th>
        <th class="num">Speed each way (Mbit/s)</th><th>Kind</th><th>Source</th></tr></thead><tbody>${links.join("")}</tbody></table></div>
      <p class="muted small wk-note">Links between tested PCs are filled in from their last test. The two speeds are first PC to second, then second to first.</p></div>` : ""}
    <div><button class="st-btn st-btn--primary" type="submit" id="pool-est-go"${w.busy ? " disabled" : ""}>${w.busy ? "Estimating…" : "Estimate"}</button></div>`;
}

/**
 * Returns the link the form shows between PCs a and b of poolWhat: what was typed, else the last test of two real PCs
 * with a ping and both speeds, else empty for typing. "typed" says whether the request sends it.
 */
function whatIfLink(w, p, a, b) {
  const typed = w.links[`${a.id} ${b.id}`];
  if (typed) return {...typed, typed: true};
  const l = !a.made && !b.made && linkBetween(p.links || [], a.id, b.id);
  const ok = l && l.ping_ms != null && Array.isArray(l.mbit) && l.mbit.length === 2 && l.mbit.every((v) => v != null);
  return ok ? {ping: l.ping_ms, ab: l.mbit[0], ba: l.mbit[1], kind: lookup(LINK_KINDS, l.kind) ? l.kind : "direct", typed: false}
    : {ping: "", ab: "", ba: "", kind: "direct", typed: true};
}

/** Returns the POST pool/estimate body of the form poolWhat: the ticked made-up PCs in MiB, the links to send, then the layout as ticked and each ticked PC alone. */
function whatIfBody(w, p) {
  const on = w.pcs.filter((pc) => pc.on);
  const ids = on.map((pc) => pc.id);
  const mib = (v) => Math.round(Number(v) * 1024);
  const pairs = on.flatMap((a, i) => on.slice(i + 1).map((b) => [a, b, whatIfLink(w, p, a, b)]));
  return {new: on.filter((pc) => pc.made).map((pc) => ({id: pc.id, gpu: pc.gpu.trim(), vram_mib: mib(pc.vram), ram_mib: mib(pc.ram)})),
          links: pairs.filter(([, , l]) => l.typed).map(([a, b, l]) => ({a: a.id, b: b.id, ping_ms: Number(l.ping),
                                                                         mbit: [Number(l.ab), Number(l.ba)], kind: l.kind})),
          rows: ids.length > 1 ? [{pcs: ids, cuts: w.cuts.map(Number)}, ...ids.map((id) => ({pcs: [id]}))] : [{pcs: ids}]};
}

/** Keeps what is ticked or typed in the Estimator's form in poolWhat. Ticking a PC draws the form again, typing does not. */
function whatIfInput(e) {
  const t = e.target, w = poolWhat;
  if (t.dataset.on) {
    w.pcs.find((pc) => pc.id === t.dataset.on).on = t.checked;
    drawWhatIf(`[data-on="${CSS.escape(t.dataset.on)}"]`);
  } else if (t.dataset.made) {
    w.pcs.find((pc) => pc.id === t.dataset.made)[t.name] = t.value;
  } else if (t.dataset.cut) {
    w.cuts[Number(t.dataset.cut)] = t.value;
  } else if (t.dataset.pair) {
    const row = t.closest("tr");
    w.links[t.dataset.pair] = Object.fromEntries(["ping", "ab", "ba", "kind"].map((k) => [k, row.querySelector(`[name="${k}"]`).value]));
    row.querySelector("[data-source]").textContent = "Typed in";
  }
}

/** Adds a made-up PC named "PC A", "PC B", ... (ticked while the layout has room), or removes one, and draws the form again. */
function whatIfClick(e) {
  const w = poolWhat;
  if (e.target.closest("[data-add]")) {
    const taken = [...poolState.pcs, ...w.pcs].map((pc) => pc.name);
    const letter = [..."ABCDEFGHIJKLMNOPQRSTUVWXYZ"].find((c) => !taken.includes(`PC ${c}`));
    const on = w.pcs.filter((pc) => pc.on).length < WHAT_MAX_PCS;
    w.pcs.push({id: `new-${++w.made}`, name: `PC ${letter}`, made: true, gpu: "", vram: "", ram: "", on});
    drawWhatIf(`[data-made="new-${w.made}"]`);
  }
  const gone = e.target.closest("[data-remove]");
  if (gone) {
    w.pcs = w.pcs.filter((pc) => pc.id !== gone.dataset.remove);
    drawWhatIf("[data-add]");
  }
}

/**
 * Marks the Estimate button as waiting or not. Disabling the button drops its focus, so when it had focus as the wait
 * began and focus has not gone anywhere else since, it gets focus back when the wait ends.
 */
function showWhatIfBusy(busy) {
  const button = $("pool-est-go");
  if (busy) poolWhat.refocus = document.activeElement === button;
  poolWhat.busy = busy;
  button.disabled = busy;
  button.textContent = busy ? "Estimating…" : "Estimate";
  if (!busy && poolWhat.refocus && [button, document.body].includes(document.activeElement)) button.focus();
}

/**
 * Sends the form as one POST pool/estimate and shows the answer, or one line that says why there is none. The line is
 * cleared first so the same line twice is read out again. The button waits disabled, a failed call leaves the form as
 * it was, and an answer for a form that started over since is dropped.
 */
async function askWhatIf() {
  const w = poolWhat, p = poolState;
  if (w.busy) return;
  const body = whatIfBody(w, p);
  if (!body.rows[0].pcs.length) {
    $("pool-est-note").innerHTML = "Tick at least one PC.";
    return;
  }
  const names = Object.fromEntries([...p.pcs, ...w.pcs].map((pc) => [pc.id, pc.name]));
  $("pool-est-note").innerHTML = "";
  showWhatIfBusy(true);
  let estimates = null, line = WHAT_NO_ANSWER;
  try {
    const r = await fetch("pool/estimate", {method: "POST", headers: headers(true), body: JSON.stringify(body), signal: AbortSignal.timeout(60000)});
    const answer = await r.json().catch(() => ({}));
    if (r.ok && Array.isArray(answer.estimates) && answer.estimates.length === body.rows.length) estimates = answer.estimates;
    else line = whatIfError(r.status, answer);
  } catch (e) {
    console.error(e);
  }
  if (poolWhat !== w) return;
  showWhatIfBusy(false);
  $("pool-est-note").innerHTML = estimates ? "" : line;
  $("pool-est-out").innerHTML = estimates ? whatIfHtml(estimates, body, names, servingOf(p).model) : "";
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

/** Returns one entry of an estimate's untested: a PC by its name, a pair as "A and B", else the entry as it is. */
function untestedText(x, names) {
  if (Object.hasOwn(names, x)) return esc(names[x]);
  const a = Object.keys(names).find((id) => x.startsWith(`${id}-`) && Object.hasOwn(names, x.slice(id.length + 1)));
  return a ? `${esc(names[a])} and ${esc(names[x.slice(a.length + 1)])}` : esc(x);
}

/**
 * Returns the Estimator's result for the estimates of body's rows (the layout, then each PC alone when there is more
 * than one): the layout's five figures or why there are none, what it assumed and what was not tested, the working of
 * one prose token, and each PC alone beside the layout when there is more than one PC.
 */
function whatIfHtml(estimates, body, names, model) {
  const [layout] = estimates, ids = body.rows[0].pcs;
  const name = (id) => esc(Object.hasOwn(names, id) ? names[id] : "Unknown PC");
  const head = layersText(ids, body.rows[0].cuts || [], model, names);
  const figures = layout.ok ? `<div class="pool-outs">${POOL_FIGURES.map(([key, label, unit, d]) => `<div class="pool-out">
      <span class="muted small">${label}</span><span class="pool-big">${figureText(layout, key, unit, d)}</span>${figureBadge(layout, key)}</div>`).join("")}</div>`
    : `<p class="pool-cell-main">${whyText(layout.why, names)}</p>`;
  const work = layout.working || [];
  const total = work.reduce((sum, x) => sum + (Number(x.ms) || 0), 0);
  const steps = work.map((x) => `<tr><td>${lookup(WHAT_PARTS, x.part) || esc(x.part)}</td><td>${x.pc == null ? "–" : name(x.pc)}</td>
    <td class="num">${x.ms == null ? "–" : `${fmt(x.ms, 1)} ${badgeHtml("e")}`}</td><td>${x.like ? `Assumed, same GPU as ${name(x.like)}` : x.source === "measured" ? "Measured" : "Assumed"}</td></tr>`);
  return `<div class="st-card wk-card"><div class="req-head"><span class="card-title">Estimate</span><span class="muted small">${head}</span></div>
      ${figures}${assumedHtml(layout, names)}${untestedHtml(layout, names)}</div>
    ${steps.length ? `<div class="st-card wk-card"><span class="card-title">The working: one prose token</span>
      <div class="table-wrap"><table class="st-table pool-work"><thead><tr><th>Part</th><th>PC</th><th class="num">ms</th><th>From</th></tr></thead>
        <tbody>${steps.join("")}<tr><td><b>Total</b></td><td></td><td class="num"><b>${fmt(total, 1)}</b> ${badgeHtml("e")}</td><td></td></tr></tbody></table></div></div>` : ""}
    ${aloneHtml(ids, estimates.slice(1), layout, names)}`;
}

/** Returns one figure of an estimate as its value and unit (a range when it has one), or "–" when it has none. */
function figureText(est, key, unit, d) {
  return Array.isArray(est[key]) ? `${rangeText(est[key], d)} ${unit}` : "–";
}

/** Returns the Estimated badge of one figure of an estimate, or nothing when it has none. */
function figureBadge(est, key) {
  return Array.isArray(est[key]) ? badgeHtml("e") : "";
}

/** Returns a layout's PCs with their layers, such as "Server 1 layers 0–29, Server 2 layers 30–47". */
function layersText(ids, cuts, model, names) {
  const ranges = layerRanges({model: model.name, cuts}, [model], ids);
  return ids.map((id, i) => `${esc(Object.hasOwn(names, id) ? names[id] : "Unknown PC")}${ranges[i] ? ` layers ${ranges[i][0]}–${ranges[i][1]}` : ""}`).join(", ");
}

/** Returns the line of what an estimate rests on that was not tested yet, or nothing. */
function untestedHtml(est, names) {
  const untested = (est.untested || []).map((x) => untestedText(x, names));
  return untested.length ? `<p class="muted small wk-note">Not tested yet: ${untested.join(" · ")}.</p>` : "";
}

/** Returns the card of each PC of ids alone (the estimates alone, in that order) beside the pooled estimate, or nothing for one PC. */
function aloneHtml(ids, alone, pooled, names) {
  if (ids.length < 2) return "";
  const name = (id) => esc(Object.hasOwn(names, id) ? names[id] : "Unknown PC");
  const speeds = (est) => (est.ok ? ["prose_tok_s", "code_tok_s"].map((k) => `<td class="num">${figureText(est, k, "tok/s", 1)} ${figureBadge(est, k)}</td>`).join("")
    : `<td colspan="2">${whyText(est.why, names)}</td>`);
  const lines = [...ids.map((id, i) => [`${name(id)} alone`, alone[i]]), ["Pooled", pooled]];
  return `<div class="st-card wk-card"><span class="card-title">Alone and pooled</span>
      <div class="table-wrap"><table class="st-table pool-alone"><thead><tr><th></th><th class="num">Prose</th><th class="num">Code</th></tr></thead>
        <tbody>${lines.map(([label, est]) => `<tr><td>${label}</td>${speeds(est)}</tr>`).join("")}</tbody></table></div></div>`;
}

const LAY_DELAY = 600;
const LAY_RETRY = 5000;
const LAY_MAX_POOLS = 8;
const LAY_COLUMNS = ["This layout", "Planner's best"];
const LAY_EMPTY = "Drag a PC onto this pool.";
const LAY_NONE_APPROVED = "No PC of this pool is approved yet, so it has no estimate.";
const LAY_NO_POOL = "Add a pool with New pool.";
const LAY_NO_NAME = "Every pool needs a name.";
const LAY_BAD_NAME = "A pool's name can be up to 32 characters long, with no control characters or direction marks.";
const LAY_WORKING = "Working out the estimate…";
const LAY_RING = "Ring preview: the estimate is for a ring, which the engine does not have yet. A ring can never be applied.";
const LAY_FULL = `A pool holds at most ${WHAT_MAX_PCS} PCs.`;
const LAY_GONE = "A PC of the saved layout is no longer in the PC list and was left out.";
const LAY_SAVED = "Saved as a draft.";
const LAY_SAVED_SERVES = "Saved. This is the pool that serves now: nothing changes until Apply.";
const LAY_NOT_SAVED = "The draft could not be saved.";
const LAY_STALE = "The pool changed since this page read it. Reload the page and try again.";
const LAY_UNSAVED = "Save the draft first: Apply uses the saved layout.";
const LAY_SERVES = "This layout is already serving.";
const LAY_APPLYING = "An apply is running. Try again when it ends.";
const LAY_TESTING = "A link test is running. Apply when it ends.";
const LAY_SAVING = "The draft is being saved. Apply when it is saved.";
const LAY_REFILLED = "Nothing was saved: check the cuts and save again.";
const APPLY_STATUS = {400: "The server could not read the request. Reload the page and try again.",
                      404: "The server has no saved pool of that name. Reload the page and try again."};
const APPLY_NO_ANSWER = "No answer from the server. It may still start the apply: its progress shows here if it does.";
const APPLY_STEPS = {waiting: "waiting for a running request", stopping: "stopping the engines", back: "putting the old layout back"};
let poolSaving = false, poolSending = false, poolPolls = 0, poolPollsAtStart = 0, poolApplyLine = "";

/**
 * Starts the Layout over from GET pool: the saved pools (or the one that mirrors what serves), each without the PCs
 * that are no longer in the PC list (that pool's cuts filled in again, and a line says so), the first pool selected,
 * and the page's handlers.
 */
function startLayout() {
  const known = new Set(poolState.pcs.map((pc) => pc.id));
  let gone = false;
  const pools = (poolState.pools || []).map((x) => {
    const pool = {name: x.name == null ? "" : String(x.name), pcs: x.pcs.filter((id) => known.has(id)), cuts: [...(x.cuts || [])],
                  path: x.path === "ring" ? "ring" : "chain"};
    if (pool.pcs.length === x.pcs.length) return pool;
    gone = true;
    return {...pool, cuts: layoutCuts(pool)};
  });
  if (poolLayout) clearTimeout(poolLayout.timer);
  poolLayout = {pools, selected: 0, n: 0, est: {}, busy: false, pending: false, timer: null, dragged: null};
  layoutNote(gone ? LAY_GONE : "");
  $("pool-lay-moved").textContent = "";
  const lanes = $("pool-lanes");
  lanes.onclick = layoutClick;
  lanes.oninput = layoutInput;
  lanes.onkeydown = layoutKey;
  lanes.ondragstart = layoutDragStart;
  lanes.ondragover = layoutDragOver;
  lanes.ondrop = layoutDrop;
  lanes.ondragend = layoutDragEnd;
  $("pool-lay-map").onclick = layoutPath;
  $("pool-lay-new").onclick = newLayoutPool;
  $("pool-lay-best").onclick = useLayoutBest;
  $("pool-lay-reset").onclick = startLayout;
  $("pool-lay-save").onclick = saveLayout;
  $("pool-lay-apply").onclick = openApply;
  drawLayout();
  askLayoutSoon();
}

/** Returns the model the Layout's pools are for: the one that serves. */
function layoutModel() {
  return servingOf(poolState).model;
}

/** Returns a pool's cuts as whatIfCuts gives them for its approved PCs. */
function layoutCuts(pool) {
  return whatIfCuts(poolState, poolLinks(pool, poolState.pcs, "chain").ok.length);
}

/** Returns whether a pool's number of cuts no longer fits its approved PCs, as after a PC's approval changed while the page was open. */
function cutsUnfit(pool) {
  return pool.cuts.length !== Math.max(0, poolLinks(pool, poolState.pcs, "chain").ok.length - 1);
}

/** Returns the path a pool is estimated and saved with: its ring only with more than two approved PCs (the only case the page shows the switch for), else the chain. */
function sentPath(pool) {
  return poolLinks(pool, poolState.pcs, "chain").ok.length > 2 ? pool.path : "chain";
}

/** Returns the ids of the PCs of GET pool that are in no pool of the Layout, in the answer's order. */
function layoutStandby() {
  const placed = new Set(poolLayout.pools.flatMap((x) => x.pcs));
  return poolState.pcs.map((pc) => pc.id).filter((id) => !placed.has(id));
}

/** Shows a line under the Layout's buttons (HTML: any typed text in it is escaped), as a warning unless ok. */
function layoutNote(html, ok = false) {
  $("pool-lay-note").innerHTML = html;
  $("pool-lay-note").className = ok ? "muted small" : "pool-est-note";
}

/**
 * Draws the Layout: one lane per pool, the standby lane, then the selected pool's map and estimate. Cuts that no longer
 * fit their pool's approved PCs are filled in again first (layoutCuts), and a line says which pools changed, followed by
 * more when given, so the boxes always show what is asked for and saved. Focus in a pool's name or cut box then goes
 * back to that box, or to the pool's name when the box is gone.
 */
function drawLayout(more = "") {
  const w = poolLayout, p = poolState, refit = w.pools.filter(cutsUnfit), lanes = $("pool-lanes"), a = document.activeElement;
  const box = refit.length && a && lanes.contains(a) ? a.dataset.name || a.dataset.cut : null;
  for (const pool of refit) pool.cuts = layoutCuts(pool);
  lanes.innerHTML = w.pools.map((pool, i) => laneHtml(p, pool, i, i === w.selected)).join("") + standbyLaneHtml(p);
  $("pool-lay-new").disabled = w.pools.length >= LAY_MAX_POOLS;
  drawLayoutSide();
  if (refit.length) layoutNote(`${refit.map((x) => esc(x.name)).join(", ")}: the cuts were filled in again because a PC's approval changed.${more ? ` ${more}` : ""}`);
  if (box) (lanes.querySelector(`[data-cut="${box}"]`) || lanes.querySelector(`[data-name="${box.split(":")[0]}"]`)).focus();
}

/** Returns one pool's lane: its name, the model as text, Remove pool, and its PCs in chain order with a mark for each link between neighbours. */
function laneHtml(p, pool, i, on) {
  const model = layoutModel(), ok = poolLinks(pool, p.pcs, "chain").ok;
  const bounds = [0, ...pool.cuts, model.layers];
  const cards = pool.pcs.map((id, k) => {
    const j = ok.indexOf(id);
    const card = j < 0 ? pcCardHtml(pcOf(p.pcs, id), null, null, null, "var(--st-ink-muted)")
      : pcCardHtml(pcOf(p.pcs, id), j ? "Stage" : "Head", [bounds[j], bounds[j + 1] - 1], j ? `${i}:${j - 1}` : null, poolColor(j));
    return (k ? hopHtml(p, pool.pcs[k - 1], id) : "") + card;
  });
  return `<div class="pool-lane${on ? " pool-lane-on" : ""}" data-lane="${i}">
    <div class="req-head"><span class="pool-lay-head"><input class="st-input pool-lane-name" data-name="${i}" value="${esc(pool.name)}" maxlength="32" aria-label="Pool name">
      <span class="muted small">${modelText(model.name, model)}</span></span>
      <button class="st-btn st-btn--secondary pool-btn-sm" type="button" data-remove-pool="${i}" aria-label="Remove ${esc(pool.name)}">Remove pool</button></div>
    <div class="pool-lane-row">${cards.join("") || `<div class="pool-drop">Drop a PC here</div>`}</div></div>`;
}

/** Returns the standby lane: every PC in no pool, and a place to drop one. */
function standbyLaneHtml(p) {
  const cards = layoutStandby().map((id) => pcCardHtml(pcOf(p.pcs, id), null, null, null, "var(--st-ink-muted)"));
  return `<div class="pool-lane" data-lane="standby"><div class="req-head"><span class="card-title">Standby</span>
      <span class="muted small">Drop a PC here to take it out of its pool</span></div>
    <div class="pool-lane-row">${cards.join("")}<div class="pool-drop">Drop here</div></div></div>`;
}

/**
 * Returns one PC's card on the Layout, in the colour color: its name and role, GPU, VRAM, RAM and CPU, a Needs test
 * badge when its facts need a test, and its layers [first, last] in a pool (cut names a stage's start field, null for
 * the head), or why it holds none; then its Details button. Its handle moves it with the mouse or the arrow keys.
 */
function pcCardHtml(pc, role, range, cut, color) {
  const name = esc(pc.name), end = (v) => `<span data-end>${Number.isInteger(v) ? v : "–"}</span>`;
  const layers = !range ? `<span class="small muted">${pc.approved ? "Holds no layers" : "Waiting for approval, holds no layers"}</span>`
    : cut ? `<label class="pool-card-layers">Layers <input class="st-input" type="number" min="1" step="1" data-cut="${cut}" value="${esc(range[0])}" aria-label="First layer of ${name}"> to ${end(range[1])}</label>`
      : `<span class="pool-card-layers">Layers 0 to ${end(range[1])}</span>`;
  return `<div class="pool-card" draggable="true" data-card="${esc(pc.id)}" style="--c:${color}">
    <div class="pool-card-head"><button class="pool-grip" type="button" data-grip="${esc(pc.id)}" aria-label="Move ${name}" aria-describedby="pool-lay-keys"></button>
      <span><b>${name}</b>${role ? ` <span class="muted">· ${role}</span>` : ""}</span></div>
    <dl class="pool-specs">${specsHtml(pc)}</dl>
    ${pc.state === "n" ? `<span class="small">${lookup(PC_WHY, pc.why) || ""} ${badgeHtml("n")}</span>` : ""}
    ${layers}
    <button class="pool-card-more" type="button" data-pc="${esc(pc.id)}" aria-label="Details of ${name}">Details</button></div>`;
}

/** Returns the mark between two neighbours of a lane in the colour of their link's test state, with its speed and kind as its title. */
function hopHtml(p, a, b) {
  const l = linkBetween(p.links || [], a, b);
  const known = Boolean(l && l.ping_ms != null);
  const text = known ? [linkSpeedText(l), lookup(LINK_KINDS, l.kind)].filter(Boolean).join(" · ") : "Needs test";
  return `<span class="pool-hop ${known && l.state === "m" ? "m" : "n"}" title="${esc(text)}" aria-hidden="true"></span>`;
}

/** Draws the selected pool's map card (its chain or ring, the switch for three or more PCs, its links) and its estimate. */
function drawLayoutSide() {
  const w = poolLayout, p = poolState, pool = w.pools[w.selected];
  if (!pool) {
    $("pool-lay-map").innerHTML = `<span class="card-title">Pool map</span><p class="muted small wk-note">${LAY_NO_POOL}</p>`;
  } else {
    const [map, links] = poolMapParts(p, {...pool, model: layoutModel().name}, pool.path);
    const pick = poolLinks(pool, p.pcs, "chain").ok.length > 2 ? pathPickHtml(pool.path) : "";
    $("pool-lay-map").innerHTML = `<div class="req-head"><span class="card-title">${esc(pool.name)} map</span>${pick}</div>
      ${pool.pcs.length ? map + links : `<p class="muted small wk-note">${LAY_EMPTY}</p>`}`;
  }
  drawLayoutEstimate();
}

/** Returns why the cuts of pool cannot be estimated or saved (a start that is not a whole number, not above the one before, or outside the model), or "". */
function cutsReason(pool) {
  const top = (layoutModel().layers || 0) - 1, cuts = pool.cuts.map(Number);
  const bad = cuts.some((c, i) => !Number.isInteger(c) || c < 1 || (top > 0 && c > top) || (i > 0 && c <= cuts[i - 1]));
  if (!bad) return "";
  return top > 0 ? `Each start must be higher than the one before and at most ${top}.` : "Each start must be higher than the one before.";
}

/**
 * Returns what the selected pool's estimate asks POST pool/estimate for, {rows}: the layout, then the planner's best
 * and each PC alone when it has more than one approved PC; or {reason} when it asks nothing. Cuts that no longer fit
 * are filled in again and drawn first (drawLayout), so the rows match the boxes.
 */
function layoutAsk(w) {
  const pool = w.pools[w.selected];
  if (!pool) return {reason: LAY_NO_POOL};
  if (!pool.pcs.length) return {reason: LAY_EMPTY};
  const ids = poolLinks(pool, poolState.pcs, "chain").ok;
  if (!ids.length) return {reason: LAY_NONE_APPROVED};
  if (w.pools.some(cutsUnfit)) drawLayout();
  const reason = cutsReason(pool);
  if (reason) return {reason};
  const row = {pcs: ids, cuts: pool.cuts.map(Number), path: sentPath(pool)};
  return {rows: ids.length > 1 ? [row, {pcs: ids, cuts: "best"}, ...ids.map((id) => ({pcs: [id]}))] : [row]};
}

/** Marks the selected pool's estimate as due and asks for it LAY_DELAY ms after the last change; a layout that asks nothing shows its reason at once. */
function askLayoutSoon() {
  const w = poolLayout, ask = layoutAsk(w);
  clearTimeout(w.timer);
  w.n++;
  w.est = {...w.est, reason: ask.reason || "", waiting: !ask.reason, error: ""};
  drawLayoutEstimate();
  if (!ask.reason) w.timer = setTimeout(() => askLayoutEstimate(w), LAY_DELAY);
}

/**
 * Sends the selected pool's rows as one POST pool/estimate, one call at a time (a change during a call asks again when
 * it ends), and keeps the answer, or the line of a failed call beside the last answer, which stays greyed when it was
 * asked for another layout than this one. An answer for an older draft is dropped. While the pool is busy (409) it
 * asks again after LAY_RETRY ms while the Layout is shown.
 */
async function askLayoutEstimate(w) {
  if (w.busy) {
    w.pending = true;
    return;
  }
  const ask = layoutAsk(w), n = w.n;
  if (!ask.rows) return;
  w.busy = true;
  w.pending = false;
  let answer = null, line = WHAT_NO_ANSWER, status = 0;
  try {
    const r = await fetch("pool/estimate", {method: "POST", headers: headers(true), body: JSON.stringify({rows: ask.rows}), signal: AbortSignal.timeout(60000)});
    const got = await r.json().catch(() => ({}));
    status = r.status;
    if (r.ok && Array.isArray(got.estimates) && got.estimates.length === ask.rows.length) answer = got.estimates;
    else line = whatIfError(r.status, got);
  } catch (e) {
    console.error(e);
  }
  w.busy = false;
  if (poolLayout !== w) return;
  if (w.n !== n) {
    if (w.pending) askLayoutEstimate(w);
    return;
  }
  const current = JSON.stringify(w.est.ask) === JSON.stringify(ask);
  w.est = answer ? {ask, answer, reason: "", waiting: false, error: ""} : {...w.est, waiting: Boolean(w.est.answer) && !current, error: line};
  if (status === 409) w.timer = setTimeout(() => poolLayout === w && poolShown === "layout" && askLayoutEstimate(w), LAY_RETRY);
  drawLayoutEstimate();
}

/** Returns the planner's best layout of the last answer, {pcs, cuts}, when it is current, has figures and differs from the selected pool; else null. */
function layoutBest() {
  const w = poolLayout, e = w.est, pool = w.pools[w.selected];
  const best = e.answer && !e.waiting && !e.reason && e.answer[1];
  if (!pool || !best || !best.ok || !best.layout) return null;
  const same = JSON.stringify(best.layout) === JSON.stringify({pcs: e.ask.rows[0].pcs, cuts: e.ask.rows[0].cuts});
  return same ? null : best.layout;
}

/** Returns why a pool can never be applied as it is (its head is not this PC, a ring) as lines, none when it can be. */
function neverLines(p, pool) {
  const ok = poolLinks(pool, p.pcs, "chain").ok;
  const head = ok.length && ok[0] !== p.self
    ? `This pool can be saved but never applied: its first PC must be ${esc(pcOf(p.pcs, p.self).name)}, which holds the first layers.` : "";
  return [head, pool.path === "ring" && ok.length > 2 ? LAY_RING : ""].filter(Boolean);
}

/** Returns why the selected pool can never be applied as it is and which of its PCs hold no layers, as lines. */
function layoutFactsHtml(p, pool) {
  const ok = poolLinks(pool, p.pcs, "chain").ok;
  const lines = [...neverLines(p, pool),
                 ...pool.pcs.filter((id) => !ok.includes(id)).map((id) => `${esc(pcOf(p.pcs, id).name)} waits for approval and holds no layers.`)];
  return lines.map((x) => `<p class="muted small wk-note">${x}</p>`).join("");
}

/**
 * Draws the selected pool's estimate: why it cannot be applied and who holds no layers, the line of a failed call, then
 * the reason no estimate is asked for, else the last answer (greyed while a newer one is due) and the Alone and pooled
 * card. Use planner's best is on only for a current answer whose best layout differs from the draft, and reads
 * "Planner's best in use" when it is the draft.
 */
function drawLayoutEstimate() {
  const w = poolLayout, p = poolState, pool = w.pools[w.selected], e = w.est;
  const best = e.answer && !e.waiting && !e.reason && e.answer[1];
  $("pool-lay-best").disabled = !layoutBest();
  $("pool-lay-best").textContent = pool && best && best.ok && best.layout && !layoutBest() ? "Planner's best in use" : "Use planner's best";
  if (!pool) {
    $("pool-lay-est").innerHTML = "";
    return;
  }
  const names = Object.fromEntries(p.pcs.map((pc) => [pc.id, pc.name]));
  const [result, alone] = e.answer && !e.reason ? layoutResultHtml(e.ask, e.answer, names) : ["", ""];
  const wait = e.waiting ? " pool-lay-wait" : "";
  const body = e.reason ? `<p class="muted small wk-note">${e.reason}</p>` : result ? `<div class="pool-stack${wait}">${result}</div>`
    : e.waiting ? `<p class="muted small wk-note">${LAY_WORKING}</p>` : "";
  $("pool-lay-est").innerHTML = `<div class="st-card wk-card"><div class="req-head"><span class="card-title">${esc(pool.name)} estimates</span>${badgeHtml("e")}</div>
      ${layoutFactsHtml(p, pool)}${e.error ? `<p class="pool-est-note">${e.error}</p>` : ""}${body}</div>
    ${alone ? `<div class="pool-stack${wait}">${alone}</div>` : ""}`;
}

/**
 * Returns the selected pool's estimate from the answers to ask's rows, and the Alone and pooled card: the five figures
 * (all estimated, as the card's badge says) of this layout beside the planner's best, why a column has none, what this layout assumed and what is untested, the planner's
 * best with each PC's layers and whom it leaves out, and which PC is best alone (the highest prose figure, each PC
 * alone is on the Alone and pooled card). One PC has this layout only.
 */
function layoutResultHtml(ask, answer, names) {
  const ids = ask.rows[0].pcs, [mine, best, ...alone] = answer, model = layoutModel();
  const name = (id) => esc(Object.hasOwn(names, id) ? names[id] : "Unknown PC");
  const prose = (est) => (est.ok && Array.isArray(est.prose_tok_s) ? est.prose_tok_s[0] : -1);
  const top = alone.reduce((k, est, i) => (prose(est) >= 0 && (k < 0 || prose(est) > prose(alone[k])) ? i : k), -1);
  const cols = ids.length > 1 ? [[LAY_COLUMNS[0], mine], [LAY_COLUMNS[1], best]] : [[LAY_COLUMNS[0], mine]];
  const cell = (est, key, unit, d) => (est && est.ok ? figureText(est, key, unit, d) : `<span class="muted">No estimate</span>`);
  const rows = POOL_FIGURES.map(([key, label, unit, d]) => `<tr><td>${label}</td>${cols.map(([, est]) => `<td class="num">${cell(est, key, unit, d)}</td>`).join("")}</tr>`);
  const whys = cols.filter(([, est]) => est && !est.ok).map(([label, est]) => `<b>${label}.</b> ${whyText(est.why, names)}`);
  const left = best && best.layout ? ids.filter((id) => !best.layout.pcs.includes(id)) : [];
  const notes = [best && best.layout ? `Planner's best: ${layersText(best.layout.pcs, best.layout.cuts, model, names)}.` : "",
                 left.length ? `It leaves out ${left.map(name).join(", ")}.` : "",
                 best && (best.assumed || []).includes("near cut") ? ASSUMED["near cut"] : "",
                 top < 0 ? "" : `Best PC alone: ${name(ids[top])}.`].filter(Boolean).join(" ");
  return [`<div class="table-wrap"><table class="st-table pool-lay-figures"><thead><tr><th></th>${cols.map(([label]) => `<th class="num">${label}</th>`).join("")}</tr></thead>
      <tbody>${rows.join("")}</tbody></table></div>
    ${whys.map((x) => `<p class="muted small wk-note">${x}</p>`).join("")}${assumedHtml(mine, names)}${untestedHtml(mine, names)}
    ${notes ? `<p class="muted small wk-note">${notes}</p>` : ""}`, aloneHtml(ids, alone, mine, names)];
}

/**
 * Moves a PC to place at (null: the end) of the lane of pool number lane, or to standby, and fills in the cuts of each
 * pool it left or joined from whatIfCuts; at counts places without the PC itself. A pool already full takes no more
 * (a line says so). Returns whether it moved.
 */
function moveLayoutPc(id, lane, at = null) {
  const w = poolLayout, from = w.pools.find((x) => x.pcs.includes(id)), to = lane === "standby" ? null : w.pools[lane];
  if (to && to !== from && to.pcs.length >= WHAT_MAX_PCS) {
    layoutNote(LAY_FULL);
    return false;
  }
  if (!from && !to) return false;
  const was = from ? from.pcs.indexOf(id) : -1;
  if (from) from.pcs.splice(was, 1);
  if (to) to.pcs.splice(at == null ? to.pcs.length : Math.max(0, Math.min(at, to.pcs.length)), 0, id);
  if (from === to && to.pcs.indexOf(id) === was) return false;
  for (const pool of new Set([from, to])) if (pool) pool.cuts = layoutCuts(pool);
  if (to && w.pools.indexOf(to) !== w.selected) {
    w.selected = w.pools.indexOf(to);
    w.est = {};
  }
  layoutNote("");
  return true;
}

/** Returns where a PC sits now on the Layout, for the line after a move by keys. */
function movedText(id) {
  const pool = poolLayout.pools.find((x) => x.pcs.includes(id)), name = esc(pcOf(poolState.pcs, id).name);
  return pool ? `${name} is now in ${esc(pool.name)}, place ${pool.pcs.indexOf(id) + 1} of ${pool.pcs.length}.` : `${name} is now on standby.`;
}

/** Draws the Layout again after a change and asks for the estimate soon. */
function layoutChanged() {
  drawLayout();
  askLayoutSoon();
}

/**
 * Moves the PC whose handle has focus with the arrow keys: left and right one place in its pool, up and down to the end
 * of the lane above or below (standby last). Focus stays on its handle and a line says where it is now.
 */
function layoutKey(e) {
  const id = e.target.dataset && e.target.dataset.grip;
  if (!id || !["ArrowLeft", "ArrowRight", "ArrowUp", "ArrowDown"].includes(e.key)) return;
  e.preventDefault();
  const w = poolLayout, step = e.key === "ArrowLeft" || e.key === "ArrowUp" ? -1 : 1;
  const here = w.pools.findIndex((x) => x.pcs.includes(id)), lanes = [...w.pools.keys(), "standby"];
  const k = lanes.indexOf(here < 0 ? "standby" : here) + step;
  const moved = e.key === "ArrowLeft" || e.key === "ArrowRight"
    ? here >= 0 && moveLayoutPc(id, here, w.pools[here].pcs.indexOf(id) + step)
    : k >= 0 && k < lanes.length && moveLayoutPc(id, lanes[k]);
  if (!moved) return;
  layoutChanged();
  $("pool-lanes").querySelector(`[data-grip="${CSS.escape(id)}"]`).focus();
  $("pool-lay-moved").innerHTML = movedText(id);
}

/** Starts dragging a PC's card. */
function layoutDragStart(e) {
  const card = e.target.closest && e.target.closest("[data-card]");
  if (!card) return;
  poolLayout.dragged = card.dataset.card;
  e.dataTransfer.setData("text/plain", card.dataset.card);
  e.dataTransfer.effectAllowed = "move";
}

/** Lets a dragged card drop on a lane and marks that lane. */
function layoutDragOver(e) {
  const lane = e.target.closest && e.target.closest("[data-lane]");
  if (!poolLayout.dragged || !lane) return;
  e.preventDefault();
  for (const other of $("pool-lanes").querySelectorAll("[data-lane]")) other.classList.toggle("pool-lane-over", other === lane);
}

/** Drops a dragged card on a lane: before or after the card it lands on, by the half it lands on, else at the lane's end. */
function layoutDrop(e) {
  const w = poolLayout, lane = e.target.closest && e.target.closest("[data-lane]"), id = w.dragged;
  if (!id || !lane) return;
  e.preventDefault();
  layoutDragEnd();
  const to = lane.dataset.lane === "standby" ? "standby" : Number(lane.dataset.lane);
  const card = e.target.closest("[data-card]");
  let at = null;
  if (card && to !== "standby" && card.dataset.card !== id) {
    const box = card.getBoundingClientRect();
    at = w.pools[to].pcs.filter((x) => x !== id).indexOf(card.dataset.card) + (e.clientX > box.left + box.width / 2 ? 1 : 0);
  }
  if ((!card || card.dataset.card !== id) && moveLayoutPc(id, to, at)) layoutChanged();
}

/** Ends a drag: nothing is dragged and no lane is marked. */
function layoutDragEnd() {
  poolLayout.dragged = null;
  for (const lane of $("pool-lanes").querySelectorAll("[data-lane]")) lane.classList.remove("pool-lane-over");
}

/** Handles a click on the lanes: Remove pool, a PC's Details, or a pool's lane, which selects that pool. */
function layoutClick(e) {
  const w = poolLayout, remove = e.target.closest("[data-remove-pool]"), more = e.target.closest("[data-pc]");
  if (remove) {
    const i = Number(remove.dataset.removePool);
    w.pools.splice(i, 1);
    w.selected = Math.min(i < w.selected ? w.selected - 1 : w.selected, w.pools.length - 1);
    w.est = {};
    layoutChanged();
    $("pool-lay-new").focus();
    return;
  }
  if (more) {
    showPc(more.dataset.pc);
    return;
  }
  const lane = e.target.closest("[data-lane]");
  if (!lane || lane.dataset.lane === "standby" || e.target.closest("input, button") || Number(lane.dataset.lane) === w.selected) return;
  w.selected = Number(lane.dataset.lane);
  w.est = {};
  layoutChanged();
}

/**
 * Keeps what is typed in the lanes: a pool's name (the side is drawn again), or a stage's start (the last layers on the
 * cards follow, the pool is selected, and the estimate is asked for soon). The lanes are not drawn again, so focus stays.
 */
function layoutInput(e) {
  const w = poolLayout, t = e.target;
  if (t.dataset.name) {
    w.pools[Number(t.dataset.name)].name = t.value;
    t.closest("[data-lane]").querySelector("[data-remove-pool]").setAttribute("aria-label", `Remove ${t.value}`);
    drawLayoutSide();
  } else if (t.dataset.cut) {
    const [i, j] = t.dataset.cut.split(":").map(Number), pool = w.pools[i];
    pool.cuts[j] = Number(t.value);
    const bounds = [0, ...pool.cuts, layoutModel().layers];
    t.closest("[data-lane]").querySelectorAll("[data-end]").forEach((el, k) => {
      el.textContent = Number.isInteger(bounds[k + 1]) ? bounds[k + 1] - 1 : "–";
    });
    if (w.selected !== i) {
      w.selected = i;
      w.est = {};
      for (const lane of $("pool-lanes").querySelectorAll("[data-lane]")) lane.classList.toggle("pool-lane-on", lane.dataset.lane === String(i));
    }
    drawLayoutSide();
    askLayoutSoon();
  }
}

/** Switches the selected pool between chain and ring from its map card's switch, keeping focus on the switch. */
function layoutPath(e) {
  const button = e.target.closest("[data-path]"), pool = poolLayout.pools[poolLayout.selected];
  if (!button || !pool) return;
  pool.path = button.dataset.path;
  drawLayoutSide();
  askLayoutSoon();
  $("pool-lay-map").querySelector(`[data-path="${pool.path}"]`).focus();
}

/** Adds an empty pool named "Pool A", "Pool B", ... (the first free letter), selects it and focuses its name. */
function newLayoutPool() {
  const w = poolLayout, taken = w.pools.map((x) => x.name);
  if (w.pools.length >= LAY_MAX_POOLS) return;
  w.pools.push({name: `Pool ${[..."ABCDEFGHIJKLMNOPQRSTUVWXYZ"].find((c) => !taken.includes(`Pool ${c}`))}`, pcs: [], cuts: [], path: "chain"});
  w.selected = w.pools.length - 1;
  w.est = {};
  layoutChanged();
  $("pool-lanes").querySelector(`[data-name="${w.selected}"]`).focus();
}

/**
 * Copies the planner's best layout into the selected pool: its PCs in its order, its cuts and the chain it was searched
 * as. The PCs it leaves out go to standby; one waiting for approval stays at the end. Nothing is applied.
 */
function useLayoutBest() {
  const best = layoutBest(), pool = poolLayout.pools[poolLayout.selected];
  if (!best) return;
  pool.pcs = [...best.pcs, ...pool.pcs.filter((id) => !pcOf(poolState.pcs, id).approved)];
  pool.cuts = [...best.cuts];
  pool.path = "chain";
  layoutChanged();
}

/**
 * Returns why the draft cannot be saved as it is (no pool, a name missing, too long, with a control character or a
 * direction mark, or used twice, a pool with no PCs, cuts that do not fit), or "". Names are checked as the server
 * checks them.
 */
function layoutProblem(w) {
  if (!w.pools.length) return LAY_NO_POOL;
  const names = w.pools.map((x) => x.name.trim());
  const twice = names.find((n, i) => names.indexOf(n) !== i);
  const empty = w.pools.find((x) => !x.pcs.length), cuts = w.pools.find((x) => cutsReason(x));
  if (names.some((n) => !n)) return LAY_NO_NAME;
  if (names.some((n) => [...n].length > 32 || /[\p{Cc}\u200e\u200f\u202a-\u202e\u2066-\u2069]/u.test(n))) return LAY_BAD_NAME;
  if (twice) return `Two pools are called ${esc(twice)}.`;
  if (empty) return `${esc(empty.name)} has no PCs: add one or remove it.`;
  return cuts ? `${esc(cuts.name)}: ${cutsReason(cuts)}` : "";
}

/**
 * Saves the draft with POST pool/layout and says how it went; GET pool is asked again so the Overview shows it. Cuts that
 * no longer fit are filled in again and drawn instead, so the admin sees them before saving. Nothing is saved while an
 * apply or a comparison runs or another save is out, and a refusal shows the server's line (the reload line when stale).
 */
async function saveLayout() {
  const w = poolLayout, problem = layoutProblem(w);
  if (poolSaving) return;
  if (poolApplying() || (poolBenching() && poolState.bench.kind === "compare")) {
    layoutNote(poolBenching() ? BENCH_BUSY : LAY_APPLYING);
    return;
  }
  if (w.pools.some(cutsUnfit)) {
    drawLayout(LAY_REFILLED);
    return;
  }
  if (problem) {
    layoutNote(problem);
    return;
  }
  const model = layoutModel().name;
  const line = await postLayout({v: 1, pools: w.pools.map((x) => ({name: x.name.trim(), model, pcs: x.pcs, cuts: x.cuts.map(Number), path: sentPath(x)})),
                                 standby: layoutStandby()});
  if (poolLayout !== w) return;
  layoutNote(line || (layoutServes(w.pools[w.selected]) ? LAY_SAVED_SERVES : LAY_SAVED), !line);
  if (!line) {
    poolAskedAt = 0;
    loadPoolState();
  }
}

/**
 * Sends one POST pool/layout with body, marking the save in flight meanwhile, and returns "" once it is saved, else the
 * line to show: the reload line when stale, the server's own line for another 409 or a 400, else that it was not saved.
 */
async function postLayout(body) {
  poolSaving = true;
  poolButtons();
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
  poolButtons();
  return line;
}

/** Returns whether a pool of the Layout is the layout that serves now (its approved PCs, cuts and path are GET pool's serving ones), never while nothing serves. */
function layoutServes(pool) {
  const s = poolState.serving, shape = (x) => JSON.stringify([poolLinks(x, poolState.pcs, "chain").ok, x.cuts.map(Number)]);
  return Boolean(pool && s) && !servesNothing(poolState) && sentPath(pool) === "chain" && shape(pool) === shape(s);
}

/** Returns whether an apply runs, as the last GET pool says, whichever browser started it. */
function poolApplying() {
  return Boolean(poolState && poolState.apply && poolState.apply.running);
}

/**
 * Marks Apply, Save and the dialog's Apply disabled while an apply runs, and each while its own request is out (Cancel
 * too while the apply's is), then the Members page's buttons. They stay focusable (aria-disabled), so a pressed button
 * keeps the keyboard focus.
 */
function poolButtons() {
  const running = poolApplying();
  for (const [id, busy] of [["pool-lay-apply", poolSending], ["pool-apply-go", poolSending], ["pool-lay-save", poolSaving]]) {
    $(id).setAttribute("aria-disabled", String(running || busy));
  }
  $("pool-apply-cancel").setAttribute("aria-disabled", String(poolSending));
  $("pool-apply-go").textContent = poolSending ? "Checking…" : "Apply";
  memberButtons();
}

/** Returns whether the Layout's pools differ from the saved ones as a save would send them, or hold cuts that no longer fit. */
function layoutUnsaved(w, p) {
  const shape = (x) => [x.name, x.pcs, x.cuts, x.path];
  const mine = w.pools.map((x) => shape({name: x.name.trim(), pcs: x.pcs, cuts: x.cuts.map(Number), path: sentPath(x)}));
  return w.pools.some(cutsUnfit) || JSON.stringify(mine) !== JSON.stringify((p.pools || []).map(shape));
}

/**
 * Returns why the page will not apply the selected pool, before any request: a benchmark, an apply, a link test or a
 * save in flight, an unsaved change, a pool that can never be applied, the main PC alone that its drive switch stops
 * (driveRefusal), or one that already serves (not said while
 * nothing serves); else "".
 */
function applyRefusal(w, p) {
  const busy = applyBusy();
  if (busy) return busy;
  if (!w.pools[w.selected]) return LAY_NO_POOL;
  if (layoutUnsaved(w, p)) return LAY_UNSAVED;
  const pool = p.pools[w.selected];
  return neverLines(p, pool)[0] || driveRefusal(p, poolLinks(pool, p.pcs, "chain").ok)
    || (pool.applied && !servesNothing(p) ? LAY_SERVES : "");
}

/** Returns why no apply can start now (a benchmark, an apply, a link test or a save in flight), else "". */
function applyBusy() {
  return poolBenching() ? BENCH_BUSY : poolApplying() ? LAY_APPLYING : poolRunning ? LAY_TESTING : poolSaving ? LAY_SAVING : "";
}

/**
 * Opens the Apply dialog for the selected pool as it is saved, or says under the buttons why the page will not apply it.
 * The dialog names the PCs whose engines start with the new layers (the pool's) and those that only stop (serving now, not in the pool).
 * Escape and Cancel close it, except while its request is out, and focus goes back to Apply.
 */
function openApply() {
  const w = poolLayout, p = poolState, line = applyRefusal(w, p);
  layoutNote(line);
  if (line) return;
  const pool = p.pools[w.selected], now = servingOf(p).pool, dialog = $("pool-apply");
  const on = poolLinks(pool, p.pcs, "chain").ok, off = (now ? poolLinks(now, p.pcs, "chain").ok : []).filter((id) => !on.includes(id));
  const list = (ids) => andList(ids.map((id) => esc(pcOf(p.pcs, id).name)));
  const stops = off.length ? `, and the engine${off.length > 1 ? "s" : ""} on ${list(off)} ${off.length > 1 ? "stop" : "stops"}` : "";
  $("pool-apply-title").innerHTML = `Apply ${esc(pool.name)}?`;
  $("pool-apply-text").innerHTML = `<p>The engines on ${list(on) || "the pool's PCs"} start again with the new layers${stops}. For about one to two minutes
    nothing is served, and requests get "try again". A request that is running is waited for first, up to five minutes. If a
    start fails, the layout serving now is put back.</p>${pool.pcs.length > 2 ? `<p>${CHAIN_CERTS}</p>` : ""}`;
  $("pool-apply-note").innerHTML = "";
  dialog.oncancel = (e) => {
    if (poolSending) e.preventDefault();
  };
  dialog.onclose = () => $("pool-lay-apply").focus();
  $("pool-apply-cancel").onclick = () => poolSending || dialog.close();
  $("pool-apply-go").onclick = () => sendApply(pool);
  dialog.showModal();
  poolButtons();
}

/**
 * Sends POST pool/apply once for the saved pool shown in the dialog, from its Apply only. 202 closes the dialog and
 * the progress shows; any other answer keeps the dialog open with its line (nothing was changed), and every button is
 * usable again. With no answer the server may still start it after its checks, so GET pool is asked at once, and the
 * dialog closes when that shows the apply running. A line for a dialog that was closed meanwhile (Chrome lets a second
 * Escape through), or never opened, goes to say: under the Layout's buttons unless named. Returns that line, "" once
 * the apply started.
 */
async function sendApply(pool, say = layoutNote) {
  if (poolSending) return LAY_APPLYING;
  if (poolApplying()) {
    $("pool-apply-note").innerHTML = LAY_APPLYING;
    return LAY_APPLYING;
  }
  poolSending = true;
  poolButtons();
  $("pool-apply-note").innerHTML = "";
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
  $("pool-apply-note").innerHTML = line;
  if (line && !$("pool-apply").open) say(line);
  if (!line) {
    poolState.apply = {running: true, pool: pool.name, step: null};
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
 * Shows an apply's progress or result on the Layout page and as the Overview's and the Map's banner, coloured by its
 * result, and marks the buttons. The line is a live region written only when it changes, so a screen reader reads each
 * step once; the seconds tick beside it, outside the region. A running apply closes the Apply dialog unless its own
 * request is still out. The apply of a comparison's or the fastest setup's turn shows nothing (applyOfCompare), nor
 * an ended one while what serves cannot answer (workerGone), so no old "serves now" stays beside that.
 */
function showPoolApply(a) {
  const shown = applyOfCompare(poolState) || (a && !a.running && workerGone(poolState)) ? null : a;
  const [line, seconds] = applyText(shown, poolState), tone = shown && !shown.running && shown.result ? ` ${shown.result}` : "", fresh = line !== poolApplyLine;
  poolApplyLine = line;
  for (const id of ["pool-apply-over", "pool-apply-lay", "pool-apply-map"]) {
    if (fresh) $(`${id}-line`).innerHTML = line;
    $(`${id}-time`).textContent = seconds;
    $(id).hidden = !line;
    $(id).className = `pool-banner${tone}`;
  }
  if (a && a.running && !poolSending && $("pool-apply").open) $("pool-apply").close();
  poolButtons();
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
const BENCH_BANNERS = ["pool-bench-over", "pool-bench-res", "pool-bench-map"];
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
 * Shows a benchmark's progress or result on the Map, the Overview and Tests and results, coloured by its result, with Cancel
 * while it runs. The line is a live region written only when it changes; the time ticks beside it. A run that ends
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

/** Returns why the page offers no benchmark of the serving pool: the Overview does not read it as serving, or it is one PC alone; else "". */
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

/** Forgets the invite the Members page shows, and takes it off the page: on leaving the page or the Pools tab, and when the browser hides the page. */
function forgetInvite() {
  if (!poolInvite) return;
  poolInvite = null;
  drawInvite(poolState, false);
}

/**
 * Draws the Members page from GET pool: every PC with its place, whether it answers, and Rename and Remove for each but
 * this one; the protection line, every approved PC counted, of what serves (or with nothing serving, of what holds
 * without links); each waiting PC with its id, when it joined, Approve, Refuse and Rename; and the
 * invite part. An invite the page holds is forgotten once GET pool no longer has it open. A focused button hands
 * its focus to its new copy, or to the Members page's tab when it is gone (an approved or removed PC's).
 */
function drawMembers() {
  const p = poolState, a = document.activeElement, page = $("pool-page-members");
  const focus = a && a.dataset && a.dataset.act && page.contains(a) ? memberSelector(a) : null;
  const pool = servingOf(p).pool, keys = (p.protection || []).filter((k) => k !== "tls");
  const approved = p.pcs.filter((pc) => pc.approved).length;
  const protect = pool ? poolProtect(p, pool, "chain", approved) : protectText(keys, approved, 0, false);
  const waiting = (p.waiting || []).map((w) => `<tr><td><span class="wk-name">${esc(w.name)}</span></td><td><code>${esc(w.id)}</code></td>
    <td>${esc(clock(w.at))}</td><td><div class="pool-acts">${memberButtonHtml("approve", w, "Approve", true)}${memberButtonHtml("refuse", w, "Refuse")}${memberButtonHtml("rename", w, "Rename")}</div></td></tr>`);
  $("pool-mem-body").innerHTML = p.pcs.map((pc) => memberRowHtml(p, pc)).join("");
  $("pool-mem-protect").textContent = protect && `Protection now: ${protect}`;
  $("pool-mem-wait").innerHTML = waiting.join("") || `<tr><td colspan="4" class="muted">No PC is waiting.</td></tr>`;
  if (poolInvite && (!p.invite || p.invite.until !== poolInvite.until)) poolInvite = null;
  drawInvite(p);
  page.onclick = membersClick;
  $("pool-inv-form").onsubmit = askInvite;
  $("pool-inv-copy").onclick = copyInvite;
  if (focus) (page.querySelector(focus) || $("pool-btn-members")).focus();
}

/** Returns a selector for the Members page button that does the same action for the same PC as button b. */
function memberSelector(b) {
  return `[data-act="${b.dataset.act}"][data-id="${CSS.escape(b.dataset.id || "")}"]`;
}

/** Returns one row of the Members table: the PC, its place as the details panel says it, whether it answers, and Rename and Remove unless it is this PC. */
function memberRowHtml(p, pc) {
  const here = pc.id === p.self;
  const answers = pc.online ? `<span class="st-badge st-badge--generating">Answers</span>` : `<span class="st-badge">No answer</span><span class="muted small wk-sub">Check that its agent runs</span>`;
  return `<tr><td><span class="wk-name">${esc(pc.name)}</span>${here ? `<span class="muted small wk-sub">This PC</span>` : ""}</td>
    <td>${placeText(p, pc.id)}</td><td>${answers}</td>
    <td><div class="pool-acts">${here ? "" : memberButtonHtml("rename", pc, "Rename") + memberButtonHtml("remove", pc, "Remove")}</div></td></tr>`;
}

/** Returns a Members page button that does act for a member or a waiting PC, marked as memberBlocked says. */
function memberButtonHtml(act, pc, text, primary = false) {
  return `<button class="st-btn st-btn--${primary ? "primary" : "secondary"} pool-btn-sm" type="button" data-act="${act}" data-id="${esc(pc.id)}"
    aria-label="${text} ${esc(pc.name)}" aria-disabled="${memberBlocked(act)}">${text}</button>`;
}

/** Returns why the server refuses every members action but Cancel invite now (a benchmark, the fastest setup's test, an apply or a link test runs), or "". */
function membersRefusal() {
  return poolBenching() ? BENCH_BUSY : poolState?.fastest_run?.running ? POOL_BUSY.fastest_running : poolApplying() ? LAY_APPLYING
    : poolRunning ? MEM_TESTING : "";
}

/** Returns whether a Members page button that does act is disabled: while a members request is out, and while the pool is busy unless it closes the invite or adds time to it. */
function memberBlocked(act) {
  return poolMemSending || (!["cancel", "more"].includes(act) && Boolean(membersRefusal()));
}

/** Marks the Members page's and the Map's buttons and the dialog's as memberBlocked says, and shows why the pool refuses actions now. The line is written only when it changes. */
function memberButtons() {
  const why = membersRefusal(), buttons = [...$("pool-page-members").querySelectorAll("[data-act]"), ...$("pool-page-map").querySelectorAll("[data-act]")];
  for (const b of buttons) b.setAttribute("aria-disabled", String(memberBlocked(b.dataset.act)));
  $("pool-mem-go").setAttribute("aria-disabled", String(memberBlocked("go")));
  $("pool-mem-cancel").setAttribute("aria-disabled", String(poolMemSending));
  if ($("pool-mem-busy").textContent !== why) $("pool-mem-busy").textContent = why;
}

/**
 * Handles a click on the Members page: Refuse and Cancel invite send at once, and Refuse then gives focus back as the
 * dialog does (focusAfter); Approve, Remove and Rename open the dialog first. A disabled button, or one for a PC no
 * longer in the lists, does nothing.
 */
function membersClick(e) {
  const b = e.target.closest("[data-act]"), act = b && b.dataset.act;
  if (!act || act === "invite" || memberBlocked(act)) return;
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
 * Returns the dialog of an action on one PC as [title, text, its button, the request body]: Approve with the PC's id,
 * Remove with what it takes away and what may still trust the PC, or Rename with the new name's field.
 */
function memberDialog(act, pc) {
  const name = esc(pc.name);
  if (act === "approve") {
    const body = approveBody(pc.id);
    return [`Approve ${name}?`, `<p>Its id is <code>${esc(pc.id)}</code>. Approve it only when ${name} printed this same id when it joined.</p>
      <p>${name} then becomes a member of the pool: it can be given layers and its links can be tested.</p>`, "Approve", () => body];
  }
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
 * a redraw replaced it, else to the Members page's tab.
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

/** Asks for an invite to the typed address, or to the server's own default address when the field is empty. */
function askInvite(e) {
  e.preventDefault();
  const address = $("pool-inv-addr").value.trim();
  if (!memberBlocked("invite")) sendMembers({invite: address ? {address} : {}});
}

/**
 * Sends one POST pool/members (none while one is out) and shows its answer on the page until the next action: the
 * server's message with a removal's still lines under it, else the server's line (membersError), or a plain line when no
 * answer came; on the Map an approve's line leaves out the download command, since the Map shows the download the
 * server started. A new invite is kept in the page's memory only, "+30 min" moves its end, and Copy takes the focus
 * from the hidden form. Every button waits until a GET pool asked after the answer was drawn, so no button of the old
 * lists can send again. The answer is then scrolled into view, since the button pressed may sit far below it.
 */
async function sendMembers(body) {
  if (poolMemSending) return;
  poolMemSending = true;
  membersNote("", true);
  memberButtons();
  let line = MEM_NO_ANSWER, ok = false, fetchCommand = "";
  const name = body.approve && ((poolState.waiting || []).find((w) => w.id === body.approve) || {}).name;
  try {
    const r = await fetch("pool/members", {method: "POST", headers: headers(true), body: JSON.stringify(body), signal: AbortSignal.timeout(120000)});
    const got = await r.json().catch(() => ({}));
    const still = r.ok && Array.isArray(got.still) ? got.still : [];
    ok = r.ok && !still.length;
    line = r.ok ? esc(got.message || "") + (still.length ? `<ul class="pool-list">${still.map((x) => `<li>${esc(x)}</li>`).join("")}</ul>` : "")
      : membersError(r.status, got);
    if (r.ok && typeof got.fetch === "string" && poolShown !== "map") {
      fetchCommand = got.fetch;
      line += fetchHtml(name || "the new PC", fetchCommand);
    }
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
  if (fetchCommand) $("pool-fetch-copy").onclick = () => copyPoolText(fetchCommand, $("pool-fetch-copied"));
  drawInvite(poolState);
  if (poolInvite && body.invite) $(poolShown === "map" ? "pool-map-copy" : "pool-inv-copy").focus();
  await pollAgain();
  $(poolShown === "map" ? "pool-map-note" : "pool-mem-note").scrollIntoView({block: "nearest"});
  poolMemSending = false;
  memberButtons();
}

/** Waits for the GET pool that is out, if one is, then asks it once more and waits for that answer to be drawn. */
async function pollAgain() {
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
 * Shows a members answer line (HTML: any server text in it is escaped) on the Map or the Members page, whichever is
 * shown, as a warning unless ok. The other page's line is emptied, so the ids in an approve's line are never there twice.
 */
function membersNote(html, ok) {
  const note = $(poolShown === "map" ? "pool-map-note" : "pool-mem-note");
  $("pool-mem-note").innerHTML = $("pool-map-note").innerHTML = "";
  note.innerHTML = html;
  note.className = ok ? "muted small" : "pool-est-note";
}

/**
 * Shows the invite part: the address form while no invite is open; else when it runs out and Cancel invite, with the
 * invite itself above them only while this page holds it from its own Create invite. After a reload, once the page
 * forgot it, or when the invite's answer never came, the page says only that one is open: an invite for many PCs is
 * shown again on the Map, a one-PC invite never. The Map's box follows, asking for its line again unless not ask.
 */
function drawInvite(p, ask = true) {
  const open = p && p.invite, text = open && poolInvite ? poolInvite.text : "";
  $("pool-inv-form").hidden = Boolean(open);
  $("pool-inv-new").hidden = !text;
  $("pool-inv-text").textContent = text;
  $("pool-inv-open").hidden = !open;
  $("pool-inv-until").textContent = !open ? "" : text ? `It runs out at ${clock(open.until)}.`
    : open.many ? `An invite for many PCs is open until ${clock(open.until)}. The Map shows its line again.`
    : `An invite is open until ${clock(open.until)}. It cannot be shown again: if you do not have it, cancel it and make a new one.`;
  if (!text) $("pool-inv-copied").textContent = "";
  drawMapInvite(p, ask);
}

/** Copies the shown invite to the clipboard and says whether that worked. */
async function copyInvite() {
  if (poolInvite) await copyPoolText(poolInvite.text, $("pool-inv-copied"));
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

/** Returns what an approve's answer adds under its line: where to run the command that downloads the model onto the new PC, the command, and Copy. */
function fetchHtml(name, command) {
  return `<span class="pool-stack"><span>Next, ${esc(name)} needs the model. Run this in a terminal on the main PC: it downloads the model onto ${esc(name)}.</span>
    <code class="pool-invite" id="pool-fetch-text">${esc(command)}</code>
    <span class="pool-lay-head"><button class="st-btn st-btn--secondary pool-btn-sm" type="button" id="pool-fetch-copy">Copy</button>
    <span class="muted small" id="pool-fetch-copied" role="status"></span></span></span>`;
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
