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
const MAP_HEAD = "The main PC stays first: it holds the first layers.";
const MAP_FEW = "A second ready PC is needed.";
const MAP_BARE = "No model here";
const MAP_NO_CARD = "No usable card";
const MAP_ONE_CARD = "It can use one graphics card while the main PC keeps conversation checkpoints. To use two, remove <code>--prompt-cache</code> in Settings.";
const MAP_OFF = "Out of use";
const MAP_DRIVE = "Read from the drive when memory is short";
const MAP_DRIVE_LATER = "Only the main PC reads from its drive, and only when it serves alone.";
let mapView = null, mapWidth = 0, mapIds = [], mapHover = null, mapSize = null, mapChosen = null, mapFold = {}, mapInvite = "";
let mapDraft = null, mapFigures = new Map(), mapEstOf = "", mapAsking = false, mapAskTimer = null, mapDragging = null, mapBorderDrag = null;
let mapSending = false, mapAskAfter = 0, mapTicked = new Map(), mapLong = new Set(), mapMem = new Set(), mapShowing = false, mapShowFail = 0, mapCopyStopping = false, mapLimit = null;
const MAP_JOIN = {line: "stratanet join", cmd: "call stratanet.cmd join", sh: "sh ./stratanet join"};
const MAP_MEMBER_BODIES = {invite: {invite: {minutes: 30}}, more: {more: 30}, refuse_all: {refuse_all: true}};
const MAP_FIRST_JOIN = "Fresh clone: <code>.\\stratanet.cmd join</code> or <code>./stratanet join</code> (Linux). Install script: the <code>strata-net:...</code> part.";
const MAP_JOIN_SAY ="Joins this PC to the pool. Put it in the Strata-Net folder and run it. Keep it private: whoever has it can ask to join.";
const MAP_STEPS = [["Check", "Test every link, measure the layout now"], ["PCs", "Measure each PC"], ["Plan", "Work out the fastest setup"], ["Load", "Load it"],
                   ["Measure", "Measure it"], ["Compare", "Try the two nearest setups, keep the fastest"]];
const MAP_ENDS = {ok: "", cancelled: "", failed: "back", "not restored": "down", "cut off": "down"};
const MAP_WHY = {
  head: (r) => `main PC, first ${r.figure} layers`,
  before: (r) => `in the layout from before, ${fmt(r.figure, 1)} tok/s`,
  fastest_link: (r) => `fastest link, ${fmt(r.figure)} Mbit/s`,
  won: (r, p) => `beat ${esc(pcOf(p.pcs, r.pc).name)} in step 6`,
  picked: () => "placed by the measured figures",
  within_2pct: (r) => `out, under 2% faster at ${fmt(r.figure, 1)} tok/s`,
  measured_slower: (r) => `out, slower when tried, ${fmt(r.figure, 1)} tok/s`,
  estimated_slower: (r) => `out, estimated slower, ${fmt(r.figure, 1)} tok/s`,
  does_not_fit: (r) => `out, does not fit${r.figure == null ? "" : `, room ${r.figure}`}`,
  too_small: (r) => `out, too small to test alone, room ${r.figure}`,
  no_figure: () => "out, a figure or link test is missing",
  not_answering: () => "out, not answering at the test",
};
const MAP_CARDS_SKIP = {not_nvidia: "one card is not NVIDIA's or gives no speed", relay_cards: "it passes layers on to another PC",
                        agent_cards: "it runs an older pool agent", checkpoint_cards: "the main PC keeps conversation checkpoints",
                        main_keeps: "its run config uses a feature two cards turn off", apply_refused: "Apply refused it"};
const MAP_END_WHY = {
  new: (now, was) => `Faster than before: ${now} against ${was} tok/s`,
  before_faster: (best, was) => `Kept: ${was} tok/s, best tried ${best}`,
  before_within_2pct: (best, was) => `Kept: ${was} tok/s, best tried ${best}, within 2%`,
};
let mapFast = {confirm: false, sending: false, stopping: false, seen: false, say: "", stopSay: ""}, mapRunHtml = "", mapWhyOpen = false, mapNaming = null;

/**
 * Draws the Map from one GET pool answer: the fastest setup's run card, the head with the model and Add PCs, the totals
 * (with driveLine's line while the main PC serves alone short of memory or not known),
 * the first steps, the invite, the chain with its network outlines, the delay line, the layer strip with the memory notes, the draft bar and the lines on
 * the fastest setup, the shelf and the panel, lit up again for the
 * PC or link under the pointer or chosen. A PC's last graphics card ticked stays ticked, and a tick past what it may
 * use (cardsMost) unticks the others. Rows or Stops is the one chosen last. A draft, or the layout an apply loads,
 * is drawn in place of the layout that serves, and the element in focus keeps it in its new copy. The delay line,
 * legend and strip leave out a PC the apply takes out. Estimates kept from earlier answers are dropped when
 * the server worked its own out again, and the ones the Map lacks are asked for.
 */
function drawMap(p) {
  const {pool, model} = servingOf(p), rows = mapRows(p), el = $("pool-map-chain"), page = $("pool-page-map"), a = document.activeElement;
  const keep = a && page.contains(a) && ["edit", "edge", "k", "choose", "tick", "rename", "limit", "drive", "mem"].map((k) => a.dataset?.[k] != null && `[data-${k}="${CSS.escape(a.dataset[k])}"]`).find(Boolean);
  if (estimatesOf(p) !== mapEstOf) {
    mapEstOf = estimatesOf(p);
    mapFigures.clear();
  }
  mapView ||= store.get("poolMap", "rows") === "stops" ? "stops" : "rows";
  mapCopyStopping &&= p.pcs.some((pc) => (pc.copy || {}).state === "copying");
  mapIds = rows.map((r) => r.id);
  $("pool-map-head").innerHTML = `<h2 class="card-title" id="pool-map-title">${esc((pool && pool.name) || servingWord(p))}</h2>
    ${model.name ? `<button class="model-btn" type="button" data-choose="model" title="${modelText(model.name, model)}">${esc(model.name)}</button>` : ""}
    <div class="seg map-view" role="radiogroup" aria-label="Chain">${[["rows", "Rows"], ["stops", "Stops"]].map(([k, text]) =>
      `<button type="button" role="radio" data-view="${k}" aria-checked="${k === mapView}">${text}</button>`).join("")}</div>
    ${p.invite ? "" : `<button class="st-btn st-btn--secondary pool-btn-sm" type="button" data-act="invite" aria-disabled="${memberBlocked("invite")}"
      title="Opens the pool for new PCs for 30 minutes. The pool keeps serving.">+ Add PCs</button>`}`;
  const drive = pool && !servesNothing(p) ? driveLine(p, poolLinks(pool, p.pcs, "chain").ok) : "";
  $("pool-map-totals").innerHTML = totalsHtml(p, model) + (drive && `<span class="wk-sub">${drive}</span>`);
  $("pool-map-firsts").innerHTML = firstsHtml(p);
  $("pool-sheet-fast").hidden = !$("pool-map-firsts").innerHTML;
  $("pool-sheet-fast").setAttribute("aria-disabled", String(!fastReady(p)));
  drawMapInvite(p);
  el.innerHTML = mapView === "stops" ? stopsHtml(p, rows) : rowsHtml(p, rows, perRow(rows.length, el.clientWidth || 0));
  const stay = rows.filter((r) => !r.out);
  $("pool-map-delay").innerHTML = delayHtml(p, stay) + legendHtml(p, stay);
  $("pool-map-strip").innerHTML = stripHtml(stay, model.layers, mapEditable(p)) + memSaysHtml(stay);
  drawNets(el.querySelector(".chain"), mapNets(p.links || [], mapIds).map((run) => ({...run, name: mapNetName(p, run)})));
  drawRun(p);
  drawDraft(p);
  drawShelf(p);
  drawSide(p);
  mapFocus();
  const back = keep ? page.querySelector(`${keep}:is([tabindex], button, input, summary)`) || page.querySelector(`${keep} button`) : null;
  back?.focus();
  if (back?.matches("input[data-rename]")) back.setSelectionRange(back.value.length, back.value.length);
  mapWidth = el.clientWidth;
  mapSize ||= new ResizeObserver(() => el.clientWidth !== mapWidth && mapAgain());
  mapSize.observe(el);
  page.onclick = mapClick;
  page.ondragstart = mapDragStart;
  page.ondragend = mapDragEnd;
  el.ondragover = mapDragOver;
  el.ondrop = mapDrop;
  el.ondragleave = (e) => el.contains(e.relatedTarget) || el.classList.remove("drop-on");
  $("pool-map-strip").onpointerdown = mapBorderDown;
  $("pool-shelf-q").oninput = () => drawShelf(poolState);
  page.oninput = (e) => {
    if (mapNaming && e.target.matches("input[data-rename]")) mapNaming.value = e.target.value;
    const box = e.target.dataset.limit && e.target.closest(".limit");
    const others = e.target.dataset.card ? [...box.querySelectorAll("[data-card]")].filter((x) => x.checked && x !== e.target) : [];
    if (e.target.dataset.card && !e.target.checked && !others.length) e.target.checked = true;
    if (e.target.checked) others.slice(0, Math.max(0, others.length + 1 - cardsMost(box.dataset.id))).forEach((x) => (x.checked = false));
    if (box) mapLimit = limitOf(box);
  };
  mapAskSoon(p);
}

/**
 * Handles a click on the Map page: a network's name (opens its field; a click anywhere else leaves an open one), the draft's
 * buttons, the fastest setup's, Rows or Stops, the actions (tests, the benchmark and members; Approve at
 * once, since the code shows beside it), the invite (open for 30 minutes on the server's own address, or on the one typed
 * under Other address, +30 min, Copy, a join file), a tick, Approve ticked, Refuse all, a PC's limits, the main PC's drive switch, the sheet's buttons, and choosing a PC, a link or the model (not from
 * inside a card's Memory drop-down, a control of its own).
 */
function mapClick(e) {
  const t = e.target, view = t.closest("[data-view]"), test = t.closest("[data-check]"), act = t.closest("[data-act]");
  const pick = t.closest("[data-choose], #pool-mapcard [data-k]"), edit = t.closest("[data-edit]"), fast = t.closest("[data-fast]");
  const tick = t.closest("[data-tick]"), save = t.closest("[data-save]"), does = act && act.dataset.act, rename = t.closest("button[data-rename]");
  const drive = t.closest("[data-drive]");
  if (mapNaming && !t.closest("input[data-rename]")) {
    mapNaming = null;
    drawMap(poolState);
  }
  if (rename) {
    mapNaming = {i: Number(rename.dataset.rename), value: rename.dataset.name};
    drawMap(poolState);
    $("pool-page-map").querySelector("input[data-rename]")?.focus();
  } else if (tick) {
    mapTick(tick.dataset.tick, tick.checked);
  } else if (t.closest("[data-ticked]")) {
    approveTicked();
  } else if (save) {
    saveJoinFile(save.dataset.save);
  } else if (t.closest("[data-limits]")) {
    if (!memberBlocked("limit")) saveLimits(limitOf(t.closest(".limit")));
  } else if (t.closest("[data-cards-back]")) {
    const pc = poolState.pcs.find((x) => x.id === t.closest(".limit").dataset.id), c = pc.cap || {};
    if (!memberBlocked("limit")) {
      sendMembers({limit: pc.id, vram_mib: c.vram_mib ?? null, ram_mib: c.ram_mib ?? null, off: !!pc.off, cards: null});
    }
  } else if (drive) {
    if (memberBlocked("drive")) e.preventDefault();
    else sendMembers({drive: drive.checked});
  } else if (["invite", "more", "approve", "refuse_all"].includes(does)) {
    const address = does === "invite" && $("pool-map-addr-in").value.trim();
    if (!memberBlocked(does)) sendMembers(does === "approve" ? approveBody(act.dataset.id) : address ? {invite: {minutes: 30, address}} : MAP_MEMBER_BODIES[does]);
  } else if (edit) {
    mapEditClick(...edit.dataset.edit.split(":"));
  } else if (fast) {
    mapFastClick(fast.dataset.fast);
  } else if (view) {
    mapView = view.dataset.view;
    store.set("poolMap", mapView);
    drawMap(poolState);
  } else if (test) {
    startPoolCheck(JSON.parse(test.dataset.check), test);
  } else if (t.closest("[data-bench]")) {
    openOneBench();
  } else if (t.closest("#pool-map-copy")) {
    copyPoolText($("pool-map-line").textContent, $("pool-map-copied"));
  } else if (act) {
    membersClick(e);
  } else if (t.closest("#pool-sheet-toggle")) {
    openSheet(!$("pool-map-panel").classList.contains("open"));
  } else if (t.closest("#pool-sheet-close")) {
    mapChoose(null);
  } else if (pick && !t.closest(".mem")) {
    mapChoose((pick.dataset.choose ?? pick.dataset.k).replace(/^seg:/, "pc:"));
  }
}

/**
 * Chooses a PC, a link or the model ("pc:ID", "link:ID", "model") for the panel and keeps its part of the Map lit; the
 * one chosen already, or nothing, lets go. The Map is drawn again, since a chosen PC in the chain shows its controls.
 */
function mapChoose(key) {
  mapChosen = key && key !== mapChosen ? key : null;
  drawMap(poolState);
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
  const edge = ["ArrowLeft", "ArrowRight"].includes(e.key) && e.target.closest?.("[data-edge]");
  const naming = e.target.closest?.("input[data-rename]");
  if (naming) {
    if (e.key === "Enter") e.preventDefault();
    if (e.key === "Enter" && !e.repeat && !e.isComposing) nameNetwork(naming.dataset.ids.split(","), naming.value);
    if (e.key === "Escape") {
      mapNaming = null;
      drawMap(poolState);
    }
  } else if (edge) {
    e.preventDefault();
    const i = Number(edge.dataset.edge), rows = mapPairs(poolState);
    mapEdit(draftBorder(rows, i, draftRanges(rows)[i][1] + (e.key === "ArrowLeft" ? 0 : 2)));
  } else if (card) {
    e.preventDefault();
    mapChoose(card.dataset.k);
  } else if (e.key === "Escape" && mapChosen) {
    mapChoose(null);
  }
});
addEventListener("toggle", (e) => {
  if (e.target.matches?.("#pool-shelf .group") && !$("pool-shelf-q").value.trim()) mapFold[e.target.dataset.group] = e.target.open;
  if (e.target.matches?.("#pool-map-side .why")) mapWhyOpen = e.target.open;
  if (e.target.matches?.("#pool-page-map .long")) mapLong[e.target.open ? "add" : "delete"](e.target.dataset.id);
  if (e.target.matches?.("#pool-mapcard .mem") && mapMem.has(e.target.dataset.mem) !== e.target.open) {
    mapMem[e.target.open ? "add" : "delete"](e.target.dataset.mem);
    mapAgain();
  }
}, true);

/**
 * Draws the shelf: the PCs of the pool that are not in the chain, in groups that fold (open by default below eight PCs)
 * and are left out when empty, with the search field from eight PCs on. The waiting PCs come with one line on what to
 * compare and, from two of them on, a tick each, "Approve ticked" and "Refuse all". Nothing when every PC is in the chain.
 */
function drawShelf(p) {
  const waiting = p.waiting || [], off = p.pcs.filter((pc) => pc.approved && !mapIds.includes(pc.id)), up = off.filter((pc) => !mapDown(pc));
  const many = p.pcs.length + waiting.length >= 8, q = many ? $("pool-shelf-q").value.trim().toLowerCase() : "";
  const named = (list) => list.filter((pc) => pc.name.toLowerCase().includes(q)), ticks = waiting.length > 1;
  mapTicked = new Map(waiting.filter((w) => mapTicked.has(w.id)).map((w) => [w.id, mapTicked.get(w.id)]));
  const groups = [["wait", "Waiting for approval", named(waiting)], ["prep", "Getting ready", named(up.filter((pc) => mapPrep(p, pc)))],
                  ["ready", "On standby", named(up.filter((pc) => !mapPrep(p, pc)))], ["down", "Not answering", named(off.filter(mapDown))]]
    .filter(([, , list]) => list.length);
  const head = `<p class="small muted">Approve when codes match.</p>${ticks ? `<button class="st-btn st-btn--primary pool-btn-sm ticked"
    type="button" id="pool-map-ticked" data-ticked aria-disabled="${!mapTicked.size}">Approve ticked (${mapTicked.size})</button>
    <button class="st-btn st-btn--secondary pool-btn-sm" type="button" data-act="refuse_all" aria-disabled="${memberBlocked("refuse_all")}">Refuse all</button>` : ""}`;
  $("pool-shelf").hidden = !waiting.length && !off.length;
  $("pool-shelf-find").hidden = !many;
  $("pool-shelf-groups").innerHTML = groups.map(([key, title, list]) => `<details class="group" data-group="${key}"${(mapFold[key] ?? !many) || q ? " open" : ""}>
      <summary>${icon("chevron", "st-icon st-icon--sm st-chev")}${title} <span class="count">${list.length}</span></summary>
      ${key === "wait" ? head : ""}<div class="chips">${list.map((pc) => chipHtml(p, pc, key, ticks)).join("")}</div></details>`).join("")
    || `<p class="empty">No PC by that name.</p>`;
}

/**
 * Returns one PC on the shelf: its name, which opens its panel, and by group its code to compare with Approve and Refuse
 * (and a tick when ticks), what it does to get ready, Try again (under "Out of use" when it is), or its room (one short line when it holds no layer)
 * with "Use this PC" and what that costs, under a copy that failed or "No model here"; such a PC can also be dragged
 * onto the chain.
 */
function chipHtml(p, pc, group, ticks) {
  const i = p.pcs.indexOf(pc), name = `<button class="chip__name" type="button" data-choose="pc:${esc(pc.id)}">${esc(pc.name)}</button>`;
  const calm = group === "ready" && (pc.off ? MAP_OFF : mapNoCard(pc) && MAP_NO_CARD);
  const room = group === "ready" && !calm && Number.isInteger(pc.room) ? pc.room : null, use = group === "ready" && !calm && room !== 0 && mapEditable(p);
  const tick = group === "wait" && ticks ? `<input type="checkbox" data-tick="${esc(pc.id)}" aria-label="Tick ${esc(pc.name)}"${mapTicked.has(pc.id) ? " checked" : ""}>` : "";
  const fact = group === "ready" ? copyHtml(p, pc, false) || (mapBare(pc) && !calm ? `<span class="chip__why">${MAP_BARE}</span>` : "") : "";
  const body = group === "wait" ? `${codeHtml(pc)}<div class="chip__acts">${memberButtonHtml("approve", pc, "Approve", true)}${memberButtonHtml("refuse", pc, "Refuse")}</div>`
    : group === "prep" ? mapPrep(p, pc)[1]
    : group === "down" ? `${pc.off ? `<span class="chip__why">${MAP_OFF}</span>` : ""}<div class="chip__acts">${tryHtml(pc)}</div>` : calm ? `<span class="chip__why">${calm}</span>`
    : room === 0 ? `<span class="chip__why bad">No room for a layer</span>`
    : fact + (use ? `<div class="chip__acts">${useHtml(p, pc)}</div>` : "");
  return `<div class="chip"${i < 0 ? "" : ` style="--c:${MAP_COLORS[i % MAP_COLORS.length]}"`}${use ? ` draggable="true" data-drag="shelf:${esc(pc.id)}"` : ""}>
    <div class="chip__top">${tick}${use ? `<span class="grip" aria-hidden="true"></span>` : ""}${name}${room ? `<span class="muted small right">room ${room}</span>` : ""}</div>${body}</div>`;
}

/** Returns a waiting PC's short code, large, with "Show the long id" under it, or its long id alone when it joined without a code. */
function codeHtml(pc) {
  return pc.code ? `<span class="big-code">${esc(pc.code)}</span><details class="long" data-id="${esc(pc.id)}"${mapLong.has(pc.id) ? " open" : ""}>
      <summary>Show the long id</summary><code class="code">${esc(pc.id)}</code></details>` : `<code class="code">${esc(pc.id)}</code>`;
}

/**
 * Returns what an approved PC still does before it is ready, one thing at a time, as [state, HTML]: layers being copied
 * to it (copyHtml), getting the model once a byte or the total is known
 * (a bar from its bytes, or a moving bar while the total is not known), a download that failed (the server's line), or
 * testing its link while a test runs and it has no tested link yet; null once it is ready. Before that the server
 * only looks whether a download can start, and most often none does (a PC gets its layers when it is used).
 */
function mapPrep(p, pc) {
  const f = pc.fetch || {}, done = f.done_bytes || 0, total = f.total_bytes, bar = mapBar;
  if (!pc.off && (pc.copy || {}).state === "copying") return ["Copying layers", copyHtml(p, pc, false)];
  if (f.state === "getting" && (done || total)) {
    return ["Getting the model", `<span class="chip__why">${total ? `Model ${gb(done, 0)} of ${gb(total, 0)} GB` : `Model, ${gb(done, 0)} GB so far`}</span>
      ${bar(total ? Math.min(100, Math.round((done / total) * 100)) : null)}`];
  }
  if (f.state === "failed") return ["Model not downloaded", `<span class="chip__why bad">${esc(f.line)}</span>`];
  const tested = (p.links || []).some((l) => (l.a === pc.id || l.b === pc.id) && l.ping_ms != null);
  return poolRunning && !tested ? ["Testing its link", `<span class="chip__why">Testing link</span>${bar(null)}`] : null;
}

/** Returns a thin progress bar this wide in percent, or a moving one while width is null. */
function mapBar(width) {
  return `<span class="st-progress${width == null ? " busy" : ""}" data-tone="info" aria-hidden="true"><span class="st-progress__bar"${width == null ? "" : ` style="width:${width}%"`}></span></span>`;
}

/**
 * Returns the layers being copied to a PC as the Map shows them: one line ("Copying layers 43 to 45 from Main PC", only
 * those still to come when GET pool says which it holds) and a
 * thin bar from its bytes, with Cancel off a card unless the fastest setup's job runs (its own Cancel stops it); a copy
 * that failed is its line (on a card "Copy failed", the line in its title); else "", also for a PC out of use.
 */
function copyHtml(p, pc, card) {
  const c = pc.copy;
  if (!c || pc.off) return "";
  if (c.state === "failed") return card ? `<span class="pc__st bad" title="${esc(c.line)}">Copy failed</span>` : `<span class="chip__why bad">${esc(c.line)}</span>`;
  const asked = layerSpan(c.layers), left = mapLacks(pc, asked);
  const line = `Copying ${layersSaid(left && left.length ? left : asked)} from ${esc(c.from)}`, done = c.total_bytes ? Math.min(100, Math.round((c.done_bytes / c.total_bytes) * 100)) : null;
  const stop = card || fastRunning(p) ? "" : `<button class="linkish" type="button" data-fast="copycancel" aria-disabled="${mapCopyStopping}">${mapCopyStopping ? "Cancelling…" : "Cancel"}</button>`;
  return `<span class="${card ? "pc__st now" : "chip__why"}" data-copy="${done ?? ""}">${line}</span>${mapBar(done)}${stop}`;
}

/**
 * Ticks or unticks a waiting PC for "Approve ticked", keeping the approve with the code shown when it was ticked, and
 * updates that button's count in place, so the tick keeps its focus.
 */
function mapTick(id, on) {
  if (on) mapTicked.set(id, approveBody(id));
  else mapTicked.delete(id);
  $("pool-map-ticked").textContent = `Approve ticked (${mapTicked.size})`;
  $("pool-map-ticked").setAttribute("aria-disabled", String(!mapTicked.size));
}

/**
 * Approves the ticked PCs that still wait, one POST pool/members each, in turn. The server refuses an approve while a
 * link test runs, and approving starts one, so before each approve it waits for the test to end (two minutes at most,
 * asking GET pool each second); after that the PCs left stay ticked.
 */
async function approveTicked() {
  if (!mapTicked.size || memberBlocked("approve")) return;
  for (const [id, body] of [...mapTicked]) {
    for (let s = 0; membersRefusal() && s < 120; s++) {
      await new Promise((r) => setTimeout(r, 1000));
      await pollPoolAgain();
    }
    if (membersRefusal()) break;
    if ((poolState.waiting || []).some((w) => w.id === id)) await sendMembers(body);
  }
}

/** Returns "Use this PC" for a PC on standby and, once its estimate is in, the one figure that pressing it costs. */
function useHtml(p, pc) {
  const cost = mapCost(p, pc.id);
  return `<button class="st-btn st-btn--secondary pool-btn-sm" type="button" data-edit="use:${esc(pc.id)}" aria-label="Use ${esc(pc.name)}">Use this PC</button>
    ${cost ? `<span class="cost" data-cost="${esc(pc.id)}" title="Placed last with half the last PC's layers, prose estimate">${cost}</span>` : ""}`;
}

/** Returns Try again for a PC that does not answer: the test of it and its links, which reads it again. */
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
  $("pool-sheet-title").textContent = pc ? pc.name : link ? "Link" : mapChosen ? model.name : (pool && pool.name) || servingWord(p);
}

/**
 * Returns the pool's panel: prose as measured while serving (the fastest setup's figures while it serves), else as
 * estimated, the five figures and this layout's totals behind a closed "All figures", Test links, Benchmark when the
 * pool can be benchmarked, "Why this setup?", the way back to the layout from before the test, and the fastest setup's
 * button.
 * While the test runs only the pool's name.
 */
function poolSide(p) {
  const {pool, model} = servingOf(p), fast = fastRows(p);
  if (!pool) return "";
  const title = `<h2>${esc(pool.name || servingWord(p))}</h2>`;
  if (fastRunning(p)) return title;
  const mine = fast && JSON.stringify(fast) === JSON.stringify(mapLive(p)), seen = {...pool, measured: pool.measured || (mine ? p.fastest.measured : null)};
  const serving = {applied: true, ...seen}, names = Object.fromEntries(p.pcs.map((pc) => [pc.id, pc.name])), stat = proseStat(seen);
  return `${title}
    ${stat ? `<div class="stat"><strong>${stat[0]}</strong><span class="muted">${stat[1]}</span></div>` : ""}
    <details class="more"><summary>All figures</summary>${poolFiguresHtml(serving, noEstimateText(p, serving), names, benchOf(p, serving))}
      <p class="small muted">This layout: ${totalsHtml({...p, pcs: mapRows(p).filter((r) => !r.out).map((r) => r.pc)}, model)}</p></details>
    <div class="btns">${checkButtonHtml("Test links", {}, "Test every link that needs a test")}${benchRefusal(p, pool) ? "" : `<button
      class="st-btn st-btn--secondary pool-btn-sm" type="button" data-bench aria-disabled="${poolBenching() || poolBenchSending}">Benchmark</button>`}</div>
    ${whyHtml(p)}${keptHtml(p)}${autoHtml(p)}`;
}

/** Returns whether two PCs are ready for "Test and find the fastest setup": approved, answering, holding the model and not getting it. */
function fastReady(p) {
  return mapServers(p).filter((pc) => (pc.fetch || {}).state !== "getting").length > 1;
}

/** Returns whether the job of "Test and find the fastest setup" runs, as GET pool says. */
function fastRunning(p) {
  return Boolean(p.fastest_run && p.fastest_run.running);
}

/**
 * Returns a layout of GET pool, the fastest setup it keeps unless s is given, as [id, layers] pairs, or null without one
 * or while one of its PCs is no longer approved.
 */
function fastRows(p, s = p.fastest && p.fastest.setup) {
  const total = servingOf(p).model.layers;
  if (!s || !Number.isInteger(total) || !s.pcs.every((id) => p.pcs.some((pc) => pc.id === id && pc.approved))) return null;
  return s.pcs.map((id, i) => [id, (s.cuts[i] ?? total) - (s.cuts[i - 1] ?? 0)]);
}

/**
 * Returns the layout the Map showed when the test started, as [id, layers] pairs, or null when it no longer fits the
 * pool.
 */
function mapKept(p) {
  const rows = store.get("poolMapKept", null), total = servingOf(p).model.layers;
  const fits = Array.isArray(rows) && rows.length > 0 && rows.every(([id, n]) => Number.isInteger(n) && p.pcs.some((pc) => pc.id === id && pc.approved));
  return fits && draftLeft(rows, total) === 0 ? rows : null;
}

/**
 * Returns the six steps as one compact stepper: a numbered mark and a word each, the state by icon and colour, done
 * before step, running at it and waiting after it (all waiting without a step).
 */
function stepperHtml(step) {
  const said = {done: "done", now: "running", wait: "waiting"};
  return `<ol class="stepper">${MAP_STEPS.map(([word, full], k) => {
    const s = !step || k + 1 > step ? "wait" : k + 1 === step ? "now" : "done";
    return `<li data-s="${s}" title="${k + 1}. ${full}" aria-label="${k + 1}. ${full}: ${said[s]}"><span class="k" aria-hidden="true">${s === "done" ? icon("check", "") : k + 1}</span><span aria-hidden="true">${word}</span></li>`;
  }).join("")}</ol>`;
}

/**
 * Returns "Test and find the fastest setup", off with why until a second PC is ready, or its confirm step (the steps,
 * what it costs, what it keeps, the promise, Start and Not now), and the line of a start that was refused.
 */
function autoHtml(p) {
  const say = mapFast.say ? `<p class="say" role="status">${mapFast.say}</p>` : "", ready = fastReady(p);
  if (!mapFast.confirm) {
    return `<button class="st-btn st-btn--primary auto-btn" type="button" data-fast="ask" aria-disabled="${!ready}"${ready ? "" : ` title="${MAP_FEW}"`}>Test and find the fastest setup</button>${fewHtml(ready)}${say}`;
  }
  return `<section class="auto" aria-labelledby="pool-fast-title"><h3 id="pool-fast-title">Test and find the fastest setup</h3>${stepperHtml(null)}
    <p>Measures the layout now, then each new PC (about 6 min each), then a few minutes more.${mapLive(p).length < 2 ? " With the main PC alone it first reads the model's facts." : ""}
      Clients get "try again" until it ends. Your layout stays unless another is over 2% faster.</p>
    <p class="promise">Same PCs, test results and starting point: same setup.</p>
    <div class="btns"><button class="st-btn st-btn--primary pool-btn-sm" type="button" data-fast="go" aria-disabled="${mapFast.sending}">${mapFast.sending ? "Starting…" : "Start"}</button>
      <button class="st-btn st-btn--secondary pool-btn-sm" type="button" data-fast="notnow">Not now</button></div></section>${say}`;
}

/** Returns the small line under "Test and find the fastest setup" that says why it is off, or "" while it is ready. */
function fewHtml(ready) {
  return ready ? "" : `<p class="small muted">${MAP_FEW}</p>`;
}

/**
 * Returns "Why this setup?", closed by default: how it ended against the layout from before, with both figures (the
 * new setup's, or the best one tried); one short line per PC the test chose from, the setup's PCs first, from its reason
 * code and figure, with what it found about the PC's graphics cards under it (cardsWhy); and one line when the planner
 * took its shortcut. Nothing without a kept result.
 */
function whyHtml(p) {
  const f = p.fastest;
  if (!f) return "";
  const ids = [...f.setup.pcs, ...f.pcs.filter((id) => !f.setup.pcs.includes(id))];
  const lines = ids.map((id) => [p.pcs.find((pc) => pc.id === id), f.reasons[id]]).filter(([pc, r]) => pc && r && lookup(MAP_WHY, r.code));
  const best = f.end === "new" ? f.measured.prose_tok_s : Math.max(...(f.tried || []).map((t) => t.prose_tok_s || 0));
  const end = f.before && lookup(MAP_END_WHY, f.end) ? `<p class="small">${MAP_END_WHY[f.end](fmt(best, 1), fmt(f.before.prose_tok_s, 1))}</p>` : "";
  return `<details class="why"${mapWhyOpen ? " open" : ""}><summary>Why this setup?</summary>${end}
    <ul>${lines.map(([pc, r]) => `<li><b>${esc(pc.name)}:</b> ${[MAP_WHY[r.code](r, p), r.cards && cardsWhy(pc, r.cards)].filter(Boolean).join("<br>")}</li>`).join("")}</ul>
    ${f.search === "shortcut" ? `<p class="small">With four or more PCs, not every setup was tried.</p>` : ""}</details>`;
}

/**
 * Returns what the fastest setup's test found about a PC's graphics cards (its reason's "cards" `c`): both setups it
 * tried, the new one first, each with its prose figure and 4K prompt time when both have one, and the cards it serves
 * on, such as "Both graphics cards 82.1 tok/s, 4K prompt 4.2 s; RTX 3080 alone 74.1 tok/s, 3.4 s. Serves on both.";
 * "two" in place of "both" on a PC with more than two cards; else why the other setup was not tried, from its code.
 */
function cardsWhy(pc, c) {
  if (!c.prose) return lookup(MAP_CARDS_SKIP, c.code) ? `Other card setup not tried: ${MAP_CARDS_SKIP[c.code]}.` : "";
  const name = (i) => esc(String(((pc.cards || []).find((g) => g.index === i) || {}).name || `Graphics card ${i}`).replace(/^NVIDIA (GeForce )?/, ""));
  const many = (pc.cards || []).length > 2, set = (cards) => (cards.length > 1 ? `${many ? "two" : "both"} graphics cards` : `${name(cards[0])} alone`);
  const k4 = c.prompt_4k_s || [], both = k4[0] != null && k4[1] != null, first = set(c.tried[1]);
  return `${first[0].toUpperCase()}${first.slice(1)} ${fmt(c.prose[1], 1)} tok/s${both ? `, 4K prompt ${fmt(k4[1], 1)} s` : ""}; `
    + `${set(c.tried[0])} ${fmt(c.prose[0], 1)} tok/s${both ? `, ${fmt(k4[0], 1)} s` : ""}. Serves on ${c.kept.length > 1 ? (many ? "the two" : "both") : name(c.kept[0])}.`;
}

/** Returns "Bring back your last layout" once a test ran and the Map shows another layout than the one it started from. */
function keptHtml(p) {
  const rows = mapKept(p);
  return p.fastest && rows && mapEditable(p) && JSON.stringify(rows) !== JSON.stringify(mapPairs(p))
    ? `<button class="linkish" type="button" data-fast="kept">Bring back your last layout</button>` : "";
}

/**
 * Draws the run card while the test runs: its seconds so far, Cancel, the stepper and the line of what it does now;
 * after it, one line when it kept the layout from before (both figures), was cancelled (seen from this page) or failed,
 * and the loud line when the layout from before was not put back or a restart cut the run off, the latter with "Put it
 * back" while that layout has two PCs or more and does not show; under it the loud line while a worker is gone (goneHtml).
 * Written only when it changes, so Cancel keeps a click; the seconds tick on their own.
 */
function drawRun(p) {
  const r = p.fastest_run || {}, tone = lookup(MAP_ENDS, r.result), loud = tone === "down", from = r.result === "cut off" && fastRows(p, r.from);
  const quiet = (r.result === "cancelled" && !mapFast.seen) || (r.result === "ok" && !String((p.fastest || {}).end).startsWith("before")) || (!loud && workerGone(p));
  const put = from && from.length > 1 && mapEditable(p) && JSON.stringify(from) !== JSON.stringify(mapPairs(p))
    ? `<button class="st-btn st-btn--secondary pool-btn-sm" type="button" data-fast="before">Put it back</button>` : "";
  mapFast.seen ||= Boolean(r.running);
  if (!r.running) mapFast = {...mapFast, stopping: false, stopSay: ""};
  let html = r.running ? `<section class="st-card pmap run" aria-labelledby="pool-run-title"><div class="run__head">
      <h2 class="card-title" id="pool-run-title">Finding the fastest setup</h2><span class="small" id="pool-map-run-time"></span>
      <button class="st-btn st-btn--danger pool-btn-sm" type="button" data-fast="cancel" aria-disabled="${mapFast.stopping}">${mapFast.stopping ? "Cancelling…" : "Cancel"}</button></div>
      ${stepperHtml(r.step)}<p class="run__now" role="status">${esc(r.doing || "")}</p>${mapFast.stopSay ? `<p class="say">${mapFast.stopSay}</p>` : ""}</section>`
    : tone == null || !r.line || quiet ? ""
      : `<p ${loud ? 'class="pool-banner down loud" role="alert"' : `class="pool-banner ${tone}"`}>${loud ? icon("error") : ""}${r.at ? `At ${esc(clock(r.at))}: ` : ""}${esc(r.line)}${put}</p>`;
  html += goneHtml(p);
  if (html !== mapRunHtml) $("pool-map-run").innerHTML = mapRunHtml = html;
  if (r.running) $("pool-map-run-time").textContent = durationText(r.seconds || 0);
}

/**
 * Returns the loud line while the layout that serves cannot answer: with the PCs that run no worker and "Start it
 * again", which loads that layout again, else with the PCs that do not answer and no button, since a load cannot reach
 * them; nothing while the test runs.
 */
function goneHtml(p) {
  if (!workerGone(p) || fastRunning(p)) return "";
  const names = (state) => Object.entries(p.serving.workers || {}).filter(([, s]) => s === state).map(([id]) => esc(pcOf(p.pcs, id).name));
  const gone = names("gone"), silent = names("silent");
  const say = gone.length ? `no worker runs on ${andList(gone)}. ${reloadHtml(p, "Start it again")}`
    : `${andList(silent)} ${silent.length > 1 ? "do not answer. Switch them on." : "does not answer. Switch it on."}`;
  return `<p class="pool-banner down loud" role="alert">${icon("error")}Not serving: ${say}</p>`;
}

/** Returns the button that loads the layout that serves again, with its words, off while it cannot. */
function reloadHtml(p, words) {
  return `<button class="st-btn st-btn--secondary pool-btn-sm" type="button" data-fast="reload" aria-disabled="${Boolean(applyBusy()) || mapSending || !mapEditable(p)}">${words}</button>`;
}

/** Handles a button of the fastest setup: open or close its confirm step, start, cancel, go back to a setup or layout, the notice, start again. */
function mapFastClick(act) {
  const p = poolState;
  if (act === "ask") {
    mapChosen = null;
    openSheet(true);
  }
  if (act === "ask" && !fastReady(p)) return drawMap(p);
  if (act === "ask" || act === "notnow" || act === "again") {
    mapFast = {...mapFast, confirm: act !== "notnow", say: ""};
    if (act === "again") mapChosen = null;
    drawMap(p);
    if (act === "again") openSheet(true);
  } else if (act === "go") {
    startFastest();
  } else if (act === "cancel") {
    cancelFastest();
  } else if (act === "copycancel") {
    cancelCopy();
  } else if (["back", "kept", "before"].includes(act)) {
    mapEdit(act === "back" ? fastRows(p) : act === "before" ? fastRows(p, p.fastest_run.from) : mapKept(p));
    if (mapDraft) mapEditClick("apply");
  } else if (act === "later") {
    store.set("poolMapNag", mapPcSet(p));
    drawDraft(p);
  } else if (act === "reload" && !mapSending && !applyBusy() && mapEditable(p)) {
    sendLayout(p, mapLive(p)).then(mapSay);
  }
}

/**
 * Sends POST pool/fastest once from the confirm step. Once it started, the layout on the Map is kept for "Bring back
 * your last layout" and a draft is dropped; a refusal shows its line under the button.
 */
async function startFastest() {
  if (mapFast.sending) return;
  const kept = mapPairs(poolState);
  mapFast.sending = true;
  drawSide(poolState);
  let line = WHAT_NO_ANSWER;
  try {
    const r = await fetch("pool/fastest", {method: "POST", headers: headers(true), body: "{}", signal: AbortSignal.timeout(30000)});
    const got = await r.json().catch(() => ({}));
    line = r.status === 202 ? "" : esc((got.error || {}).message || `The server could not start it (status ${r.status}).`);
  } catch (e) {
    console.error(e);
  }
  mapFast = {...mapFast, sending: false, confirm: false, say: line};
  if (!line) {
    store.set("poolMapKept", kept);
    mapDraft = null;
  }
  poolAskedAt = 0;
  await loadPoolState();
  if (poolState && poolShown === "map") drawMap(poolState);
}

/** Sends POST pool/fastest/cancel once; Cancel then waits until the run ends, and a refusal shows its line in the run card. */
async function cancelFastest() {
  if (mapFast.stopping) return;
  mapFast.stopping = true;
  drawRun(poolState);
  let line = WHAT_NO_ANSWER, ok = false;
  try {
    const r = await fetch("pool/fastest/cancel", {method: "POST", headers: headers(true), body: "{}", signal: AbortSignal.timeout(10000)});
    const got = await r.json().catch(() => ({}));
    ok = r.ok;
    line = ok ? "" : esc((got.error || {}).message || `The server could not cancel it (status ${r.status}).`);
  } catch (e) {
    console.error(e);
  }
  mapFast = {...mapFast, stopping: ok, stopSay: line};
  drawRun(poolState);
  poolAskedAt = 0;
  await loadPoolState();
}

/** Sends POST pool/copy/cancel once; its Cancel stays off until the copy ends, and a refusal shows its line by the draft bar. */
async function cancelCopy() {
  if (mapCopyStopping) return;
  mapCopyStopping = true;
  drawMap(poolState);
  let line = WHAT_NO_ANSWER;
  try {
    const r = await fetch("pool/copy/cancel", {method: "POST", headers: headers(true), body: "{}", signal: AbortSignal.timeout(10000)});
    const got = await r.json().catch(() => ({}));
    line = r.ok ? "" : esc((got.error || {}).message || `The server could not cancel it (status ${r.status}).`);
  } catch (e) {
    console.error(e);
  }
  mapCopyStopping = !line;
  mapSay(line);
  poolAskedAt = 0;
  await loadPoolState();
}

/** Returns the main PC and every approved PC, sorted, as one text: the set a test chooses from. */
function mapPcSet(p) {
  return [...new Set([p.self, ...p.pcs.filter((pc) => pc.approved && !pc.off).map((pc) => pc.id)])].sort().join();
}

/**
 * Returns the quiet lines under the strip: while the test runs, that editing is off; else, when the layout shown
 * differs from the fastest setup, both figures with "Back to the fastest setup", and once the PCs differ from the set
 * the test chose from, that the fastest setup may differ, with Test again and Not now (kept until the set changes).
 */
function fastLinesHtml(p) {
  if (fastRunning(p)) return `<p class="quiet">${icon("info")}<span>Editing is off meanwhile.</span></p>`;
  const f = p.fastest, rows = fastRows(p), set = mapPcSet(p), stat = !mapDraft && servingOf(p).pool && proseStat(servingOf(p).pool);
  const back = rows && mapEditable(p) && JSON.stringify(rows) !== JSON.stringify(mapPairs(p)) ? `<p class="quiet">${icon("gauge")}<span>${stat
    ? `Your layout <b>${stat[0]}</b>${stat[1].endsWith("estimated") ? " estimated" : ""} · fastest` : "Fastest"} <b>${fmt(f.measured.prose_tok_s, 1)}</b> tok/s</span>
    <button class="st-btn st-btn--secondary pool-btn-sm" type="button" data-fast="back">Back to the fastest setup</button></p>` : "";
  const nag = f && set !== [...f.pcs].sort().join() && store.get("poolMapNag", "") !== set ? `<p class="quiet">${icon("info")}<span>PCs changed, so the fastest setup may differ.</span>
    <button class="st-btn st-btn--secondary pool-btn-sm" type="button" data-fast="again" title="Test and find the fastest setup">Test again</button>
    <button class="st-btn st-btn--secondary pool-btn-sm" type="button" data-fast="later">Not now</button></p>` : "";
  return back + nag;
}

/** Returns a pool's prose figure and its words, [figure, words]: as measured while serving, else as estimated, else null. */
function proseStat(pool) {
  const seen = (pool.measured || {}).prose_tok_s, est = pool.estimate && pool.estimate.ok && pool.estimate.prose_tok_s;
  return seen != null ? [fmt(seen, 1), "tok/s prose"] : est ? [rangeText(est, 1), "tok/s prose, estimated"] : null;
}

/**
 * Returns a PC's panel: its state (new or taken out in a draft), its facts (cards, or one line per graphics card when
 * it has several (cardsHtml), a lone card's slot and speed from RAM, RAM, what its agent last read free,
 * room and what limits it, its layers, its link from the PC before it, or from this PC when it is not in the chain),
 * its controls in the chain or "Use this PC" on standby, and its actions. A waiting PC shows its code to compare, a PC
 * getting ready what it does, a PC in the chain the layers being copied to it, and a PC that holds no model that its
 * layers come when it is used. A PC with no card to use whose picked card its lender keeps out says to tick another.
 * A limit its worker does not run with yet, or graphics cards the main PC does not run on yet, says that it counts from
 * the next load, with Load again. The main PC has its graphics card switches when it has two or more (limitHtml; a list
 * without them from a server that sends no "checkpoints", as it takes no cards for the main PC) and its drive switch
 * (driveHtml), an approved member a line that only the main PC reads from its drive, unless its engine never does.
 */
function pcSide(p, pc) {
  const {model} = servingOf(p), rows = mapRows(p), i = mapIds.indexOf(pc.id), here = pc.id === p.self;
  const waiting = (p.waiting || []).includes(pc), down = !waiting && mapDown(pc), live = mapLive(p).some(([id]) => id === pc.id);
  const prep = !waiting && !down && i < 0 && pc.approved && mapPrep(p, pc), bare = !waiting && !prep && mapBare(pc);
  const card = !waiting && !down && mapNoCard(pc), copying = !waiting && i >= 0 && copyHtml(p, pc, false);
  const [tone, state] = waiting ? ["queued", "Waiting for approval"] : down ? ["error", pc.off ? `Not answering · ${MAP_OFF}` : "Not answering"]
    : i >= 0 ? (live ? ["generating", "Serving"] : ["reading", "New"]) : prep ? [pc.fetch?.state === "failed" ? "error" : "reading", prep[0]]
    : pc.off ? ["", MAP_OFF] : card ? ["", "Cannot serve"] : live ? ["", "Taken out"] : ["", "On standby"];
  const use = !waiting && !down && !prep && !card && i < 0 && pc.approved && pc.room !== 0 && mapEditable(p);
  const edit = i >= 0 && rows.length > 1 && mapEditable(p) ? `<div class="sizer">${editHtml(rows[i], i, rows, true)}</div>` : "";
  const prev = i > 0 ? rows[i - 1].pc : i < 0 && !here && !waiting ? pcOf(p.pcs, p.self) : null;
  const [vram, ram] = mapLent(pc), size = cardMib(pc), over = pc.stale_limit && i >= 0 && Number.isInteger(pc.room) && rows[i].n - pc.room;
  const cards = vram < size ? `${(pc.gpus || []).map((g) => esc(g.name || "GPU")).join(" + ")} ${limitText(vram, size)}` : (pc.gpus || []).map(gpuText).join(" + ");
  const many = (pc.cards || []).length > 1, one = !many && pc.cards && pc.cards[0];
  const facts = waiting ? [["Joined", esc(clock(pc.at))]] : [
    ...(many ? vram < size ? [["VRAM", limitText(vram, size)]] : [] : [["Card", cards || (card ? "None usable" : "Unknown")]]),
    ...(one && slotText(one) ? [["Slot", slotText(one)]] : []), ...(one && speedText(one) ? [["RAM to card", speedText(one)]] : []),
    ["RAM", pc.ram_mib ? limitText(ram, pc.ram_mib) : "Unknown"],
    ...(pc.free ? [["Free now", freeText(pc, live)]] : []),
    ...(card || pc.off ? [] : [["Room", roomText(pc.room, model.layers, pc.free?.sets_room ? "its free RAM" : ram < pc.ram_mib ? "its limit" : "its RAM")]]),
    ...(i >= 0 && rows[i].n != null ? [["Layers", `${rows[i].a} to ${rows[i].b}`]] : []),
    ...(prev ? [[`Link from ${esc(prev.name)}`, linkText(p, prev, pc)]] : [])];
  const rename = here ? "" : memberButtonHtml("rename", pc, "Rename");
  const test = down ? tryHtml(pc) : pc.approved ? checkButtonHtml("Test", {pcs: [pc.id]}, `Test ${pc.name} and its links`) : "";
  const acts = waiting ? memberButtonHtml("approve", pc, "Approve", true) + memberButtonHtml("refuse", pc, "Refuse") + rename
    : (use ? useHtml(p, pc) : "") + test + (i > 0 && edit ? editButton("out", pc, "Take out", "st-btn st-btn--secondary pool-btn-sm", false)
    : "") + rename + (here ? "" : memberButtonHtml("remove", pc, "Remove"));
  return `${MAP_BACK}<h2>${esc(pc.name)}${here ? ` <span class="muted small">this PC</span>` : ""}</h2>
    <span class="st-badge${tone && ` st-badge--${tone}`}">${state}</span>
    ${waiting ? `<div class="need">Approve if its screen shows${codeHtml(pc)}</div>` : prep ? `<div class="need">${prep[1]}</div>` : copying ? `<div class="need">${copying}</div>` : ""}
    ${card ? `<p class="need">${(pc.cards || []).some((g) => g.owner_on && g.lender_off) && (pc.cards || []).some((g) => !g.lender_off)
      ? "Its lender keeps out the graphics card picked for it: tick another." : "It has no card its engine can use, so it cannot serve."}</p>` : bare && i < 0 && !pc.off ? `<p class="need">${MAP_BARE}: its layers are copied to it when it is used.</p>` : pc.room === 0 && !pc.off ? `<p class="need bad">Its ${pc.free?.sets_room ? "free RAM" : "RAM"} holds no layer of ${esc(model.name)}.</p>` : ""}${edit}
    <dl class="pool-specs">${facts.map(([k, v]) => `<dt>${k}</dt><dd>${v}</dd>`).join("")}</dl>
    ${here && many ? ("checkpoints" in p ? limitHtml(pc, true) : `<div class="limit"><span class="small muted">Graphics cards</span>${cardsHtml(pc, null)}</div>`) : ""}
    ${!here && !waiting && pc.approved ? limitHtml(pc, false) : ""}${here ? driveHtml(pc) : !waiting && pc.approved && !pcOf(p.pcs, p.self).drive_never ? `<p class="small muted">${MAP_DRIVE_LATER}</p>` : ""}${over > 0 ? `<p class="need bad">It holds ${over} layer${over > 1 ? "s" : ""} more than its new limit leaves room for. Move layers off it, or press Test and find the fastest setup.</p>`
      : pc.stale_limit ? `<p class="need">${here ? "Its graphics cards change" : "Its new limit or graphics cards count"} from the next load. ${reloadHtml(p, "Load again")}</p>` : ""}
    ${acts && `<div class="btns">${acts}</div>`}`;
}

/** Returns the most of a PC's cards and RAM the pool may use, [vram, ram] in MiB: their sizes, each at most its limit. */
function mapLent(pc) {
  const most = pc.limit || {};
  return [Math.min(cardMib(pc), most.vram_mib ?? Infinity), Math.min(pc.ram_mib || 0, most.ram_mib ?? Infinity)];
}

/** Returns the VRAM of a PC's cards in MiB; a card that shares its PC's memory counts none, as that is its RAM. */
function cardMib(pc) {
  return (pc.gpus || []).reduce((sum, g) => sum + (g.shared ? 0 : g.vram_mib || 0), 0);
}

/** Returns a memory size with the part the pool may use, such as "12 of 24 GB", or the size alone when it may use all. */
function limitText(lent, size) {
  return lent < size ? `${gb(lent * MIB, 0)} of ${gbText(size)}` : gbText(size);
}

/**
 * Returns a PC's limits in its panel: for a member "Use at most" its VRAM and RAM in GB (empty for all of it), then
 * for any PC its graphics cards with a switch each when it has more than one (cardsHtml; drawMap keeps the last one
 * ticked from being unticked, as "In use" is how a PC is taken out) with who picked them (the owner's pick with a
 * link that hands it to the fastest test: POST pool/members "cards": null, its saved limits sent as they are) and, on
 * a member that may use one while the main PC keeps conversation checkpoints, why; then a member's "In use", and Save.
 * The main PC (`main`) has only its cards, the choice for the experts (expertHtml) and Save. What is typed or chosen
 * stays across the Map's redraws until it is saved (mapLimit).
 */
function limitHtml(pc, main) {
  const c = pc.cap || {}, gbOf = (mib) => (mib ? String(Math.round(mib / 102.4) / 10) : "");
  const v = mapLimit && mapLimit.id === pc.id ? mapLimit : {vram: gbOf(c.vram_mib), ram: gbOf(c.ram_mib), on: !pc.off,
    cards: (pc.cards || []).filter((g) => g.owner_on).map((g) => g.index), expert: pc.expert_card};
  const field = (key, word) => `<label>${word} <input class="st-input" type="number" min="0" step="any" placeholder="all" data-limit="${key}"
    value="${esc(v[key])}" aria-label="Most ${word} in GB"> GB</label>`;
  const by = {owner: ", picked by you", fastest: ", left to the fastest test"}[pc.cards_by] || "";
  const back = pc.cards_by === "owner" ? ` <button class="linkish" type="button" data-cards-back
    aria-disabled="${memberBlocked("limit")}">Leave to the fastest test</button>` : "";
  const one = cardsMost(pc.id) < (poolState?.cards_per_pc || 1) && !pc.cards_why ? `<span class="small muted">${MAP_ONE_CARD}</span>` : "";
  const experts = main && "expert_card" in pc && (pc.cards || []).length > 1;
  return `<div class="limit" data-id="${esc(pc.id)}" data-was="${(pc.cards || []).filter((g) => g.owner_on).map((g) => g.index)}"${experts ? ` data-was-expert="${pc.expert_card}"` : ""}>${main ? ""
    : `<span class="small muted">Use at most</span>${field("vram", "VRAM")}${field("ram", "RAM")}`}
    ${(pc.cards || []).length > 1 ? `<span class="small muted">Graphics cards${by}</span>${back}${cardsHtml(pc, v.cards || [])}${one}${pc.cards_why && !(pc.cards || []).some((g) => !g.owner_on && !g.lender_off) ? `<span class="small muted">${esc(pc.cards_why)}</span>` : ""}` : ""}${experts ? expertHtml(pc, v.expert) : ""}
    ${main ? "" : `<label><input type="checkbox" data-limit="on"${v.on ? " checked" : ""}> In use</label>`}
    <button class="st-btn st-btn--secondary pool-btn-sm" type="button" data-limits aria-disabled="${memberBlocked("limit")}">Save</button></div>`;
}

/**
 * Returns the main PC's choice for the experts, for a model whose engine can keep a graphics card for them (GET pool's
 * "expert_card"): the pool picks (null), one of its cards by index, or "none", which says what the cards then do in the
 * layout that serves; `chosen` is the one marked.
 */
function expertHtml(pc, chosen) {
  const choices = [[null, "Let the pool pick"], ...pc.cards.map((g) => [g.index, esc(g.name || "GPU") + gpuMark(pc, g)]),
    ["none", `No expert card, ${servingOf(poolState).pool?.pcs?.length === 1 ? "the larger card runs every layer" : "both share the layers"}`]];
  return `<div class="gcards" role="radiogroup" aria-labelledby="pool-experts"><span class="small muted" id="pool-experts">Experts go on</span>
    ${choices.map(([value, text]) => `<label><input type="radio" name="expert-card" data-limit="expert-${value}" data-expert="${value}"${
      value === chosen ? " checked" : ""}> ${text}</label>`).join("")}</div>`;
}

/** Returns " (GPU n)" for a card of a PC whose name another card of that PC has too, where the cards have roles; else "". */
function gpuMark(pc, g) {
  return "expert_card" in pc && pc.cards.some((x) => x !== g && x.name === g.name) ? ` (GPU ${g.index})` : "";
}

/**
 * Returns one line per graphics card of a PC (GET pool's "cards"): its name, memory and slot, its own part of the
 * PC's layers and the head where it holds it (cardRuns), and how fast data moved from RAM to it when last measured.
 * With `on` (the indices the owner ticked) each name is the label of its switch, off and locked when the PC's lender
 * keeps the card out, which then keeps the owner's choice for Save (data-keep) and says when it was the one picked;
 * without it a card the pool does not use says so. Where a card can be kept for experts ("expert_card") every card in
 * use says what it does now: its layers, "Experts only" or "No layers now".  A card left off on a PC with no pick says
 * why (its "cards_why").
 */
function cardsHtml(pc, on) {
  const runs = cardRuns(pc);
  return `<ul class="gcards">${pc.cards.map((g) => {
    const part = g.experts ? "Experts only" : g.layers && ("expert_card" in pc || runs.includes(g)) ? `Layers ${g.layers[0]} to ${g.layers[1] - 1}${g.head ? " and the head" : ""}`
      : "expert_card" in pc && g.use ? "No layers now" : "";
    const says = [slotText(g), ...(g.lender_off ? [on && on.includes(g.index) ? "Picked, kept out by its lender" : "Kept out by its lender"] : !g.use && !on ? ["Not in use"] : [part, speedText(g) && `RAM to card ${speedText(g)}`]),
      !g.owner_on && !g.lender_off && pc.cards_why ? esc(pc.cards_why) : ""];
    const box = on ? `<input type="checkbox" data-limit="card" data-card="${g.index}"${g.lender_off ? ` disabled${on.includes(g.index) ? " data-keep" : ""}`
      : on.includes(g.index) ? " checked" : ""} aria-label="${esc(g.name || "GPU")} in use"> ` : "";
    return `<li class="gcard${g.use ? "" : " off"}"><label>${box}<b>${gpuText(g)}${gpuMark(pc, g)}</b></label>
      <span class="small muted">${says.filter(Boolean).map((x) => `<span>${x}</span>`).join("")}</span></li>`;
  }).join("")}</ul>`;
}

/**
 * Returns the cards of a PC that each run their own part of its layers or only hold experts: none while they all run
 * the same.
 */
function cardRuns(pc) {
  const runs = (pc.cards || []).filter((g) => g.layers || g.experts);
  return new Set(runs.map((g) => String(g.layers))).size > 1 ? runs : [];
}

/** Returns a graphics card's slot in plain words, such as "PCIe 4, x16", or "" when its agent did not say. */
function slotText(g) {
  return Number(g.pcie_gen) ? `PCIe ${Number(g.pcie_gen)}${Number(g.pcie_width) ? `, x${Number(g.pcie_width)}` : ""}` : "";
}

/**
 * Returns how fast data moved from RAM to a graphics card and how long ago that was measured in whole minutes, hours
 * or days, such as "24.6 GB/s, 2 h ago", or "" when never.
 */
function speedText(g) {
  const s = Math.max(0, Date.now() / 1000 - g.link_at);
  const ago = !g.link_at ? "" : s < 60 ? ", just now" : s < 3600 ? `, ${Math.floor(s / 60)} min ago` : s < 172800 ? `, ${Math.floor(s / 3600)} h ago` : `, ${Math.floor(s / 86400)} days ago`;
  return g.link_gbps == null ? "" : `${fmt(g.link_gbps, 1)} GB/s${ago}`;
}

/** Returns the main PC's switch for reading from its drive when its memory is short, with its note, or "" when its engine never does. */
function driveHtml(pc) {
  if (pc.drive_never) return "";
  return `<div class="limit"><label><input type="checkbox" data-drive${pc.drive_read ? " checked" : ""} aria-disabled="${memberBlocked("drive")}"> ${MAP_DRIVE}</label>
    <span class="small muted">Lets this PC alone be applied when the model looks too big for its memory. The engine decides what it reads from the drive.</span></div>`;
}

/**
 * Returns what a limits box (limitHtml) holds now: the PC's id, the two fields' text, whether "In use" is ticked and,
 * when it has graphics card switches, the indices of the cards the owner wants (those ticked, then those the lender
 * keeps out that the owner had on, data-keep, at most GET pool's "cards_per_pc") and the ones he had on when it was
 * drawn (was), and the choice for the experts (expertHtml) with the saved one (wasExpert), undefined without one.
 */
function limitOf(box) {
  const field = (key) => box.querySelector(`[data-limit="${key}"]`), cards = [...box.querySelectorAll("[data-card]")];
  const expert = box.querySelector("[data-expert]:checked")?.dataset.expert;
  return {id: box.dataset.id, vram: field("vram")?.value, ram: field("ram")?.value, on: field("on")?.checked ?? true,
          cards: cards.length ? [...cards.filter((x) => x.checked), ...cards.filter((x) => "keep" in x.dataset)].slice(0, poolState?.cards_per_pc || 1)
            .map((x) => Number(x.dataset.card)) : null, was: box.dataset.was,
          expert: expert === "null" ? null : expert === "none" ? expert : expert && Number(expert), wasExpert: box.dataset.wasExpert};
}

/**
 * Sends a PC's limits (limitOf's) as POST pool/members: GB as MiB, an empty field or 0 as no limit, "In use" as off,
 * and the graphics cards the owner wants when they differ from the ones he had on (never an empty list), always with
 * his choice for the experts where there is one, also when only that changed. The main PC has only these, so it sends
 * nothing while they are unchanged.
 */
function saveLimits(v) {
  const mib = (text) => (Number(text) > 0 ? Math.round(Number(text) * 1024) : null);
  const changed = v.cards?.length && ([...v.cards].sort((a, b) => a - b).join() !== v.was || v.expert !== undefined && String(v.expert) !== v.wasExpert);
  mapLimit = null;
  if (changed || v.id !== poolState?.self) sendMembers({limit: v.id, vram_mib: mib(v.vram), ram_mib: mib(v.ram), off: !v.on, ...(changed ? {cards: v.cards, expert_card: v.expert} : {})});
}

/**
 * Returns how many graphics cards a PC may tick: GET pool's "cards_per_pc" (1 when it sends none), and one on a member
 * while the main PC keeps conversation checkpoints ("checkpoints"), as Apply refuses a member on two cards then.
 */
function cardsMost(id) {
  return poolState?.checkpoints && id !== poolState.self ? 1 : poolState?.cards_per_pc || 1;
}

/** Returns a PC's room in layers and what sets it: the whole model, else `by` (its RAM, its limit or its free RAM). */
function roomText(room, layers, by) {
  if (room == null) return "Unknown";
  return room ? `${room} layers, ${room >= layers ? "the whole model" : `set by ${by}`}` : "None";
}

/**
 * Returns what a PC's agent last read free, such as "4.8 of 16 GB VRAM, 19 of 62 GB RAM" (its first card's VRAM), with
 * the time it was read when a worker runs there (`running`), as the reading is from before it started.
 */
function freeText(pc, running) {
  const f = pc.free, card = (pc.gpus || [])[0] || {}, size = card.shared ? 0 : card.vram_mib;
  const parts = [size && f.vram_mib != null ? `${gb(f.vram_mib * MIB, 1)} of ${gbText(size)} VRAM` : "",
    pc.ram_mib && f.ram_mib != null ? `${gb(f.ram_mib * MIB, 0)} of ${gbText(pc.ram_mib)} RAM` : ""].filter(Boolean);
  return (parts.join(", ") || "Unknown") + (running && f.at ? `, read at ${clock(f.at)}` : "");
}

/** Returns the link between two PCs in a few words: broken, not tested, or its kind and ping. */
function linkText(p, a, b) {
  const k = mapLink(p, {id: a.id, pc: a}, {id: b.id, pc: b});
  return k.down ? "Broken" : !k.tested ? "Not tested" : `${k.kind}, ${fmt(k.l.ping_ms, 1)} ms`;
}

/** Returns a link's panel: its state and kind, its test result, and Test again. */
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

/**
 * Returns the model's panel: its size, its layers and a layer's size, the room each counted PC has against what it needs,
 * and one line for each other model this PC holds on how the pool fits it.
 */
function modelSide(p) {
  const {model} = servingOf(p), pcs = mapServers(p), room = pcs.reduce((sum, pc) => sum + (pc.room || 0), 0), others = p.other_models || [];
  return `${MAP_BACK}<h2>${esc(model.name)}</h2>
    <dl class="pool-specs"><dt>Size</dt><dd>${model.bytes ? `${gb(model.bytes, 0)} GB` : "Unknown"}</dd><dt>Layers</dt><dd>${model.layers ?? "Unknown"}</dd>
      ${model.bytes && model.layers ? `<dt>A layer</dt><dd>About ${gb(model.bytes / model.layers, 1)} GB</dd>` : ""}</dl>
    <h3>Room ${room} · needs ${model.layers ?? "?"}</h3>
    <dl class="rooms">${pcs.map((pc) => `<dt>${esc(pc.name)}</dt><dd>${pc.room ?? "?"}</dd>`).join("")}</dl>
    ${others.length ? `<h3>Other models</h3><ul class="models">${others.map((m) => `<li><b>${esc(m.name)}</b>
      <span class="muted small">${gb(m.bytes, 0)} GB, ${m.layers} layers</span><span>${fitText(p, m)}</span></li>`).join("")}</ul>` : ""}`;
}

/**
 * Returns how the pool fits another model, from the room GET pool gives each counted PC for it: does not fit with the room
 * against its layers, else the PCs that cannot hold a layer of it, else that every PC can. Without rooms its experts' sizes
 * are not known, and that is said in place of a guess.
 */
function fitText(p, m) {
  if (!m.rooms) return "Room not known for this model";
  const pcs = mapCounted(p), room = pcs.reduce((sum, pc) => sum + (m.rooms[pc.id] || 0), 0);
  const none = pcs.filter((pc) => m.rooms[pc.id] === 0).map((pc) => esc(pc.name));
  return room < m.layers ? `Does not fit this pool: room for ${room} of its ${m.layers} layers`
    : none.length ? `${none.join(", ")} cannot hold it` : pcs.every((pc) => m.rooms[pc.id]) ? "Every PC can hold it" : "Fits this pool";
}

/**
 * Draws the Add PCs box while an invite is open (Other address hidden meanwhile): until when, how many PCs joined on it, +30 min and Close, and the join
 * command to copy or save as a join file while the Map holds the invite (as text only). An invite for many PCs that
 * the Map does not hold (after a reload) is asked for again while the Pools tab shows it, unless not ask (leaving the page
 * forgets the line and must not ask for it); a one-PC invite is shown once. Drawn
 * only when that changes, the count apart, so Copy keeps focus.
 */
function drawMapInvite(p, ask = true) {
  const open = p && p.invite, text = open && poolInvite && poolShown === "map" ? poolInvite.text : "";
  $("pool-map-addr").hidden = Boolean(open);
  if (open && open.many && !text && ask && poolShown === "map" && !$("view-pool").hidden) showMapInvite(open.until);
  const key = JSON.stringify([open && {...open, joined: 0}, text]);
  if (key !== mapInvite) {
    mapInvite = key;
    const button = (attrs, label, words) => `<button class="st-btn st-btn--secondary pool-btn-sm" type="button" ${attrs} aria-label="${label}">${words}</button>`;
    const how = open && open.many ? "Send privately: it lets PCs ask to join." : "On the new PC, in its Strata-Net folder. One PC per invite.";
    $("pool-map-invite").innerHTML = !open ? "" : `<section class="joinbox" aria-labelledby="pool-join-title"><div class="join-top">
        <h3 id="pool-join-title">${open.many ? "Add PCs" : "Add a PC"}</h3><span class="pool-trust m">Open until ${esc(clock(open.until))}</span>
        ${open.many ? `<span class="small muted" id="pool-map-joined"></span>${button('data-act="more"', "Keep it open 30 minutes longer", "+30 min")}` : ""}
        ${button(`data-act="cancel"${open.many ? ' title="PCs still waiting are refused"' : ""}`, "Close the invite", "Close")}</div>
      ${text ? `<div class="join-line"><code id="pool-map-line" title="Run it on each new PC, in its Strata-Net folder"></code>${button('id="pool-map-copy"', "Copy the join line", "Copy")}</div>
        <p class="small muted">${MAP_FIRST_JOIN}</p>
        <div class="join-files"><span class="small muted">${how}</span><span class="small muted" id="pool-map-copied" role="status"></span>
          ${/^strata-net:[\w-]+$/.test(text) ? ["Windows", "Linux"].map((os, k) => button(`data-save="${k ? "sh" : "cmd"}" title="Save a join file that runs this line"`,
            `Save a join file for ${os}`, `${icon("download")}${os}`)).join("") : ""}</div>${firewallHtml(invitePort(text))}`
        : open.many ? "" : `<p class="small muted">Shown once: close it and add again for a new line.</p>`}</section>`;
    if (text) $("pool-map-line").textContent = `${MAP_JOIN.line} ${text}`;
  }
  if (open && open.many) $("pool-map-joined").textContent = `${open.joined || 0} joined`;
}

/** The port an invite's joins come in on, read from its text (stage_join.make_invite), else the default 7839. */
function invitePort(text) {
  try {
    return String(Number(JSON.parse(atob(text.slice(11).replace(/-/g, "+").replace(/_/g, "/"))).addr.split(":").pop()) || 7839);
  } catch (e) {
    return "7839";
  }
}

/** The Add PCs box's line that this PC must accept the joins on `port`, folding the firewall rule for Linux and Windows. */
function firewallHtml(port) {
  return `<details class="long"><summary>This PC must accept TCP ${port} while the invite is open.</summary>
    <span class="small muted">Linux:</span><code class="pool-invite">sudo ufw allow proto tcp to any port ${port}</code>
    <span class="small muted">Windows, in PowerShell as administrator:</span><code class="pool-invite">New-NetFirewallRule -DisplayName "Strata-Net join" -Direction Inbound -Protocol TCP -LocalPort ${port} -Action Allow</code></details>`;
}

/**
 * Asks POST pool/members for the open invite again ({"show": true}) once, and draws it when it comes; an invite that
 * cannot be shown is not asked for again until its end moves.
 */
async function showMapInvite(until) {
  if (mapShowing || mapShowFail === until) return;
  mapShowing = true;
  try {
    const r = await fetch("pool/members", {method: "POST", headers: headers(true), body: JSON.stringify({show: true}), signal: AbortSignal.timeout(10000)});
    const got = await r.json().catch(() => ({}));
    if (r.ok && typeof got.invite === "string") poolInvite = {text: got.invite, until: got.until};
    else mapShowFail = until;
  } catch (e) {
    console.error(e);
    mapShowFail = until;
  }
  mapShowing = false;
  if (poolState) drawMapInvite(poolState);
}

/**
 * Returns the join file for Windows ("cmd") or Linux ("sh") as {name, body}: a plain text script that goes to its own
 * folder and runs the join tool (MAP_JOIN) with the invite inside, so the other PC's owner pastes nothing.
 */
function joinFile(kind, text) {
  return kind === "cmd"
    ? {name: "strata-join.cmd", body: ["@echo off", `rem ${MAP_JOIN_SAY}`, 'cd /d "%~dp0"', `${MAP_JOIN.cmd} ${text}`, "pause", ""].join("\r\n")}
    : {name: "strata-join.sh", body: ["#!/bin/sh", `# ${MAP_JOIN_SAY}`, 'cd "$(dirname "$0")" || exit 1', `exec ${MAP_JOIN.sh} '${text}'`, ""].join("\n")};
}

/** Saves the join file of that kind (joinFile) from the invite the Map holds, made in the browser. */
function saveJoinFile(kind) {
  if (!poolInvite) return;
  const {name, body} = joinFile(kind, poolInvite.text), a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([body], {type: "text/plain"}));
  a.download = name;
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 1000);
}

/**
 * Returns the three first steps as marks of two words each, a done one ticked: shown until the pool serves on more than
 * one PC or a test found its fastest setup (which can be the main PC alone), and not while the test runs.
 */
function firstsHtml(p) {
  if (mapLive(p).length > 1 || fastRunning(p) || p.fastest) return "";
  const waiting = (p.waiting || []).length > 0, added = waiting || p.pcs.some((pc) => pc.id !== p.self);
  return [[added, "Add PCs"], [added && !waiting, "Approve them"], [false, "Find fastest"]].map(([done, words], i) =>
    `<li data-done="${done}"><span class="n" aria-hidden="true">${done ? icon("check", "") : i + 1}</span>${words}${done ? `<span class="sr"> (done)</span>` : ""}</li>`).join("");
}

/** Says on the Map that the server is not reachable and greys the Map out, or takes both back once it answers again. */
function showMapLost(lost) {
  $("pool-map-lost").hidden = !lost;
  $("pool-map-work").classList.toggle("lost", lost);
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
  el.insertAdjacentHTML("afterbegin", `<svg class="nets" width="${el.scrollWidth}" height="${el.scrollHeight}" aria-hidden="true">${shapes.join("")}</svg>${runs.map(netTagHtml).join("")}`);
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
 * Returns a network's name on its outline: a button that renames it, or while it is renamed the field for its new name,
 * which Enter saves and Escape leaves. Without a name it reads "Network N".
 */
function netTagHtml(run, i) {
  const style = `--net:${MAP_NETS[run.net % MAP_NETS.length]}`, ids = esc(mapNetwork(poolState, run.ids[0]).join(",")), label = `Network ${run.net + 1}`;
  return mapNaming && mapNaming.i === i
    ? `<input class="net-tag net-name" style="${style}" data-rename="${i}" data-ids="${ids}" maxlength="32" value="${esc(mapNaming.value)}"
        placeholder="${label}" aria-label="Name of this network" autocomplete="off">`
    : `<button class="net-tag" type="button" style="${style}" data-rename="${i}" data-name="${esc(run.name)}"
        aria-label="Rename ${esc(run.name || label)}" title="Rename this network">${esc(run.name || label)}</button>`;
}

/** Returns the PCs of GET pool on the network of the PC id, it among them: PCs joined by LAN links, through others too. */
function mapNetwork(p, id) {
  const on = new Set([id]);
  let size;
  do {
    size = on.size;
    for (const l of p.links || []) if (l.kind === "lan" && on.has(l.a) !== on.has(l.b)) on.add(on.has(l.a) ? l.b : l.a);
  } while (on.size !== size);
  return p.pcs.filter((pc) => on.has(pc.id)).map((pc) => pc.id);
}

/** Returns the name most PCs on the network of a run have (the first of them on a tie), "" when none has one. */
function mapNetName(p, run) {
  const names = mapNetwork(p, run.ids[0]).map((id) => pcOf(p.pcs, id).network).filter(Boolean);
  const count = (name) => names.filter((n) => n === name).length;
  return names.reduce((best, name) => (count(name) > count(best) ? name : best), names[0] || "");
}

/** Saves a network's name for each of its PCs (POST pool/members; "" takes the name away) and leaves its field. */
function nameNetwork(ids, name) {
  mapNaming = null;
  drawMap(poolState);
  sendMembers({network: ids, name: name.trim()});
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
 * Returns the PCs the Map shows in chain order (mapPairs), each with its colour, its layers (first, last, count), the
 * layers null when the cuts do not match the PCs, and its number in the chain; a PC an apply takes out is marked out
 * and has no number.
 */
function mapRows(p) {
  const pairs = mapPairs(p), ranges = draftRanges(pairs), stays = mapLoads(p) ? p.apply.pcs : pairs.map(([id]) => id);
  let ord = 0;
  return pairs.map(([id], i) => {
    const r = ranges[i], out = !stays.includes(id);
    return {id, pc: pcOf(p.pcs, id), c: mapColor(p, id), a: r ? r[0] : null, b: r ? r[1] : null, n: r ? r[1] - r[0] + 1 : null,
            out, ord: out ? null : ++ord};
  });
}

/** Returns a PC's colour on the Map, by its place in GET pool's list of PCs. */
function mapColor(p, id) {
  return MAP_COLORS[p.pcs.findIndex((pc) => pc.id === id) % MAP_COLORS.length];
}

/**
 * Returns the layout that serves, or the given pool's, as [id, layers] pairs: its approved PCs in chain order, the
 * layers null when the cuts do not match the PCs.
 */
function mapLive(p, pool = servingOf(p).pool) {
  const ids = pool ? poolLinks(pool, p.pcs, "chain").ok : [], ranges = pool ? layerRanges(pool, p.models || [], ids) : [];
  return ids.map((id, i) => [id, ranges[i] ? ranges[i][1] - ranges[i][0] + 1 : null]);
}

/**
 * Returns the layout an apply loads while it runs, from GET pool's apply, as [id, layers] pairs, each PC it takes out
 * kept in its old place (mapFrom) without layers; null without an apply or its layout, and while it puts the old one back.
 */
function mapLoads(p) {
  const a = p.apply || {};
  if (!a.running || a.step === "back" || !(a.pcs || []).length) return null;
  const now = mapLive(p, {model: servingOf(p).model.name, pcs: a.pcs, cuts: a.cuts});
  mapFrom(p).forEach((id, i) => now.some(([x]) => x === id) || now.splice(i, 0, [id, null]));
  return now;
}

/** Returns the approved PCs an apply started from in chain order: GET pool's apply.from, else (an older server) the layout that serves. */
function mapFrom(p) {
  const from = (p.apply || {}).from || [];
  return (from.length ? mapLive(p, {model: servingOf(p).model.name, pcs: from, cuts: []}) : mapLive(p)).map(([id]) => id);
}

/**
 * Returns the layout the Map shows as [id, layers] pairs: the one an apply loads while it runs (mapLoads), else the
 * draft's while there is one and no test runs, else the one that serves.
 */
function mapPairs(p) {
  return mapLoads(p) || (mapDraft && !fastRunning(p) ? mapDraft.rows : mapLive(p));
}

/**
 * Returns whether the layout can be changed by hand: no test or apply runs, it has PCs with known layer counts, and the
 * model's layers are known.
 */
function mapEditable(p) {
  const live = mapLive(p);
  return !fastRunning(p) && !(p.apply || {}).running && live.length > 0 && Number.isInteger(servingOf(p).model.layers) && live.every(([, n]) => Number.isInteger(n));
}

/**
 * Returns the PC the test or an apply works on now as {name: word}: the one measured in step 2 of the test, else the
 * one an apply starts ("Loading" in the test, else "Starting"); else {}.
 */
function mapBusy(p) {
  const r = p.fastest_run || {}, a = p.apply || {};
  if (r.running && r.step === 2 && r.measuring && r.measuring.pc) return {[r.measuring.pc]: "Measuring"};
  return a.running && ["worker", "main"].includes(a.step) ? {[a.step === "main" ? pcOf(p.pcs, p.self).name : a.pc]: r.running ? "Loading" : "Starting"} : {};
}

/** Returns each PC's room in layers by id, null where GET pool gives none. */
function mapRooms(p) {
  return Object.fromEntries(p.pcs.map((pc) => [pc.id, Number.isInteger(pc.room) ? pc.room : null]));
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

/** Returns the PCs counted in the pool: approved, answering and in use. */
function mapCounted(p) {
  return p.pcs.filter((pc) => pc.approved && !mapDown(pc) && !pc.off);
}

/** Returns whether a PC of GET pool holds no model yet: a layout that uses it gets its layers copied there first. */
function mapBare(pc) {
  return pc.has_model === false;
}

/** Returns whether a PC of GET pool has no card its engine can use (its agent lists none, so its room is 0). */
function mapNoCard(pc) {
  return pc.room === 0 && !(pc.gpus || []).length;
}

/** Returns the PCs counted in the pool that can serve its model: those with a card their engine can use. */
function mapServers(p) {
  return mapCounted(p).filter((pc) => !mapNoCard(pc));
}

/** Returns the pool's totals in one line: PCs, the VRAM and RAM they lend (mapLent), both, and the room its PCs have against what the model needs. */
function totalsHtml(p, model) {
  const pcs = mapCounted(p), down = p.pcs.filter((pc) => pc.approved && mapDown(pc)).map((pc) => esc(pc.name));
  const vram = pcs.reduce((sum, pc) => sum + mapLent(pc)[0], 0), ram = pcs.reduce((sum, pc) => sum + mapLent(pc)[1], 0);
  const rooms = pcs.filter((pc) => Number.isInteger(pc.room)), room = rooms.reduce((sum, pc) => sum + pc.room, 0);
  const parts = [`${pcs.length} PC${pcs.length === 1 ? "" : "s"}`, vram ? `${gbText(vram)} VRAM` : "", ram ? `${gbText(ram)} RAM` : "",
                 vram && ram ? `${gbText(vram + ram)} in all` : "", rooms.length ? `space for ${room} layers` : "",
                 Number.isInteger(model.layers) ? `the model has ${model.layers}` : ""];
  return `<span data-pcs="${pcs.length}" data-vram="${vram}" data-ram="${ram}" data-room="${rooms.length ? room : ""}"${down.length
    ? ` title="${down.join(", ")} not answering, not counted"` : ""}>${parts.filter(Boolean).join(" · ")}</span>`;
}

/** Returns how many PCs fit on one row of the chain in a box this wide: one on a phone. */
function perRow(count, width) {
  if (matchMedia("(max-width: 640px)").matches) return 1;
  return Math.max(1, Math.min(count, Math.floor((width - 76 + MAP_GAP) / (MAP_CARD + MAP_GAP))));
}

/**
 * Returns one PC in the chain: its order, name, layers (each graphics card's part of them when its cards split them or
 * one only holds experts, cardRuns, left out like the drop-down below), how full it is
 * ("N of ROOM" when GET pool gives its room, else the layer count), and a status only when it is not answering, is out of use, gets layers copied (copyHtml), runs no worker, is measured or loaded by the test, is started by an apply,
 * is added or taken out by one (with a dashed outline, dimmed when taken out), or is new in a draft. In Stops the layers are also a bar.
 * A card can be dragged along the chain; the chosen one shows its controls in place of being a button itself. Under
 * them is its Memory drop-down (memHtml), left out while a draft or the layout an apply loads is drawn. Only the card's
 * top part is the button, so the drop-down is a control of its own.
 */
function pcCard(row, i, rows, dir, stop) {
  const {pc, a, b, n} = row, alone = rows.filter((r) => !r.out).length === 1, room = Number.isInteger(pc.room) ? pc.room : null, down = mapDown(pc);
  const edit = !alone && mapEditable(poolState), ctl = edit && mapChosen === `pc:${row.id}`, fresh = !mapLive(poolState).some(([id]) => id === row.id);
  const draft = Boolean(mapDraft) && !fastRunning(poolState), isNew = draft && fresh, busy = mapBusy(poolState)[pc.name];
  const move = row.out ? "out" : mapLoads(poolState) && !mapFrom(poolState).includes(row.id) ? "in" : "";
  const gone = workerGone(poolState) && poolState.serving.workers[row.id] === "gone", copy = copyHtml(poolState, pc, true);
  const over = !alone && room != null && n > room;
  const full = Math.min(100, Math.round((n / Math.max(room || 1, 1)) * 100));
  const hold = alone || n == null ? "" : room == null ? `<span class="hold">${n} layers</span>`
    : `<span class="hold${over ? " over" : ""}" title="Holds ${n} of the ${room} layers it has room for"><span class="hold__bar"><i style="width:${full}%"></i></span>${over ? `over by ${n - room}` : `${n} of ${room}`}</span>`;
  const total = rows.reduce((sum, r) => sum + (r.n || 0), 0);
  const gantt = stop && n != null ? `<span class="gantt" aria-hidden="true"><i style="left:${(a / total) * 100}%;width:${(n / total) * 100}%"></i></span>` : "";
  const runs = cardRuns(pc), split = runs.length && !draft && !mapLoads(poolState) ? `<span class="pc__gpus">${runs.map((g) =>
    `<span>${esc(String(g.name || "GPU").replace(/^NVIDIA (GeForce )?/, ""))}${gpuMark(pc, g)} · ${g.experts ? "experts only" : `${g.layers[0]} to ${g.layers[1] - 1}`}</span>`).join("")}</span>` : "";
  return `<div class="pc${stop ? " pc--stop" : ""}" style="--c:${row.c}" data-k="pc:${esc(row.id)}" data-id="${esc(row.id)}" data-i="${i}" data-dir="${dir}"
      data-n="${n ?? ""}" data-over="${over}" data-down="${down}"${move ? ` data-move="${move}"` : ""}${edit ? ` draggable="true" data-drag="row:${esc(row.id)}"` : ""}>
    <div class="pc__main"${ctl ? "" : ` tabindex="0" role="button"`} data-k="pc:${esc(row.id)}">
    <div class="pc__top">${stop || row.out ? "" : `<span class="ord" aria-hidden="true">${row.ord}</span>`}<span class="pc__name">${esc(pc.name)}</span></div>
    ${n == null ? "" : `<span class="pc__layers">Layers ${a} to ${b}</span>`}${split}${gantt}${hold}
    ${down ? `<span class="pc__st bad">Not answering</span>` : pc.off ? `<span class="pc__st bad">${MAP_OFF}</span>` : copy || (gone ? `<span class="pc__st bad">No worker</span>` : busy || move ? `<span class="pc__st now">${busy || (move === "in" ? "Adding" : "Taking out")}</span>` : isNew ? `<span class="pc__st new">New</span>` : "")}</div>
    ${ctl ? `<div class="ctl" role="group" aria-label="${esc(pc.name)}">${editHtml(row, i, rows, false)}</div>` : ""}${draft || mapLoads(poolState) ? "" : memHtml(row, rows)}</div>`;
}

/**
 * Returns a PC's Memory drop-down from its "use" in GET pool, which is for the layout that serves: closed unless it was
 * opened, with a bar for its card and one for its RAM, and the size of each part under them when open, with a line when
 * other use outgrows an expert cache under 1 GB. A PC that holds layers without a "use" while another PC of the chain has one gets "Memory not reported" in its place.
 */
function memHtml(row, rows) {
  const {pc} = row, use = pc.use;
  if (!use) return row.n && rows.some((r) => r.pc.use) ? `<span class="pc__st">Memory not reported</span>` : "";
  const card = memCard(use.vram), ram = memRam(use.ram), other = card.find(([name]) => name === "Other"), expert = use.vram.expert_cache_mib;
  const small = other && expert < 1024 && other[2] > expert ? `<p class="mem__plain">Small expert cache: ${gbText(other[2], 1)} of this card is in other use.</p>` : "";
  return `<details class="mem" data-mem="${esc(row.id)}"${mapMem.has(row.id) ? " open" : ""}><summary data-mem="${esc(row.id)}">
      <span class="mem__head">Memory<span class="sr"> on ${esc(pc.name)}</span>${icon("chevron", "st-icon st-chev")}</span>
      <span class="mem__bars" aria-hidden="true">${memBar("Card", card, use.vram.total_mib)}${memBar("RAM", ram, use.ram.total_mib)}</span></summary>
    <div class="mem__body">${memFigs("Card", card, use.vram.used_mib == null)}${small}${memFigs("RAM", ram, use.ram.available_mib == null)}</div></details>`;
}

/**
 * Returns the parts of a card's "use" as [name, tone, MiB]: layers, cache, expert cache, other (used less those) and free
 * (the card less used). "Expert cache and other" stands for the two while the expert cache is not known, and without
 * used there is no other or free.
 */
function memCard(v) {
  const known = v.expert_cache_mib != null, rest = Math.max(0, v.used_mib - v.layers_mib - v.cache_mib - (v.expert_cache_mib ?? 0));
  const parts = [["Layers", "t1", v.layers_mib], ["Cache", "t2", v.cache_mib], ...(known ? [["Expert cache", "t3", v.expert_cache_mib]] : [])];
  if (v.used_mib == null) return parts;
  return [...parts, known ? ["Other", "t4", rest] : ["Expert cache and other", "t3", rest],
    ...(v.total_mib == null ? [] : [["Free", "free", Math.max(0, v.total_mib - v.used_mib)]])];
}

/**
 * Returns the parts of a RAM "use" as [name, tone, MiB]: the model, its cache copy when there is one, other (the RAM less
 * the available and those two) and free (the available); only the first two while the available is not known.
 */
function memRam(r) {
  const parts = [["Model", "t1", r.layers_mib], ...(r.cache_mib ? [["Cache copy", "t2", r.cache_mib]] : [])];
  if (r.available_mib == null) return parts;
  const other = r.total_mib == null ? [] : [["Other", "t4", Math.max(0, r.total_mib - r.available_mib - r.layers_mib - r.cache_mib)]];
  return [...parts, ...other, ["Free", "free", r.available_mib]];
}

/** Returns a caption and a thin bar of memory parts (memCard's or memRam's), drawn against the total when it is known. */
function memBar(cap, parts, total) {
  const all = Math.max(total || 0, parts.reduce((sum, [, , mib]) => sum + mib, 0)) || 1;
  return `<span class="mem__cap">${cap}</span><span class="mem__bar">${parts.filter(([, , mib]) => mib > 0)
    .map(([, tone, mib]) => `<i class="${tone}" style="width:${(mib / all) * 100}%"></i>`).join("")}</span>`;
}

/**
 * Returns a caption and the size of each memory part (memCard's or memRam's) in GB, with one line under them when the
 * used and free memory are not read (`unread`), as the parts then do not fill the bar.
 */
function memFigs(cap, parts, unread) {
  return `<span class="mem__cap">${cap}</span><dl class="mem__figs">${parts.map(([name, tone, mib]) =>
    `<dt><i class="sw ${tone}"></i>${name}</dt><dd>${gbText(mib, 1)}</dd>`).join("")}</dl>${unread ? `<p class="mem__none">Used and free memory not reported.</p>` : ""}`;
}

/**
 * Returns the notes under the strip on what the Memory drop-downs show, hidden while none is open (none shows while a
 * draft or the layout an apply loads is drawn), or nothing when no PC of the chain gives its memory.
 */
function memSaysHtml(rows) {
  const use = rows.map((r) => r.pc.use).find(Boolean), open = !(mapDraft && !fastRunning(poolState) || mapLoads(poolState)) && rows.some((r) => r.pc.use && mapMem.has(r.id));
  return use ? `<div class="mem-says" id="pool-map-mem"${open ? "" : " hidden"}>
      <p><b>Cache:</b> what the model keeps of the conversation. It is set aside for ${ctxfmt(use.context)} tokens, the context length, when the model loads.</p>
      <p><b>Expert cache:</b> a copy of model parts kept on the card for speed. It takes what the card has left, so a serving card is nearly full.</p>
      <p class="how">Layers, model, cache and cache copy are worked out from the model and the context length. The expert cache and the used and
        free memory are read from each PC. Other is what is left: the rest of the engine and other programs, and on the main PC also saved
        conversations kept in RAM and the drafter's own cache.</p></div>` : "";
}

/**
 * Returns the controls of a PC in the chain: one layer fewer and more (with its count between them in the panel), and
 * for any PC but the main PC, move earlier and later and, on the card, take out. A control that cannot act stays
 * focusable: earlier on the second PC says why the main PC stays first.
 */
function editHtml(row, i, rows, panel) {
  const {pc, n} = row, name = esc(pc.name);
  return editButton("minus", pc, "−", "ib", n <= 1, `One layer fewer on ${name}`) + (panel ? `<b>${n}</b>` : "")
    + editButton("plus", pc, "+", "ib", false, `One layer more on ${name}`)
    + (i ? `<span class="gap"></span>${editButton("earlier", pc, "‹", "ib", i <= 1, `Move ${name} earlier`)}${editButton("later", pc, "›", "ib", i >= rows.length - 1, `Move ${name} later`)}`
      + (panel ? "" : editButton("out", pc, "×", "ib", false, `Take ${name} out`)) : "");
}

/** Returns one button of the draft for a PC: its action, text and class, disabled when off, label as its name and title. */
function editButton(act, pc, text, cls, off, label = "") {
  return `<button class="${cls}" type="button" data-edit="${act}:${esc(pc.id)}" aria-disabled="${off}"${label ? ` aria-label="${label}" title="${label}"` : ""}>${text}</button>`;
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
      <span class="dot" aria-hidden="true">${row.ord ?? ""}</span>${pcCard(row, i, rows, "d", true)}</div>`;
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

/**
 * Returns the strip of the model's layers in chain order with each PC's part and the layers left to place, or nothing
 * while the cuts do not match the PCs. When the layout can be changed, each border between two PCs is a handle to drag
 * or to move with the arrow keys.
 */
function stripHtml(rows, total, edit) {
  if (!rows.length || !Number.isInteger(total) || rows.some((r) => r.n == null)) return "";
  const ticks = [0, 0.25, 0.5, 0.75].map((f) => Math.round(f * total)).concat(total - 1), left = total - rows.reduce((sum, r) => sum + r.n, 0);
  const edges = edit ? rows.slice(0, -1).map((r, i) => `<button class="edge" type="button" data-edge="${i}" style="left:${((r.b + 1) / total) * 100}%"
      aria-label="Border between ${esc(r.pc.name)} and ${esc(rows[i + 1].pc.name)}, after layer ${r.b}. Drag it, or use the left and right arrow keys."></button>`).join("") : "";
  return `<div class="strip-wrap"><div class="strip" style="--layers:${total}" role="img" aria-label="${total} layers in chain order: ${rows.map((r, i) => `${i + 1}. ${esc(r.pc.name)} ${r.a} to ${r.b}`).join(", ")}${left > 0 ? `, ${left} left to place` : ""}">
      ${rows.map((r, i) => `<span style="--c:${r.c};width:${(r.n / total) * 100}%" data-k="seg:${esc(r.id)}" data-n="${r.n}" title="${i + 1}. ${esc(r.pc.name)}, layers ${r.a} to ${r.b}">${i + 1} ${esc(r.pc.name)}</span>`).join("")}
      ${left > 0 ? `<span class="left-seg" style="width:${(left / total) * 100}%" data-left="${left}">${left} left</span>` : ""}</div>${edges}</div>
    <div class="axis" aria-hidden="true">${ticks.map((t) => `<span>${t}</span>`).join("")}</div>`;
}

/** Returns the first and last layer of each [id, layers] pair in chain order, null for a PC whose count is not known. */
function draftRanges(rows) {
  let at = 0;
  return rows.map(([, n]) => (n == null ? null : [at, (at += n) - 1]));
}

/** Returns how many of the model's total layers a layout leaves to place. */
function draftLeft(rows, total) {
  return total - rows.reduce((sum, [, n]) => sum + n, 0);
}

/** Returns a layout's cuts: the first layer of each PC after the first. */
function draftCuts(rows) {
  return draftRanges(rows).slice(1).map(([a]) => a);
}

/**
 * Returns the layout with a PC put in at place at (after the last PC when left out, never before the main PC): it takes
 * half the layers of the PC it is placed after, at least one and at most its own room, and no other PC changes. Null
 * when that PC has no layer to spare or the new PC has no room.
 */
function draftInsert(rows, id, at, rooms) {
  const i = Math.max(1, Math.min(at ?? rows.length, rows.length)), [prev, n] = rows[i - 1];
  const take = Math.min(Math.max(1, Math.floor(n / 2)), rooms[id] ?? Infinity, n - 1);
  return take < 1 ? null : [...rows.slice(0, i - 1), [prev, n - take], [id, take], ...rows.slice(i)];
}

/**
 * Returns the layout with the PC at place i taken out: the PC before it takes its layers as far as its room goes, the
 * rest is left to place. A main PC left alone holds the whole model.
 */
function draftTakeOut(rows, i, rooms, total) {
  const out = rows.filter((_, k) => k !== i), [prev, m] = rows[i - 1];
  out[i - 1] = [prev, out.length === 1 ? total : m + Math.min(rows[i][1], Math.max(0, (rooms[prev] ?? Infinity) - m))];
  return out;
}

/** Returns the layout with the border after place i moved so that PC ends before layer at, both PCs keeping one layer or more. */
function draftBorder(rows, i, at) {
  const start = draftRanges(rows)[i][0], both = rows[i][1] + rows[i + 1][1], n = Math.max(1, Math.min(both - 1, at - start));
  return rows.map((r, k) => (k === i ? [r[0], n] : k === i + 1 ? [r[0], both - n] : r));
}

/**
 * Returns the layout with the layers left to place shared out one at a time, each to the PC with the most room left
 * (the whole model where its room is not known).
 */
function draftShare(rows, rooms, total) {
  const out = rows.map((r) => [...r]);
  for (let left = draftLeft(out, total); left > 0; left--) {
    const free = out.map(([id, n]) => (rooms[id] ?? total) - n), most = Math.max(...free);
    if (most <= 0) break;
    out[free.indexOf(most)][1]++;
  }
  return out;
}

/** Returns the PCs over their room in a layout of two or more PCs, as [id, layers over]. */
function draftOvers(rows, rooms) {
  return rows.length < 2 ? [] : rows.filter(([id, n]) => rooms[id] != null && n > rooms[id]).map(([id, n]) => [id, n - rooms[id]]);
}

/**
 * Returns the layout with one layer more at place i: one left to place, else one from the next PC, the one before, or
 * any other with more than one.
 */
function draftPlus(rows, i, total) {
  const out = rows.map((r) => [...r]);
  if (draftLeft(out, total) <= 0) {
    const from = [i + 1, i - 1, ...out.keys()].find((k) => k !== i && out[k] && out[k][1] > 1);
    if (from == null) return rows;
    out[from][1]--;
  }
  out[i][1]++;
  return out;
}

/** Returns the layout with one layer fewer at place i, which keeps one at least: it goes to the next PC, the last PC's to the one before. */
function draftMinus(rows, i) {
  const to = i + 1 < rows.length ? i + 1 : i - 1;
  return rows[i][1] > 1 && rows[to] ? rows.map((r, k) => (k === i ? [r[0], r[1] - 1] : k === to ? [r[0], r[1] + 1] : r)) : rows;
}

/** Returns the layout with the PC at place from moved to place to, its layers with it. */
function draftMove(rows, from, to) {
  const out = rows.filter((_, k) => k !== from);
  out.splice(to, 0, rows[from]);
  return out;
}

/** Returns the draft d with rows as its layout, the one before kept for Undo. */
function draftWith(d, rows) {
  return {...d, rows, undo: [...d.undo, d.rows]};
}

/** Returns the draft d one change back, or d when there is nothing to undo. */
function draftBack(d) {
  return d.undo.length ? {...d, rows: d.undo.at(-1), undo: d.undo.slice(0, -1)} : d;
}

/**
 * Returns what saves and applies a layout as the layout that serves: the POST pool/layout body (the saved pools with
 * the serving pool's replaced by this layout; when the serving layout has no saved name, a saved pool of its model
 * with the same PCs in the same order keeps its name for it, else a new "Pool X"; any other pool gives up the PCs this
 * layout takes, its cuts filled in again, and is left out once empty; every other PC on standby) and the pool that
 * POST pool/apply names.
 */
function draftBodies(p, rows) {
  const {pool, model} = servingOf(p), saved = p.pools || [], ids = rows.map(([id]) => id);
  const name = (pool && pool.name) || (saved.find((x) => x.model === model.name && x.pcs.join() === ids.join()) || {}).name
    || [..."ABCDEFGHIJKLMNOPQRSTUVWXYZ"].map((c) => `Pool ${c}`).find((n) => !saved.some((x) => x.name === n));
  const mine = {name, model: model.name, pcs: ids, cuts: draftCuts(rows), path: "chain"};
  const pools = (saved.some((x) => x.name === name) ? saved : [...saved, mine]).map((x) => {
    if (x.name === name) return mine;
    const pcs = x.pcs.filter((id) => !ids.includes(id));
    return {name: x.name, model: model.name, pcs, cuts: pcs.length < x.pcs.length ? layoutCuts({pcs}) : x.cuts, path: x.path || "chain"};
  }).filter((x) => x.pcs.length);
  return {body: {v: 1, pools, standby: p.pcs.map((pc) => pc.id).filter((id) => !pools.some((x) => x.pcs.includes(id)))}, pool: mine};
}

/**
 * Returns the rows of one POST pool/estimate for the Map: the layout shown when every layer is placed, else the one that
 * serves, then that layout with each PC on standby that answers and has room put in last by the half rule, while the
 * chain has room for one more; 12 rows at most, the server's limit.
 */
function draftAsk(p, rows) {
  const basis = draftLeft(rows, servingOf(p).model.layers) === 0 ? rows : mapLive(p), ids = basis.map(([id]) => id), rooms = mapRooms(p);
  const shelf = basis.length < WHAT_MAX_PCS ? mapServers(p).filter((pc) => pc.room !== 0 && !ids.includes(pc.id)) : [];
  return [basis, ...shelf.map((pc) => draftInsert(basis, pc.id, undefined, rooms)).filter(Boolean)].slice(0, 12)
    .map((r) => ({pcs: r.map(([id]) => id), cuts: draftCuts(r)}));
}

/**
 * Makes rows the Map's draft, the first change starting it from the layout that serves, and draws the Map. The change
 * can be undone, unless record is false (the later steps of one drag), and the draft is dropped once it is the layout
 * that serves again. A change that changes nothing does nothing, nor does any change while the layout cannot be edited
 * (mapEditable), such as a drag still going when an apply started.
 */
function mapEdit(rows, record = true) {
  if (!mapEditable(poolState) || JSON.stringify(rows) === JSON.stringify(mapPairs(poolState))) return;
  const live = mapLive(poolState);
  mapDraft ||= {rows: live, base: JSON.stringify(live), undo: [], confirm: false};
  mapDraft = {...(record ? draftWith(mapDraft, rows) : {...mapDraft, rows}), confirm: false};
  if (record) mapTidy();
  mapSay("");
  drawMap(poolState);
}

/** Drops the draft once it is the layout that serves. */
function mapTidy() {
  if (mapDraft && JSON.stringify(mapDraft.rows) === JSON.stringify(mapLive(poolState))) mapDraft = null;
}

/** Shows one short line by the draft bar (HTML: names in it are escaped). */
function mapSay(html) {
  $("pool-map-say").innerHTML = html;
}

/** Handles a button of the draft: act for the PC id where it names one. */
function mapEditClick(act, id) {
  const p = poolState, rows = mapPairs(p), i = rows.findIndex(([x]) => x === id), total = servingOf(p).model.layers, rooms = mapRooms(p);
  if (act === "minus") mapEdit(draftMinus(rows, i));
  else if (act === "plus") mapEdit(draftPlus(rows, i, total));
  else if (act === "earlier" && i > 1) mapEdit(draftMove(rows, i, i - 1));
  else if (act === "earlier") mapSay(MAP_HEAD);
  else if (act === "later" && i > 0 && i < rows.length - 1) mapEdit(draftMove(rows, i, i + 1));
  else if (act === "out" && i > 0) mapEdit(draftTakeOut(rows, i, rooms, total));
  else if (act === "use") mapUse(id);
  else if (act === "share") {
    const out = draftShare(rows, rooms, total);
    mapEdit(out);
    if (draftLeft(out, total) > 0) mapSay("No PC has room for the rest.");
  } else if (act === "undo" || act === "discard") {
    mapDraft = act === "undo" && mapDraft ? draftBack(mapDraft) : null;
    mapTidy();
    mapSay("");
    drawMap(p);
  } else if (act === "apply") {
    const why = mapBlock(p) || applyBusy();
    mapSay(why);
    if (!why && mapDraft) mapDraft.confirm = true;
    drawDraft(p);
    $("pool-map-draft").querySelector?.('[data-edit="go:"]')?.focus();
  } else if (act === "notnow" && mapDraft) {
    mapDraft.confirm = false;
    drawDraft(p);
    $("pool-map-draft").querySelector?.('[data-edit="apply:"]')?.focus();
  } else if (act === "go") {
    applyDraft();
  }
}

/**
 * Puts a PC on standby into the chain at place at (last when left out) by the half rule and chooses it, or says why
 * not: the chain is full or the PC before has no layer to spare.
 */
function mapUse(id, at) {
  const p = poolState, rows = mapPairs(p), next = rows.length < WHAT_MAX_PCS && draftInsert(rows, id, at, mapRooms(p));
  if (next) {
    mapChosen = `pc:${id}`;
    mapEdit(next);
  } else {
    mapSay(rows.length >= WHAT_MAX_PCS ? LAY_FULL : `${esc(pcOf(p.pcs, rows[Math.max(1, Math.min(at ?? rows.length, rows.length)) - 1][0]).name)} has no layer to spare.`);
  }
}

/**
 * Returns why the draft cannot be applied as it is, in a few words: the main PC alone that its drive switch stops
 * (driveRefusal), a PC out of use, a PC over its room (its RAM limit included), or layers left to place; else "".
 */
function mapBlock(p) {
  const rows = mapPairs(p), [over] = draftOvers(rows, mapRooms(p)), left = draftLeft(rows, servingOf(p).model.layers);
  const out = rows.map(([id]) => pcOf(p.pcs, id)).find((pc) => pc.off);
  if (rows.length < 2) return driveRefusal(p, [rows[0][0]]);
  if (out) return `${esc(out.name)} is out of use.`;
  return over ? `${esc(pcOf(p.pcs, over[0]).name)} is ${over[1]} over its room.` : left > 0 ? "Place every layer first." : "";
}

/**
 * Draws the draft bar while there is a draft: the PC over its room and by how much, else the layers left to place with
 * "Share out the rest", else a PC out of use, else for the main PC alone short of memory or not known what it reads
 * from its drive (driveLine, no figure), else the draft's estimate beside the figure of the layout that serves; a line when that layout
 * changed since the draft started; Undo, Discard and Apply (off with its reason in a title). Apply's confirm step says
 * what loading costs, with "Apply now" and "Not now", until the draft is stopped (mapBlock). Under it the lines on the fastest setup (fastLinesHtml).
 */
function drawDraft(p) {
  $("pool-map-draft").innerHTML = (mapDraft && !fastRunning(p) ? draftBarHtml(p, mapDraft) : "") + fastLinesHtml(p);
}

/** Returns the draft bar for the draft d (drawDraft). */
function draftBarHtml(p, d) {
  const {pool} = servingOf(p), rows = d.rows, rooms = mapRooms(p), [over] = draftOvers(rows, rooms), left = draftLeft(rows, servingOf(p).model.layers);
  const drive = driveLine(p, rows.map(([id]) => id));
  const block = mapBlock(p), button = (act, text, primary, off = false, title = "") => `<button class="st-btn st-btn--${primary ? "primary" : "secondary"} pool-btn-sm"
    type="button" data-edit="${act}:" aria-disabled="${off}"${title ? ` title="${title}"` : ""}>${text}</button>`;
  if (d.confirm && !block) {
    const copy = copyNote(p, rows);
    return `<div class="draft" role="region" aria-label="Your changes"><div class="draft__text">${copy && `<span data-copy-note>${copy}</span> `}Loading takes 1 to 2 minutes. Clients get "try again" meanwhile.
      ${rows.length > 2 ? `<span class="small muted">${CHAIN_CERTS}</span>` : ""}</div>
      <div class="btns">${button("go", mapSending ? "Applying…" : "Apply now", true, mapSending)}${button("notnow", "Not now", false, mapSending)}</div></div>`;
  }
  let text;
  if (over) {
    const name = esc(pcOf(p.pcs, over[0]).name);
    text = `<span class="why" title="${name} holds ${rows.find(([id]) => id === over[0])[1]}, it has room for ${rooms[over[0]]}">${name}: ${over[1]} over its room</span>`;
  } else if (left > 0) {
    text = `<span class="why" data-left="${left}">${left} layer${left > 1 ? "s" : ""} left to place</span>`;
  } else if (block) {
    text = `<span class="why">${block}</span>`;
  } else if (drive) {
    text = `<span>${drive}</span>`;
  } else {
    const f = mapFigures.get(JSON.stringify(draftAsk(p, rows)[0])), stat = pool && proseStat(pool), names = Object.fromEntries(p.pcs.map((pc) => [pc.id, pc.name]));
    const mine = !f ? "Draft …" : f.ok ? `Draft <b>${rangeText(f.prose_tok_s, 1)}</b> estimated` : `<span title="${f.line || whyText(f.why, names)}">Draft: no estimate</span>`;
    text = `<span>${[mine, stat && `now <b>${stat[0]}</b>`].filter(Boolean).join(" · ")}${(f && f.ok) || stat ? " tok/s" : ""}</span>`;
  }
  const moved = d.base !== JSON.stringify(mapLive(p)) ? `<span class="moved">The layout that serves changed.</span>` : "";
  return `<div class="draft${over ? " stop" : ""}" role="region" aria-label="Your changes"><div class="draft__text">${moved}${text}</div>
    <div class="btns">${left > 0 && !over ? button("share", "Share out the rest", false) : ""}${button("undo", "Undo", false)}${button("discard", "Discard", false)}
      ${button("apply", "Apply", true, Boolean(block), block || "Load this layout")}</div></div>`;
}

/**
 * Returns what applying rows copies first, in one line, or "": the layers each PC gets that it does not hold on its
 * drive (GET pool's "holds"; where that is not known, all it gets when it holds no model and those outside the ones it
 * serves now when it serves), and about how long that takes over each one's link from the main PC at its measured
 * speed, when every such link has a figure. Without "holds", a PC that holds the model and does not serve is taken to
 * hold every layer; when it does not, the apply copies them all the same and its card shows it.
 */
function copyNote(p, rows) {
  const {model} = servingOf(p), live = mapLive(p), was = draftRanges(live), now = draftRanges(rows);
  const old = Object.fromEntries(live.map(([id], i) => [id, was[i]])), per = model.bytes && model.layers ? model.bytes / model.layers : 0;
  const copies = rows.map(([id], i) => {
    const pc = pcOf(p.pcs, id), r = now[i], o = old[id];
    if (id === p.self || !r) return null;
    const gets = layerSpan(r), need = mapLacks(pc, gets) ?? (mapBare(pc) ? gets : o ? gets.filter((l) => l < o[0] || l > o[1]) : []);
    const mbit = (linkBetween(p.links || [], p.self, id) || {}).mbit || [], slow = mbit.length && mbit.every(Number.isFinite) ? Math.min(...mbit) : 0;
    return need.length ? {pc, need, s: slow && per ? (need.length * per * 8) / (slow * 1e6) : null} : null;
  }).filter(Boolean);
  if (!copies.length) return "";
  const s = copies.every((c) => c.s != null) ? copies.reduce((sum, c) => sum + c.s, 0) : null;
  const time = s == null ? "" : s < 55 ? `, about ${Math.max(5, Math.round(s / 5) * 5)} s` : `, about ${Math.round(s / 60)} min`;
  const [one] = copies;
  return copies.length === 1 ? `First copies ${layersSaid(one.need)} to ${esc(one.pc.name)}${time}.`
    : `First copies layers to ${andList(copies.map((c) => esc(c.pc.name)))}${time}.`;
}

/** Returns the layers from first to last, both in, as a list. */
function layerSpan([first, last]) {
  return Array.from({length: last - first + 1}, (_, k) => first + k);
}

/** Returns the layers of a list that a PC does not hold on its drive, by GET pool's "holds", or null while that is not known. */
function mapLacks(pc, layers) {
  return Array.isArray(pc.holds) ? layers.filter((l) => !pc.holds.some(([a, b]) => l >= a && l <= b)) : null;
}

/** Returns layers in order as words: "layer 30", "layers 30 to 47", or "layers 28 and 31 to 33" with gaps. */
function layersSaid(layers) {
  const runs = [];
  for (const l of layers) {
    if (runs.length && runs.at(-1)[1] === l - 1) runs.at(-1)[1] = l;
    else runs.push([l, l]);
  }
  return `${layers.length > 1 ? "layers" : "layer"} ${andList(runs.map(([a, b]) => (a === b ? `${a}` : `${a} to ${b}`)))}`;
}

/**
 * Saves the draft as the layout that serves (POST pool/layout) and applies it (POST pool/apply),
 * unless a PC is over its room, layers are left to place, or an apply cannot start now. Once the apply started
 * the draft is gone and the apply's banner shows its progress; a refusal shows its line by the draft bar.
 */
async function applyDraft() {
  const p = poolState, why = mapBlock(p) || applyBusy();
  if (mapSending || !mapDraft) return;
  if (why) return mapSay(why);
  const line = await sendLayout(p, mapDraft.rows);
  if (!line) mapDraft = null;
  else if (mapDraft) mapDraft.confirm = false;
  if (poolShown === "map") drawMap(poolState);
  mapSay(line);
}

/**
 * Saves the layout rows as the one that serves (POST pool/layout) and applies it (POST pool/apply):
 * the line of a refusal, "" once the apply started.
 */
async function sendLayout(p, rows) {
  const {body, pool} = draftBodies(p, rows);
  mapSending = true;
  drawDraft(p);
  let line = await postLayout(body);
  if (!line) line = await sendApply(pool, mapSay);
  mapSending = false;
  return line;
}

/** Returns what "Use this PC" would cost or gain for a PC on standby, as one short figure, or "" until both estimates are in. */
function mapCost(p, id) {
  const [basis, ...rows] = draftAsk(p, mapPairs(p)), row = rows.find((r) => r.pcs.includes(id));
  const a = mapFigures.get(JSON.stringify(basis)), b = row && mapFigures.get(JSON.stringify(row)), mid = (e) => (e.prose_tok_s[0] + e.prose_tok_s[1]) / 2;
  if (!a?.ok || !b?.ok) return "";
  const d = Math.round((mid(b) / mid(a) - 1) * 100);
  return d < 0 ? `costs ${-d}%` : d > 0 ? `${d}% faster` : "same speed";
}

/**
 * Asks for the estimates the Map lacks, LAY_DELAY ms after the last change of a draft, else at once (LAY_RETRY after
 * the server was busy), all in one POST pool/estimate: the draft's and each standby PC's cost. Nothing is asked while
 * the layout cannot be changed, nor without a draft when no PC is on standby.
 */
function mapAskSoon(p) {
  clearTimeout(mapAskTimer);
  const all = mapEditable(p) ? draftAsk(p, mapPairs(p)) : [], rows = all.filter((r) => !mapFigures.has(JSON.stringify(r)));
  if (rows.length && (mapDraft || all.length > 1)) mapAskTimer = setTimeout(() => mapAsk(rows), Math.max(mapDraft ? LAY_DELAY : 0, mapAskAfter - Date.now()));
}

/**
 * Sends one POST pool/estimate for rows while the Map is shown, one call at a time, and keeps each answer by its row;
 * a failed call keeps its line as the rows' answer, except while the server is busy (409), when a draft's rows are
 * asked again later (the others with the next change). The editing never waits for it: the Map is drawn again with
 * the figures, and asks for what changed meanwhile, unless a drag is on.
 */
async function mapAsk(rows) {
  if (mapAsking || poolShown !== "map") return;
  mapAsking = true;
  let got = null, status = 0, line = WHAT_NO_ANSWER;
  try {
    const r = await fetch("pool/estimate", {method: "POST", headers: headers(true), body: JSON.stringify({rows}), signal: AbortSignal.timeout(60000)});
    const answer = await r.json().catch(() => ({}));
    status = r.status;
    if (r.ok && Array.isArray(answer.estimates) && answer.estimates.length === rows.length) got = answer.estimates;
    else line = whatIfError(r.status, answer);
  } catch (e) {
    console.error(e);
  }
  mapAsking = false;
  if (status === 409) mapAskAfter = Date.now() + LAY_RETRY;
  else rows.forEach((r, i) => mapFigures.set(JSON.stringify(r), got ? got[i] : {ok: false, line}));
  if (poolState && poolShown === "map" && !mapDragging && !mapBorderDrag && (status !== 409 || mapDraft)) drawMap(poolState);
}

/** Starts dragging a card along the chain or a PC from the shelf. */
function mapDragStart(e) {
  const from = e.target.closest?.("[data-drag]");
  if (!from) return;
  mapDragging = from.dataset.drag;
  e.dataTransfer.setData("text/plain", mapDragging);
  e.dataTransfer.effectAllowed = "move";
}

/** Ends a drag, wherever it ended. */
function mapDragEnd() {
  mapDragging = null;
  $("pool-map-chain").classList.remove("drop-on");
}

/** Lets a drag drop on the chain and marks the chain while one is over it. */
function mapDragOver(e) {
  if (!mapDragging) return;
  e.preventDefault();
  $("pool-map-chain").classList.add("drop-on");
}

/**
 * Drops a dragged PC where it lands in the chain: a PC from the shelf goes in by the half rule, a card moves with its
 * layers. Nothing goes before the main PC, and one line says why when that is tried.
 */
function mapDrop(e) {
  e.preventDefault();
  const [kind, id] = (mapDragging || "").split(":"), rows = mapPairs(poolState), from = rows.findIndex(([x]) => x === id);
  const cards = [...$("pool-map-chain").querySelectorAll(".pc[data-i]")], at = cards.length ? mapDropAt(cards, e.clientX, e.clientY) : rows.length;
  mapDragEnd();
  if (kind === "shelf") mapUse(id, Math.max(1, at));
  else if (from > 0 && at > 0) mapEdit(draftMove(rows, from, at > from ? at - 1 : at));
  if (id && (from === 0 || at === 0)) mapSay(MAP_HEAD);
}

/** Returns the place in the chain a drop at x, y lands on: before or after the nearest card, read along the path's direction. */
function mapDropAt(cards, x, y) {
  const mid = (c) => c.getBoundingClientRect(), dist = (c) => Math.hypot(x - mid(c).left - mid(c).width / 2, y - mid(c).top - mid(c).height / 2);
  const near = cards.reduce((a, c) => (dist(c) < dist(a) ? c : a)), r = mid(near), dir = near.dataset.dir;
  const after = dir === "d" ? y > r.top + r.height / 2 : dir === "l" ? x < r.left + r.width / 2 : x > r.left + r.width / 2;
  return Number(near.dataset.i) + (after ? 1 : 0);
}

/** Starts dragging a border of the layer strip. */
function mapBorderDown(e) {
  const edge = e.target.closest(".edge");
  if (!edge) return;
  e.preventDefault();
  edge.focus();
  mapBorderDrag = {i: Number(edge.dataset.edge), first: true};
}
addEventListener("pointermove", (e) => {
  if (!mapBorderDrag) return;
  const box = $("pool-map-strip").querySelector(".strip").getBoundingClientRect(), rows = mapPairs(poolState);
  const next = draftBorder(rows, mapBorderDrag.i, Math.round(((e.clientX - box.left) / box.width) * servingOf(poolState).model.layers));
  if (JSON.stringify(next) === JSON.stringify(rows)) return;
  mapEdit(next, mapBorderDrag.first);
  mapBorderDrag.first = false;
});
addEventListener("pointerup", () => {
  if (!mapBorderDrag) return;
  mapBorderDrag = null;
  mapTidy();
  drawMap(poolState);
});
