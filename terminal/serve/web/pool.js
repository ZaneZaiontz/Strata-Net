// The Pool tab (read-only): the pool's PCs in layer order, this PC (the overseer and the head) and then each remote
// stage's worker, from the same "stages" of GET /metrics?workers=1 as the Workers card. No "stages" is a one-PC pool.
const POOL_COLORS = ["var(--st-accent)", "var(--st-info)", "var(--st-warn)", "var(--st-danger)"];
const HERE_STATE = {generating: ["st-badge--generating", "Generating"], reading: ["st-badge--reading", "Reading prompt"],
                    idle: ["", "Idle"], unloaded: ["", "Unloaded"]};
const poolColor = (i) => POOL_COLORS[i] || "var(--st-ink-muted)";
const POOL_MAX_LAYERS = 256;

// Each PC of the pool as a row: name, role, GPU and its memory in bytes, layers, state badge, and its link to the next PC.
function poolPCs(m) {
  const s = m.stages, ws = (s && s.workers) || [], hw = m.hardware || {}, st = m.hardware_static || {};
  const [cls, text] = HERE_STATE[(m.live || {}).state] || HERE_STATE.idle;
  const here = {name: "This PC", sub: "", role: s ? "overseer + head" : "overseer + every layer", gpu: st.gpu_name,
                used: hw.gpu_mem_used, total: hw.gpu_mem_total, layers: s ? s.local_layers : null, cls, text};
  const stages = ws.map((w) => {
    const g = w.gpu || {};
    const [c, t, tip] = WK_STATE[w.state] || WK_STATE.unknown;
    return {name: w.host || w.address, sub: [w.host ? w.address : "", w.version ? `v${w.version}` : ""].filter(Boolean).join(" · "),
            role: "stage", gpu: g.name, used: g.used_mib == null ? null : g.used_mib * 1048576,
            total: g.vram_mib ? g.vram_mib * 1048576 : null, layers: w.layers, cls: c, text: t, tip, error: w.error};
  });
  return [here, ...stages].map((pc, i) => ({...pc, link: ws[i] && ws[i].state === "connected" ? ws[i].round_trip_ms : null,
                                         kind: ws[i] ? ws[i].link_kind : null}));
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
  $("pool-sum").textContent = s ? `${pcs.length} PCs${total ? ` · ${total} layers` : ""}` : "This PC runs every layer";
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
    ? [["This PC", s.gap_ms, poolColor(0)], [ws.length > 1 ? "The other PCs" : "The other PC", w0.worker_ms, poolColor(1)],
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
      <td><span class="st-badge ${pc.cls}"${pc.tip ? ` title="${esc(pc.tip)}"` : ""}>${pc.text}</span>${pc.error ? `<span class="muted small wk-sub">${esc(pc.error.text || "")}</span>` : ""}</td>
      <td>${pc.link == null ? "–" : `${fmt(pc.link, 1)} ms round trip`}${pc.kind ? linkKind(pc.kind) : ""}</td></tr>`).join("");
  $("pool-note").textContent = s ? stageNotes(s, "workers' GPU and VRAM figures").filter(Boolean).join(" ") : "";
}

const MIB = 1048576;
const POOL_PAGES = ["overview", "pcs"];
const BADGES = {m: "Measured", e: "Estimated", n: "Needs test"};
const DRIVE_KINDS = {nvme: "NVMe", sata: "SATA SSD", usb: "USB drive", hdd: "Hard disk"};
const LINK_KINDS = {lan: "Direct, LAN", direct: "Direct, internet", relayed: "Relayed"};
const KIND_WORDS = {lan: "LAN", direct: "direct", relayed: "relayed"};
const PC_WHY = {never: "Never tested", age: "Older than 7 days", hardware: "Hardware, driver or engine changed since the test"};
let poolState = null, poolPage = "overview", poolAskedAt = 0, poolAsking = false, poolText;

/**
 * Asks for GET pool at most every 5 s while the Pools tab is open, one request at a time. The pages are drawn again
 * only when the answer changed, so focus and selection survive. A server without it leaves the tab as it was.
 */
async function loadPoolState() {
  if (poolAsking || Date.now() - poolAskedAt < 5000) return;
  poolAsking = true;
  poolAskedAt = Date.now();
  try {
    const r = await fetch("pool", {headers: headers()});
    const text = r.ok ? await r.text() : null;
    if (text !== poolText) {
      poolText = text;
      renderPoolState(text === null ? null : JSON.parse(text));
    }
  } catch (e) {
    poolText = null;
    renderPoolState(null);
  } finally {
    poolAsking = false;
  }
}

/** Shows one page of the Pools tab (the Overview while there is no pool data) and returns the tab's place for the address. */
function showPoolPage(page = poolPage) {
  poolPage = POOL_PAGES.includes(page) ? page : "overview";
  const shown = poolState ? poolPage : "overview";
  for (const name of POOL_PAGES) {
    $(`pool-btn-${name}`).setAttribute("aria-selected", String(name === shown));
    $(`pool-page-${name}`).hidden = name !== shown;
  }
  return poolPage === "overview" ? "pool" : `pool/${poolPage}`;
}

/** Draws the pages of the Pools tab from one GET pool answer, or only the Overview and a note when there is none. */
function renderPoolState(p) {
  poolState = p;
  $("pool-none").hidden = Boolean(p);
  $("pool-pages").hidden = !p;
  showPoolPage();
  if (!p) return;
  const models = p.models || [];
  $("pool-pcs").innerHTML = `<thead><tr><th>PC</th><th>GPU · VRAM</th><th>RAM</th><th>CPU</th><th>Drive · read rate</th>
    ${models.map((m) => `<th>${esc(m.name)}: in memory / from drive</th>`).join("")}<th>Speed alone, prose</th><th>Last tested</th><th></th></tr></thead>
    <tbody>${p.pcs.map((pc) => pcRowHtml(pc, models)).join("")}</tbody>`;
  $("pool-links").innerHTML = matrixHtml(p.pcs, p.links || []);
  $("pool-page-pcs").onclick = (e) => {
    const button = e.target.closest("[data-pc]");
    if (button) showPc(button.dataset.pc);
  };
}

/** Returns the badge that says how far a number can be trusted: measured, estimated or needs test. Any other key shows Needs test. */
function badgeHtml(key) {
  const k = Object.hasOwn(BADGES, key) ? key : "n";
  return `<span class="pool-trust ${k}">${BADGES[k]}</span>`;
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
  const kind = DRIVE_KINDS[d.kind] || esc(d.kind);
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

/** Returns how a PC would run one model alone: [in memory / from drive, prose speed], each with its badge. */
function soloHtml(pc, model) {
  const s = (pc.solo || []).find((x) => x.model === model.name);
  const none = badgeHtml("n");
  if (!s) return [none, none];
  const sizes = s.drive_mib == null ? `${gbText(s.memory_mib, 1)} / Unknown` : `${gb(s.memory_mib * MIB)} / ${gbText(s.drive_mib, 1)}`;
  return [s.memory_mib != null ? `${sizes} ${badgeHtml(s.state)}` : none,
          s.prose_tok_s != null ? `${fmt(s.prose_tok_s, 1)} tok/s ${badgeHtml(s.state)}` : none];
}

/** Returns one row of the PCs table. */
function pcRowHtml(pc, models) {
  const [first, ...more] = pc.gpus || [];
  const gpus = first ? gpuText(first) + more.map((g) => `<span class="wk-sub muted">+ ${gpuText(g)}</span>`).join("") : "Unknown";
  const solo = models.map((m) => soloHtml(pc, m));
  const speed = models.map((m, i) => `<span class="wk-sub">${esc(m.name)}: ${solo[i][1]}</span>`).join("") || badgeHtml("n");
  const tested = pc.state === "n" ? `${badgeHtml("n")}<span class="wk-sub muted small">${PC_WHY[pc.why] || ""}</span>`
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
  return [l.ping_ms != null ? `${fmt(l.ping_ms, 1)} ms` : "",
          l.mbit ? `${l.mbit.map((v) => fmt(v)).join(" / ")} Mbit/s` : ""].filter(Boolean).join(" · ");
}

/** Returns a link's kind and loss, such as "Direct, LAN · 0% loss". */
function linkKindText(l) {
  return [LINK_KINDS[l.kind] ? `${LINK_KINDS[l.kind]}${l.region ? ` via ${esc(l.region)}` : ""}` : "",
          l.loss != null ? `${+(l.loss * 100).toFixed(1)}% loss` : ""].filter(Boolean).join(" · ");
}

/** Returns the lines shown for a link: its speeds, its kind or how the kind changed, and when it was tested. */
function linkLines(l) {
  if (!l || l.why === "never") return [badgeHtml("n"), "Never tested"];
  const speed = linkSpeedText(l);
  const kind = l.why === "kind" && KIND_WORDS[l.kind] && KIND_WORDS[l.kind_now]
    ? `Was ${KIND_WORDS[l.kind]}, now ${KIND_WORDS[l.kind_now]}` : linkKindText(l);
  return [speed ? `<span class="pool-cell-main${l.state === "n" ? " muted" : ""}">${speed}</span>` : "", kind,
          `${esc(clock(l.tested_at))} ${badgeHtml(l.state)}`.trim()].filter(Boolean);
}

/** Returns one cell of the links matrix: the result from the row's PC to the column's PC, or that it needs a test. */
function linkCellHtml(l) {
  const cls = !l || l.why === "never" ? "pool-todo" : l.state === "n" ? "pool-stale" : "";
  return `<td${cls ? ` class="${cls}"` : ""}>${linkLines(l).join("<br>")}</td>`;
}

/** Returns the matrix of links between every two PCs: the upper half holds the results, the lower half points to them. */
function matrixHtml(pcs, links) {
  const head = `<thead><tr><th></th>${pcs.map((pc) => `<th>${esc(pc.name)}</th>`).join("")}</tr></thead>`;
  const rows = pcs.map((pc, i) => `<tr><th>${esc(pc.name)}</th>${pcs.map((other, j) =>
    i === j ? `<td class="pool-self"></td>`
      : i > j ? `<td class="pool-mirror">Same as ${esc(other.name)} to ${esc(pc.name)}</td>`
        : linkCellHtml(linkBetween(links, pc.id, other.id))).join("")}</tr>`).join("");
  return `${head}<tbody>${rows}</tbody>`;
}

/** Returns where a PC sits: head or stage of a pool and its layers, from the pool's cuts and its model's layer count. */
function placeText(p, id) {
  const pool = (p.pools || []).find((x) => x.pcs.includes(id));
  if (!pool) return "On standby";
  const i = pool.pcs.indexOf(id);
  const model = (p.models || []).find((m) => m.name === pool.model);
  const bounds = [0, ...(pool.cuts || []), model ? model.layers : NaN].map(Number);
  const layers = Number.isInteger(bounds[i]) && Number.isInteger(bounds[i + 1]) ? ` · layers ${bounds[i]}–${bounds[i + 1] - 1}` : "";
  return `${i ? "Stage" : "Head"} of ${esc(pool.name)}${layers}`;
}

/** Opens the details panel of one PC: its hardware, its drive, how it would run each model alone, and its links. */
function showPc(id) {
  const p = poolState;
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
    <div class="pool-panel__part"><b>Hardware</b><dl class="pool-specs">${specsHtml(pc)}</dl></div>
    <div class="pool-panel__part"><b>Storage</b><dl class="pool-specs">${storage}</dl>
      <p class="muted small">A pool does not use the drive. It counts only when this PC runs a model alone and the model does not fit in its memory, which is usually slower.</p></div>
    <div class="pool-panel__part"><b>This PC alone</b>
      <table class="st-table"><thead><tr><th>Model</th><th>In memory / from drive</th><th>Prose</th></tr></thead><tbody>${solo}</tbody></table></div>
    <div class="pool-panel__part"><b>Links to the other PCs</b><table class="st-table"><tbody>${links}</tbody></table></div></div>`;
  panel.onclick = (e) => {
    if (e.target === panel) panel.close();
  };
  panel.showModal();
}
