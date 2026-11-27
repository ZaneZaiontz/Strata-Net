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
