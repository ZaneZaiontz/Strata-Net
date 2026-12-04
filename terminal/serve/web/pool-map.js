// The Map page of the Pools tab: the serving pool on one page, from GET pool. It uses pool.js's helpers.

/** Draws the Map from one GET pool answer: the serving pool's name and its model. */
function drawMap(p) {
  const {pool, model} = servingOf(p);
  $("pool-map-head").innerHTML = `<h2 class="card-title" id="pool-map-title">${esc((pool && pool.name) || POOL_SERVING)}</h2>
    <span class="muted small" title="${modelText(model.name, model)}">${esc(model.name || "")}</span>`;
}
