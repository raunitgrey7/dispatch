/* dispatch dashboard: plain JS, no build step.
   Talks to the FastAPI service; the API key (if the server needs one) is read
   from the URL fragment, e.g. /#key=secret, and sent as X-API-Key. */
(function () {
  "use strict";

  const SERIES = ["--s1", "--s2", "--s3", "--s4", "--s5", "--s6", "--s7", "--s8"];
  const state = { scenarios: [], policies: [], replay: null, time: 0, playing: false, lastFrame: 0 };
  const $ = (id) => document.getElementById(id);

  function apiKey() {
    const m = /key=([^&]+)/.exec(location.hash);
    return m ? decodeURIComponent(m[1]) : null;
  }

  async function api(path, body) {
    const headers = { "Content-Type": "application/json" };
    const key = apiKey();
    if (key) headers["X-API-Key"] = key;
    const res = await fetch(path, { method: body ? "POST" : "GET", headers, body: body ? JSON.stringify(body) : undefined });
    if (!res.ok) {
      let detail = res.statusText;
      try { detail = (await res.json()).detail || detail; } catch (e) { /* plain text */ }
      throw new Error(`${res.status}: ${JSON.stringify(detail)}`);
    }
    return res.json();
  }

  function cssVar(name) {
    return getComputedStyle(document.documentElement).getPropertyValue(name).trim();
  }

  function seriesColour(i) {
    return cssVar(SERIES[i % SERIES.length]);
  }

  function clock(minutes) {
    const total = Math.round(8 * 60 + minutes);
    const h = Math.floor(total / 60), m = total % 60;
    return `${String(h).padStart(2, "0")}:${String(m).padStart(2, "0")}`;
  }

  function fmt(value, digits) {
    return Number(value).toFixed(digits === undefined ? 1 : digits);
  }

  function fillSelect(select, items, labelFn) {
    select.innerHTML = "";
    for (const item of items) {
      const opt = document.createElement("option");
      opt.value = item.name;
      opt.textContent = labelFn ? labelFn(item) : item.name;
      if (item.available === false) opt.disabled = true;
      select.appendChild(opt);
    }
  }

  function setBusy(button, busy) {
    button.disabled = busy;
    button.dataset.label = button.dataset.label || button.textContent;
    button.textContent = busy ? "Running" : button.dataset.label;
  }

  /* ---------------------------------------------------------------- bootstrap */
  async function init() {
    try {
      const [health, scenarios, policies] = await Promise.all([api("/health"), api("/api/scenarios"), api("/api/policies")]);
      state.scenarios = scenarios;
      state.policies = policies;
      $("status").textContent = `version ${health.version}; policies: ${health.policies.join(", ")}` +
        (health.auth_required ? "; API key required (add #key=... to the URL)" : "");
      for (const id of ["run-scenario", "cmp-scenario"]) fillSelect($(id), scenarios);
      for (const id of ["run-policy", "cmp-a", "cmp-b", "wi-policy"]) fillSelect($(id), policies, (p) => p.available ? p.name : `${p.name} (unavailable)`);
      const firstAvailable = policies.filter((p) => p.available).map((p) => p.name);
      if (firstAvailable.includes("greedy")) { $("cmp-b").value = "greedy"; }
      if (firstAvailable.includes("local_search")) { $("cmp-a").value = "local_search"; $("run-policy").value = "local_search"; }
      updateHint();
    } catch (err) {
      $("status").textContent = `could not reach the API: ${err.message}`;
    }
  }

  function updateHint() {
    const s = state.scenarios.find((x) => x.name === $("run-scenario").value);
    if (s) $("scenario-hint").textContent = `${s.description} ${s.n_vehicles} vehicles of capacity ${s.capacity}, ${s.depots} depot(s), about ${s.expected_orders} orders, ${s.speed_kmh} km/h.`;
  }

  /* ---------------------------------------------------------------- run episode */
  function overrides() {
    const o = {};
    if ($("ov-orders").value) o.expected_orders = Number($("ov-orders").value);
    if ($("ov-vehicles").value) o.n_vehicles = Number($("ov-vehicles").value);
    return Object.keys(o).length ? o : null;
  }

  async function runEpisode(ev) {
    ev.preventDefault();
    setBusy($("run-button"), true);
    try {
      const body = { scenario: $("run-scenario").value, policy: $("run-policy").value, seed: Number($("run-seed").value) };
      const ov = overrides();
      if (ov) body.overrides = ov;
      const result = await api("/api/episodes", body);
      showMetrics(result);
      const replay = await api(`/api/episodes/${result.episode_id}/replay`);
      loadReplay(replay);
    } catch (err) {
      alert(err.message);
    } finally {
      setBusy($("run-button"), false);
    }
  }

  function showMetrics(r) {
    const m = r.metrics;
    const tiles = [
      ["on-time rate", `${fmt(100 * m.on_time_rate)}%`],
      ["late minutes", fmt(m.late_minutes_total)],
      ["distance km", fmt(m.distance_km)],
      ["utilisation", `${fmt(100 * m.vehicle_utilisation)}%`],
      ["cost", fmt(m.cost)],
      ["orders", `${m.n_delivered}/${m.n_orders}`],
      ["ms per decision", fmt(r.decision_ms_mean, 2)],
      ["overtime min", fmt(m.overtime_minutes)],
    ];
    const box = $("metric-tiles");
    box.hidden = false;
    box.innerHTML = tiles.map(([k, v]) => `<div class="tile"><div class="v">${v}</div><div class="k">${k}</div></div>`).join("");
  }

  /* ---------------------------------------------------------------- replay */
  function loadReplay(replay) {
    state.replay = replay;
    state.time = 0;
    state.playing = false;
    $("play-button").textContent = "Play";
    $("replay-card").hidden = false;
    const slider = $("time-slider");
    slider.max = Math.ceil(replay.end_time);
    slider.value = 0;
    $("legend").innerHTML = replay.vehicles.map((v) => `<span style="--c:${seriesColour(v.id)}">vehicle ${v.id} (${fmt(v.distance_km)} km)</span>`).join("") +
      `<span style="--c:${cssVar("--good")}">delivered on time</span><span style="--c:${cssVar("--critical")}">delivered late</span><span style="--c:${cssVar("--text-2")}">waiting</span>`;
    renderEvents(replay);
    draw();
  }

  function vehiclePosition(v, t, depots) {
    let x = depots[v.home][0], y = depots[v.home][1];
    for (const leg of v.legs) {
      const [t0, x0, y0, t1, x1, y1] = leg;
      if (t < t0) break;
      if (t >= t1) { x = x1; y = y1; continue; }
      const f = (t - t0) / Math.max(t1 - t0, 1e-9);
      return [x0 + f * (x1 - x0), y0 + f * (y1 - y0)];
    }
    return [x, y];
  }

  function draw() {
    const replay = state.replay;
    if (!replay) return;
    const canvas = $("map");
    const ctx = canvas.getContext("2d");
    const W = canvas.width, pad = 24, scale = (W - 2 * pad) / replay.area_km;
    const px = (x) => pad + x * scale, py = (y) => W - pad - y * scale;
    const t = state.time;
    ctx.clearRect(0, 0, W, W);
    ctx.fillStyle = cssVar("--surface");
    ctx.fillRect(0, 0, W, W);
    ctx.strokeStyle = cssVar("--border");
    ctx.lineWidth = 1;
    for (let k = 0; k <= replay.area_km; k += 1) {
      ctx.beginPath(); ctx.moveTo(px(k), py(0)); ctx.lineTo(px(k), py(replay.area_km)); ctx.stroke();
      ctx.beginPath(); ctx.moveTo(px(0), py(k)); ctx.lineTo(px(replay.area_km), py(k)); ctx.stroke();
    }
    for (const o of replay.orders) {
      if (o.arrival > t) continue;
      const delivered = o.delivered_at !== null && o.delivered_at <= t;
      ctx.beginPath();
      ctx.arc(px(o.x), py(o.y), delivered ? 4 : 5, 0, Math.PI * 2);
      if (delivered) {
        ctx.fillStyle = o.late_minutes > 0 ? cssVar("--critical") : cssVar("--good");
        ctx.fill();
      } else {
        ctx.strokeStyle = o.due < t ? cssVar("--critical") : cssVar("--text-2");
        ctx.lineWidth = 1.5;
        ctx.stroke();
      }
    }
    replay.depots.forEach((d, i) => {
      ctx.fillStyle = cssVar("--text");
      ctx.fillRect(px(d[0]) - 7, py(d[1]) - 7, 14, 14);
      ctx.fillStyle = cssVar("--surface");
      ctx.font = "bold 10px system-ui";
      ctx.textAlign = "center"; ctx.textBaseline = "middle";
      ctx.fillText(String(i), px(d[0]), py(d[1]));
    });
    for (const v of replay.vehicles) {
      const [x, y] = vehiclePosition(v, t, replay.depots);
      ctx.beginPath();
      ctx.arc(px(x), py(y), 9, 0, Math.PI * 2);
      ctx.fillStyle = seriesColour(v.id);
      ctx.fill();
      ctx.lineWidth = 2; ctx.strokeStyle = cssVar("--surface"); ctx.stroke();
      ctx.fillStyle = "#fff";
      ctx.font = "bold 10px system-ui";
      ctx.textAlign = "center"; ctx.textBaseline = "middle";
      ctx.fillText(String(v.id), px(x), py(y));
    }
    ctx.fillStyle = cssVar("--text-2");
    ctx.font = "12px system-ui";
    ctx.textAlign = "left"; ctx.textBaseline = "top";
    const arrived = replay.orders.filter((o) => o.arrival <= t).length;
    const delivered = replay.orders.filter((o) => o.delivered_at !== null && o.delivered_at <= t).length;
    ctx.fillText(`${clock(t)}  orders ${arrived}  delivered ${delivered}  (${replay.scenario}, seed ${replay.seed})`, pad, 6);
    $("clock").textContent = clock(t);
  }

  function renderEvents(replay) {
    const rows = replay.orders.map((o) => `<tr><td>${o.id}</td><td>${clock(o.arrival)}</td><td>${clock(o.due)}</td><td>${o.vehicle === null ? "" : o.vehicle}</td>` +
      `<td>${o.picked_at === null ? "" : clock(o.picked_at)}</td><td>${o.delivered_at === null ? "" : clock(o.delivered_at)}</td>` +
      `<td class="${o.late_minutes > 0 ? "bad" : "good"}">${fmt(o.late_minutes)}</td></tr>`);
    $("event-table").innerHTML = "<thead><tr><th>order</th><th>ordered</th><th>due</th><th>vehicle</th><th>picked</th><th>delivered</th><th>late min</th></tr></thead><tbody>" + rows.join("") + "</tbody>";
  }

  function tick(now) {
    if (!state.playing || !state.replay) return;
    const dt = (now - state.lastFrame) / 1000;
    state.lastFrame = now;
    state.time = Math.min(state.time + dt * Number($("speed").value) / 60, state.replay.end_time);
    $("time-slider").value = state.time;
    draw();
    if (state.time >= state.replay.end_time) { state.playing = false; $("play-button").textContent = "Play"; return; }
    requestAnimationFrame(tick);
  }

  function togglePlay() {
    if (!state.replay) return;
    state.playing = !state.playing;
    $("play-button").textContent = state.playing ? "Pause" : "Play";
    if (state.playing) {
      if (state.time >= state.replay.end_time) state.time = 0;
      state.lastFrame = performance.now();
      requestAnimationFrame(tick);
    }
  }

  /* ---------------------------------------------------------------- compare */
  const METRIC_LABELS = {
    cost: ["cost (km + late min)", -1],
    on_time_rate: ["on-time rate", 1],
    late_minutes_total: ["late minutes", -1],
    distance_km: ["distance km", -1],
    vehicle_utilisation: ["utilisation", 0],
  };

  async function compare(ev) {
    ev.preventDefault();
    setBusy($("compare-button"), true);
    try {
      const body = { scenario: $("cmp-scenario").value, policy_a: $("cmp-a").value, policy_b: $("cmp-b").value, seeds: Number($("cmp-seeds").value) };
      const out = await api("/api/compare", body);
      renderIntervals(out);
      renderCompareTable(out);
    } catch (err) {
      alert(err.message);
    } finally {
      setBusy($("compare-button"), false);
    }
  }

  function intervalSvg(p, betterSign) {
    const span = Math.max(Math.abs(p.ci_low), Math.abs(p.ci_high), Math.abs(p.mean_diff), 1e-9) * 1.25;
    const x = (v) => 150 + (v / span) * 140;
    const sig = p.ci_low > 0 || p.ci_high < 0;
    const better = betterSign === 0 ? null : Math.sign(p.mean_diff) === betterSign;
    const colour = sig ? (better ? cssVar("--good") : cssVar("--critical")) : cssVar("--text-2");
    return `<svg viewBox="0 0 300 64" role="img" aria-label="mean difference ${fmt(p.mean_diff, 3)} with interval ${fmt(p.ci_low, 3)} to ${fmt(p.ci_high, 3)}">` +
      `<line x1="150" y1="8" x2="150" y2="48" stroke="${cssVar("--border")}" stroke-width="1"/>` +
      `<line x1="${x(p.ci_low)}" y1="28" x2="${x(p.ci_high)}" y2="28" stroke="${colour}" stroke-width="2"/>` +
      `<line x1="${x(p.ci_low)}" y1="20" x2="${x(p.ci_low)}" y2="36" stroke="${colour}" stroke-width="2"/>` +
      `<line x1="${x(p.ci_high)}" y1="20" x2="${x(p.ci_high)}" y2="36" stroke="${colour}" stroke-width="2"/>` +
      `<circle cx="${x(p.mean_diff)}" cy="28" r="5" fill="${colour}"/>` +
      `<text x="150" y="60" text-anchor="middle" font-size="10" fill="${cssVar("--text-2")}">0</text></svg>`;
  }

  function renderIntervals(out) {
    const box = $("compare-plots");
    box.innerHTML = Object.entries(out.paired).map(([metric, p]) => {
      const [label, sign] = METRIC_LABELS[metric] || [metric, 0];
      const digits = metric === "on_time_rate" || metric === "vehicle_utilisation" ? 3 : 1;
      return `<div class="interval"><h3>${label}: ${out.policy_a} minus ${out.policy_b}</h3>${intervalSvg(p, sign)}` +
        `<div class="num mono">${fmt(p.mean_diff, digits)} [${fmt(p.ci_low, digits)}, ${fmt(p.ci_high, digits)}], p=${fmt(p.p_value, 3)}, A better in ${Math.round(100 * (sign >= 0 ? 1 - p.win_rate : p.win_rate))}% of ${p.n} episodes</div></div>`;
    }).join("");
  }

  function renderCompareTable(out) {
    const a = out.per_seed[out.policy_a], b = out.per_seed[out.policy_b];
    const head = `<thead><tr><th>seed</th><th>${out.policy_a} cost</th><th>${out.policy_b} cost</th><th>diff</th><th>${out.policy_a} on-time</th><th>${out.policy_b} on-time</th></tr></thead>`;
    const rows = a.map((ra, i) => {
      const rb = b[i];
      return `<tr><td>${ra.seed}</td><td>${fmt(ra.cost)}</td><td>${fmt(rb.cost)}</td><td class="${ra.cost < rb.cost ? "good" : "bad"}">${fmt(ra.cost - rb.cost)}</td><td>${fmt(100 * ra.on_time_rate)}%</td><td>${fmt(100 * rb.on_time_rate)}%</td></tr>`;
    });
    $("compare-table").innerHTML = head + "<tbody>" + rows.join("") + "</tbody>";
    $("compare-table-wrap").hidden = false;
  }

  /* ---------------------------------------------------------------- what-if */
  async function whatIf(ev) {
    ev.preventDefault();
    setBusy($("whatif-button"), true);
    try {
      const body = { policy: $("wi-policy").value, scenarios: state.scenarios.map((s) => s.name), seeds: Number($("wi-seeds").value) };
      const out = await api("/api/whatif", body);
      const head = "<thead><tr><th>scenario</th><th>on-time</th><th>late min</th><th>distance km</th><th>utilisation</th><th>cost</th></tr></thead>";
      const rows = Object.entries(out.scenarios).map(([name, m]) =>
        `<tr><td>${name}</td><td>${fmt(100 * m.on_time_rate)}%</td><td>${fmt(m.late_minutes_total)}</td><td>${fmt(m.distance_km)}</td><td>${fmt(100 * m.vehicle_utilisation)}%</td><td>${fmt(m.cost)}</td></tr>`);
      $("whatif-table").innerHTML = head + "<tbody>" + rows.join("") + "</tbody>";
    } catch (err) {
      alert(err.message);
    } finally {
      setBusy($("whatif-button"), false);
    }
  }

  /* ---------------------------------------------------------------- wiring */
  document.addEventListener("DOMContentLoaded", () => {
    init();
    $("run-form").addEventListener("submit", runEpisode);
    $("run-scenario").addEventListener("change", updateHint);
    $("compare-form").addEventListener("submit", compare);
    $("whatif-form").addEventListener("submit", whatIf);
    $("play-button").addEventListener("click", togglePlay);
    $("time-slider").addEventListener("input", (e) => { state.time = Number(e.target.value); draw(); });
    window.matchMedia("(prefers-color-scheme: dark)").addEventListener("change", draw);
  });
})();
