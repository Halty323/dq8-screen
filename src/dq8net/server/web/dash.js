"use strict";
const $ = (id) => document.getElementById(id);
const esc = (s) =>
  String(s == null ? "" : s).replace(
    /[<>&"]/g,
    (c) => ({ "<": "&lt;", ">": "&gt;", "&": "&amp;", '"': "&quot;" }[c])
  );

function duration(s) {
  s = Math.round(s || 0);
  if (s < 60) return s + "s";
  if (s < 3600) return Math.floor(s / 60) + "m";
  if (s < 86400) return Math.floor(s / 3600) + "h " + Math.floor((s % 3600) / 60) + "m";
  return Math.floor(s / 86400) + "d " + Math.floor((s % 86400) / 3600) + "h";
}
const num = (n) => (n == null ? "—" : Number(n).toLocaleString());
const get = (p) => fetch(p).then((r) => r.json());

function stats(s) {
  const u = s.units || {};
  const cards = [
    [num(u.done), "work units completed"],
    [num(u.ready - (u.awaiting_replica || 0) + u.leased),
      "units waiting or out"],
    [duration(s.compute_seconds), "volunteer compute"],
    [
      `${(s.workers || {}).active_10min}/${(s.workers || {}).registered}`,
      "volunteers active now",
    ],
  ];
  $("stats").innerHTML = cards
    .map((c) => `<div class="stat"><div class="k">${c[0]}</div>
      <div class="l">${c[1]}</div></div>`)
    .join("");
}

// A coverage histogram, drawn from the results the server has published.
// Bins are fixed so the shape is comparable between refreshes, and the
// pre-registered coverage threshold is marked, because the only thing worth
// looking at is how far the distribution is from it.
function histogram(results, threshold) {
  const vals = results
    .map((r) => r.result && r.result.max_coverage_A2)
    .filter((v) => typeof v === "number");
  if (!vals.length) return "";
  // The pass threshold is itself a bin edge, so no bar straddles the line
  // between passing and not.
  const edges = [0, 100, 200, 300, 400, 500, 600, 700, 800];
  if (threshold != null && threshold > 800) edges.push(threshold);
  edges.push(1000, 1e9);
  const bins = new Array(edges.length - 1).fill(0);
  vals.forEach((v) => {
    for (let i = 0; i < bins.length; i++)
      if (v >= edges[i] && v < edges[i + 1]) {
        bins[i]++;
        break;
      }
  });
  const max = Math.max(...bins);
  const rows = bins
    .map((n, i) => {
      const hi = edges[i + 1] >= 1e9 ? "+" : "–" + edges[i + 1];
      const over = threshold != null && edges[i] >= threshold;
      return `<div class="histRow">
        <span class="lab">${edges[i]}${hi} Å²${over ? " ✓" : ""}</span>
        <span class="track"><span style="width:${
          max ? (100 * n) / max : 0
        }%${over ? ";background:#4cc9a7" : ""}"></span></span>
        <span class="n">${n}</span></div>`;
    })
    .join("");
  return `<div class="hist"><h2>Best coverage per unit (${vals.length} units)</h2>
    ${rows}<p class="prose dim" style="margin-top:8px">
    A unit passes only at ${threshold ?? "—"} Å² or more <em>and</em> specificity
    at or above the registered floor. Coverage alone is not a result: the
    project has twice been fooled by a score that rewarded size.</p></div>`;
}

function campaignCard(c, results) {
  const d = c.definition || {};
  const th = d.thresholds || {};
  const u = c.units || {};
  const pct = Math.round(100 * (c.progress || 0));
  const passing = results.reduce(
    (a, r) => a + ((r.result && r.result.passing) || 0),
    0
  );
  const scored = results.reduce(
    (a, r) => a + ((r.result && r.result.n_items) || 0),
    0
  );
  return `<div class="camp">
    <div class="campHead">
      <div>
        <div class="campName">${esc(c.campaign_id)}</div>
        <span class="pill ${c.state}">${c.state}</span>
        <span class="pill">${esc(c.kind)}</span>
      </div>
      <div class="num" style="font:13px var(--mono);color:var(--dim)">
        ${u.done} / ${u.total} units · ${pct}%</div>
    </div>
    <p class="campQ">${esc(c.question)}</p>
    <div class="bar"><span style="width:${pct}%"></span></div>
    ${u.awaiting_replica
      ? `<p class="prose dim" style="margin-top:10px">${u.awaiting_replica}
         unit(s) have one answer and are held for a second, different
         volunteer: nobody is allowed to check their own work. On a network
         with one machine these wait indefinitely, and the operator can accept
         them as they are with <code>dq8net-admin waive-replication</code>,
         which records that they carry one answer rather than two.</p>`
      : ""}
    <div class="campStats">
      <div><span>candidates scored</span><b>${num(scored)}</b></div>
      <div><span>passing all criteria</span><b>${num(passing)}</b></div>
      <div><span>units out now</span><b>${num(u.leased)}</b></div>
      <div><span>unresolved</span><b>${num(u.failed)}</b></div>
      <div><span>awaiting a 2nd volunteer</span><b>${num(
        u.awaiting_replica || 0)}</b></div>
      <div><span>mean unit</span><b>${c.mean_unit_seconds}s</b></div>
      <div><span>compute</span><b>${duration(c.compute_seconds)}</b></div>
    </div>
    <div class="thresholds">
      Registered pass criteria: coverage ≥ <b>${th.coverage_A2 ?? "—"} Å²</b>,
      specificity ≥ <b>${th.specificity ?? "—"}</b>, clashes ≤
      <b>${th.max_clashes ?? "—"}</b>. Definition hash
      <span style="font:12px var(--mono)">${esc(
        (c.definition_sha256 || "").slice(0, 16)
      )}…</span>
      ${d.expectation ? `<p class="prose dim" style="margin-top:10px">
        <strong style="color:var(--warn)">Registered expectation.</strong>
        ${esc(d.expectation)}</p>` : ""}
    </div>
    ${histogram(results, th.coverage_A2)}
  </div>`;
}

async function refresh() {
  try {
    const s = await get("/api/v1/stats");
    stats(s);
    const { campaigns } = await get("/api/v1/campaigns");
    const cards = [];
    for (const c of campaigns) {
      let results = [];
      try {
        results = (await get(
          `/api/v1/campaigns/${encodeURIComponent(c.campaign_id)}/results?limit=500`
        )).results;
      } catch (e) {
        /* a campaign with no results yet is normal */
      }
      cards.push(campaignCard(c, results));
    }
    $("campaigns").innerHTML =
      cards.join("") || '<div class="card dim">No campaigns registered yet.</div>';

    const { workers } = await get("/api/v1/leaderboard?limit=15");
    $("board").tBodies[0].innerHTML =
      workers
        .map(
          (b, i) => `<tr><td>${i + 1}. ${esc(b.name)}
        <br><span class="dim" style="font-size:12px">${esc(b.platform)}</span></td>
        <td class="num">${num(Math.round(b.credit))}
        <br><span class="dim">${b.units_done} units</span></td>
        <td class="num">${duration(b.seconds_donated)}
        <br><span class="dim">${b.spikes_passed} controls passed</span></td></tr>`
        )
        .join("") || '<tr><td class="dim">No contributors yet.</td></tr>';

    const { events } = await get("/api/v1/events?limit=40");
    $("events").innerHTML = events
      .map(
        (e) =>
          `<div>${new Date(e.at * 1000).toTimeString().slice(0, 8)}  ${esc(
            e.kind
          )} ${esc(JSON.stringify(e.detail))}</div>`
      )
      .join("");
    $("clock").textContent = "updated " + new Date().toTimeString().slice(0, 8);
  } catch (e) {
    $("clock").textContent = "server unreachable: " + (e.message || e);
  }
}

$("origin").textContent = location.origin;
refresh();
setInterval(refresh, 5000);
