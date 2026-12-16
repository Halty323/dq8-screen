"use strict";
const T = window.PANEL_TOKEN;
const $ = (id) => document.getElementById(id);

// One control request at a time. A click that takes a few seconds used to
// invite more clicks, and every one of those left a request in flight that
// broke when the tab was closed.
let busy = false;
function post(path, body) {
  if (busy) return Promise.resolve({ busy: true });
  busy = true;
  setButtons(false);
  return fetch(path + "?t=" + encodeURIComponent(T), {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body || {}),
  })
    .then((r) => r.json())
    .catch((e) => ({ error: String(e.message || e) }))
    .finally(() => {
      busy = false;
      setButtons(true);
    });
}
function setButtons(on) {
  for (const id of ["primary", "stop", "threads"]) $(id).disabled = !on;
}

function duration(s) {
  s = Math.round(s || 0);
  if (s < 60) return s + "s";
  if (s < 3600) return Math.floor(s / 60) + "m " + (s % 60) + "s";
  const h = Math.floor(s / 3600);
  return h + "h " + Math.floor((s % 3600) / 60) + "m";
}
function bytes(n) {
  if (!n) return "0 B";
  const u = ["B", "kB", "MB", "GB"];
  const i = Math.min(Math.floor(Math.log(n) / Math.log(1024)), 3);
  return (n / Math.pow(1024, i)).toFixed(i ? 1 : 0) + " " + u[i];
}
function ago(t) {
  const s = Date.now() / 1000 - t;
  return s < 60 ? Math.round(s) + "s ago" : duration(s) + " ago";
}
function text(el, s) {
  if (el.textContent !== s) el.textContent = s;
}

let latest = null;

function render(data) {
  latest = data;
  const w = data.worker,
    n = data.network || {};
  const conn = w.connection || {};

  // --- status line -------------------------------------------------------
  const unreachable = conn.state === "unreachable";
  let state, detail;
  if (unreachable) {
    state = "Cannot reach the server";
    detail = conn.detail || "";
  } else if (w.stopping) {
    state = "Stopping";
    detail = "Finishing the candidate in hand; the unit goes back to the queue.";
  } else if (!w.running) {
    state = "Stopped";
    detail = "This machine is not donating compute.";
  } else if (w.paused) {
    state = "Paused";
    detail = "Finishing the unit in hand, then idle.";
  } else if (w.active.length) {
    state = "Donating";
    detail = "Scoring candidates against the DQ8 surface.";
  } else {
    state = "Waiting for work";
    detail = conn.detail || "Connected; the queue is empty right now.";
  }
  text($("state"), state);
  text($("statedetail"), detail);
  $("dot").className =
    "dot " + (unreachable ? "bad" : w.running && !w.paused ? "on" : "");
  text(
    $("server"),
    (conn.server || "") + (w.identity.worker_id ? "  ·  " + w.identity.worker_id : "")
  );

  const primary = $("primary");
  if (busy) {
    // leave the labels alone while a control request is in flight
  } else if (!w.running) {
    primary.textContent = "Start donating";
    primary.onclick = () => post("/api/start").then(tick);
  } else if (w.paused) {
    primary.textContent = "Resume";
    primary.onclick = () => post("/api/resume").then(tick);
  } else {
    primary.textContent = "Pause";
    primary.onclick = () => post("/api/pause").then(tick);
  }
  $("stop").onclick = () => post("/api/stop").then(tick);
  if (document.activeElement !== $("threads") && !busy)
    $("threads").value = w.machine.threads;

  // --- totals ------------------------------------------------------------
  text($("t_units"), w.totals.units);
  text($("t_items"), w.totals.items.toLocaleString());
  text($("t_seconds"), duration(w.totals.seconds));
  text($("t_credit"), Math.round(w.totals.credit).toLocaleString());

  // --- current units -----------------------------------------------------
  const active = $("active");
  if (!w.active.length) {
    active.innerHTML =
      '<p class="prose dim">Nothing in hand. Units arrive automatically.</p>';
  } else {
    active.innerHTML = w.active
      .map((a) => {
        const pct = a.items_total
          ? Math.round((100 * a.items_done) / a.items_total)
          : 0;
        const best =
          a.best_coverage == null ? "—" : a.best_coverage + " Å²";
        return `<div class="unit">
        <div class="unitHead">
          <span>unit ${a.unit_id} <span class="dim">${esc(a.label)}</span></span>
          <span class="mono">${a.items_done}/${a.items_total} · best ${best} · ${duration(
          Date.now() / 1000 - a.started_at
        )}</span>
        </div>
        <div class="bar"><span style="width:${pct}%"></span></div>
      </div>`;
      })
      .join("");
  }

  // --- the campaign question --------------------------------------------
  const camps = n.campaigns_detail || [];
  const mine = w.active.length
    ? camps.find((c) => c.campaign_id === w.active[0].campaign_id)
    : null;
  const shown = mine || camps.find((c) => c.units.ready > 0) || camps[0];
  text(
    $("question"),
    shown ? shown.question : "Waiting for the server to describe its campaigns."
  );

  // --- history -----------------------------------------------------------
  $("history").tBodies[0].innerHTML = w.history.length
    ? w.history
        .slice(0, 8)
        .map(
          (h) => `<tr>
        <td>unit ${h.unit_id}${
            h.spike
              ? ' <span class="pill spike">control ' + h.spike + "</span>"
              : ""
          }<br><span class="dim">${esc(h.label)}</span></td>
        <td class="num">${h.items}<br><span class="dim">scored</span></td>
        <td class="num">${h.max_coverage_A2 ?? "—"}<br><span class="dim">best Å²</span></td>
        <td class="num">${h.seconds}s<br><span class="dim">${ago(
            h.finished_at
          )}</span></td></tr>`
        )
        .join("")
    : '<tr><td class="dim">No units finished yet.</td></tr>';

  // --- network -----------------------------------------------------------
  const net = $("network");
  if (n.error) {
    net.innerHTML = `<p class="prose dim">Network figures unavailable: ${esc(
      n.error
    )}</p>`;
  } else {
    const u = n.units || {};
    const done = u.total ? Math.round((100 * u.done) / u.total) : 0;
    net.innerHTML = `
      <div class="unitHead"><span>queue</span><span class="mono">${
        u.done
      } of ${u.total} units done</span></div>
      <div class="bar"><span style="width:${done}%"></span></div>
      <table><tbody>
        <tr><td>volunteers active</td><td class="num">${
          (n.workers || {}).active_10min
        } of ${(n.workers || {}).registered}</td></tr>
        <tr><td>compute contributed</td><td class="num">${duration(
          n.compute_seconds
        )}</td></tr>
        <tr><td>units waiting</td><td class="num">${u.ready}</td></tr>
      </tbody></table>`;
  }
  $("board").tBodies[0].innerHTML = (n.leaderboard || [])
    .map(
      (b, i) =>
        `<tr><td>${i + 1}. ${esc(b.name)}<br><span class="dim">${esc(
          b.platform
        )}</span></td><td class="num">${Math.round(
          b.credit
        ).toLocaleString()}<br><span class="dim">${b.units_done} units</span></td></tr>`
    )
    .join("") || '<tr><td class="dim">Nobody has finished a unit yet.</td></tr>';

  // --- log ---------------------------------------------------------------
  $("log").innerHTML = w.log
    .map(
      (l) =>
        `<div class="${l.level}">${new Date(l.at * 1000)
          .toTimeString()
          .slice(0, 8)}  ${esc(l.text)}</div>`
    )
    .join("");

  text(
    $("machine"),
    `${w.machine.node} · ${w.machine.platform} · python ${w.machine.python} · cache ${bytes(
      w.cache_bytes
    )}`
  );
}

function esc(s) {
  return String(s == null ? "" : s).replace(
    /[<>&"]/g,
    (c) => ({ "<": "&lt;", ">": "&gt;", "&": "&amp;", '"': "&quot;" }[c])
  );
}

function tick() {
  fetch("/api/state?t=" + encodeURIComponent(T))
    .then((r) => r.json())
    .then((d) => {
      if (d.error) throw new Error(d.error);
      render(d);
    })
    .catch((e) => {
      text($("state"), "Control panel lost the worker");
      text($("statedetail"), String(e.message || e));
      $("dot").className = "dot bad";
    });
}

$("threads").addEventListener("change", (e) => {
  post("/api/threads", { threads: Number(e.target.value) }).then(tick);
});

tick();
setInterval(tick, 1000);
