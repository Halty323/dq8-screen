# dq8net — the volunteer compute application

A work-unit server, a desktop client with a control panel, and a public web
dashboard, sitting on top of the campaign machinery in this repository.

```
dq8net-server   registers campaigns, hands out work, checks it, publishes it
dq8net-worker   the volunteer's program: a desktop app or a headless loop
dq8net-admin    the operator's side: seed campaigns, queue designs, report
```

Nothing here is new science. The computation a volunteer runs is
`dq8screen.footprint.score_pose`, which is the code that produced the published
Track B numbers, and the known-answer control reproduces the published
878.7 Å² / 0.9737 for the real T1D3 receptor to the decimal.

---

## Try it in five minutes

```bash
pip install -e .                               # numpy and pyyaml, nothing else
dq8net-admin seed --poses 400 --poses-per-unit 20
dq8net-server --port 8080                      # dashboard at http://127.0.0.1:8080
dq8net-worker --server http://127.0.0.1:8080   # opens the control panel
```

`seed` downloads 1JK8 and 6DFX from files.rcsb.org, trims the reference complex,
superposes the control receptor into its frame, computes the known answer and
queues the units. It takes about a minute and only has to be done once.

On another machine, point the same worker command at the server's address. Use
`--headless` on a box with no desktop, `--threads N` to choose how much of the
machine to give, and `--once` for a smoke test.

---

## Why this shape, and where it departs from the step-3 architecture

The architecture document chose **BOINC for Track A** and a custom queue later.
Track A — docking compound libraries — is parked, and would still be parked when
the BOINC server was finished. The workload that exists today is Track B, and it
splits cleanly in two:

| step | needs | who can do it |
|---|---|---|
| generate backbones (RFdiffusion3) | CUDA, ~15 s each | rented GPU, one operator |
| **score them against the footprint** | **numpy, ~1 s each** | **any volunteer, any OS** |

The scoring half is embarrassingly parallel, needs no GPU, no licence and no
large download, and is deterministic to the last decimal — which is what makes
volunteer answers checkable at all. So the custom queue was built first and
BOINC was not, and the client was built around scoring rather than docking.

Three other consequences of the last day's results are built in rather than
documented:

* **The pre-registration is in the payload.** A unit carries the campaign's
  pass criteria inside the hash the client verifies, so the thresholds a result
  is judged against cannot be edited after the run.
* **The dashboard shows the registered expectation next to the progress bar.**
  Three times in this project a confounder limit caught what a headline number
  missed. A volunteer looking at the page is told in advance what a surprising
  result would mean: a suspected bug.
* **Nothing the network produces is called a candidate.** `dq8net-admin report`
  says so explicitly when a design passes every criterion, because an
  independent forward fold is still owed.

---

## How a unit is trusted

The honest problem with volunteer compute is that a result arrives from a
machine nobody controls. Four mechanisms, each cheap:

**Deterministic work.** Two honest clients must produce the same numbers. The
tolerances in `dq8net/protocol.py` allow a few tenths of an Å² for a different
BLAS and nothing more, so a disagreement is informative rather than noise.

**Sampled redundancy.** A tenth of units are answered twice and compared.
Two answers that agree close the unit; two that disagree buy a third opinion,
and the majority wins. A unit nobody can agree on is marked `failed` and
reported as unresolved — never averaged into a result.

No machine is ever given a unit it has already answered, so **on a network
with one volunteer the replicated tenth never completes**: the queue stops at
about 90% with those units answered once and waiting for a second opinion that
cannot arrive. That is the trust layer working, not a fault, and nothing is
lost. The dashboard counts them separately as *awaiting a 2nd volunteer*, the
client says so instead of "no work queued", and the operator has two ways out:

```bash
dq8net-admin seed --replication 0            # a one-machine run, declared up front
dq8net-admin waive-replication <campaign>    # accept what is already in hand
```

The second is a weakening of the trust layer, so it is recorded rather than
quietly applied: those units' consensus reads `single` with
`redundancy_waived`, and the campaign carries an event saying how many were
closed that way. A reader of the published record can tell them from units two
volunteers agreed on.

**Spiked known-answer units.** Indistinguishable from real work: a client
cannot tell which unit is the control, and the expected answer never leaves the
server. The control is the real T1D3 receptor in its crystallographic pose,
the same control that caught two chain-mapping bugs during the GPU pilot. A new
volunteer gets one as its first unit, and roughly one in twenty afterwards.

**Quarantine with re-run.** A client that answers a control wrongly is
quarantined, and every unit it has ever answered goes back in the queue. Its
earlier answers are not assumed wrong; they stop counting as evidence.

The client's side of the bargain: it checks the payload hash before running
anything, and verifies every input file against its content hash. A server
that changed a parameter after leasing, or served a different structure under
the same name, is refused by the client.

---

## What is queued today

**`dq8net-cover-null`** — the calibration and soak campaign. Random
orientations of a real T cell receptor at the real site, the same null the
`dq8-cover-objective` campaign published. It extends that distribution and
keeps the network busy; it is explicitly **not** discovery, and the registered
expectation is that essentially nothing passes.

**`dq8net-binder-score`** — the real workload. Designed backbones from a GPU
run, scored in the pose they were generated in, against coverage ≥ 867.7 Å²,
specificity ≥ 0.973 and zero clashes. It has no units until designs are
uploaded:

```bash
tar xzf pilot-results.tar.gz -C /tmp/designs
dq8net-admin designs /tmp/designs --per-unit 8
```

That is the pipeline the GPU pilot was missing: the operator rents a GPU for
the generation, and the network does the scoring. It takes whatever a pod
produces, `.pdb`, `.cif` or the gzipped mmCIF RFdiffusion3 actually writes.

The forward fold a design still owes before it is called a candidate is
campaign `dq8-binder-fold`, registered on main and run on the GPU box, not
here: it needs the model weights and a CUDA card. dq8net scores geometry.

A note that looks like a bug and is not: the real T1D3 receptor itself scores
`0 passing`. It clears coverage and specificity but has a handful of atom pairs
under 2.2 Å once moved into 1JK8's frame, because each receptor was
crystallised on a different insulin peptide. That slack is recorded in the
cover-track notes; the zero-clash criterion is written for designs, which have
no such excuse.

---

## The pieces

```
src/dq8net/
  protocol.py          what a unit is, how it is hashed, how answers are compared
  runners.py           the only module that touches science; calls dq8screen
  admin.py             dq8net-admin
  server/
    store.py           SQLite: campaigns, units, leases, results, workers, events
    campaigns.py       turns Track B's objective into units and inputs
    api.py             the HTTP API
    http.py            ThreadingHTTPServer; dashboard on everything but /api
    web/               the public dashboard (no build step, no framework)
  worker/
    client.py          HTTP, identity, content-addressed input cache
    engine.py          the donation loop and the state the panel reads
    app.py             the local control panel server
    web/               the panel (no build step, no framework)
```

Standard library plus numpy. No framework, no build step, no database server,
no package to vendor: a volunteer installs two wheels and an operator runs one
process. That is a deliberate trade — this has to be maintainable by one
person, and every dependency is a thing that breaks on someone else's machine
at three in the morning.

### Stopping, and a browser that goes away

Stop gives up between candidates, not between units: it takes about as long as
one candidate and the unit is handed back to the queue, so nothing is lost and
nobody waits. That matters for more than patience — when Stop blocked for
twenty seconds it invited more clicking, and every abandoned request left a
dead socket behind. Both servers here now treat a client hanging up as an
event rather than an error, because a volunteer closing a tab should not
produce a stack trace (`dq8net/netutil.py`).

### Why the desktop app is a browser window

Three desktops, one person maintaining them. Tk looks like 1998 and bundling a
browser engine is a 100 MB download for a status panel. The client serves a
page on 127.0.0.1 and opens it, which is how Transmission, qBittorrent and
Syncthing solve the same problem. The panel is token-protected, because
anything else running on the machine can reach 127.0.0.1 too.

---

## API

Public, no authentication: `GET /api/v1/stats`, `/campaigns`,
`/campaigns/{id}`, `/campaigns/{id}/results`, `/leaderboard`, `/events`,
`/inputs/{sha256}`.

Worker, with an id and token from `POST /api/v1/workers/register`:
`POST /api/v1/work/lease`, `/work/submit`, `/work/abandon`.

Admin, with a bearer token: `POST /api/v1/admin/campaigns`,
`/admin/campaigns/{id}/units`, `/admin/campaigns/{id}/state`, `/admin/inputs`.

---

## What is not built

* **Phone clients and the browser game.** Both are in the architecture document
  and both are later stages. The queue they would feed exists now.
* **A GPU work kind.** Generation stays with the operator until there is a
  reason to hand CUDA payloads to strangers.
* **Accounts, teams, or anything social** beyond a contributors list.
* **TLS.** Run it behind a reverse proxy if it is ever exposed to the internet.
  The admin token is a bearer token over whatever transport it is given.
