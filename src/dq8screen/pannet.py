"""One model over every allele, with the register as a latent variable.

Why this module exists. Three pre-registered campaigns failed the floor
(dq8-peptide-competition, dq8-peptide-blend, dq8-peptide-alignment) and between
them ruled out the obvious explanations. The third is the one that matters: it
made the register and the number of motifs into swept parameters, and selection
on held-out training alleles chose the previous model's limiting case,
monotonically. So flexibility in a per-allele estimator is not what was missing.

What all three had in common is that each allele got its own matrix and the
matrices were combined afterwards. The other alleles' 102,250 measurements could
only ever act as a prior on DQ8's own 2,216. The published pan-allele methods do
something different in kind: one set of parameters, trained on every allele at
once, with the groove's own residues as an input. A peptide measured against
DRB1*0101 then changes the parameters that score a DQ8 peptide. That is the
difference this module is built to test, and it is the last untried architecture
in the track.

The model, which is NNAlign's shape with a 34-residue pseudosequence appended:

    core (9 residues, BLOSUM62-encoded)  ->
                                           one hidden layer, tanh  ->  affinity
    groove (34 residues, BLOSUM62-encoded) ->

The register is latent: every 9-mer window of a peptide is scored, the peptide's
prediction is the best of them, and only that window is trained on. The network
therefore learns where its own core sits rather than being told.

BLOSUM62 encoding on both sides is deliberate. It is what lets an unseen groove
residue, or an unseen core residue, land near chemically similar ones, which is
the whole mechanism by which a held-out allele can be predicted at all. The
peptide side is parameterised as (BLOSUM62 @ weights) so that the forward pass
can be a gather while the semantics stay exactly those of a BLOSUM-encoded
dense layer.

Trained with Adam on the IEDB target scale, early-stopped on a set of held-out
TRAINING alleles, and ensembled over seeds. The ensemble is where a distributed
pool earns its place: the members are independent, the objective is non-convex,
and published methods in this family ensemble tens of networks.

Nothing here runs the NetMHCIIpan binary, and no number produced here may be
compared with numbers from running it. Reimplementing a published architecture
is not the same act as benchmarking against their program; see the licensing
section of campaigns/dq8-peptide-competition/SURVEY.md.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .peptide import AA, CORE, to_target

PSEUDO_LENGTH = 34

_LUT = np.full(256, -1, dtype=np.int64)
for _i, _c in enumerate(AA):
    _LUT[ord(_c)] = _i


def blosum_encoding() -> np.ndarray:
    """A (20, 20) BLOSUM62 block, scaled to roughly unit range.

    Row r is how residue r is presented to the first layer. Dividing by 5 keeps
    the pre-activations in tanh's useful range at initialisation; the matrix is
    otherwise untouched.
    """
    from Bio.Align import substitution_matrices

    mat = substitution_matrices.load("BLOSUM62")
    out = np.zeros((len(AA), len(AA)))
    for i, a in enumerate(AA):
        for j, b in enumerate(AA):
            out[i, j] = float(mat[a, b])
    return out / 5.0


def encode_pseudosequences(pseudo: dict[str, str],
                           order: list[str]) -> np.ndarray:
    """(n_alleles, 34 * 20) BLOSUM62 encoding, in the order given.

    An 'X' in a pseudosequence means the position is unknown; it becomes a zero
    row rather than a guess.
    """
    block = blosum_encoding()
    out = np.zeros((len(order), PSEUDO_LENGTH * len(AA)))
    for row, allele in enumerate(order):
        seq = pseudo[allele][:PSEUDO_LENGTH].ljust(PSEUDO_LENGTH, "X")
        for pos, residue in enumerate(seq):
            idx = _LUT[ord(residue)] if residue != "X" else -1
            if idx >= 0:
                out[row, pos * len(AA):(pos + 1) * len(AA)] = block[idx]
    return out


def pad_windows(peptides: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """One rectangular array of every peptide's windows, plus how many are real.

    Returns (windows, n_windows): windows is (n_peptides, max_windows, CORE) of
    residue indices, padded by repeating the first window, and n_windows says
    how many of them count. Padding by repetition rather than by a sentinel
    keeps the forward pass branch-free; the mask is applied before the maximum.
    """
    counts = np.array([max(0, len(p) - CORE + 1) for p in peptides])
    if counts.max(initial=0) == 0:
        raise ValueError("no peptides long enough to hold a core")
    widest = int(counts.max())
    out = np.zeros((len(peptides), widest, CORE), dtype=np.int64)
    take = np.arange(widest)[:, None] + np.arange(CORE)[None, :]
    for row, pep in enumerate(peptides):
        if counts[row] == 0:
            continue
        codes = _LUT[np.frombuffer(pep.encode("ascii"), dtype=np.uint8)]
        usable = take[:counts[row]]
        out[row, :counts[row]] = codes[usable]
        out[row, counts[row]:] = out[row, 0]
    return out, counts


class PanAlleleNet:
    """One hidden layer over (core, groove), with the register max-pooled.

    `allele_encoding` is the (n_alleles, 680) matrix from
    `encode_pseudosequences`; peptides carry an index into its rows. The allele
    side is a dense layer whose output is precomputed once per step, because
    there are a few dozen alleles and hundreds of thousands of windows.
    """

    def __init__(self, allele_encoding: np.ndarray, hidden: int, seed: int,
                 learning_rate: float = 0.05, weight_decay: float = 1e-5,
                 momentum: float = 0.9):
        self.alleles = allele_encoding
        self.hidden = hidden
        self.lr = learning_rate
        self.weight_decay = weight_decay
        self.momentum = momentum
        self.blosum = blosum_encoding()
        rng = np.random.default_rng(seed)
        scale = 1.0 / np.sqrt(CORE * len(AA) + PSEUDO_LENGTH * len(AA))
        # Peptide side, parameterised so the effective embedding is
        # BLOSUM62 @ wp[i]: the semantics of a BLOSUM-encoded dense layer.
        self.wp = rng.normal(0.0, scale, (CORE, len(AA), hidden))
        self.wa = rng.normal(0.0, scale, (PSEUDO_LENGTH * len(AA), hidden))
        self.b1 = np.zeros(hidden)
        self.w2 = rng.normal(0.0, 1.0 / np.sqrt(hidden), hidden)
        self.b2 = np.zeros(1)
        self._velocity = {}
        self._step = 0

    # ------------------------------------------------------------- forward
    def _embedding(self) -> np.ndarray:
        """(CORE, 20, hidden): what each residue contributes at each position."""
        return np.einsum("rs,psh->prh", self.blosum, self.wp)

    def _hidden_pre(self, windows: np.ndarray, allele_idx: np.ndarray,
                    embedding: np.ndarray, allele_pre: np.ndarray) -> np.ndarray:
        pre = np.zeros(windows.shape[:2] + (self.hidden,))
        for i in range(CORE):
            pre += embedding[i][windows[:, :, i]]
        pre += allele_pre[allele_idx][:, None, :]
        return pre + self.b1

    def _forward(self, windows, counts, allele_idx, embedding, allele_pre):
        pre = self._hidden_pre(windows, allele_idx, embedding, allele_pre)
        h = np.tanh(pre)
        logit = h @ self.w2 + self.b2[0]
        out = 1.0 / (1.0 + np.exp(-logit))
        mask = np.arange(windows.shape[1])[None, :] < counts[:, None]
        masked = np.where(mask, out, -np.inf)
        best = masked.argmax(axis=1)
        rows = np.arange(windows.shape[0])
        return out[rows, best], h[rows, best], best

    def predict(self, windows: np.ndarray, counts: np.ndarray,
                allele_idx: np.ndarray, batch: int = 4096) -> np.ndarray:
        embedding = self._embedding()
        allele_pre = self.alleles @ self.wa
        out = np.empty(len(counts))
        for start in range(0, len(counts), batch):
            stop = start + batch
            pred, _h, _b = self._forward(
                windows[start:stop], counts[start:stop],
                allele_idx[start:stop], embedding, allele_pre)
            out[start:stop] = pred
        return out

    def best_registers(self, windows, counts, allele_idx) -> np.ndarray:
        embedding = self._embedding()
        allele_pre = self.alleles @ self.wa
        _pred, _h, best = self._forward(
            windows, counts, allele_idx, embedding, allele_pre)
        return best

    # ------------------------------------------------------------ training
    def _apply(self, name: str, param: np.ndarray, grad: np.ndarray) -> None:
        """SGD with momentum, and weight decay on the matrices only.

        Not Adam, on purpose, and the reason is worth recording. The groove
        enters through 680 inputs that are perfectly correlated across the
        samples of one allele, so every one of that block's parameters receives
        gradient in the same direction at the same time. Adam's per-parameter
        normalisation gives each of them a step of about the learning rate
        whatever its gradient's size, and 680 coordinated steps of that size
        move the pre-activation by hundreds of units, which saturates tanh on
        the first epoch. The peptide gradient is then multiplied by a tanh
        derivative of zero and the network settles on predicting the mean. It
        looks exactly like a broken gradient and is not one; the finite
        difference check in tests/test_pannet.py passes either way.

        Plain momentum keeps each step proportional to its gradient, so a wide
        correlated block moves at the scale its gradient actually warrants. It
        is also what this architecture was published with.
        """
        velocity = self._velocity.setdefault(name, np.zeros_like(param))
        velocity *= self.momentum
        velocity += grad
        param -= self.lr * velocity
        if param.ndim > 1 and self.weight_decay:
            param -= self.lr * self.weight_decay * param

    def train_epoch(self, windows, counts, allele_idx, targets, rng,
                    batch: int = 256) -> float:
        order = rng.permutation(len(targets))
        total, seen = 0.0, 0
        for start in range(0, len(order), batch):
            idx = order[start:start + batch]
            self._step += 1
            embedding = self._embedding()
            allele_pre = self.alleles @ self.wa
            pred, h_best, best = self._forward(
                windows[idx], counts[idx], allele_idx[idx], embedding,
                allele_pre)
            error = pred - targets[idx]
            total += float(np.dot(error, error))
            seen += len(idx)

            n = len(idx)
            d_out = (2.0 / n) * error * pred * (1.0 - pred)
            grad_w2 = h_best.T @ d_out
            grad_b2 = np.array([d_out.sum()])
            d_h = np.outer(d_out, self.w2) * (1.0 - h_best * h_best)
            grad_b1 = d_h.sum(axis=0)

            # Only the winning window of each peptide was used, so only its
            # residues and its allele receive gradient.
            chosen = windows[idx][np.arange(n), best]        # (n, CORE)
            grad_emb = np.zeros((CORE, len(AA), self.hidden))
            for i in range(CORE):
                onehot = np.zeros((n, len(AA)))
                onehot[np.arange(n), chosen[:, i]] = 1.0
                grad_emb[i] = onehot.T @ d_h
            grad_wp = np.einsum("rs,prh->psh", self.blosum, grad_emb)

            n_alleles = self.alleles.shape[0]
            onehot_allele = np.zeros((n, n_alleles))
            onehot_allele[np.arange(n), allele_idx[idx]] = 1.0
            grad_wa = self.alleles.T @ (onehot_allele.T @ d_h)

            self._apply("wp", self.wp, grad_wp)
            self._apply("wa", self.wa, grad_wa)
            self._apply("b1", self.b1, grad_b1)
            self._apply("w2", self.w2, grad_w2)
            self._apply("b2", self.b2, grad_b2)
        return total / max(seen, 1)


def snapshot(net: "PanAlleleNet") -> dict:
    return {name: getattr(net, name).copy()
            for name in ("wp", "wa", "b1", "w2", "b2")}


def restore(net: "PanAlleleNet", state: dict) -> None:
    for name, value in state.items():
        setattr(net, name, value.copy())


def auc_numpy(scores: np.ndarray, labels: np.ndarray) -> float:
    """Rank-based AUC. The pure-Python one in `peptide` is quadratic, which is
    fine for 554 test peptides and far too slow inside a training loop."""
    labels = np.asarray(labels, dtype=bool)
    n_pos = int(labels.sum())
    n_neg = int((~labels).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(np.asarray(scores), kind="mergesort")
    ranks = np.empty(len(labels), dtype=float)
    ranks[order] = np.arange(1, len(labels) + 1)
    return float((ranks[labels].sum() - n_pos * (n_pos + 1) / 2)
                 / (n_pos * n_neg))


def fit_ensemble(train, validation, allele_encoding, hidden, seeds,
                 learning_rate, max_epochs, patience, batch, weight_decay,
                 momentum=0.9, log=None):
    """Train one network per seed, early-stopped on the validation alleles.

    `train` and `validation` are (windows, counts, allele_idx, targets). The
    validation alleles are TRAINING alleles held out of the fit; the target
    allele appears in neither, so nothing here can tune on it.

    Returns (networks, history). Each network carries the parameters from its
    best validation epoch, not its last.
    """
    nets, history = [], []
    v_windows, v_counts, v_alleles, v_targets = validation
    # 500 nM, the conventional class II binder threshold, on the IEDB scale.
    v_labels = v_targets >= to_target(500.0)
    for seed in seeds:
        net = PanAlleleNet(allele_encoding, hidden=hidden, seed=seed,
                           learning_rate=learning_rate,
                           weight_decay=weight_decay, momentum=momentum)
        rng = np.random.default_rng(seed)
        best_score, best_state, best_epoch, waited = -np.inf, None, 0, 0
        curve = []
        for epoch in range(max_epochs):
            net.train_epoch(*train, rng, batch=batch)
            score = auc_numpy(
                net.predict(v_windows, v_counts, v_alleles), v_labels)
            curve.append(round(score, 4))
            if score > best_score:
                best_score, best_state, best_epoch, waited = (
                    score, snapshot(net), epoch, 0)
            else:
                waited += 1
                if waited >= patience:
                    break
        if best_state is not None:
            restore(net, best_state)
        nets.append(net)
        history.append({"seed": seed, "best_epoch": best_epoch,
                        "best_validation_auc": round(best_score, 4),
                        "epochs_run": len(curve)})
        if log:
            log(history[-1])
    return nets, history


def ensemble_predict(nets, windows, counts, allele_idx) -> np.ndarray:
    """Mean prediction over the ensemble."""
    total = np.zeros(len(counts))
    for net in nets:
        total += net.predict(windows, counts, allele_idx)
    return total / len(nets)


def _plain(value):
    """numpy scalars and arrays to built-in types, so a finished run can always
    be written out. A 20-minute training run dying on json.dumps is not a
    failure worth repeating."""
    if isinstance(value, dict):
        return {k: _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return [_plain(v) for v in value.tolist()]
    return value


# ------------------------------------------------------------------- campaign
def run(root: str | Path) -> dict:
    """Run the registered pan-allele campaign and publish its manifest.

    Same discipline as the matrix campaigns: campaign.yaml is canonicalised and
    hashed into the campaign id, and a definition that has changed since
    registration is refused rather than run.
    """
    import hashlib
    import json
    import statistics as st
    from datetime import datetime, timezone

    import yaml

    from .campaign import CampaignError, _canonical
    from . import peptide as P

    root = Path(root)
    spec_path = root / "campaign.yaml"
    if not spec_path.exists():
        raise CampaignError(f"no campaign.yaml in {root}")
    spec = yaml.safe_load(spec_path.read_text())
    digest = hashlib.sha256(_canonical(spec).encode()).hexdigest()
    campaign_id = f"{spec['name']}-{digest[:12]}"

    published = root / "published"
    published.mkdir(parents=True, exist_ok=True)
    reg_path = published / "campaign.registered.json"
    if reg_path.exists():
        prior = json.loads(reg_path.read_text())
        if prior["definition_sha256"] != digest:
            raise CampaignError(
                "campaign.yaml changed after registration. Copy the directory "
                "and register the change as a new campaign.")
    else:
        reg_path.write_text(json.dumps(
            {"campaign_id": campaign_id, "definition_sha256": digest,
             "definition": spec}, indent=2, sort_keys=True))

    data = spec["data"]
    method = spec["method"]
    ba_dir = Path(data["netmhciipan_ba_dir"])
    iedb_dir = Path(data["iedb_similarity_reduced_dir"])
    for path in (ba_dir, iedb_dir):
        if not path.exists():
            raise CampaignError(
                f"{path} missing. The fetch commands are in "
                "campaigns/dq8-peptide-competition/SURVEY.md")

    pseudo_all = P.load_pseudosequences(ba_dir / data["pseudosequence_file"])
    ba = P.load_ba(ba_dir)
    target = data["target_allele"]
    excluded = set(data["excluded_alleles"])
    train_alleles = sorted(
        a for a, rows in ba.items()
        if a not in excluded and a in pseudo_all
        and len(rows) >= int(data["min_peptides_per_allele"]))
    if target in train_alleles:
        raise CampaignError("the target allele is in the training set")

    stride = int(method["early_stopping_allele_stride"])
    stop_alleles = train_alleles[::stride]
    fit_alleles = [a for a in train_alleles if a not in set(stop_alleles)]

    order = train_alleles + [target]
    index = {a: i for i, a in enumerate(order)}
    encoding = encode_pseudosequences(pseudo_all, order)

    def pack(rows_with_allele):
        peps = [pep for pep, _t, _a in rows_with_allele]
        windows, counts = pad_windows(peps)
        return (windows, counts,
                np.array([index[a] for _p, _t, a in rows_with_allele]),
                np.array([t for _p, t, _a in rows_with_allele]))

    def allele_rows(alleles):
        return [(pep, t, a) for a in alleles for pep, t in ba[a].items()]

    fit_rows = allele_rows(fit_alleles)
    stop_data = pack(allele_rows(stop_alleles))

    seeds = [int(s) for s in method["seeds"]]
    settings = dict(
        hidden=int(method["hidden_units"]),
        learning_rate=float(method["learning_rate"]),
        max_epochs=int(method["max_epochs"]),
        patience=int(method["patience"]),
        batch=int(method["batch_size"]),
        weight_decay=float(method["weight_decay"]),
        momentum=float(method["momentum"]),
    )

    folds = P.load_iedb_folds(iedb_dir, data["iedb_allele_name"])
    train_folds = P.load_iedb_folds(iedb_dir, data["iedb_allele_name"], "train")
    seen_peptides = {p for a in train_alleles for p in ba[a]}
    target_idx = index[target]

    def evaluate(predict_fold):
        per_fold, d_scores, d_labels = [], [], []
        all_scores, all_targets, all_peps = [], [], []
        for k, rows in enumerate(folds):
            peps = [p for p, _ in rows]
            y = [v for _, v in rows]
            scores = [float(v) for v in predict_fold(k, peps)]
            labels = [P.binder(v) for v in y]
            per_fold.append({
                "fold": k, "n": len(rows), "binders": sum(labels),
                "spearman": round(P.spearman(scores, y), 3),
                "auc": round(P.auc(scores, labels), 3)})
            all_scores += scores
            all_targets += y
            all_peps += peps
            for pep, value, score in zip(peps, y, scores):
                if pep not in seen_peptides:
                    d_scores.append(score)
                    d_labels.append(P.binder(value))
        return {
            "per_fold": per_fold,
            "mean_spearman": round(st.mean(f["spearman"] for f in per_fold), 3),
            "mean_auc": round(st.mean(f["auc"] for f in per_fold), 3),
            "peptides_never_seen_in_training": {
                "n": len(d_scores), "binders": sum(d_labels),
                "auc": round(P.auc(d_scores, d_labels), 3)},
            "confounders": {
                "score_vs_peptide_length_r": round(P.pearson(
                    all_scores, [float(len(p)) for p in all_peps]), 3),
                "score_vs_hydrophobicity_r": round(P.pearson(
                    all_scores, [st.mean(P.KD[c] for c in p)
                                 for p in all_peps]), 3)},
        }

    def predict_with(nets, peps):
        windows, counts = pad_windows(peps)
        return ensemble_predict(
            nets, windows, counts, np.full(len(peps), target_idx))

    # Arm A: no DQ8 measurement of any kind.
    transfer_nets, transfer_history = fit_ensemble(
        pack(fit_rows), stop_data, encoding, seeds=seeds, **settings)
    arm_transfer = evaluate(lambda _k, peps: predict_with(transfer_nets, peps))

    # Arm B: the same, plus each fold's own DQ8 training partition.
    arm_with_target, with_target_history = None, None
    if method.get("include_target_training_folds_arm"):
        fold_nets, with_target_history = {}, []
        for k, rows in enumerate(train_folds):
            extra = [(pep, value, target) for pep, value in rows]
            nets, history = fit_ensemble(
                pack(fit_rows + extra), stop_data, encoding, seeds=seeds,
                **settings)
            fold_nets[k] = nets
            with_target_history.append({"fold": k, "seeds": history})
        arm_with_target = evaluate(
            lambda k, peps: predict_with(fold_nets[k], peps))
        control_nets = fold_nets[0]
    else:
        control_nets = transfer_nets

    control = spec["controls"]
    epitope = control["positive"]["sequence"]
    decoys = P.scrambles(epitope, int(control["n_scrambles"]),
                         int(control["scramble_seed"]))
    control_scores = predict_with(control_nets, [epitope] + decoys)
    epitope_score, decoy_scores = control_scores[0], control_scores[1:]
    better = int((decoy_scores > epitope_score).sum())
    epitope_fraction = better / len(decoy_scores)

    crit = spec["pass_criteria"]
    primary = arm_with_target or arm_transfer
    checks = {
        "beats_floor_spearman":
            primary["mean_spearman"] > float(crit["floor_spearman"]),
        "beats_floor_auc": primary["mean_auc"] > float(crit["floor_auc"]),
        "beats_floor_auc_on_peptides_never_seen":
            primary["peptides_never_seen_in_training"]["auc"]
            > float(crit["floor_auc"]),
        "transfer_arm_beats_the_first_campaign": (
            arm_transfer["mean_spearman"]
            > float(crit["transfer_arm_min_spearman"])
            and arm_transfer["mean_auc"] > float(crit["transfer_arm_min_auc"])),
        "length_confounder_within_limit":
            abs(primary["confounders"]["score_vs_peptide_length_r"])
            <= float(crit["max_abs_confounder_correlation"]),
        "hydrophobicity_confounder_within_limit":
            abs(primary["confounders"]["score_vs_hydrophobicity_r"])
            <= float(crit["max_abs_confounder_correlation"]),
        "epitope_in_top_fraction_of_scrambles":
            epitope_fraction <= float(crit["epitope_max_rank_fraction"]),
    }

    manifest = {
        "campaign_id": campaign_id,
        "definition_sha256": digest,
        "run_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "target_allele": target,
        "training_alleles": len(train_alleles),
        "fit_alleles": len(fit_alleles),
        "early_stopping_alleles": len(stop_alleles),
        "training_peptides": len(fit_rows),
        "early_stopping_peptides": len(stop_data[3]),
        "target_allele_peptides_used_in_training": (
            0 if arm_with_target is None
            else sum(len(f) for f in train_folds)),
        "hidden_units": settings["hidden"],
        "learning_rate": settings["learning_rate"],
        "ensemble_size": len(seeds),
        "arm_transfer_only": arm_transfer,
        "arm_transfer_only_training": transfer_history,
        "arm_with_target_folds": arm_with_target,
        "arm_with_target_folds_training": with_target_history,
        "positive_control": {
            "name": control["positive"]["name"], "sequence": epitope,
            "scrambles": len(decoy_scores), "scrambles_scoring_better": better,
            "rank_fraction": round(epitope_fraction, 4),
            "limit": float(crit["epitope_max_rank_fraction"]),
            "arm": "with_target_folds" if arm_with_target else "transfer_only"},
        "floor": {"spearman": float(crit["floor_spearman"]),
                  "auc": float(crit["floor_auc"]),
                  "source": crit["floor_source"]},
        "checks": checks,
        "passed": all(checks.values()),
        "caveat": (
            "A ranking metric on measured affinity is not a demonstration that "
            "a peptide blocks presentation in a cell. It is the computable "
            "proxy, chosen because it has measured labels; the assay is still "
            "the arbiter."),
    }
    manifest = _plain(manifest)
    (published / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True))
    return manifest
