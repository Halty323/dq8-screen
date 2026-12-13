"""Tests for the pan-allele network.

Two of these are load-bearing for the campaign's conclusion, whatever it turns
out to be:

- the finite-difference check, because this is hand-rolled backpropagation and
  an analytic gradient that is quietly wrong produces a plausible-looking
  negative result;
- the allele-conditioning check, because the whole point of this architecture
  over the three matrix campaigns is that the groove sequence is an input. A
  network that ignored it would be a per-peptide model with extra steps, and
  would still train and still score.
"""

from __future__ import annotations

import hashlib
import json
import random
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from dq8screen import pannet  # noqa: E402
from dq8screen.campaign import _canonical  # noqa: E402
from dq8screen.peptide import AA, CORE, auc, to_target  # noqa: E402

CAMPAIGNS = Path(__file__).resolve().parents[1] / "campaigns"
MOTIF_A = "YKAVNDLWE"
MOTIF_B = "WWGGPPCCM"
PSEUDO = {"A0": "Y" * 17 + "K" * 17, "A1": "W" * 17 + "P" * 17}


def _conditioned(n: int, seed: int, with_offsets: bool = False):
    """Both motifs appear against both alleles; only the matching pair binds.

    A network that ignores the allele input cannot do better than chance here,
    because every peptide contains a motif and half of each motif's peptides
    are non-binders.
    """
    rng = random.Random(seed)
    motifs = {0: MOTIF_A, 1: MOTIF_B}
    peps, alleles, targets, offsets = [], [], [], []
    for allele in (0, 1):
        for i in range(n):
            which = i % 2
            length = rng.choice([12, 15, 18])
            seq = [rng.choice(AA) for _ in range(length)]
            offset = rng.randrange(length - CORE + 1)
            seq[offset:offset + CORE] = list(motifs[which])
            peps.append("".join(seq))
            alleles.append(allele)
            offsets.append(offset)
            targets.append(0.85 if which == allele else 0.1)
    windows, counts = pannet.pad_windows(peps)
    packed = (peps, windows, counts, np.array(alleles), np.array(targets))
    return packed + (np.array(offsets),) if with_offsets else packed


# ------------------------------------------------------------------ encoding
def test_blosum_encoding_is_square_and_symmetric():
    block = pannet.blosum_encoding()
    assert block.shape == (len(AA), len(AA))
    assert np.allclose(block, block.T)
    assert block[AA.index("W"), AA.index("W")] > block[AA.index("W"), AA.index("D")]


def test_pseudosequence_encoding_shape_and_unknown_positions():
    enc = pannet.encode_pseudosequences(
        {"a": "X" * pannet.PSEUDO_LENGTH, "b": "Y" * pannet.PSEUDO_LENGTH},
        ["a", "b"])
    assert enc.shape == (2, pannet.PSEUDO_LENGTH * len(AA))
    assert np.allclose(enc[0], 0.0), "an unknown residue must not become a guess"
    assert not np.allclose(enc[1], 0.0)


def test_short_pseudosequences_are_padded_not_truncated_silently():
    enc = pannet.encode_pseudosequences({"a": "YK"}, ["a"])
    assert enc.shape == (1, pannet.PSEUDO_LENGTH * len(AA))
    assert not np.allclose(enc[0, :len(AA) * 2], 0.0)
    assert np.allclose(enc[0, len(AA) * 2:], 0.0)


def test_pad_windows_counts_and_padding():
    windows, counts = pannet.pad_windows(["ACDEFGHIK", "ACDEFGHIKLM"])
    assert list(counts) == [1, 3]
    assert windows.shape == (2, 3, CORE)
    # The short peptide's padding repeats its only real window.
    assert np.array_equal(windows[0, 0], windows[0, 1])
    assert [AA[i] for i in windows[1, 2]] == list("DEFGHIKLM")


def test_pad_windows_refuses_peptides_that_cannot_hold_a_core():
    with pytest.raises(ValueError):
        pannet.pad_windows(["ACDEF"])


# ------------------------------------------------------- the gradient itself
def test_every_gradient_matches_finite_differences():
    rng = np.random.default_rng(0)
    n = 7
    peps = ["".join(rng.choice(list(AA), 11)) for _ in range(n)]
    windows, counts = pannet.pad_windows(peps)
    alleles = rng.integers(0, 2, n)
    targets = rng.random(n)
    net = pannet.PanAlleleNet(rng.normal(0, 0.3, (2, 680)), hidden=5, seed=3)

    def loss():
        embedding = net._embedding()
        allele_pre = net.alleles @ net.wa
        pred, _h, _best = net._forward(
            windows, counts, alleles, embedding, allele_pre)
        error = pred - targets
        return float(np.dot(error, error)) / n

    embedding = net._embedding()
    allele_pre = net.alleles @ net.wa
    pred, h_best, best = net._forward(
        windows, counts, alleles, embedding, allele_pre)
    d_out = (2.0 / n) * (pred - targets) * pred * (1.0 - pred)
    grads = {"w2": h_best.T @ d_out, "b2": np.array([d_out.sum()])}
    d_h = np.outer(d_out, net.w2) * (1.0 - h_best * h_best)
    grads["b1"] = d_h.sum(axis=0)
    chosen = windows[np.arange(n), best]
    grad_emb = np.zeros((CORE, len(AA), net.hidden))
    for i in range(CORE):
        onehot = np.zeros((n, len(AA)))
        onehot[np.arange(n), chosen[:, i]] = 1.0
        grad_emb[i] = onehot.T @ d_h
    grads["wp"] = np.einsum("rs,prh->psh", net.blosum, grad_emb)
    onehot_allele = np.zeros((n, 2))
    onehot_allele[np.arange(n), alleles] = 1.0
    grads["wa"] = net.alleles.T @ (onehot_allele.T @ d_h)

    eps = 1e-6
    for name, grad in grads.items():
        flat = getattr(net, name).reshape(-1)
        picks = rng.choice(len(flat), size=min(6, len(flat)), replace=False)
        for j in picks:
            old = flat[j]
            flat[j] = old + eps
            up = loss()
            flat[j] = old - eps
            down = loss()
            flat[j] = old
            numeric = (up - down) / (2 * eps)
            analytic = grad.reshape(-1)[j]
            scale = max(abs(numeric), abs(analytic), 1e-9)
            assert abs(numeric - analytic) / scale < 1e-5, (
                f"{name}[{j}]: numeric {numeric}, analytic {analytic}")


# ------------------------------------------------------- does it learn at all
def test_it_can_fit_a_separable_set():
    rng = random.Random(1)
    peps = [MOTIF_A if i % 2 == 0
            else "".join(rng.choice(AA) for _ in range(9))
            for i in range(200)]
    targets = np.array([0.85 if i % 2 == 0 else 0.1 for i in range(200)])
    windows, counts = pannet.pad_windows(peps)
    alleles = np.zeros(200, dtype=np.int64)
    net = pannet.PanAlleleNet(pannet.encode_pseudosequences(PSEUDO, ["A0"]),
                              hidden=16, seed=1, learning_rate=0.05)
    generator = np.random.default_rng(1)
    for _ in range(120):
        net.train_epoch(windows, counts, alleles, targets, generator, batch=200)
    pred = net.predict(windows, counts, alleles)
    assert pred[targets > 0.5].mean() - pred[targets < 0.5].mean() > 0.5


def test_it_finds_a_planted_register_to_within_one_residue():
    """The register is learned, but approximately, and that is worth recording.

    A window shifted by one still holds 8 of a 9-residue motif, so it is almost
    as discriminative and nothing in the loss prefers the exact alignment. The
    network lands within one residue for most binders and on the exact offset
    for a minority. Asserting the exact offset would be asserting something
    this model does not do; asserting only "better than chance" would pass on
    almost anything, so the chance rate is computed here and compared against.
    """
    peps, windows, counts, alleles, targets, offsets = _conditioned(
        600, seed=2, with_offsets=True)
    net = pannet.PanAlleleNet(pannet.encode_pseudosequences(PSEUDO, ["A0", "A1"]),
                              hidden=32, seed=1, learning_rate=0.05)
    generator = np.random.default_rng(1)
    for _ in range(120):
        net.train_epoch(windows, counts, alleles, targets, generator, batch=256)

    binders = targets > 0.5
    best = net.best_registers(windows, counts, alleles)[binders]
    planted = offsets[binders]
    within_one = float(np.mean(np.abs(best - planted) <= 1))

    # What picking a register uniformly at random would score on this data.
    rng = np.random.default_rng(0)
    widths = counts[binders]
    guesses = np.array([rng.integers(0, w) for w in widths])
    chance = float(np.mean(np.abs(guesses - planted) <= 1))

    assert within_one > 0.75, f"within one residue for only {within_one:.2f}"
    assert within_one > chance + 0.25, (
        f"within one residue {within_one:.2f} vs chance {chance:.2f}")


def test_the_groove_input_does_real_work():
    """Swap each peptide's allele and the answer must invert, not survive.

    This is the architectural claim being tested: parameters shared across
    alleles, conditioned on the groove sequence.
    """
    peps, windows, counts, alleles, targets = _conditioned(600, seed=3)
    net = pannet.PanAlleleNet(pannet.encode_pseudosequences(PSEUDO, ["A0", "A1"]),
                              hidden=32, seed=1, learning_rate=0.05)
    generator = np.random.default_rng(1)
    for _ in range(50):
        net.train_epoch(windows, counts, alleles, targets, generator, batch=256)
    labels = targets > 0.5
    right = pannet.auc_numpy(net.predict(windows, counts, alleles), labels)
    wrong = pannet.auc_numpy(net.predict(windows, counts, 1 - alleles), labels)
    assert right > 0.95
    assert wrong < 0.2, (
        "scoring against the wrong allele should invert the answer; "
        f"got {wrong:.3f}, which means the groove input is being ignored")


# ------------------------------------------------------------------ plumbing
def test_auc_numpy_agrees_with_the_quadratic_one():
    rng = np.random.default_rng(5)
    scores = rng.random(200)
    labels = rng.random(200) > 0.6
    assert pannet.auc_numpy(scores, labels) == pytest.approx(
        auc(list(scores), list(labels)), abs=1e-9)


def test_auc_numpy_is_nan_without_both_classes():
    value = pannet.auc_numpy(np.array([0.1, 0.2]), np.array([True, True]))
    assert value != value


def test_snapshot_and_restore_round_trip():
    net = pannet.PanAlleleNet(np.zeros((1, 680)), hidden=4, seed=1)
    state = pannet.snapshot(net)
    net.wp += 1.0
    net.b2 += 1.0
    pannet.restore(net, state)
    assert np.allclose(net.wp, state["wp"])
    assert np.allclose(net.b2, state["b2"])


def test_fit_ensemble_keeps_the_best_epoch_and_can_stop_early():
    peps, windows, counts, alleles, targets = _conditioned(200, seed=4)
    data = (windows, counts, alleles, targets)
    nets, history = pannet.fit_ensemble(
        data, data, pannet.encode_pseudosequences(PSEUDO, ["A0", "A1"]),
        hidden=8, seeds=[1, 2], learning_rate=0.05, max_epochs=40, patience=2,
        batch=128, weight_decay=0.0)
    assert len(nets) == 2
    for entry in history:
        assert entry["epochs_run"] <= 40
        assert entry["best_epoch"] <= entry["epochs_run"]
        assert 0.0 <= entry["best_validation_auc"] <= 1.0
    # The kept parameters are the best epoch's, so the validation score of the
    # returned network matches the best seen, not whatever the last epoch gave.
    labels = targets >= to_target(500.0)
    first = pannet.auc_numpy(nets[0].predict(windows, counts, alleles), labels)
    assert first == pytest.approx(history[0]["best_validation_auc"], abs=5e-4)


def test_ensemble_predict_averages():
    peps, windows, counts, alleles, _t = _conditioned(20, seed=6)
    enc = pannet.encode_pseudosequences(PSEUDO, ["A0", "A1"])
    nets = [pannet.PanAlleleNet(enc, hidden=4, seed=s) for s in (1, 2)]
    mean = pannet.ensemble_predict(nets, windows, counts, alleles)
    singles = [net.predict(windows, counts, alleles) for net in nets]
    assert np.allclose(mean, (singles[0] + singles[1]) / 2)


# -------------------------------------------------- the published record
def test_published_pan_allele_record_is_consistent():
    root = CAMPAIGNS / "dq8-pan-allele-net"
    manifest_path = root / "published" / "manifest.json"
    if not manifest_path.exists():
        pytest.skip("campaign not run in this checkout")
    manifest = json.loads(manifest_path.read_text())
    registration = json.loads(
        (root / "published" / "campaign.registered.json").read_text())
    assert manifest["definition_sha256"] == registration["definition_sha256"]
    assert manifest["campaign_id"] == registration["campaign_id"]

    live = yaml.safe_load((root / "campaign.yaml").read_text())
    digest = hashlib.sha256(_canonical(live).encode()).hexdigest()
    assert digest == registration["definition_sha256"], (
        "campaign.yaml has drifted from the published record")

    assert manifest["target_allele"] not in (
        registration["definition"]["data"]["excluded_alleles"][1:]), (
        "the target allele must be the first excluded one")
    assert manifest["arm_transfer_only"] is not None
    # Arm A sees no DQ8 label of any kind; arm B sees only its training folds.
    assert manifest["arm_transfer_only"]["per_fold"]
    for arm in ("arm_transfer_only", "arm_with_target_folds"):
        if manifest[arm] is None:
            continue
        assert len(manifest[arm]["per_fold"]) == 5
    assert manifest["positive_control"]["rank_fraction"] <= 1.0
