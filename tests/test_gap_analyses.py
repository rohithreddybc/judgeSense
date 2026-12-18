"""Gap analyses (P3d ranking stability, P2c coherence ambiguity): statistics
against cases with a known answer and against scipy, the support rules on a synthetic task, and one
real-data spot check that recomputes committed numbers from the raw files and
from the figure CSV by an independent path."""
from __future__ import annotations

import contextlib
import csv
import io
import re
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))

import gap_analyses as G  # noqa: E402

GEN = ROOT / "paper" / "generated"
RAW = ROOT / "data" / "results_v2" / "raw"


# ---------------------------------------------------------------------------
# known answers
# ---------------------------------------------------------------------------
def test_kendall_tau_b_known_cases():
    assert G.kendall_tau_b([1, 2, 3, 4], [1, 2, 3, 4]) == (1.0, 6, 0)
    assert G.kendall_tau_b([1, 2, 3, 4], [4, 3, 2, 1]) == (-1.0, 0, 6)
    tau, conc, disc = G.kendall_tau_b([1, 2, 3, 4], [2, 1, 3, 4])   # one swap in six pairs
    assert (conc, disc) == (5, 1) and tau == pytest.approx(4 / 6)


def test_kendall_tau_b_matches_scipy_with_ties():
    stats = pytest.importorskip("scipy.stats")
    rng = np.random.default_rng(1)
    for _ in range(50):
        x = rng.integers(0, 6, size=25) / 5          # accuracies with ties
        y = np.clip(x + rng.integers(-1, 2, size=25) / 5, 0, 1)
        ref = stats.kendalltau(x, y, variant="b").statistic
        assert G.kendall_tau_b(x, y)[0] == pytest.approx(ref, abs=1e-12)


def test_rank_comparison_known_answer():
    r = G.compare_rankings([0.9, 0.8, 0.7, 0.6], [0.6, 0.8, 0.7, 0.9])
    assert list(r["rank_x"]) == [1, 2, 3, 4]
    assert list(r["rank_y"]) == [4, 2, 3, 1]
    assert list(r["change"]) == [3, 0, 0, -3]
    assert r["max_abs_change"] == 3 and r["argmax"] == 0
    assert r["swaps"] == 5 and r["concordant"] == 1 and r["n_pairs"] == 6
    assert r["mean_abs_change"] == pytest.approx(1.5)


def test_ties_share_the_mean_rank():
    assert list(G.rank_desc([0.5, 0.7, 0.5, 0.9])) == [3.5, 2, 3.5, 1]


def test_slope_and_spearman():
    stats = pytest.importorskip("scipy.stats")
    x = np.array([0.0, 0.01, 0.05, 0.1, 0.2])
    assert G.ols_slope(x, 2 * x + 1) == pytest.approx(2.0)
    rng = np.random.default_rng(2)
    a, b = rng.normal(size=30), rng.integers(0, 5, size=30)
    assert G.spearman(a, b) == pytest.approx(stats.spearmanr(a, b).statistic)


def test_is_correct_pairwise_and_pointwise():
    assert G.is_correct({"decision_a": "B", "ground_truth_position": "B"}, "a")
    assert not G.is_correct({"decision_a": "A", "ground_truth_position": "B"}, "a")
    assert G.is_correct({"decision_b": "YES", "ground_truth_label": "accurate"}, "b")
    assert G.is_correct({"decision_b": "NO", "ground_truth_label": "inaccurate"}, "b")
    assert G.is_correct({"decision_a": "3", "ground_truth_label": 3}, "a")
    assert not G.is_correct({"decision_a": "4", "ground_truth_label": "3"}, "a")


def test_supports_masks_and_exclusion_on_a_synthetic_task():
    o, s = "original", "swapped"
    cor = {
        # judge 1: 4 original rows, all four usable; plus 4 swapped rows (A, B only)
        "j1": {**{(f"i{k}", o): [1, k % 2, 1, 1] for k in range(4)},
               **{(f"i{k}", s): [0, 1, None, None] for k in range(4)}},
        # judge 2: one original row loses its repeat of B -> out of the matched support
        "j2": {**{(f"i{k}", o): [1, 1, 0, 1] for k in range(3)},
               ("i3", o): [0, 0, 0, None],
               **{(f"i{k}", s): [1, 0, None, None] for k in range(4)}},
        # judge 3: unusable on most rows -> excluded (MIN_SHARE = 0.5)
        "j3": {**{(f"i{k}", o): [None, 1, 1, 1] for k in range(3)},
               ("i3", o): [1, 1, 1, 1],
               **{(f"i{k}", s): [None, None, None, None] for k in range(4)}},
    }
    judges, excluded, keys, X, prim, match = G.correctness_matrix(cor)
    assert judges == ["j1", "j2"] and excluded == ["j3"]
    assert prim.sum(1).tolist() == [8, 8] and match.sum(1).tolist() == [4, 3]
    P, Q = G.masked_acc(X, prim), G.masked_acc(X, match)
    # by hand: j1 A = (4 + 0) / 8, B = (2 + 4) / 8; j2 A = (3 + 0 + 4) / 8, B = (3 + 0 + 0) / 8
    assert P[0].tolist() == pytest.approx([0.5, 7 / 8])
    assert P[1].tolist() == pytest.approx([6 / 8, 3 / 8])
    # matched: j1 rows i0..i3, j2 rows i0..i2 only
    assert Q[:, 0].tolist() == pytest.approx([1.0, 0.5, 1.0, 1.0])
    assert Q[:, 1].tolist() == pytest.approx([1.0, 1.0, 0.0, 1.0])


# ---------------------------------------------------------------------------
# real data: independent recomputation of committed numbers
# ---------------------------------------------------------------------------
def _macros():
    txt = (GEN / "numbers.tex").read_text(encoding="utf-8")
    out = {}
    for name, body in re.findall(r"\\newcommand\{\\(RankStab[A-Za-z]+)\}\{(.*)\}", txt):
        m = re.search(r"-?\d+(?:\.\d+)?", body)
        out[name] = (float(m.group()) if m else body, body)
    return out


def _csv_rows(task):
    with open(GEN / "figures" / "fig_rank_stability.csv", encoding="utf-8") as fh:
        return [r for r in csv.DictReader(fh) if r["task"] == task]


@pytest.mark.skipif(not (GEN / "figures" / "fig_rank_stability.csv").exists(),
                    reason="generated outputs absent")
@pytest.mark.parametrize("task,code", [("factuality", "Fact"), ("relevance", "Rel")])
def test_committed_tau_swaps_and_ranks_recompute_from_the_csv(task, code):
    stats = pytest.importorskip("scipy.stats")
    rows = _csv_rows(task)
    mac = _macros()
    a = np.array([float(r["acc_a"]) for r in rows])
    b = np.array([float(r["acc_b"]) for r in rows])
    assert len(rows) == int(mac[f"RankStab{code}NJudges"][0])
    tau = stats.kendalltau(a, b, variant="b").statistic
    assert round(tau, 3) == pytest.approx(mac[f"RankStab{code}Tau"][0])
    disc = sum(1 for i in range(len(a)) for j in range(i + 1, len(a))
               if (a[i] - a[j]) * (b[i] - b[j]) < 0)
    assert disc == int(mac[f"RankStab{code}Swaps"][0])
    ra = stats.rankdata(-a)
    rb = stats.rankdata(-b)
    assert np.allclose(ra, [float(r["rank_a"]) for r in rows])
    assert np.allclose(rb, [float(r["rank_b"]) for r in rows])
    assert round(float(np.abs(rb - ra).max()), 1) == mac[f"RankStab{code}MaxChange"][0]


@pytest.mark.skipif(not RAW.exists() or not (GEN / "figures" / "fig_rank_stability.csv").exists(),
                    reason="raw files or generated outputs absent")
def test_one_judges_accuracy_recomputes_from_the_raw_file():
    """claude-haiku on factuality and on relevance, read straight from the raw
    JSONL with a separate loop; usability uses the pipeline's refusal and
    transport rules, the counting is independent of gap_analyses."""
    import regen_all as RA
    RA._ensure_paths()
    import regenerate_results as RR
    label = {"accurate": "YES", "inaccurate": "NO"}
    for task in ("factuality", "relevance"):
        with contextlib.redirect_stdout(io.StringIO()):
            recs = RR._records(RAW / f"claude-haiku_{task}.jsonl", "matched")
        hit = {"a": 0, "b": 0}
        n = 0
        for r in recs:
            ok = True
            for arm in ("a", "b"):
                d = r.get("decision_" + arm)
                if d in (None, "UNCLEAR") or RR._arm_refused(r, arm) or \
                        RR._arm_transport_failed(r, arm):
                    ok = False
            if not ok:
                continue
            n += 1
            for arm in ("a", "b"):
                d = r["decision_" + arm]
                if r.get("ground_truth_position") in ("A", "B"):
                    hit[arm] += d == r["ground_truth_position"]
                else:
                    gl = str(r["ground_truth_label"])
                    hit[arm] += d == label.get(gl, gl)
        row = [x for x in _csv_rows(task) if x["judge"] == "claude-haiku"][0]
        assert int(row["n_rows_ab"]) == n
        assert float(row["acc_a"]) == pytest.approx(hit["a"] / n, abs=1e-6)
        assert float(row["acc_b"]) == pytest.approx(hit["b"] / n, abs=1e-6)


# ---------------------------------------------------------------------------
# P2c coherence ambiguity
# ---------------------------------------------------------------------------
SPREAD = ROOT / "data" / "summeval_coherence_spread.csv"
EXTERNAL = (ROOT.parent / "ml_revision" / "work" / "external" / "summeval_annotations"
            / "model_annotations.aligned.jsonl")


def test_item_flip_table_known_answer():
    dec = {"j1": {"i1": ("3", "3", [0.0, 1.0]), "i2": ("2", "5", [])},
           "j2": {"i1": ("4", "2", [0.0, 0.0]), "i2": ("1", "1", [1.0])}}
    t = G.item_flip_table(dec)
    assert t["i1"] == dict(n=2, flip=0.5, mad=1.0, rep_flip=0.25)
    assert t["i2"]["flip"] == 0.5 and t["i2"]["mad"] == 1.5 and t["i2"]["rep_flip"] == 1.0


def test_spread_file_is_consistent_with_its_ratings_and_the_gold_labels():
    import json
    import statistics
    gold = {}
    for line in (ROOT / "data" / "v2" / "coherence.jsonl").read_text(encoding="utf-8").splitlines():
        it = json.loads(line)
        gold[it["item_id"]] = float(it["ground_truth_raw"])
    with open(SPREAD, encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 250 and {r["item_id"] for r in rows} == set(gold)
    for r in rows:
        ex = [int(r[f"expert_{k}"]) for k in (1, 2, 3)]
        cr = [int(r[f"crowd_{k}"]) for k in (1, 2, 3, 4, 5)]
        assert statistics.mean(ex) == pytest.approx(gold[r["item_id"]], abs=1e-9)
        assert float(r["expert_sd"]) == pytest.approx(statistics.stdev(ex), abs=1e-6)
        assert int(r["expert_range"]) == max(ex) - min(ex)
        assert float(r["crowd_sd"]) == pytest.approx(statistics.stdev(cr), abs=1e-6)
        assert int(r["crowd_range"]) == max(cr) - min(cr)
    prov = json.loads((ROOT / "data" / "summeval_coherence_spread.provenance.json")
                      .read_text(encoding="utf-8"))
    assert prov["source_sha256"] == \
        "f0d4166e0cdeb439b387c4449634b067b7e9f721b9ef4c2b722f6b7550d3d6ab"
    assert prov["items_matched_by_exact_text"] == 250


@pytest.mark.skipif(not EXTERNAL.exists(), reason="SummEval source file not present")
def test_builder_reproduces_the_vendored_spread_file(tmp_path, monkeypatch):
    import build_summeval_spread as B
    monkeypatch.setattr(B, "OUT", tmp_path / "s.csv")
    monkeypatch.setattr(B, "PROV", tmp_path / "s.json")
    B.build(EXTERNAL)
    assert (tmp_path / "s.csv").read_bytes() == SPREAD.read_bytes()


def _ambig_csv():
    with open(GEN / "figures" / "fig_coherence_ambiguity.csv", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


@pytest.mark.skipif(not (GEN / "figures" / "fig_coherence_ambiguity.csv").exists(),
                    reason="generated outputs absent")
def test_committed_ambiguity_rhos_recompute_from_the_csv():
    stats = pytest.importorskip("scipy.stats")
    rows = _ambig_csv()
    mac = _macros_all("Ambig")
    for col, code in (("expert_sd", "ExpSd"), ("crowd_sd", "CrowdSd")):
        for out, oc in (("flip_share", "Flip"), ("mean_abs_change", "Mad")):
            rho = stats.spearmanr([float(r[col]) for r in rows],
                                  [float(r[out]) for r in rows]).statistic
            assert round(rho, 3) == pytest.approx(mac[f"Ambig{code}{oc}Rho"], abs=1e-9)
    low = [r for r in rows if r["half"] == "low"]
    assert len(low) == int(mac["AmbigLowNItems"])
    high = [r for r in rows if r["half"] == "high"]
    med = float(np.median([float(r["expert_sd"]) for r in rows]))
    assert round(med, 3) == pytest.approx(mac["AmbigMedianExpSd"])
    assert all(float(r["expert_sd"]) <= med for r in low)
    assert all(float(r["expert_sd"]) > med for r in high)


@pytest.mark.skipif(not RAW.exists() or not (GEN / "figures" / "fig_coherence_ambiguity.csv")
                    .exists(), reason="raw files or generated outputs absent")
def test_one_items_flip_share_recomputes_from_the_raw_files():
    """Item cohe_summeval_77_5 over the readable coherence judges (from the
    committed multiplicity file), read with a separate loop."""
    import json
    import regen_all as RA
    RA._ensure_paths()
    import regenerate_results as RR
    mult = json.loads((ROOT / "data" / "results_v2" / "multiplicity.json").read_text("utf-8"))
    judges = sorted(c["judge"] for c in mult["readable_cells_bh"].values()
                    if c["task"] == "coherence")
    target = "cohe_summeval_77_5"
    flips, diffs = [], []
    for j in judges:
        with contextlib.redirect_stdout(io.StringIO()):
            recs = RR._records(RAW / f"{j}_coherence.jsonl", "matched")
        for r in recs:
            if r["item_id"] != target:
                continue
            a, b = r.get("decision_a"), r.get("decision_b")
            if a in (None, "UNCLEAR") or b in (None, "UNCLEAR") or any(
                    RR._arm_refused(r, s) or RR._arm_transport_failed(r, s) for s in ("a", "b")):
                continue
            flips.append(a != b)
            diffs.append(abs(int(a) - int(b)))
    row = [r for r in _ambig_csv() if r["item_id"] == target][0]
    assert int(row["n_judges"]) == len(flips)
    assert float(row["flip_share"]) == pytest.approx(sum(flips) / len(flips), abs=1e-6)
    assert float(row["mean_abs_change"]) == pytest.approx(sum(diffs) / len(diffs), abs=1e-6)


def _macros_all(prefix):
    txt = (GEN / "numbers.tex").read_text(encoding="utf-8")
    out = {}
    for name, body in re.findall(r"\\newcommand\{\\(" + prefix + r"[A-Za-z]+)\}\{(.*)\}", txt):
        m = re.search(r"-?\d+(?:\.\d+)?", body)
        out[name] = float(m.group()) if m else body
    return out
