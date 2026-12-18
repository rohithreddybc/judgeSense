"""CR2 / Bell-McCaffrey, the vendor-balanced mean and the source-record interval
(scripts/small_cluster.py), and the Wave A facts (scripts/wave_a_facts.py).

The CR2 variance and degrees of freedom are checked against a direct matrix
computation that builds A_g = (I - H_gg)^(-1/2) by eigendecomposition, so the
closed form in the module is not checked against itself."""
from __future__ import annotations

import csv
import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))

import small_cluster as SC  # noqa: E402
import wave_a_facts as W  # noqa: E402

GEN = ROOT / "paper" / "generated"


def _inv_sqrt(S):
    w, V = np.linalg.eigh(S)
    return V @ np.diag(1.0 / np.sqrt(w)) @ V.T


def _cr2_direct(vals, groups):
    y = np.asarray(vals, float)
    n = len(y)
    X = np.ones((n, 1))
    H = X @ np.linalg.inv(X.T @ X) @ X.T
    e = y - y.mean()
    gs = sorted(set(groups))
    idx = {g: [i for i, h in enumerate(groups) if h == g] for g in gs}
    bread = np.linalg.inv(X.T @ X)
    meat = 0.0
    cols = []
    IH = np.eye(n) - H
    for g in gs:
        ii = idx[g]
        A = _inv_sqrt(np.eye(len(ii)) - H[np.ix_(ii, ii)])
        u = (X[ii].T @ A @ e[ii]).item()
        meat += u * u
        w = A @ X[ii] @ bread                       # n_g x 1
        cols.append(IH[:, ii] @ w[:, 0])
    C = np.column_stack(cols)
    CC = C.T @ C
    df = np.trace(CC) ** 2 / np.trace(CC @ CC)
    return y.mean(), math.sqrt(bread.item() ** 2 * meat), df


@pytest.mark.parametrize("sizes", [(7, 4, 3, 3, 3, 2, 1, 1), (3, 3, 3, 3), (5, 1, 1, 2, 6)])
def test_cr2_matches_direct_matrix_computation(sizes):
    rng = np.random.default_rng(sum(sizes))
    groups = [f"v{g}" for g, k in enumerate(sizes) for _ in range(k)]
    vals = list(rng.normal(-0.05, 0.03, size=len(groups)))
    r = SC.cr2_mean(vals, groups)
    m, se, df = _cr2_direct(vals, groups)
    assert r["mean"] == pytest.approx(m, abs=1e-12)
    assert r["se"] == pytest.approx(se, rel=1e-9)
    assert r["df"] == pytest.approx(df, rel=1e-9)


def test_balanced_clusters_give_g_minus_one_df():
    groups = [g for g in "abcde" for _ in range(4)]
    vals = list(np.linspace(-0.1, 0.0, len(groups)))
    assert SC.cr2_mean(vals, groups)["df"] == pytest.approx(4.0, rel=1e-9)


def test_unbalanced_clusters_lose_df():
    groups = ["a"] * 7 + list("bcdefg")
    vals = list(np.linspace(-0.1, 0.0, len(groups)))
    assert SC.cr2_mean(vals, groups)["df"] < len(set(groups)) - 1


def test_t_tail_and_quantile_against_scipy():
    st = pytest.importorskip("scipy.stats")
    for df in (1.5, 4.26, 7.0):
        for t in (0.3, 1.7, 3.2):
            assert SC.t_sf(t, df) == pytest.approx(st.t.sf(t, df), rel=1e-7)
        assert SC.t_quantile(0.05, df) == pytest.approx(st.t.ppf(0.95, df), rel=1e-6)


def test_vendor_balanced_mean_weights_vendors_equally():
    vals = [-0.1, -0.1, -0.1, -0.1, 0.0]
    groups = ["a", "a", "a", "a", "b"]
    r = SC.vendor_balanced(vals, groups)
    assert r["mean"] == pytest.approx(-0.05)
    assert r["lo"] < r["mean"] < r["hi"]


def _csv(name):
    p = GEN / "figures" / name
    if not p.exists():
        pytest.skip("run scripts/regenerate_results.py --all first")
    with open(p, encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def test_generated_csv_agrees_with_the_paper_table():
    """Means equal the wild/LOO table's means (the verdict's judge-weighted mean),
    and the source-record point estimate is that same mean."""
    cr = {r["contrast"]: r for r in _csv("fig_cr2_balanced.csv")}
    wl = {r["contrast"]: r for r in _csv("fig_wild_loo.csv")}
    assert set(cr) == {"coherence", "factuality", "preference", "relevance_bal"}
    for c, r in cr.items():
        assert float(r["mean"]) == pytest.approx(float(wl[c]["mean"]), abs=2e-6)
        assert float(r["source_mean"]) == pytest.approx(float(r["mean"]), abs=2e-6)
        assert float(r["source_lo95"]) < float(r["source_mean"]) < float(r["source_hi95"])
        assert float(r["se_cr2"]) >= float(r["se_cr1"]) * 0.99
        assert 1.0 <= float(r["df_bm"]) <= int(r["n_vendors"]) - 1 + 1e-9


def test_generated_vendor_balanced_mean_recomputes_from_cells():
    """Recompute the vendor-balanced mean from the per-judge deltas in
    fig_readability_bar_cells.csv at the 0.90 bar."""
    cr = {r["contrast"]: r for r in _csv("fig_cr2_balanced.csv")}
    cells = _csv("fig_readability_bar_cells.csv")
    key = {"coherence": "coherence", "factuality": "factuality",
           "preference": "preference", "relevance": "relevance_bal"}
    for t, c in key.items():
        by = {}
        for r in cells:
            if r["task"] == t and r["in_090"] == "1":
                by.setdefault(r["vendor"], []).append(float(r["delta"]))
        bal = sum(sum(v) / len(v) for v in by.values()) / len(by)
        assert float(cr[c]["vendor_balanced_mean"]) == pytest.approx(bal, abs=2e-6)


# ---------------------------------------------------------------------------
# wave_a_facts
# ---------------------------------------------------------------------------
def test_placement_audit_matches_the_shipped_templates():
    """The structural audit must describe the templates the builder emits."""
    from dataset_builder_v2 import TEMPLATES
    a = {t["task"]: t for t in json.loads(W.AUDIT.read_text(encoding="utf-8"))}
    for task, tmpls in TEMPLATES.items():
        for k, s in enumerate(tmpls, 1):
            assert a[task]["templates"][f"T{k}"]["skeleton"] == s, (task, k)
    p = W.placement()
    assert p["n_pairs"] == 40
    assert p["rel_t1_query"] > p["rel_t3_query"]
    assert p["rel_t1t3_delta"] == pytest.approx(p["rel_t1_query"] - p["rel_t3_query"], abs=1e-3)


def test_coherence_validity_csv():
    rows = _csv("fig_coherence_validity.csv")
    judges = {r["judge"] for r in rows}
    assert len(judges) == 19
    for r in rows:
        if r["template"] == "all":
            parts = [x for x in rows if x["judge"] == r["judge"] and x["template"] != "all"]
            assert int(r["n"]) == sum(int(x["n"]) for x in parts)
        assert -1.0 <= float(r["spearman_expert_mean"]) <= 1.0
        assert 0.0 <= float(r["exact_acc"]) <= 1.0


def test_call_log_macros_match_raw_files():
    num = (GEN / "numbers.tex").read_text(encoding="utf-8")
    def mac(name):
        import re
        m = re.search(r"\\newcommand\{\\" + name + r"\}\{([^}]*)\}", num)
        if not m:
            pytest.skip("run scripts/regenerate_results.py --all first")
        return int(m.group(1))
    raw = ROOT / "data" / "results_v2" / "raw"
    lines = sum(1 for p in raw.glob("*_*.jsonl") for ln in open(p, encoding="utf-8") if ln.strip())
    assert mac("CallLogLines") == lines
    assert mac("CallLogRows") + mac("CallLogSuperseded") == lines
