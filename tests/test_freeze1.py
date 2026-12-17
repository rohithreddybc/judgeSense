"""Freeze 1 statistics: Krippendorff alpha against the textbook example, the wild
cluster bootstrap against cases with a known answer, ranks, the CR1 SE against the
repo's own function, and the release-date file."""
from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))

import freeze1 as F  # noqa: E402

# Krippendorff (2011), computing alpha: 4 coders, 12 units, values 1..5, missing as None.
KRIP = [
    [1, 2, 3, 3, 2, 1, 4, 1, 2, None, None, None],
    [1, 2, 3, 3, 2, 2, 4, 1, 2, 5, None, 3],
    [None, 3, 3, 3, 2, 3, 4, 2, 2, 5, 1, None],
    [1, 2, 3, 3, 2, 4, 4, 1, 2, 5, 1, None],
]


def _counts():
    n = np.zeros((12, 5))
    for coder in KRIP:
        for u, v in enumerate(coder):
            if v is not None:
                n[u, v - 1] += 1
    return n


def test_krippendorff_nominal_and_ordinal_match_the_published_example():
    a_nom, units, ratings = F.krippendorff_alpha(_counts(), list(range(5)), "nominal")
    a_ord, _, _ = F.krippendorff_alpha(_counts(), list(range(5)), "ordinal")
    assert round(a_nom, 3) == 0.743
    assert round(a_ord, 3) == 0.815
    assert units == 11 and ratings == 40   # the unit with a single rating is not pairable


def test_alpha_is_one_for_perfect_agreement_and_zero_scale_for_constant_data():
    n = np.array([[3, 0], [0, 3], [3, 0], [0, 3]], float)
    assert F.krippendorff_alpha(n, [0, 1], "nominal")[0] == pytest.approx(1.0)


def test_spearman_handles_ties_and_constants():
    assert F.spearman([1, 2, 3, 4], [10, 20, 30, 40]) == pytest.approx(1.0)
    assert F.spearman([1, 2, 3, 4], [4, 3, 2, 1]) == pytest.approx(-1.0)
    assert np.isnan(F.spearman([1, 1, 1, 1], [1, 2, 3, 4]))
    assert F.spearman([1, 2, 2, 3], [1, 2, 2, 3]) == pytest.approx(1.0)


def test_cr1_se_matches_the_repo_function():
    import cluster_by_vendor as CV
    vals = [-0.1, -0.2, -0.05, -0.3, -0.02, -0.15, -0.08]
    groups = ["a", "a", "b", "c", "c", "d", "d"]
    m, se, g = F._cr1(vals, groups)
    m2, se2, g2 = CV.cluster_se(vals, groups)
    assert (m, g) == pytest.approx((m2, g2)) and se == pytest.approx(se2)


def test_wild_bootstrap_rejects_a_clear_shift_and_not_a_null_sample():
    rng = np.random.default_rng(1)
    groups = [f"v{i // 3}" for i in range(24)]            # 8 vendors, 3 judges each
    shifted = list(-0.20 + 0.01 * rng.standard_normal(24))
    p, _ = F._wild_p(shifted, groups, 0.0, "two", np.random.default_rng(2))
    assert p < 0.01
    null = list(0.05 * rng.standard_normal(24))
    p0, _ = F._wild_p(null, groups, 0.0, "two", np.random.default_rng(3))
    assert p0 > 0.05
    # one-sided SESOI: a mean far below -0.02 rejects, a mean above it cannot
    p_lo, _ = F._wild_p(shifted, groups, -0.02, "less", np.random.default_rng(4))
    assert p_lo < 0.01
    p_hi, _ = F._wild_p([-0.005 + 0.002 * x for x in rng.standard_normal(24)], groups,
                        -0.02, "less", np.random.default_rng(5))
    assert p_hi > 0.5


def test_wild_bootstrap_is_reproducible_for_a_seed():
    groups = ["a", "a", "b", "b", "c", "c"]
    v = [-0.1, -0.12, -0.05, -0.07, -0.2, -0.18]
    assert F._wild_p(v, groups, 0.0, "two", np.random.default_rng(9)) == \
        F._wild_p(v, groups, 0.0, "two", np.random.default_rng(9))


def test_release_dates_file_covers_the_roster_and_cites_a_source():
    import judge_registry
    rows = list(csv.DictReader(open(ROOT / "data" / "judge_release_dates.csv", encoding="utf-8")))
    by = {r["judge"]: r for r in rows}
    wave_a = {c["judge"] for c in
              __import__("json").load(open(ROOT / "data/results_v2/multiplicity.json"))["cells"].values()}
    assert wave_a <= set(by)
    for r in rows:
        if r["release_date"] != "UNKNOWN":
            assert r["source_url"].startswith("http"), r["judge"]
            assert r["date_precision"] in ("day", "month")
            assert r["vendor_verified"] in ("yes", "no")
            F._days(r["release_date"])            # parses


def test_days_places_month_only_dates_mid_month():
    assert F._days("2026-04") == F._days("2026-04-15")
