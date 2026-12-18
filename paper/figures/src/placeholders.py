"""Synthetic stand-ins for Wave B figure CSVs. NEVER results.

Each function documents the schema the real regenerated CSV must have. The loader
in style.py uses the real file in paper/generated/figures when it exists, so the
exhibit scripts need no edit when Wave B lands. Seeded, so output is stable.
"""
import random

def _rng(): return random.Random(20261217)

def _roster():
    from style import judge_order
    return judge_order()

def make(name):
    return {"fig_thinking.csv": thinking, "fig_waveb.csv": waveb, "fig_x60.csv": x60,
            "fig_equivalence.csv": equivalence, "fig_labels.csv": labels,
            "fig_temp07.csv": temp07}[name]()

def thinking():
    """judge, vendor, cell in {off_preference,off_relevance,on_preference,on_relevance}, order_gap (JSS answer-at-A minus answer-at-B), ci_lo, ci_hi, source in {own,outside}"""
    r, rows = _rng(), []
    for j, v in [("qwen3-8b", "alibaba"), ("qwen3-14b", "alibaba")]:
        for c in ["off_preference", "off_relevance", "on_preference", "on_relevance"]:
            g = r.uniform(0.02, 0.09) * (0.5 if c.startswith("on") else 1)
            rows.append(dict(judge=j, vendor=v, cell=c, order_gap=g, ci_lo=g - 0.03, ci_hi=g + 0.03, source="own"))
            g2 = g + r.uniform(-0.02, 0.02)
            rows.append(dict(judge=j, vendor=v, cell=c, order_gap=g2, ci_lo=g2 - 0.04, ci_hi=g2 + 0.04, source="outside"))
    return rows

def waveb():
    """task, wave_a_mean, pi_lo, pi_hi (Wave A prediction interval), t0, t0_lo, t0_hi, t07, t07_lo, t07_hi, vb_mean (vendor-balanced Wave B mean at T0)"""
    r, rows = _rng(), []
    for t, m in [("coherence", -0.18), ("factuality", -0.057), ("preference", -0.045), ("relevance", -0.042)]:
        d = lambda: r.uniform(-0.02, 0.02)
        a, b = m + d(), m + d()
        rows.append(dict(task=t, wave_a_mean=m, pi_lo=m - 0.07, pi_hi=m + 0.07,
                         t0=a, t0_lo=a - 0.04, t0_hi=a + 0.04, t07=b, t07_lo=b - 0.04, t07_hi=b + 0.04, vb_mean=a + d()))
    return rows

def x60():
    """task, pair (e.g. AB), jss (JSS of that template pair), ceiling (repeat agreement of the task): ten template pairs per task from five templates"""
    r, rows = _rng(), []
    import itertools
    for t, base in [("coherence", 0.78), ("factuality", 0.9), ("preference", 0.92), ("relevance", 0.93)]:
        for a, b in itertools.combinations("ABCDE", 2):
            rows.append(dict(task=t, pair=a + b, jss=base - r.uniform(0, 0.08), ceiling=base + 0.06))
    return rows

def equivalence():
    """kind in {paraphrase,decoy}, rating (1..5 equivalence), share (of ratings of that kind), n_ratings, n_raters"""
    paraphrase = [0.01, 0.03, 0.08, 0.28, 0.60]
    decoy = [0.62, 0.22, 0.10, 0.04, 0.02]
    return [dict(kind=k, rating=i + 1, share=s, n_ratings=600, n_raters=2) for k, v in (("paraphrase", paraphrase), ("decoy", decoy)) for i, s in enumerate(v)]

def labels():
    """judge, task in {coherence,factuality}, label, share"""
    r, rows = _rng(), []
    for j in _roster():
        w = [r.random() for _ in range(5)]; s = sum(w)
        for k in range(5): rows.append(dict(judge=j, task="coherence", label=str(k + 1), share=w[k] / s))
        p = r.uniform(0.3, 0.7)
        rows += [dict(judge=j, task="factuality", label="accurate", share=p), dict(judge=j, task="factuality", label="inaccurate", share=1 - p)]
    return rows

def temp07():
    """judge, vendor, task, delta_t0, delta_t07"""
    r, rows = _rng(), []
    for j, v in [("local-1", "alibaba"), ("local-2", "meta"), ("local-3", "mistral"), ("local-4", "google")]:
        for t in ["coherence", "factuality", "preference", "relevance"]:
            d0 = r.uniform(-0.2, -0.02)
            rows.append(dict(judge=j, vendor=v, task=t, delta_t0=d0, delta_t07=d0 * r.uniform(0.3, 0.7)))
    return rows
