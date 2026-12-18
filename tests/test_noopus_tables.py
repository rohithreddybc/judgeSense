"""The Opus-excluded pooled, vendor-clustered and threshold tables agree with the
reduced-roster run (opus_excluded.tex) and with ERRATA section 11."""
from pathlib import Path

import pytest

GEN = Path(__file__).resolve().parent.parent / "paper" / "generated"
FILES = ("noopus_pooled.tex", "noopus_vendor.tex", "noopus_threshold.tex", "opus_excluded.tex")
TASKS = ("coherence", "factuality", "preference", "relevance")


def _cells(name):
    """{task: [cells]} for the body rows of a generated table."""
    out = {}
    for line in (GEN / name).read_text(encoding="utf-8").splitlines():
        cells = [c.strip().rstrip("\\").strip() for c in line.split("&")]
        task = cells[0].split(" (")[0].split(",")[0].lower()
        if len(cells) > 3 and task in TASKS and task not in out:
            out[task] = cells
    return out


@pytest.mark.skipif(not all((GEN / f).exists() for f in FILES),
                    reason="paper/generated has not been regenerated yet")
def test_noopus_tables_match_reduced_run_and_errata():
    ref = _cells("opus_excluded.tex")            # n, Mean, p without the judge: cells 5, 6, 7
    assert ref["relevance"][7] == "0.016"        # ERRATA 11: p 0.0144 to 0.0160
    pooled, vendor, thr = (_cells(f) for f in FILES[:3])
    for t in TASKS:
        n, mean = ref[t][5], ref[t][6]
        assert pooled[t][1].strip("$") == n and thr[t][1].strip("$") == n, t
        assert vendor[t][0].endswith(f"({n})"), t
        assert pooled[t][3] == mean == thr[t][3] == vendor[t][1], t
    # the n without the judge is one less where the judge was readable, equal on preference
    assert [pooled[t][1].strip("$") for t in TASKS] == ["18", "23", "20", "23"]
    assert [v[-1] for v in (vendor[t] for t in TASKS)] == [
        r"\textbf{robust}", r"\textbf{\shortstack[l]{vendor-\\sensitive}}", r"\textbf{fragile}", r"\textbf{fragile}"]
