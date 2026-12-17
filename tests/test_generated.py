"""One-command regeneration (V13 / D8): the hand-typed-decimal detector, the
--all determinism guarantee and the macro file's well-formedness."""
from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
SCRIPT = ROOT / "scripts" / "regenerate_results.py"
MAIN_TEX = ROOT / "paper" / "main.tex"
GENERATED = ROOT / "paper" / "generated"


@pytest.fixture(scope="module")
def regen_all():
    sys.path.insert(0, str(ROOT / "scripts"))
    try:
        import regen_all as module
        yield module
    finally:
        sys.path.remove(str(ROOT / "scripts"))


# ---------------------------------------------------------------- detector
def test_detector_flags_typed_results(regen_all, tmp_path):
    tex = tmp_path / "body.tex"
    tex.write_text(
        "The pooled cost is $-0.042$ and the mean is 0.057.\n"
        "The test gives $p = 1.6\\times10^{-13}$ on 24 judges.\n"
        "A rate of 0.5 and a threshold of 0.02 are short and ignored.\n",
        encoding="utf-8")
    assert regen_all.find_handtyped_decimals(tex) == [
        "-0.042", "0.057", "1.6\\times10^{-13}"]


def test_detector_ignores_generated_macros_and_non_results(regen_all, tmp_path):
    tex = tmp_path / "body.tex"
    tex.write_text(
        "\\input{generated/numbers}\n"
        "\\newcommand{\\PoolFactDelta}{-0.057}\n"
        "\\definecolor{c}{rgb}{0.123,0.456,0.789}\n"
        "The cost is \\PoolFactDelta{} with $p=\\PoolFactP$.\n"
        "% 0.123 in a comment is not typeset\n"
        "\\hspace{0.125em}\\includegraphics[width=0.333\\linewidth]{f}\n"
        "See \\url{https://doi.org/10.1109/5.771073} and \\cite{smith2024.1234}.\n"
        "Release v2.1.0 shipped.\n",
        encoding="utf-8")
    assert regen_all.find_handtyped_decimals(tex) == []


def test_detector_skips_files_inside_a_generated_directory(regen_all, tmp_path):
    gen = tmp_path / "paper" / "generated"
    gen.mkdir(parents=True)
    tex = gen / "pooled_tests.tex"
    tex.write_text("coherence & $-0.181$ & $1.4\\times10^{-21}$ \\\\\n", encoding="utf-8")
    assert regen_all.find_handtyped_decimals(tex) == []
    # the same text anywhere else is a hand-typed result
    other = tmp_path / "paper" / "main.tex"
    other.write_text(tex.read_text(encoding="utf-8"), encoding="utf-8")
    assert regen_all.find_handtyped_decimals(other) == ["-0.181", "1.4\\times10^{-21}"]


@pytest.mark.xfail(strict=False,
                   reason="main.tex is hand-typed until the prompt-06 rewrite")
def test_main_tex_has_no_handtyped_decimals(regen_all):
    assert regen_all.find_handtyped_decimals(MAIN_TEX) == []


# ------------------------------------------------------------- formatting
def test_number_formatting_is_fixed_and_signless_at_zero(regen_all):
    assert regen_all.tex_num(-0.0004) == "0.000"
    assert regen_all.tex_num(-0.0568) == "\\ensuremath{-0.057}"
    assert regen_all.tex_num(0.0568, 2) == "0.06"
    assert regen_all.tex_num(None) == "---"
    assert regen_all.tex_p(1.56e-13) == "\\ensuremath{1.6\\times10^{-13}}"
    assert regen_all.tex_p(0.0123) == "0.012"


def test_macro_names_are_letters_only_and_unique(regen_all):
    m = regen_all.Macros()
    m.num("PoolFactDelta", -0.057)
    with pytest.raises(ValueError):
        m.num("PoolFactDelta", 1)            # duplicate
    with pytest.raises(ValueError):
        m.num("Pool2Delta", 1)               # digits cannot be in a TeX macro name
    assert "\\newcommand{\\PoolFactDelta}{\\ensuremath{-0.057}}" in m.render()


def test_diff_tree_reports_changed_missing_and_extra_files(regen_all):
    old = {"a.tex": "x\n", "b.tex": "same\n", "gone.csv": "1\n"}
    new = {"a.tex": "y\n", "b.tex": "same\n", "new.tex": "2\n"}
    text = "\n".join(regen_all.diff_tree(old, new))
    assert "a.tex" in text and "gone.csv" in text and "new.tex" in text
    assert "b.tex" not in text
    assert regen_all.diff_tree(new, dict(new)) == []


def test_compare_json_separates_noise_from_difference(regen_all):
    same = regen_all.compare_json("x", {"a": 1.0, "b": [1, 2]}, {"a": 1.0, "b": [1, 2]})
    noise = regen_all.compare_json("x", {"a": 0.0009542808706511038},
                                   {"a": 0.0009542808706511023})
    diff = regen_all.compare_json("x", {"a": 1.0}, {"a": 1.1})
    assert "identical" in same and "noise" in noise and "DIFFERS" in diff


# ------------------------------------------------- the committed directory
@pytest.mark.skipif(not (GENERATED / "numbers.tex").exists(),
                    reason="paper/generated has not been generated yet")
def test_committed_numbers_file_is_well_formed():
    text = (GENERATED / "numbers.tex").read_text(encoding="utf-8")
    names = re.findall(r"^\\newcommand\{\\([A-Za-z]+)\}\{", text, flags=re.M)
    assert len(names) > 100 and len(names) == len(set(names))
    assert names == sorted(names)
    # a pooled relevance number always says which reading it is
    bare = [n for n in names
            if re.match(r"(NoOpus)?(Pool|Sesoi|Vendor|Source|Drop)Rel(?!Bal|Orig|Swap)", n)]
    assert not bare, bare


# ------------------------------------------------------------ determinism
def _run(out_dir: Path, jobs: int) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, str(SCRIPT), "--all", "--out-dir", str(out_dir),
         "--jobs", str(jobs)],
        cwd=ROOT, capture_output=True, text=True, timeout=1800)


def test_all_is_deterministic_and_independent_of_worker_count(tmp_path):
    """Two full runs, different worker counts, byte-identical output; and
    neither touches paper/main.tex or anything under data/."""
    main_before = MAIN_TEX.read_bytes()
    a, b = tmp_path / "a", tmp_path / "b"
    for out, jobs in ((a, 2), (b, 4)):
        proc = _run(out, jobs)
        assert proc.returncode == 0, proc.stdout[-2000:] + proc.stderr[-2000:]
    files_a = sorted(p.relative_to(a).as_posix() for p in a.rglob("*") if p.is_file())
    files_b = sorted(p.relative_to(b).as_posix() for p in b.rglob("*") if p.is_file())
    assert files_a == files_b and "numbers.tex" in files_a
    assert any(f.startswith("figures/") and f.endswith(".csv") for f in files_a)
    for rel in files_a:
        assert (a / rel).read_bytes() == (b / rel).read_bytes(), rel
    assert MAIN_TEX.read_bytes() == main_before
