"""Rebuild every JudgeSense exhibit: python build_all.py [--check]
Reads only paper/generated/figures/*.csv (and data/counts.json); writes vector PDF + PNG to
judgeSense-paper/paper/springer/figures and booktabs .tex to .../springer/tables.
Needs: python >= 3.10, matplotlib, numpy, scipy. Env JS_GEN / JS_OUT / JS_OUT_TABLES override paths.
--check: fail if any figure is not 6.4 cm or 13.1 cm wide or taller than 23.4 cm."""
import subprocess, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
def main():
    scripts = sorted(p for p in HERE.glob("*.py") if p.name.startswith(("fig", "tab")))
    bad = []
    for s in scripts:
        r = subprocess.run([sys.executable, str(s)], cwd=HERE, capture_output=True, text=True)
        print(r.stdout.strip() or f"{s.name}: no output")
        if r.returncode:
            bad.append(s.name); print(r.stderr[-800:], file=sys.stderr)
    if bad:
        print("FAILED:", ", ".join(bad), file=sys.stderr); return 1
    if "--check" in sys.argv:
        from style import OUT, CM
        import re
        for pdf in sorted(OUT.glob("Fig*.pdf")):
            m = re.search(rb"/MediaBox\s*\[\s*0\s+0\s+([\d.]+)\s+([\d.]+)", pdf.read_bytes())
            w, h = float(m.group(1)) / 72 * 2.54, float(m.group(2)) / 72 * 2.54
            print(f"{pdf.name}: {w:.1f} x {h:.1f} cm")
            if abs(w - 6.4) > .05 and abs(w - 13.1) > .05: print("BAD WIDTH", pdf.name); return 1
            if h > 23.4: print("TOO TALL", pdf.name); return 1
    print(f"built {len(scripts)} exhibit scripts"); return 0
if __name__ == "__main__": sys.exit(main())
