"""Pairwise colour checks for the vendor palette: CIE76 delta-E under normal vision and simulated deuteranopia, protanopia, tritanopia
(Machado et al. 2009, severity 1.0, applied in linear sRGB), and greyscale delta-L*. Prints the minimum of each and the closest pair.
Colour is never the only channel (a distinct marker per vendor), so these numbers bound the colour channel only."""
import itertools, sys
import numpy as np
from style import VENDORS, VENDOR_STYLE, VENDOR_LABEL
M = {"deuteranopia": [[0.367322, 0.860646, -0.227968], [0.280085, 0.672501, 0.047413], [-0.011820, 0.042940, 0.968881]],
     "protanopia": [[0.152286, 1.052583, -0.204868], [0.114503, 0.786281, 0.099216], [-0.003882, -0.048116, 1.051998]],
     "tritanopia": [[1.255528, -0.076749, -0.178779], [-0.078411, 0.930809, 0.147602], [0.004733, 0.691367, 0.303900]]}
def lin(c): c = np.asarray(c, float); return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
def delin(c): c = np.clip(c, 0, 1); return np.where(c <= 0.0031308, c * 12.92, 1.055 * c ** (1 / 2.4) - 0.055)
def lab(rgb_lin):
    X = np.array([[0.4124, 0.3576, 0.1805], [0.2126, 0.7152, 0.0722], [0.0193, 0.1192, 0.9505]]) @ rgb_lin
    w = np.array([0.95047, 1, 1.08883]); f = lambda t: np.where(t > 216 / 24389, np.cbrt(t), (24389 / 27 * t + 16) / 116)
    fx, fy, fz = f(X / w); return np.array([116 * fy - 16, 500 * (fx - fy), 200 * (fy - fz)])
def rgb(h): return np.array([int(h[i:i + 2], 16) / 255 for i in (1, 3, 5)])
def main():
    cols = {v: lin(rgb(VENDOR_STYLE[v][0])) for v in VENDORS}
    out = {}
    for name, f in [("normal", lambda c: c)] + [(k, (lambda m: lambda c: np.clip(np.array(m) @ c, 0, 1))(m)) for k, m in M.items()]:
        d = {(a, b): float(np.linalg.norm(lab(f(cols[a])) - lab(f(cols[b])))) for a, b in itertools.combinations(VENDORS, 2)}
        k = min(d, key=d.get); out[name] = (d[k], k)
    L = {v: float(lab(cols[v])[0]) for v in VENDORS}
    dl = {(a, b): abs(L[a] - L[b]) for a, b in itertools.combinations(VENDORS, 2)}; k = min(dl, key=dl.get)
    for n, (v, p) in out.items(): print(f"min dE76 {n:13s} {v:5.1f}  ({VENDOR_LABEL[p[0]]} / {VENDOR_LABEL[p[1]]})")
    print(f"min dL* greyscale     {dl[k]:5.1f}  ({VENDOR_LABEL[k[0]]} / {VENDOR_LABEL[k[1]]})")
    print("L*:", {VENDOR_LABEL[v]: round(L[v]) for v in VENDORS})
    print("pairs under dL* 8:", sorted(f"{VENDOR_LABEL[a]}/{VENDOR_LABEL[b]} {x:.1f}" for (a, b), x in dl.items() if x < 8))
if __name__ == "__main__": main()
