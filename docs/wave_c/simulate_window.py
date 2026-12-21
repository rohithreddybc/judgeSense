"""Offline simulation of Wave C in credit window 1 (docs/WAVE_C_PREREGISTRATION.md section 8).

    python docs/wave_c/simulate_window.py MINUTES_PER_BATCH OUTPUT_FACTOR [START]

Runs the real scheduler of src/wavec.py on a simulated clock, against its in-memory provider: every
batch takes the same time, input tokens follow the estimate, and output tokens are ASSUMED_OUTPUT
times the factor. START is the Eastern Time of 21 Dec 2026, 08:30 unless given. No
request leaves the machine and nothing is written to disk.
"""
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO), str(REPO / "src")]
from src import wavec  # noqa: E402


def main(minutes: float, factor: float, start: str = "08:30") -> None:
    clock = [wavec._epoch(f"2026-12-21T{start}:00-05:00")]
    window = wavec.Window(clock[0] - 9 * 3600, wavec._epoch("2026-12-21T16:59:00-05:00"))
    est = wavec.estimate()[0]
    files: dict = {}
    wavec._now = lambda: clock[0]
    wavec._log = wavec._beat = lambda *args: None
    wavec._append = lambda recs, path: files.setdefault(str(path), []).extend(recs)
    wavec._load = lambda path: list(files.get(str(path), []))

    class Provider(wavec.MockTransport):
        def answer(self, req):
            r, p = super().answer(req), req["params"]
            spec = next(s for s in wavec.ROSTER["runs"].values() if (s["model"], s["effort"], s["thinking"]) == (
                p["model"], p["output_config"]["effort"], p.get("thinking")))
            r["result"]["message"]["usage"].update(
                output_tokens=int(wavec.ASSUMED_OUTPUT[spec["think_label"]] * factor),
                input_tokens=int(wavec.input_bound(p["messages"][0]["content"]) * est["input_est"] / est["input_bound"]))
            return r

        def create(self, requests):
            bid = super().create(requests)
            self.batches[bid]["ended"] = clock[0] + minutes * 60
            clock[0] += 2
            return bid

        def list_since(self, t):
            return [dict(b, status="ended" if clock[0] >= b["ended"] else "in_progress") for b in super().list_since(t)]

    def sleep(s):
        clock[0] += s

    root, runs, provider = Path("simulation"), wavec.run_order(), Provider()
    why = "all runs finished"
    try:
        for pilot in (True, False):
            wavec.run_batches(runs, root=root, transport=provider, window=window, pilot=pilot, sleep=sleep)
    except wavec.Checkpoint as e:
        why = str(e)
    print(f"{minutes:g} min per batch, output x{factor:g}, start {start} ET: ends {wavec._iso(clock[0] - 5 * 3600)[11:16]} ET, "
          f"spent {wavec.Ledger(root).committed_usd(window)['spent']:.2f} USD; {why}")
    for r in runs:
        print(f"  {r}: {wavec.progress(r, root)['done']} of {len(wavec.planned(r))} calls")


if __name__ == "__main__":
    main(float(sys.argv[1]), float(sys.argv[2]), *sys.argv[3:])
