"""Command line: python -m judgesense_community go"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

from . import __version__, apps, board, core, onepaste, run, submit, suggest, validate


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="python -m judgesense_community",
                                description="Run a judge on JudgeSense and share the result. No API keys.")
    p.add_argument("--version", action="version", version=__version__)
    sp = p.add_subparsers(dest="command", required=True)
    for name, text in (("go", "guided: pick an engine, run a share, check it, submit it"),
                       ("run", "the same as go, without submitting")):
        r = sp.add_parser(name, help=text)
        engine = r.add_mutually_exclusive_group()
        engine.add_argument("--app", choices=sorted(apps.ADAPTERS), help="your own assistant app")
        engine.add_argument("--local-model", help="a model on this computer")
        engine.add_argument("--manual", nargs="?", const="manual", metavar="ASSISTANT",
                            help="copy and paste into any chat")
        r.add_argument("--model", help="model name for --app or --manual")
        r.add_argument("--share", type=int, choices=range(1, core.SHARES + 1), metavar="1-10")
        r.add_argument("--set", dest="set_name", default="share", choices=["smoke", "share", "full"])
        r.add_argument("--github", help="your GitHub user name")
        r.add_argument("--university", help="optional")
        r.add_argument("--company", help="optional")
        r.add_argument("--server", default="ollama", choices=["ollama", "openai"])
        r.add_argument("--base-url", help="local server only (localhost or 127.0.0.1)")
        r.add_argument("--think", default="off", choices=["on", "off"])
        r.add_argument("--ai-assistance", default="none", choices=["none", "setup", "full"])
        r.add_argument("--vendor-tie", action="store_true", help="you have a tie to the model's vendor")
        r.add_argument("--notes", help="why you ran this, in your own words (public)")
        r.add_argument("--found-via", choices=validate.FOUND_VIA,
                       help="how you came to the project (public)")
        r.add_argument("--yes", action="store_true", help="do not ask for confirmation")
        r.add_argument("--no-submit", action="store_true")
    suggestions = sp.add_parser("suggest", help="list models nobody has run yet, smallest first")
    suggestions.add_argument("--json", action="store_true", help="print suggestions as JSON")
    suggestions.add_argument("--max-gb", type=float, help="maximum model size in GB, inclusive")
    q = sp.add_parser("prompts", help="write the paste-ready prompts of all 10 shares")
    q.add_argument("--root", default=str(core.REPO_ROOT), help="default: this repository")
    v = sp.add_parser("validate", help="check a run folder")
    v.add_argument("path")
    v.add_argument("--author", help="GitHub name of the pull request author")
    s = sp.add_parser("score", help="print the metrics of a run folder (needs numpy)")
    s.add_argument("path")
    b = sp.add_parser("board", help="rebuild the leaderboard (needs numpy)")
    b.add_argument("--root", default=str(core.REPO_ROOT), help="default: this repository")
    u = sp.add_parser("submit", help="open a pull request with a run folder")
    u.add_argument("path")
    u.add_argument("--yes", action="store_true")
    return p


def _gh_login() -> str:
    try:
        p = subprocess.run(["gh", "api", "user", "--jq", ".login"], capture_output=True, text=True, timeout=15)
        return p.stdout.strip() if p.returncode == 0 else ""
    except (OSError, subprocess.SubprocessError):
        return ""


def _menu(a, ask) -> None:
    """Fill in the engine from a numbered menu of what this computer has."""
    options = [(f"{name} app, your own login: about 4 messages", "app", name)
               for name in apps.ADAPTERS if shutil.which(apps.ANTIGRAVITY_CLI if name == "antigravity" else name)]
    options += [(f"local model {m}: about 200 short local calls, free", "local_model", m)
                for m in run.ollama_models(a.base_url or run.OLLAMA_URL)]
    options.append(("any chat (ChatGPT, Gemini, ...): copy and paste 4 messages", "manual", "manual"))
    for i, (label, _, _) in enumerate(options, 1):
        print(f"  {i}. {label}")
    choice = ""
    while not (choice.isdigit() and 1 <= int(choice) <= len(options)):
        choice = ask("Choose a number: ").strip()
    _, attr, value = options[int(choice) - 1]
    setattr(a, attr, value)
    if attr == "manual":
        a.manual = ask("Which assistant will you paste into? ").strip() or "manual"


def go(a, submit_after: bool, ask=input, root: Path = core.REPO_ROOT) -> int:
    interactive = sys.stdin is not None and sys.stdin.isatty()
    submit_after = submit_after and not a.no_submit and a.set_name != "smoke"
    if interactive and not (a.app or a.local_model or a.manual):
        _menu(a, ask)
    if not a.github:
        default = _gh_login()
        if interactive and not (a.yes and default):
            a.github = ask(f"GitHub user name{f' [{default}]' if default else ''}: ").strip() or default
        else:
            a.github = default
    if interactive and a.manual and not a.model:
        a.model = ask("Model name as the chat shows it: ").strip()
    missing = []
    if not (a.app or a.local_model or a.manual):
        missing.append("an engine: --app, --local-model or --manual")
    if not a.github:
        missing.append("--github")
    if a.manual and not a.model:
        missing.append("--model")
    if not interactive and submit_after and not a.yes:
        missing.append("--yes or --no-submit")
    if missing:
        print("Missing: " + "; ".join(missing), file=sys.stderr)
        return 2
    if interactive and not a.yes:  # an assistant passes --yes and cannot answer questions
        if a.university is None:
            a.university = ask("University (press Enter to skip): ")
        if a.company is None:
            a.company = ask("Company (press Enter to skip): ")
    if a.app:
        mode, name = "app", a.app
        model = a.model or apps.DEFAULT_MODEL[a.app] or f"{a.app}-default"
    elif a.local_model:
        mode, name, model = "local", "", a.local_model
    else:
        mode, name, model = "manual", apps.safe(a.manual, 60) or "manual", apps.safe(a.model, 120)
    share = a.share
    if a.set_name == "share" and share is None:
        share = suggest.next_share({"mode": mode, "app": name, "model": model}, a.github, root)
        print(f"Your share: {share} of {core.SHARES}")
    folder = run.run(mode, model, a.github, a.set_name, share, a.university or "", a.company or "",
                     name, a.server, a.base_url, a.think, None, a.ai_assistance, a.vendor_tie, a.notes or "",
                     root=root, wait=ask if interactive else None, found_via=a.found_via or "not_said")
    errors = validate.validate_dir(folder, a.github, folder.parent, allow_smoke=a.set_name == "smoke")
    if errors:
        print("\n".join(f"ERROR: {e}" for e in errors))
        return 1
    if submit_after:
        submit.submit(folder, a.yes, ask=ask)
    else:
        print(submit.summary(folder))
        if a.set_name != "smoke":
            print(f"To share it: python -m judgesense_community submit {folder.as_posix()}")
    return 0


def _print_scores(scores: dict) -> None:
    if not scores:
        return
    labels = {
        "jss": "JSS", "ceiling": "Ceiling", "delta": "Delta", "ci_low": "CI low", "ci_high": "CI high",
        "n_rows": "Rows", "unparseable_rate": "Unparsed", "accuracy": "Accuracy",
        "content_following": "Following", "passes_floor": "Pass",
    }
    rows = [["Task", *labels.values()]]
    for task, metrics in scores.items():
        values = (metrics[key] for key in labels)
        rows.append([task] + [str(round(v, 4) if isinstance(v, float) else v) for v in values])

    widths = [max(map(len, column)) for column in zip(*rows)]
    rows.insert(1, ["-" * width for width in widths])
    for row in rows:
        cells = [cell.rjust(width) for cell, width in zip(row, widths)]
        cells[0] = row[0].ljust(widths[0])
        print("  ".join(cells))


def main(argv=None) -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    a = parser().parse_args(argv)
    try:
        if a.command in ("board", "prompts") and not Path(a.root).exists():
            raise ValueError(f"Root folder does not exist: {a.root}")
        if a.command in ("go", "run"):
            return go(a, a.command == "go")
        if a.command == "suggest":
            if a.max_gb is not None and not a.max_gb > 0:
                print("ERROR: --max-gb needs a number above 0.", file=sys.stderr)
                return 2
            models = suggest.suggest()
            if a.max_gb is not None:
                models = [m for m in models if m["size_gb"] <= a.max_gb]
            if a.json:
                print(json.dumps(models))
                return 0
            if a.max_gb is not None and not models:
                print(f"No suggestions of {a.max_gb:g} GB or less.")
                return 0
            for m in models:
                print(f"{m['model']}  {m['size_gb']} GB  {m.get('fits', '')}")
            if not models:
                print("No suggestions left. Any model your computer can run is welcome.")
        elif a.command == "prompts":
            print(f"Wrote {apps.write_prompts(a.root).as_posix()}/")
            onepaste.write_asks(a.root)
        elif a.command == "validate":
            path = Path(a.path).resolve()
            existing = path.parent if path.parent.name == "results" else core.REPO_ROOT / "community" / "results"
            errors = validate.validate_dir(a.path, a.author, existing)
            for e in errors:
                print(f"ERROR: {e}")
            print("Valid." if not errors else f"{len(errors)} problem(s) found.")
            return 1 if errors else 0
        elif a.command == "score":
            errors = validate.validate_dir(a.path, allow_smoke=True)
            if errors:
                print("\n".join(f"ERROR: {e}" for e in errors))
                return 1
            sub = validate.load_submission(a.path)
            rows = {r["pair_id"]: r for r in core.load_rows(sub["set"], sub["share"])}
            replies = {r["pair_id"]: r for r in validate.load_replies(a.path)}
            _print_scores(core.score(rows, replies, core.SET_TASKS[sub["set"]]))
        elif a.command == "board":
            data = board.build(a.root)
            print(f"{len(data['runs'])} community run(s). Wrote {(Path(a.root) / 'community').as_posix()}/")
        elif a.command == "submit":
            submit.submit(a.path, a.yes)
    except ModuleNotFoundError as e:
        if a.command not in ("score", "board") or e.name != "numpy":
            raise
        print("ERROR: this command needs numpy. Install it with: "
              "python -m pip install numpy", file=sys.stderr)
        return 1
    except run.Missing as e:
        print(f"Next step: {e}", file=sys.stderr)
        return 2
    except (run.RunError, submit.SubmitError, ValueError, OSError) as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 1
    except (KeyboardInterrupt, EOFError):
        print("Stopped. Run the same command again to resume.", file=sys.stderr)
        return 130
    return 0


if __name__ == "__main__":
    sys.exit(main())
