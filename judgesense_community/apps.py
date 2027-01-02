"""Assistant apps: headless adapters, share prompts and batched submissions. Standard library only.

Each adapter takes (model, prompt, workdir) and returns
{text, model_reported, input_tokens, output_tokens, ms}; unknown values are None.
No API keys: key variables are removed from the child environment.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import tempfile
import time
import unicodedata
from datetime import datetime, timezone
from pathlib import Path

from . import __version__, batch, core

TIMEOUT = 600
MAX_MISSING = 0.1  # more than 5 of 50 missing answers is too many
MAX_REPLY_CHARS = 6000
DROP_ENV = ("CLAUDECODE", "ANTHROPIC_API_KEY", "OPENAI_API_KEY", "GEMINI_API_KEY", "GOOGLE_API_KEY")
DEFAULT_MODEL = {"claude": "haiku", "codex": "", "antigravity": "", "opencode": "", "copilot": ""}
ANTIGRAVITY_CLI = "agy"


class AppError(RuntimeError):
    pass


def _exec(args: list[str], prompt: str, cwd: str,
          env: dict[str, str] | None = None) -> tuple[str, int]:
    exe = shutil.which(args[0])
    if not exe:
        raise AppError(f"the `{args[0]}` command was not found on this computer")
    source = os.environ if env is None else env
    env = {k: v for k, v in source.items() if k not in DROP_ENV}
    start = time.perf_counter()
    try:
        p = subprocess.run([exe, *args[1:]], input=prompt, capture_output=True, text=True, encoding="utf-8",
                           errors="replace", cwd=cwd, env=env, timeout=TIMEOUT)
    except (OSError, subprocess.TimeoutExpired) as e:
        raise AppError(f"`{args[0]}` failed: {type(e).__name__}") from None
    if p.returncode != 0:
        raise AppError(f"`{args[0]}` exited with code {p.returncode}: {(p.stderr or p.stdout).strip()[-400:]}")
    return p.stdout, int((time.perf_counter() - start) * 1000)


def _result(text, ms, model=None, tokens_in=None, tokens_out=None) -> dict:
    return {"text": str(text or ""), "model_reported": model, "input_tokens": tokens_in,
            "output_tokens": tokens_out, "ms": ms}


def claude(model: str, prompt: str, workdir: str) -> dict:
    args = ["claude", "-p", "--model", model, "--tools", "", "--system-prompt", core.SYSTEM_PROMPT,
            "--safe-mode", "--strict-mcp-config", "--no-session-persistence", "--output-format", "json"]
    out, ms = _exec(args, prompt, workdir)
    try:
        data = json.loads(out)
        if data.get("is_error"):
            raise AppError(f"claude reported an error: {str(data.get('result'))[:300]}")
        usage = data.get("usage") or {}
        parts = [usage.get(k) for k in ("input_tokens", "cache_creation_input_tokens", "cache_read_input_tokens")]
        tokens_in = sum(p for p in parts if isinstance(p, int)) if any(p is not None for p in parts) else None
        used = data.get("modelUsage") or {}
        name = max(used, key=lambda m: used[m].get("outputTokens", 0)) if used else None
        if isinstance(data.get("duration_ms"), int):
            ms = data["duration_ms"]
        return _result(data["result"], ms, name, tokens_in, usage.get("output_tokens"))
    except (ValueError, KeyError, TypeError, AttributeError):
        raise AppError("claude did not return the expected JSON") from None


def codex(model: str, prompt: str, workdir: str) -> dict:
    with tempfile.TemporaryDirectory() as tmp:
        outfile = Path(tmp) / "last.txt"
        args = ["codex", "exec", "--skip-git-repo-check", "--ephemeral", "--ignore-user-config",
                "--sandbox", "read-only", *(["-m", model] if model else []),
                "--output-last-message", str(outfile), "-"]
        _, ms = _exec(args, prompt, workdir)
        if not outfile.is_file():
            raise AppError("codex wrote no reply file")
        return _result(outfile.read_text(encoding="utf-8", errors="replace"), ms)


def antigravity(model: str, prompt: str, workdir: str) -> dict:
    # Stream one user message per process. A share prompt can exceed Windows argv limits.
    settings = {"toolPermission": "strict", "allowNonWorkspaceAccess": False, "useG1Credits": False,
                "permissions": {"deny": [f"{action}(*)" for action in
                                         ("read_file", "write_file", "command", "mcp", "read_url",
                                          "execute_url", "download_url")]}}
    args = [ANTIGRAVITY_CLI, "--no-server", "--mode", "plan", "--disable-slash-commands",
            "--settings", json.dumps(settings), "--input-format", "stream-json", "--output-format",
            "stream-json", *(["--model", model] if model else [])]
    message = {"event": "user", "message": {"content": prompt}}
    out, ms = _exec(args, json.dumps(message) + "\n", workdir)
    try:
        event = json.loads(out.rstrip().splitlines()[-1])
        if event["event"] != "result":
            raise ValueError
        result = event["result"]
        if result["status"] != "SUCCESS":
            raise AppError(f"agy reported {result['status']}")
        reply = result["response"]
        if not isinstance(reply, str) or not reply.strip():
            raise ValueError
        usage = result.get("usage") or {}
        return _result(reply, ms, tokens_in=usage.get("input_tokens"), tokens_out=usage.get("output_tokens"))
    except (ValueError, IndexError, KeyError, TypeError, AttributeError):
        raise AppError("agy did not return the expected result") from None


def opencode(model: str, prompt: str, workdir: str) -> dict:
    # A fresh headless session per batch. An explicit title avoids a separate model call.
    args = ["opencode", "run", "--pure", "--title", "JudgeSense", "--format", "json",
            "--agent", "judgesense", *(["--model", model] if model else [])]
    agent = {"mode": "primary", "prompt": core.SYSTEM_PROMPT, "permission": "deny"}
    config = {"permission": "deny", "agent": {"judgesense": agent}, "share": "disabled"}
    env = {k: v for k, v in os.environ.items() if not k.upper().endswith("_API_KEY")}
    env.update({"OPENCODE_CONFIG_CONTENT": json.dumps(config), "OPENCODE_PERMISSION": '{"*":"deny"}',
                "OPENCODE_DISABLE_PROJECT_CONFIG": "1", "OPENCODE_DISABLE_CLAUDE_CODE": "1",
                "OPENCODE_DISABLE_EXTERNAL_SKILLS": "1"})
    out, ms = _exec(args, prompt, workdir, env)
    # A failed run can exit successfully and leave partial text in the event stream.
    parts, usage = [], None
    try:
        for line in out.split("\n"):
            if not line.strip():
                continue
            if usage is not None:
                raise ValueError
            event = json.loads(line)
            kind = event["type"]
            if kind in ("error", "tool_use"):
                raise AppError(f"opencode reported {kind}")
            if kind == "text":
                parts.append(event["part"]["text"])
            if kind == "step_finish":
                if event["part"]["reason"] != "stop":
                    raise AppError("opencode did not finish normally")
                usage = event["part"].get("tokens") or {}
        reply = "".join(parts)
        if not reply.strip() or usage is None:
            raise ValueError
        return _result(reply, ms, tokens_in=usage.get("input"), tokens_out=usage.get("output"))
    except (ValueError, KeyError, TypeError, AttributeError):
        raise AppError("opencode did not return the expected result") from None


def copilot(model: str, prompt: str, workdir: str) -> dict:
    args = ["copilot", "--silent", "--available-tools", "--deny-tool=read", "--disable-builtin-mcps",
            "--no-custom-instructions", "--prompt", prompt]
    if model:
        args.extend(["--model", model])
    output, ms = _exec(args, "", workdir)
    if not output.strip():
        raise AppError("copilot returned an empty reply")
    return _result(output.strip(), ms)


ADAPTERS = {"copilot": copilot, "claude": claude, "codex": codex, "antigravity": antigravity, "opencode": opencode}


def safe(text, limit: int) -> str:
    """Reduce text to the characters allowed in machine fields."""
    text = re.sub(r"[^\w .,&()'/+:\-]", " ", str(text))
    return re.sub(r" +", " ", text).strip()[:limit]


def free_text(text: str) -> str:
    """University and company: any characters except control characters, at most 150."""
    text = "".join(" " if unicodedata.category(c) in ("Cc", "Cs", "Zl", "Zp") else c for c in str(text or ""))
    return text.strip()[:150]


def clean_reply(text) -> str:
    text = str(text or "")
    if "</think>" in text:
        text = text.rsplit("</think>", 1)[1]
    return text.encode("utf-8", "replace").decode("utf-8")[:MAX_REPLY_CHARS]


def now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def make_id(model: str, github: str, set_name: str, share: int | None) -> str:
    slug = re.sub(r"[^a-z0-9._-]+", "-", model.lower()).lstrip("._-")[:81]
    if len(slug) < 2:
        slug = f"m-{slug or 'x'}"
    return f"{slug}--{github.lower()}--{f's{share}' if set_name == 'share' else set_name}"


def base_submission(set_name, share, github, university, company, mode, model, ai_assistance="none",
                    vendor_tie=False, notes="", found_via="not_said") -> dict:
    return {"schema_version": 1, "id": make_id(model, github, set_name, share), "set": set_name,
            "share": share, "github": github, "university": free_text(university),
            "company": free_text(company), "mode": mode, "app": "", "model": model,
            "model_revision": "unknown", "quantization": "", "server": "", "server_version": "",
            "hardware": "", "temperature": None, "seed": None, "max_tokens": None, "thinking": "app-default",
            "system_prompt_sha256": core.SYSTEM_PROMPT_SHA256, "data_sha256": core.data_digests(set_name),
            "harness_version": __version__, "started_at": now(), "finished_at": "",
            "ai_assistance": ai_assistance, "vendor_tie": bool(vendor_tie), "notes": safe(notes, 300),
            "found_via": found_via,
            "calls": []}


def write_folder(folder: Path, sub: dict, lines: list[dict]) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "replies.jsonl").write_bytes(
        "".join(json.dumps(x, ensure_ascii=False) + "\n" for x in lines).encode("utf-8"))
    (folder / "submission.json").write_bytes(
        (json.dumps(sub, indent=2, ensure_ascii=False) + "\n").encode("utf-8"))


def share_prompts(k: int) -> tuple[str, str]:
    """(prompt for wording a, prompt for wording b) of share k. Deterministic."""
    prompts = batch.plan(core.load_rows("share", k), k)[1]
    return prompts[0], prompts[1]


def build_submission(dest_root, *, mode: str, app: str, model: str, share: int | None, github: str,
                     university: str = "", company: str = "", replies: list[str], calls: list | None = None,
                     ai_assistance: str = "none", notes: str = "", vendor_tie: bool = False,
                     set_name: str = "share", started_at: str | None = None,
                     found_via: str = "not_said") -> Path:
    """Write <dest_root>/community/results/<id>/ from four raw replies (a, b, a_repeat, b_repeat)."""
    if mode not in ("app", "manual"):
        raise ValueError('mode must be "app" or "manual"')
    if not re.fullmatch(r"(?!.*--)[A-Za-z0-9](?:[A-Za-z0-9-]{0,38})", github or ""):
        raise ValueError("The GitHub user name is not valid.")
    model = safe(model, 120)
    if not model:
        raise ValueError("The model name is required.")
    if len(replies) != 4:
        raise ValueError("Exactly four replies are needed: a, b, a repeat, b repeat.")
    share = share if set_name == "share" else None
    rows = core.load_rows(set_name, share)
    ids = batch.plan(rows, share)[0]
    answers = []
    for n, text in enumerate(replies, 1):
        got, missing = batch.parse(text, ids)
        if missing > MAX_MISSING * len(ids):
            raise ValueError(f"Reply {n} is missing {missing} of {len(ids)} item ids. "
                             "Ask again in a new chat and paste the whole reply.")
        answers.append(got)
    sub = base_submission(set_name, share, github, university, company, mode, model, ai_assistance,
                          vendor_tie, notes, found_via)
    calls = calls or [{}] * 4
    sub["calls"] = [{**{k: c.get(k) for k in ("ms", "input_tokens", "output_tokens", "model_reported")},
                     "reply_sha256": hashlib.sha256(str(text).encode("utf-8", "replace")).hexdigest()}
                    for c, text in zip(calls, replies)]
    reported = sorted({c["model_reported"] for c in sub["calls"] if c["model_reported"]})
    sub.update(app=safe(app, 60) or "manual", model_revision=safe(" + ".join(reported), 200) or "unknown",
               finished_at=now(), started_at=started_at or sub["started_at"])
    by_pair = {pid: [clean_reply(answers[n][i]) for n in range(4)] for i, pid in ids.items()}
    lines = [{"pair_id": r["pair_id"], "task": r["task_type"], **dict(zip(core.REPLY_KEYS, by_pair[r["pair_id"]])),
              "finish": [""] * 4, "ms": [0] * 4} for r in rows]
    folder = Path(dest_root) / "community" / "results" / sub["id"]
    write_folder(folder, sub, lines)
    return folder


def write_prompts(root) -> Path:
    """community/prompts/share-NN/prompt-1.txt and prompt-2.txt, LF endings."""
    base = Path(root) / "community" / "prompts"
    for k in range(1, core.SHARES + 1):
        folder = base / f"share-{k:02d}"
        folder.mkdir(parents=True, exist_ok=True)
        for n, text in enumerate(share_prompts(k), 1):
            (folder / f"prompt-{n}.txt").write_bytes(text.replace("\r\n", "\n").encode("utf-8"))
    return base
