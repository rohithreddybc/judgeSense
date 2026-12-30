"""Validation of a submission folder. All content is treated as hostile."""

from __future__ import annotations

import json
import os
import re
import stat
import unicodedata
from datetime import datetime, timedelta, timezone
from pathlib import Path

from . import core
from .apps import make_id

MAX_SUBMISSION = 20 * 1024
MAX_REPLIES = 8 * 1024 * 1024
MAX_REPLY_CHARS = 6000
MAX_TOKENS = 1024
FILE_NAMES = ("replies.jsonl", "submission.json")
ID_RE = re.compile(r"[a-z0-9][a-z0-9._-]{1,80}--[a-z0-9](?:[a-z0-9-]{0,38})--(s(?:[1-9]|10)|full|smoke)")
HANDLE_RE = re.compile(r"(?!.*--)[A-Za-z0-9](?:[A-Za-z0-9-]{0,38})")
SAFE_RE = re.compile(r"[\w .,&()'/+:\-]*")
ROW_KEYS = {"pair_id", "task", "finish", "ms", *core.REPLY_KEYS}
CALL_KEYS = {"ms", "input_tokens", "output_tokens", "model_reported", "reply_sha256"}
SAFE_TEXT = {"model": 120, "model_revision": 200, "quantization": 40, "server": 20, "server_version": 60,
             "app": 60, "hardware": 200, "notes": 300, "harness_version": 20}
OPEN_TEXT = ("university", "company")  # free text, escaped wherever it is shown
SUB_KEYS = {"schema_version", "id", "set", "share", "github", "mode", "calls", "temperature", "seed",
            "max_tokens", "thinking", "system_prompt_sha256", "data_sha256", "started_at", "finished_at",
            "ai_assistance", "vendor_tie", *SAFE_TEXT, *OPEN_TEXT}

# Added after launch, so a run made with the first version may lack it.
OPTIONAL_KEYS = {"found_via"}
FOUND_VIA = ("knows_maintainer", "invited", "found_it", "not_said")


class Bad(ValueError):
    pass


def is_control(ch: str) -> bool:
    return unicodedata.category(ch) in ("Cc", "Cs", "Zl", "Zp")


def _no_dupes(pairs):
    d = dict(pairs)
    if len(d) != len(pairs):
        raise Bad("duplicate key in a JSON object")
    return d


def _no_const(name):
    raise Bad(f"{name} is not valid JSON")


def strict_json(text: str):
    try:
        return json.loads(text, object_pairs_hook=_no_dupes, parse_constant=_no_const)
    except RecursionError:
        raise Bad("JSON is nested too deeply") from None


def _count(v) -> bool:
    return type(v) is int and v >= 0


def _is_link(p: Path) -> bool:
    return p.is_symlink() or getattr(os.path, "isjunction", lambda _: False)(p)


def _read(path: Path, limit: int) -> str:
    if _is_link(path) or not stat.S_ISREG(path.lstat().st_mode):
        raise Bad(f"{path.name} must be a regular file, not a link or folder")
    if path.stat().st_size > limit:
        raise Bad(f"{path.name} is larger than the {limit} byte limit")
    with open(path, "rb") as fh:
        data = fh.read(limit + 1)
    if len(data) > limit:
        raise Bad(f"{path.name} is larger than the {limit} byte limit")
    try:
        return data.decode("utf-8")
    except UnicodeDecodeError:
        raise Bad(f"{path.name} is not valid UTF-8") from None


def load_submission(folder) -> dict:
    sub = strict_json(_read(Path(folder) / "submission.json", MAX_SUBMISSION))
    if not isinstance(sub, dict):
        raise Bad("submission.json must contain one JSON object")
    return sub


def load_replies(folder) -> list[dict]:
    rows = []
    # split on newline only: U+2028 may appear inside a JSON string
    for n, line in enumerate(_read(Path(folder) / "replies.jsonl", MAX_REPLIES).split("\n"), 1):
        if not line.strip():
            continue
        if len(rows) >= 5000:
            raise Bad("replies.jsonl has too many lines")
        try:
            rows.append(strict_json(line))
        except ValueError as e:
            raise Bad(f"replies.jsonl line {n} is not strict JSON: {str(e)[:100]}") from None
    return rows


def _time(value) -> datetime:
    if not isinstance(value, str) or not re.fullmatch(
            r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d(\.\d{1,6})?(Z|\+00:00)", value):
        raise ValueError
    return datetime.fromisoformat(value.replace("Z", "+00:00"))


def _call_ok(c) -> bool:
    if not (isinstance(c, dict) and set(c) == CALL_KEYS):
        return False
    name, sha = c["model_reported"], c["reply_sha256"]
    return (all(c[k] is None or _count(c[k]) for k in ("ms", "input_tokens", "output_tokens"))
            and (name is None or (isinstance(name, str) and len(name) <= 120 and bool(SAFE_RE.fullmatch(name))))
            and (sha is None or (isinstance(sha, str) and bool(re.fullmatch("[0-9a-f]{64}", sha)))))


def check_submission(sub: dict, folder_name: str, author: str | None, allow_smoke: bool) -> list[str]:
    errors: list[str] = []
    if SUB_KEYS - set(sub):
        errors.append(f"submission.json is missing keys: {', '.join(sorted(SUB_KEYS - set(sub)))}")
    extra = set(sub) - SUB_KEYS - OPTIONAL_KEYS
    if extra:
        errors.append(f"submission.json has {len(extra)} unexpected key(s)")
    if errors:
        return errors
    mode, set_name, share = sub["mode"], sub["set"], sub["share"]
    if mode not in ("local", "app", "manual"):
        return ['mode must be "local", "app" or "manual"']
    if set_name not in (("share", "full", "smoke") if allow_smoke else ("share", "full")):
        return ["set must be share or full (smoke runs are only a local check and cannot be submitted)"]
    if set_name == "full" and mode != "local":
        errors.append("the full set can only be run with a local model")
    if set_name == "share":
        if type(share) is not int or not 1 <= share <= core.SHARES:
            return errors + ["share must be a number from 1 to 10"]
    elif share is not None:
        errors.append("share must be null for this set")
    for key, limit in SAFE_TEXT.items():
        v = sub[key]
        if not isinstance(v, str) or len(v) > limit or not SAFE_RE.fullmatch(v):
            errors.append(f"{key} must be text of at most {limit} characters using only letters, digits, "
                          "spaces and . , & ( ) ' / + : - _")
    for key in ("model", "model_revision", "harness_version"):
        if not str(sub[key]).strip():
            errors.append(f"{key} is required")
    for key in OPEN_TEXT:
        v = sub[key]
        if not isinstance(v, str) or len(v) > 150 or any(map(is_control, v)):
            errors.append(f"{key} must be at most 150 characters on one line (it may be empty)")
    if type(sub["schema_version"]) is not int or sub["schema_version"] != 1:
        errors.append("schema_version must be 1")
    gh, sid = sub["github"], sub["id"]
    if not isinstance(gh, str) or not HANDLE_RE.fullmatch(gh):
        errors.append("github must be a valid GitHub user name")
    elif author is not None and gh.lower() != author.lower():
        errors.append("github does not match the pull request author; submit only your own runs")
    if not isinstance(sid, str) or not ID_RE.fullmatch(sid):
        errors.append("id must look like <model>--<github handle>--s<share> or --full")
    else:
        if sid != folder_name:
            errors.append("id does not match the folder name")
        if isinstance(gh, str) and isinstance(sub["model"], str) and sid != make_id(sub["model"], gh, set_name, share):
            errors.append("id does not match the model, GitHub handle and share")
    if mode == "local":
        for key, want in (("temperature", 0), ("seed", 0), ("max_tokens", MAX_TOKENS)):
            v = sub[key]
            if type(v) not in (int, float) or v != want:
                errors.append(f"{key} must be {want}")
        if sub["thinking"] not in ("on", "off", "none"):
            errors.append('thinking must be "on", "off" or "none"')
        if sub["app"] != "" or sub["server"] not in ("ollama", "openai") or not sub["quantization"]:
            errors.append("a local run needs server ollama or openai, a quantization and an empty app")
        if sub["calls"] != []:
            errors.append("calls must be empty for local runs")
    else:
        if any(sub[k] is not None for k in ("temperature", "seed", "max_tokens")) or sub["thinking"] != "app-default":
            errors.append('app runs need null temperature, seed and max_tokens and thinking "app-default"')
        if mode == "app" and sub["app"] not in ("claude", "codex"):
            errors.append("app must be claude or codex")
        if mode == "manual" and not str(sub["app"]).strip():
            errors.append("app must name the assistant you used")
        calls = sub["calls"]
        if not (isinstance(calls, list) and len(calls) == 4 and all(map(_call_ok, calls))):
            errors.append(f"calls must list 4 entries with the keys {', '.join(sorted(CALL_KEYS))}")
        elif mode == "app" and all(c["ms"] is None for c in calls):
            errors.append("no call has a duration, which a real run would have")
    if sub["ai_assistance"] not in ("none", "setup", "full"):
        errors.append('ai_assistance must be "none", "setup" or "full"')
    if sub.get("found_via", "not_said") not in FOUND_VIA:
        errors.append("found_via must be one of " + ", ".join(FOUND_VIA))
    if type(sub["vendor_tie"]) is not bool:
        errors.append("vendor_tie must be true or false")
    if sub["system_prompt_sha256"] != core.SYSTEM_PROMPT_SHA256:
        errors.append("system_prompt_sha256 does not match the pinned system prompt")
    if sub["data_sha256"] != core.data_digests(set_name):
        errors.append("data_sha256 does not match the pinned data for this set")
    try:
        start, end = _time(sub["started_at"]), _time(sub["finished_at"])
        if end < start:
            errors.append("finished_at is earlier than started_at")
        if end > datetime.now(timezone.utc) + timedelta(days=1):
            errors.append("finished_at is in the future; check your computer clock")
    except ValueError:
        errors.append("started_at and finished_at must be UTC ISO times such as 2026-01-31T12:00:00Z "
                      "(an empty finished_at means the run did not finish)")
    return errors


def check_rows(rows: list, expected_rows: list[dict], mode: str) -> list[str]:
    errors: list[str] = []
    expected = {r["pair_id"]: r for r in expected_rows}
    seen: set[str] = set()
    all_ms: set[int] = set()
    for n, row in enumerate(rows, 1):
        if len(errors) >= 10:
            break
        where = f"replies.jsonl row {n}"
        if not isinstance(row, dict) or set(row) != ROW_KEYS:
            errors.append(f"{where}: keys must be exactly {', '.join(sorted(ROW_KEYS))}")
            continue
        pid = row["pair_id"]
        if not isinstance(pid, str) or pid not in expected:
            errors.append(f"{where}: pair_id is not part of this set or share")
            continue
        if pid in seen:
            errors.append(f"{where}: pair_id {pid} appears twice")
        seen.add(pid)
        if row["task"] != expected[pid]["task_type"]:
            errors.append(f"{where}: task does not match {pid}")
        if not all(isinstance(row[k], str) and len(row[k]) <= MAX_REPLY_CHARS for k in core.REPLY_KEYS):
            errors.append(f"{where}: replies must be strings of at most {MAX_REPLY_CHARS} characters")
        fin, ms = row["finish"], row["ms"]
        if not (isinstance(fin, list) and len(fin) == 4 and all(isinstance(x, str) and len(x) <= 40 for x in fin)):
            errors.append(f"{where}: finish must be a list of 4 short strings")
        if not (isinstance(ms, list) and len(ms) == 4 and all(map(_count, ms))):
            errors.append(f"{where}: ms must be a list of 4 non-negative integers")
        elif mode != "local" and (any(ms) or fin != ["", "", "", ""]):
            errors.append(f"{where}: app and manual rows must have ms [0,0,0,0] and empty finish")
        else:
            all_ms.update(ms)
    if len(expected) - len(seen):
        errors.append(f"{len(expected) - len(seen)} of {len(expected)} rows are missing; "
                      "finish the run before submitting")
    if not errors and mode == "local" and len(all_ms) <= 1:
        errors.append("every call reports the same duration, which a real run does not produce")
    return errors


def check_copy(sub: dict, rows: list, own: Path, existing_root: Path) -> list[str]:
    mine = {r["pair_id"]: r["ms"] for r in rows}
    for other in sorted(Path(existing_root).iterdir()):
        if _is_link(other) or not other.is_dir() or other.name == own.name:
            continue
        try:
            o = load_submission(other)
            if str(o.get("github", "")).lower() == sub["github"].lower():
                continue
            if sub["mode"] == "app":
                if o.get("mode") == "app" and [c["ms"] for c in o["calls"]] == [c["ms"] for c in sub["calls"]]:
                    return [f"the four call durations are identical to the run {other.name}, "
                            "so this looks like a copy. Run it yourself."]
            elif sub["mode"] == "manual":
                mine_sha = [c["reply_sha256"] for c in sub["calls"]]
                if (o.get("mode") == "manual" and o.get("share") == sub["share"] and o.get("model") == sub["model"]
                        and None not in mine_sha and [c["reply_sha256"] for c in o["calls"]] == mine_sha):
                    return [f"all four pasted replies are identical to the run {other.name}. "
                            "Paste the prompts into your own chats."]
            elif o.get("mode") == "local":
                theirs = {r["pair_id"]: r["ms"] for r in load_replies(other)}
                shared = set(mine) & set(theirs)
                same = sum(mine[p] == theirs[p] for p in shared)
                if shared and same / len(shared) >= 0.2:
                    return [f"call durations are identical to the run {other.name} on {same} of {len(shared)} "
                            "rows, so this looks like a copy. Run the model yourself."]
        except (OSError, ValueError, KeyError, TypeError):
            continue
    return []


def validate_dir(path, author: str | None = None, existing_root=None, allow_smoke: bool = False) -> list[str]:
    """Return a list of problems; an empty list means the folder is acceptable."""
    try:
        path = Path(path)
        if _is_link(path):
            return ["not a folder (links are not allowed)"]
        if not path.exists():
            return [f"folder does not exist: {path}"]
        if not path.is_dir():
            return ["not a folder (links are not allowed)"]
        path = path.resolve()
        names = []
        with os.scandir(path) as it:
            for entry in it:
                names.append(entry.name)
                if len(names) > 2:
                    break
        if sorted(names) != list(FILE_NAMES):
            return ["the folder must contain exactly two files: submission.json and replies.jsonl"]
        sub = load_submission(path)
        rows = load_replies(path)
        errors = check_submission(sub, path.name, author, allow_smoke)
        set_name, share = sub.get("set"), sub.get("share")
        if (sub.get("mode") not in ("local", "app", "manual")
                or set_name not in (("share", "full", "smoke") if allow_smoke else ("share", "full"))
                or (set_name == "share" and (type(share) is not int or not 1 <= share <= core.SHARES))):
            return errors
        expected = core.load_rows(set_name, share)
        row_errors = check_rows(rows, expected, sub["mode"])
        errors += row_errors
        if row_errors:
            return errors
        by_id = {r["pair_id"]: r for r in rows}
        for task in core.SET_TASKS[set_name]:
            found = [v for r in expected if r["task_type"] == task for v in core.labels(task, by_id[r["pair_id"]])]
            bad = found.count(core.UNCLEAR) / len(found)
            if bad > 0.5:
                errors.append(f"{task}: {bad:.0%} of replies have no readable verdict (limit 50%). "
                              "The model is probably not following the answer format, or is cut off while "
                              "thinking; try another model or check the thinking setting.")
        if not errors and existing_root is not None and Path(existing_root).is_dir():
            errors += check_copy(sub, rows, path, existing_root)
        return errors
    except Bad as e:
        return [str(e)]
    except Exception as e:  # hostile input must never crash the checker
        return [f"could not read the submission ({type(e).__name__})"]
