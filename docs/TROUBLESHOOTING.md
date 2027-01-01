# Troubleshooting

These are the failures people hit most often when running a community judge
(`python -m judgesense_community ...`). Every entry has the same shape: the
exact message you see, what it means, and the fix.

The messages below were copied from real runs of this repository's `main`
branch with Python 3.12 on Linux. A small number of operating-system details
inside the brackets can differ (for example `Connection refused` on Linux is
`actively refused` on Windows).

Commands assume you are in the repository root. Looking for another problem?
Open an issue with the command you ran, the full error text and the output of
`python --version`.

---

## 1. Ollama is not running

**Message**

```text
$ python -m judgesense_community go --local-model llama3 --github yourname --share 1 --no-submit --yes
ERROR: Ollama does not seem to be running at http://127.0.0.1:11434. Start the Ollama app or run `ollama serve`, then try again. (cannot reach http://127.0.0.1:11434/api/version: [Errno 111] Connection refused (gave up after 3 retries))
```

**What it means**

`--local-model` talks to an Ollama server on this computer, by default at
`http://127.0.0.1:11434`. The program asked that server for its version and
got no answer. Either Ollama is not installed, or it is not running, or it is
listening somewhere else.

**Fix**

1. Start Ollama: run `ollama serve` in a terminal, or open the Ollama app.
2. Check that it answers:

   ```bash
   curl http://127.0.0.1:11434/api/version
   ```

3. Run the same command again.

If you use another OpenAI-compatible local server instead of Ollama, pass
`--server openai --base-url http://127.0.0.1:1234/v1` (the address must be
`localhost` or `127.0.0.1`).

---

## 2. The model is not downloaded yet

**Message**

```text
ERROR: The model is not downloaded yet. Run: ollama pull llama3
```

**What it means**

Ollama is running and answered, but it has no model with the name you passed
to `--local-model`. The name must match a tag that `ollama list` shows. A
short name such as `llama3` only matches when Ollama has `llama3:latest`.

**Fix**

```bash
ollama pull llama3
ollama list
```

Then run the same command again. If `ollama list` shows the model under a
different tag (for example `llama3:8b`), pass that exact name to
`--local-model`.

---

## 3. The GitHub CLI is missing or not signed in

**Message**

When the run finishes and is about to be submitted (or when you run
`python -m judgesense_community submit community/results/<run id> --yes`):

```text
ERROR: The GitHub CLI is needed. Install it from https://cli.github.com and run `gh auth login`.
Or upload your run folder in the browser: https://github.com/rohithreddybc/judgeSense/upload/main/community/results
```

**What it means**

Submitting opens a pull request with your run folder through the GitHub CLI
(`gh`). This message means `gh` is not installed, or it is installed but not
logged in (`gh auth status` fails). The run itself is already finished and
saved; only the submission step is stuck.

**Fix**

Install the GitHub CLI from https://cli.github.com, log in once, and submit
again with the second command printed in the message:

```bash
gh auth login
gh auth status
python -m judgesense_community submit community/results/<run id> --yes
```

No GitHub CLI? Open
https://github.com/rohithreddybc/judgeSense/upload/main/community/results in a
browser, drag the `community/results/<run id>` folder onto the page, press
"Propose changes", then "Create pull request".

A related message means the same kind of problem:

```text
ERROR: gh is logged in as alice but this run belongs to bob
```

The run's `--github` name must be the account `gh` is logged in as. Log in to
the right account, or delete the run folder and run again with the correct
`--github`.

---

## 4. A run stopped halfway

**Message**

There are three ways a run stops early. Pressing Ctrl+C prints:

```text
Stopped. Run the same command again to resume.
```

If the assistant app fails twice in a row (here: the `claude` command is not
on this computer), the last line before `ERROR:` is the app's own message:

```text
Message 1 of 4 to claude (50 items) ...
the `claude` command was not found on this computer
the `claude` command was not found on this computer
ERROR: stopped: the `claude` command was not found on this computer. Finished calls are kept; run the same command again later.
```

With `--manual`, the tool prints the next step and waits for your reply file:

```text
Next step: paste <repo>/community/.manual/<run id>/prompt-1.txt into a NEW chat and save the whole reply as <repo>/community/.manual/<run id>/reply-1.txt, then run the same command again.
```

**What it means**

The run is saved after every finished call. With `--local-model` the finished
replies are in `community/results/<run id>/replies.jsonl`; with `--app` the
partial calls are in `community/.partial/<run id>.json`; with `--manual` the
prompts and your replies are in `community/.manual/<run id>/`. Nothing is
lost, and the same command picks up where it stopped.

**Fix**

Run the exact same command again, with the same options. Do not delete the
folders above and do not change flags in between: if you do, the tool says so:

```text
ERROR: cannot resume <run id>: these differ from the earlier run: model. Delete <repo>/community/results/<run id> to start again.
```

Delete that run folder only if you want to start the run from zero.

---

## 5. The wrong Python version

**Message**

On Python 3.8 or older, `python -m judgesense_community prompts` stops with:

```text
Traceback (most recent call last):
  ...
  File ".../judgesense_community/onepaste.py", line 30, in items
    return {i.removeprefix("item-"): rows[p] for i, p in batch.plan(list(rows.values()), share)[0].items()}
AttributeError: 'str' object has no attribute 'removeprefix'
```

**What it means**

The tool is written for Python 3.10 and newer (`pyproject.toml` says
`requires-python = ">=3.10"`). Older interpreters lack the features it uses;
`str.removeprefix` is one of them (added in Python 3.9).

**Fix**

Check your version and run the tool with a newer interpreter:

```bash
python3 --version        # 3.10 or newer, 3.12 tested
python3 -m judgesense_community go ...
```

If `python` is older on your computer, `python3` usually points to the newer
one. On Windows, install Python 3.10+ from https://www.python.org/downloads/
and use `py -3.12 -m judgesense_community ...`.

---

## 6. `score` or `board` says numpy is missing

**Message**

```text
ERROR: this command needs numpy. Install it with: python -m pip install numpy
```

**What it means**

Only `score` and `board` need `numpy`; `go`, `run`, `validate` and `submit`
need only the Python standard library, so you can still start, finish and
submit a run without it.

**Fix**

```bash
python -m pip install numpy
python -m judgesense_community score community/results/<run id>
```

If you only want to know whether a run folder is valid, `validate` does not
need numpy:

```bash
python -m judgesense_community validate community/results/<run id>
```
