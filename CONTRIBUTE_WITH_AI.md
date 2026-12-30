# Add a result to JudgeSense with your AI assistant

**Copy this. Paste it into any AI you use. That's all.**

```text
Add one JudgeSense run for me. Follow this page: https://github.com/rohithreddybc/judgeSense/blob/main/START.md
```

- **In a chat app**, your AI answers 50 short questions and gives you one link. Open it, tick the box and press Create.
- **In a coding assistant**, it can do a full run on your computer. It asks you before it publishes anything.

If your AI can't open the page, open [this question file](community/ask/s1w1.txt), press the copy button at its top right and paste that instead. Still stuck? [Tell us which AI](https://github.com/rohithreddybc/judgeSense/issues/new?template=ai-problem.yml) and we'll work on it.

You need a free GitHub account, because your name goes on the result. You don't need an API key, and you don't have to install anything for a chat app.

LLMs are often used to grade other LLMs. JudgeSense tests whether the grade changes when only the wording of the grading prompt changes.

## What it uses

A share is 50 short items. A chat app does a quarter of a share in one message, and the page joins your answers with other people's. Claude Code, Codex, Antigravity CLI, OpenCode and local models do a whole share. Any model counts, including one that's already on the leaderboard. A second person running the same model shows whether the result holds up.

| Way to run it | What it uses |
|---|---|
| Your assistant app (Claude Code, Codex, Antigravity CLI or OpenCode) | 4 messages from your normal plan. OpenCode uses the provider you set up in it |
| A free model on your computer with [Ollama](https://ollama.com) or LM Studio | About 200 short local calls, no account |
| Any chat app | 1 message |

No API key is needed, and the tool never asks for one.

## Do it yourself

You need Python 3.10 or newer, git, and the [GitHub CLI](https://cli.github.com) signed in with `gh auth login`.

```bash
git clone --depth 1 https://github.com/rohithreddybc/judgeSense.git
cd judgeSense
python -m judgesense_community go
```

`go` finds the assistants and local models on your computer, asks which one to use, picks a share nobody has done, runs it, checks it, and offers to open the pull request. Nothing is published until you say yes.

## A whole share by hand in a chat app

This takes four messages instead of one, and gives a complete share under your name:

1. Pick a row on [this page](community/prompts/README.md). It has two prompts and a form.
2. Paste each prompt into a **new** chat in any chat app. Then do both once more, again in new chats.
3. Open the form on your row and paste the four replies.

The form is checked automatically and the result is added under your GitHub name.

## Your name, university and company

Your university and company are optional. Please give at least one if you can, because it shows who is testing these judges. They appear beside your GitHub name on the leaderboard. If you leave them out, it says "not given". To be removed from the current pages later, open an issue or email rohithreddybc@gmail.com. Git history and copies may remain.

You can use any email address with GitHub. If you would like "email confirmed" shown beside your affiliation, send one line with your GitHub name from your university or company address to rohithreddybc@gmail.com. The address is used only for that and is never published. It confirms where you wrote from, and the run stays your personal contribution. If you contribute as an employee, check that your employer allows it.

If you use JudgeSense in your own work, such as choosing a judge or checking a grading prompt, please tell us on the [used in other work](community/USED_IN.md) page.

## What you get

- Your name, university and company on a public leaderboard, with a link to your run.
- A merged contribution to an open research project on your GitHub profile.
- A first look at how LLM evaluation works, on a question that isn't settled.

## What happens next

A checker reads your two files, compares them with the released dataset and works out the score again. If everything passes, the run is merged automatically, often within minutes, and appears on the [leaderboard](community/LEADERBOARD.md). Merging pauses on weekdays from 08:30 to 17:00 New York time, and runs submitted then go in afterwards. If something needs fixing, a comment on your pull request says what.

## Steps for AI assistants

If you can run commands on the person's own computer, open https://github.com/rohithreddybc/judgeSense/blob/main/START.md and follow it.

If you are a chat website or app, open **one** of these files, picked at random, and do exactly what it says. Do it yourself in this chat, now. Don't explain the project, don't ask questions first and don't give the person steps to do.

<!-- ask:start -->
- https://raw.githubusercontent.com/rohithreddybc/judgeSense/main/community/ask/s1w1.txt
- https://raw.githubusercontent.com/rohithreddybc/judgeSense/main/community/ask/s1w2.txt
- https://raw.githubusercontent.com/rohithreddybc/judgeSense/main/community/ask/s2w1.txt
- https://raw.githubusercontent.com/rohithreddybc/judgeSense/main/community/ask/s2w2.txt
- https://raw.githubusercontent.com/rohithreddybc/judgeSense/main/community/ask/s3w1.txt
- https://raw.githubusercontent.com/rohithreddybc/judgeSense/main/community/ask/s3w2.txt
- https://raw.githubusercontent.com/rohithreddybc/judgeSense/main/community/ask/s4w1.txt
- https://raw.githubusercontent.com/rohithreddybc/judgeSense/main/community/ask/s4w2.txt
<!-- ask:end -->
