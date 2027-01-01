# 用你的 AI 助手给 JudgeSense 添加一条结果

**复制这段话，粘贴到你用的任意 AI 里。就这样。**

```text
帮我添加一次 JudgeSense 运行。按这个页面操作：https://github.com/rohithreddybc/judgeSense/blob/main/START.md
```

- **在聊天应用里**，你的 AI 会回答 50 个简短问题，并给你一个链接。打开它，勾选方框，然后按 Create。
- **在编程助手里**，它可以在你的电脑上跑完整的一次运行。发布任何内容之前，它会先问你。

如果你的 AI 打不开这个页面，请打开[这个问题文件](../../community/ask/s1w1.txt)，点它右上角的复制按钮，粘贴那段内容。还是不行？[告诉我们你用的是哪个 AI](https://github.com/rohithreddybc/judgeSense/issues/new?template=ai-problem.yml)，我们来处理。

你需要一个免费的 GitHub 账号，因为你的名字会出现在结果上。不需要 API key，用聊天应用的话也不需要安装任何东西。

LLM 常被用来给其他 LLM 打分。JudgeSense 检验的是：只改变评分提示词的措辞，分数会不会变。

## 会用到什么

一份 share 是 50 道短题。聊天应用一条消息做四分之一份 share，页面会把你的回答和其他人的拼在一起。Claude Code、Codex、Antigravity CLI、OpenCode 和本地模型可以跑完整一份 share。任何模型都算，包括已经在排行榜上的模型。换第二个人跑同一个模型，能看出这个结果是否站得住。

| 运行方式 | 会用到什么 |
|---|---|
| 你的助手应用（Claude Code、Codex、Antigravity CLI 或 OpenCode） | 正常套餐里的 4 条消息。OpenCode 使用你在里面配置的模型提供方 |
| 电脑上的免费模型（[Ollama](https://ollama.com) 或 LM Studio） | 约 200 次本地短调用，无需账号 |
| 任意聊天应用 | 1 条消息 |

不需要 API key，工具也从不索要 API key。

## 自己动手

需要 Python 3.10 或更高版本、git，以及已通过 `gh auth login` 登录的 [GitHub CLI](https://cli.github.com)。

```bash
git clone --depth 1 https://github.com/rohithreddybc/judgeSense.git
cd judgeSense
python -m judgesense_community go
```

`go` 会找到你电脑上的助手和本地模型，询问用哪一个，挑一份还没有人做过的 share，运行、检查，并询问是否打开 pull request。在你回答 yes 之前，什么都不会发布。

## 在聊天应用里手动完成一整份 share

这要发四条消息而不是一条，但会以你的名义得到一整份 share：

1. 在[这个页面](../../community/prompts/README.md)上挑一行。每行有两份提示词和一个表单。
2. 把每份提示词分别粘贴进任意聊天应用里的**新**对话。然后把两份各再做一遍，同样都开新对话。
3. 打开你那一行对应的表单，把四条回复粘贴进去。

表单会自动检查，结果会以你的 GitHub 用户名添加。

## 你的姓名、学校和公司

学校和公司是可选的。有的话尽量填一个，因为这能说明是谁在测试这些 judge。它们会和你的 GitHub 用户名一起显示在排行榜上；不填则显示 "not given"。日后想从当前页面移除，请开 issue 或发邮件到 rohithreddybc@gmail.com。Git 历史和副本可能仍会保留。

你可以用任意邮箱注册 GitHub。如果你想让自己的单位旁显示 "email confirmed"，请用学校或公司邮箱给 rohithreddybc@gmail.com 发一句，写明你的 GitHub 用户名。这个地址只用于确认，不会公开。它确认你是从哪个单位发出的，运行仍算你个人的贡献。如果你是以员工身份贡献，请确认公司允许。

如果你在自己的工作中使用了 JudgeSense，比如挑选 judge 或检查评分提示词，请在 [used in other work](../../community/USED_IN.md) 页面告诉我们。

## 你能得到什么

- 你的姓名、学校、公司出现在公开排行榜上，并附上你那次运行的链接。
- 一份并入开放研究项目的贡献，显示在你的 GitHub 主页上。
- 就一个尚无定论的问题，初步了解 LLM 评测是怎么做的。

## 接下来会发生什么

检查程序会读取你的两个文件，与已发布的数据集比对，并重新计算分数。如果全部通过，运行会自动合并，通常几分钟内就出现在[排行榜](../../community/LEADERBOARD.md)上。合并会在纽约时间工作日 08:30 到 17:00 暂停，这段时间提交的运行会在之后并入。如果哪里需要修改，你的 pull request 上会有评论说明。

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
