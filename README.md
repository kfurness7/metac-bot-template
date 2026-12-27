# A forecasting bot for Metaculus FutureEval

This bot enters Metaculus's [FutureEval](https://www.metaculus.com/futureeval/) forecasting contests by itself. It looks for new questions every 15 minutes, researches each one, and posts a forecast with its reasoning. It runs for free on GitHub. The AI is the only thing that costs money, and that's capped at $50 a season.

**It's off until you switch it on.** It forecasts in a contest only after you do step 8 below. Practice runs and test posts only start when you type YES.

## What happens to each question

1. **Research.** The bot reads the question, opens the page named as its official source, and looks up the numbers and any matching prediction-market prices. An AI agent then decides what else to search for, read or calculate.
2. **Forecast.** The same agent writes its reasoning and its forecast.
3. **Checks.** Code looks for the classic mistakes: treating an open question as already decided, wrong units or dates, and being far too sure. If something looks off, the agent has to fix it or explain it.
4. **Post.** The forecast goes to Metaculus with a private comment that explains it.
5. **Learn.** Once a week you get a one-page review of the questions that have resolved.

## Setting it up

Do these in order. Steps 1 to 4 are free.

### 1. Switch on GitHub's side

1. In this repo, open **Settings**. Under **General**, scroll to **Features** and tick **Issues**. That's how the bot reaches you: it opens an issue, and GitHub emails it to you.
2. Open the **Actions** tab. If it shows **I understand my workflows, go ahead and enable them**, click that.
3. On the same tab, click **4. Forecast in contests** on the left. If you see an **Enable workflow** button, press it. Do the same for **5. Weekly review**. Both do nothing until step 8.
4. Turn on two-factor sign-in **before February 7, 2027**. GitHub requires it by then. Click your profile picture, then **Settings > Password and authentication > Enable two-factor authentication**. Scan the code with an authenticator app on your phone, and keep the recovery codes somewhere safe. If you miss the date, the bot keeps running, but GitHub's website stays locked until you do this.

### 2. Make four accounts

| Where | What to do | You get |
|---|---|---|
| [Metaculus](https://www.metaculus.com/accounts/settings/bots/) | Sign up, open **My Forecasting Bots** and click **Create Bot** | The bot's token |
| [OpenRouter](https://openrouter.ai/settings/keys) | Create a key with a **credit limit of $47 that never resets**. Don't buy any credit yet | An API key |
| [Exa](https://dashboard.exa.ai) | Sign up. It has free credit every month and doesn't need a card | An API key |
| [Tavily](https://tavily.com) | Sign up for the free plan. It doesn't need a card either. It takes over if Exa's credit runs out in a busy month | An API key |

Why $47? OpenRouter adds a 5.5% fee, so $47 of credit costs $49.59.

### 3. Save the keys

Open **Settings > Secrets and variables > Actions**. On the **Secrets** tab, click **New repository secret** and add these four. The names have to match exactly.

| Name | Secret |
|---|---|
| `METACULUS_TOKEN` | The bot's token from Metaculus |
| `OPENROUTER_API_KEY` | The OpenRouter key |
| `EXA_API_KEY` | The Exa key |
| `TAVILY_API_KEY` | The Tavily key. The bot also runs without this one, but then it may lose web search at the end of a busy month |

Never put a key anywhere else. This repo is public.

### 4. Check the setup (free)

Open the **Actions** tab, click **1. Check setup (free)**, then **Run workflow** and the green **Run workflow** button. After a few minutes, click the run to see a table of what works and what to fix.

### 5. Practice run (posts nothing)

1. On OpenRouter's [Credits page](https://openrouter.ai/settings/credits), make sure **auto top-up is off**, then buy **$15** of credit. The fee makes it $15.83.
2. Run **2. Practice run** the same way as the check and type `YES`. It answers ten closed questions of every type and shows what each one cost. Expect about $1. It can't go over $2.50.
3. Show the results page to Claude. The average cost decides what comes next:

| Average per question | What happens next |
|---|---|
| Under 9 cents | Part of the budget would go unused. Claude suggests what it should buy, and you decide |
| 9 to 11 cents | Go on to step 6 |
| Over 11 cents | Claude lowers the research limits a little, or you switch to setup C, the backup |

Unused credit can't be refunded after 24 hours. That's why you buy it in two parts, and only once the free check passes.

### 6. Test post

Run **3. Test post** and type `YES`. It posts one forecast in Metaculus's testing area, which isn't scored, for about 10 cents. That proves posting works.

### 7. Set up the timer

GitHub's own timer skips many of its runs, so a free outside timer starts the bot.

**First, make a token for it on GitHub.** Click your profile picture, then **Settings > Developer settings > Personal access tokens > Fine-grained tokens > Generate new token**.

- Expiration: a date after the season ends, such as June 30, 2027
- Repository access: **Only select repositories**, then this repo
- Repository permissions: **Actions**, set to **Read and write**, and nothing else

**Then create a job on [cron-job.org](https://cron-job.org).** This is the address it should call:

```
https://api.github.com/repos/kfurness7/metac-bot-template/actions/workflows/run_bot_on_tournament.yaml/dispatches
```

These are the other settings. The labels there may differ a little.

| Setting | What to enter |
|---|---|
| Schedule | Every 15 minutes |
| Request method | `POST` |
| Request body | `{"ref":"main"}` |
| Header `Authorization` | `Bearer`, a space, then the token |
| Header `Accept` | `application/vnd.github+json` |
| Notify me when it fails | On |

A test run there should succeed with status 204.

### 8. Enter a contest

1. Before the main season, buy the other **$32** of credit. The first $15 covers the practice run, the test post and one MiniBench round.
2. Fill in the first section of Metaculus's [participation form](https://forms.gle/aQdYMq9Pisrf1v7d8). It's required every season.
3. Open **Settings > Secrets and variables > Actions** and choose the **Variables** tab.
4. Click **New repository variable** and add the switch you want from the table below.

**Do this for the Spring 2027 season by Friday, January 22.** Its first question is already open and closes on January 25 at 05:59 UTC, which is late on January 24 in most of the US. The others start opening on January 25.

## The switches

| Variable | Value | What it does |
|---|---|---|
| `ENTER_SEASON` | `on` | Enters the main season |
| `ENTER_MINIBENCH` | The Monday a round starts, like `2027-01-11` | Enters that MiniBench round only. The next round needs its own date |
| `BOT_SETUP` | `D` or `C` | Leave it out for D. C is the backup setup |

To stop the bot, delete the variable or change it to `off`. A run that's already going finishes first. To stop it at once, open that run on the **Actions** tab and click **Cancel workflow**.

There's also `AI_CREDIT_USD`. Leave it out. It's the credit planned for the whole season, not what you've bought so far.

## The buttons on the Actions tab

| Workflow | Cost | Posts? |
|---|---|---|
| **1. Check setup** | Free | No |
| **2. Practice run** | About $1, never over $2.50 | No |
| **3. Test post** | About 10 cents | One unscored forecast |
| **4. Forecast in contests** | See below. Free while the switches are off | Yes, in contests you switched on |
| **5. Weekly review** | Free by hand. 5 to 10 cents when it runs by itself on Mondays | No |

## What it costs

These are estimates for the season plus a MiniBench rehearsal, 395 questions in all, with OpenRouter's fee included.

| Setup | Cents per question | Total |
|---|---|---|
| **D** (the main setup): GPT-6.1 Sol does everything, at half price | About 10 (6 to 11) | $42 ($25 to $46) |
| **C** (the backup): GPT-6 Luna researches, GPT-6.2 Sol forecasts | About 8 (5 to 12) | $32 ($20 to $50) |

Practice runs, the test post and the weekly reviews add $2 to $3.

The first practice run, on December 27, 2026, came to 3 cents a question, with about 8 look-ups each. Since then the bot has been told to look up three to four times as much, to put the rest of the budget to use. The 10 cents is an estimate until the next practice run. A question the bot can't answer at the half price costs about 12 cents and gets less research.

What keeps it under $50:

- The key's $47 limit and the prepaid credit. Nothing in this code can get past those.
- Every request says the highest price it will accept.
- Each question has a cap on cost, searches and other steps. Even if everything goes wrong, one question can't cost more than 32 cents.
- If money runs short, the bot switches to cheaper ways of working. It doesn't skip questions.
- Practice runs and test posts refuse to start once $12 is spent.

## If something goes wrong

The bot opens an issue called **The forecasting bot needs a look** and says what to do. These are the most likely ones:

| It says | What to do |
|---|---|
| The outside timer has gone quiet | Check the job on cron-job.org. Error 401 means the GitHub token expired: make a new one and paste it in |
| The credit or spending limit has run out | If you've only bought the first $15 of credit, buy the other $32. Otherwise the $50 is used up |
| OpenRouter doesn't accept the key | Make a new key and update the `OPENROUTER_API_KEY` secret |
| The free search credit is used up | Forecasts still go out, but without web search. Add the free Tavily key if you haven't yet (steps 2 and 3) |
| OpenRouter no longer offers the half-price tier | Nothing. The bot has already moved to setup C |
| Missed: a question closed without a forecast | A closed question can't be recovered. If it happens more than once, ask Claude to look into it |

For anything else, show the issue to Claude.

**Don't press "Sync fork" and then "Discard commits" on this repo's front page.** That would replace the bot with the starter version.

## For programmers

- [CLAUDE.md](CLAUDE.md) has the goal, the rules, the decisions with their reasons, and a map of the code.
- [docs/agentic_bot_spec.md](docs/agentic_bot_spec.md) is Metaculus's spec for this kind of bot.
- Tests need no keys and spend nothing: `uv sync --group dev`, `docker build -t forecast-sandbox sandbox`, then `uv run --no-sync pytest -q`.
- The Python the AI writes runs in a container with no internet, no keys, a read-only disk and tight limits. See [bot/tools/python_box.py](bot/tools/python_box.py).
- Each forecast is logged with its research, reasoning and cost. The logs are encrypted, because this repo is public.

## Credits

Built on Metaculus's [starter bot](https://github.com/Metaculus/metac-bot-template) and [forecasting-tools](https://github.com/Metaculus/forecasting-tools), with weekly scores from [metaculus-bot-review](https://github.com/LouisP96/metaculus-bot-review). Several lessons, such as which prediction-market prices to trust, come from No-Stream's MIT-licensed [nostreambot](https://github.com/No-Stream/nostreambot-metaculus-bot). `main_with_no_framework.py` and `integrations/` came with the starter and aren't used here.

[MIT license](LICENSE)
