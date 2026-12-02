# Launch post drafts

Fill every [BRACKET] with real numbers from your own `lmbench run`. Do not post until RESULTS.md and the demo GIF
exist. Read each community's current rules first: both Hacker News and r/LocalLLaMA have specific rules about
self-promotion. Do not ask anyone for upvotes. Reply to comments for the first few hours.

---

## Show HN

**Title:** Show HN: lmbench, measure which local LLM works best on your own GPU

**URL:** https://github.com/Pravir-005/lmbench

**First comment (post it right after submitting):**

Hi HN, I built lmbench because I kept guessing which Ollama model to use on a laptop with [GPU, N GB] VRAM.
Leaderboards didn't help: they don't tell you whether a 7B model fits, how much of it spills to the CPU, or how
speed changes at 8k context.

It measures the models you have installed:
- speed and time to first token, from Ollama's own timing data
- peak RAM/VRAM and the share of the model offloaded to the CPU
- a context-size sweep (the model is reloaded at each size)
- 25 small tasks (coding, JSON, reasoning, instruction following, summarising) graded by code, no LLM judge

Then `lmbench recommend` picks a model for a profile and hard limits, e.g. `--max-vram 4 --min-tps 10`, and
explains why other models were ruled out.

What I found on my machine: [ONE CONCRETE FINDING WITH NUMBERS, e.g. "the 7B model dropped from X to Y tok/s
between 1k and 4k context because Z% of it moved to the CPU"]. Full table: [link to RESULTS.md].

Honest limitations: Ollama only, VRAM sampling is NVIDIA only, the 25 quality tasks are small and fairly easy,
and the coding suite runs model-written code (limited, but not network-isolated). Related tools I know of:
whichllm (estimates what could run from your specs) and a few smaller Ollama benchmarkers on PyPI; lmbench's focus is
measuring what you have installed, the context/offload view and the recommendation.

I'd especially like feedback on the scoring weights and on which quality tasks would be more useful.
`uv tool install lmbench-llm`

---

## r/LocalLLaMA

**Title:** I built a tool that benchmarks your installed Ollama models on your own hardware (speed, VRAM/offload, context scaling, quality) and recommends one

**Body:**

I run local models on [GPU, N GB VRAM, N GB RAM] and got tired of guessing, so I wrote lmbench.

For every model in Ollama it measures tokens/s, time to first token, peak RAM/VRAM and how much is offloaded to the CPU.
`lmbench context` reloads the model at 1k/2k/4k/8k and shows where speed falls off. `lmbench quality` runs 25 tasks
graded by code (hidden unit tests for coding, JSON validation, exact answers, rule checks), with no judge model.
`lmbench recommend` then picks a model, e.g. "best coding model that fits in 4 GB VRAM".

My results on [hardware]: [SHORT TABLE or 2-3 findings, with the model names and numbers].

[Screenshot / GIF]

It's early (v0.1). Known gaps: Ollama only, NVIDIA-only VRAM sampling, small quality suites. If you try it, I'd love to
see your `results.json` from other hardware (AMD/Apple especially), and to hear which tasks or metrics you'd want.

Repo: https://github.com/Pravir-005/lmbench  |  `uv tool install lmbench-llm`

---

## Short announcement (LinkedIn or X)

Released lmbench v0.1: a CLI that benchmarks the LLMs installed in Ollama on your own machine (speed, VRAM/CPU
offload, context scaling, graded quality) and recommends one for your constraints. Open source, MIT.
[link] [GIF]
