<p align="center">
  <h1 align="center">Swarm</h1>
  <p align="center">
    <strong>Self-organizing multi-agent framework in ~1000 lines of Python.</strong>
  </p>
  <p align="center">
    <img src="https://img.shields.io/badge/status-alpha-orange?style=flat-square" alt="Status">
    <img src="https://img.shields.io/badge/python-3.10+-blue?style=flat-square&logo=python&logoColor=white" alt="Python">
    <img src="https://img.shields.io/badge/license-MIT-green?style=flat-square" alt="License">
    <img src="https://img.shields.io/badge/LLM-any%20provider-blueviolet?style=flat-square" alt="LLM">
    <img src="https://img.shields.io/badge/dependencies-1-brightgreen?style=flat-square" alt="Deps">
  </p>
</p>

---

Lightweight alternative to CrewAI / AutoGen / LangGraph.
One file. One dependency ([LiteLLM](https://github.com/BerriAI/litellm)). Any LLM provider.

## Why Swarm?

| | Swarm | CrewAI | AutoGen | LangGraph |
|---|:---:|:---:|:---:|:---:|
| Lines of code | ~1,000 | ~15,000+ | ~20,000+ | ~10,000+ |
| Dependencies | 1 | 10+ | 15+ | 5+ |
| Self-organization | yes | no | no | no |
| Quality tracking | EMA | no | no | no |
| Any LLM provider | yes | partial | partial | partial |

## Features

- **Skill-based routing** — tasks auto-routed to the best agent by skill overlap, quality score, and load
- **EMA quality tracking** — each agent's reliability is tracked with exponential moving average
- **Auto-clustering** — agents that work well together are automatically grouped into teams
- **Evaluate / Revise / Reroute** — coordinator evaluates results and triggers revision if needed
- **Energy decay** — prevents infinite task decomposition depth
- **Budget control** — hard limit on total LLM calls and parallel execution
- **VISTA mode** — parallel drafting + code pruning + structural reflection for higher accuracy
- **Any LLM provider** — OpenRouter, OpenAI, Google, Anthropic, Ollama via LiteLLM

## Quick Start

```bash
pip install -r requirements.txt
cp .env.example .env   # then edit .env with your API key
python swarm.py
```

<details>
<summary><strong>.env configuration</strong></summary>

```env
LLM_API_KEY=your-key-here
LLM_PROVIDER=openrouter
LLM_MODEL=openrouter/google/gemini-2.5-flash
```

Any LiteLLM-compatible provider works:

| Provider | LLM_PROVIDER | LLM_MODEL example |
|---|---|---|
| OpenRouter | `openrouter` | `openrouter/google/gemini-2.5-flash` |
| OpenAI | `openai` | `gpt-4o` |
| Google | `google` | `gemini/gemini-2.5-flash` |
| Anthropic | `anthropic` | `claude-sonnet-4-6` |
| Ollama | `ollama` | `ollama/llama3` |

</details>

## Use in Your Code

```python
import asyncio
from swarm import build_swarm

async def main():
    swarm = build_swarm()
    result = await swarm.run("Compare Python and Rust for CLI tools")
    print(result.final_answer)

asyncio.run(main())
```

## How It Works

```
User Request
    │
    ▼
┌──────────┐
│Decompose │ ── Coordinator splits request into subtasks
└────┬─────┘
     │
     ▼
┌──────────┐
│  Route   │ ── Each subtask matched to best agent by:
└────┬─────┘    skill overlap × 4 + quality × 2 + cluster bonus − load
     │
     ▼
┌──────────┐
│ Execute  │ ── Agents work in parallel (up to MAX_PARALLEL)
└────┬─────┘
     │
     ▼
┌──────────┐
│ Evaluate │ ── Coordinator scores results: accept / revise / reroute
└────┬─────┘
     │
     ▼
┌──────────┐
│Aggregate │ ── Final answer synthesized from all subtask results
└──────────┘
```

Agents that collaborate frequently are auto-clustered into teams and share context.

## VISTA Mode

VISTA adds three layers on top of classic mode for higher accuracy:

```env
SWARM_MODE=vista
```

```
         ┌─── Agent A ───┐
Task ──► ├─── Agent B ───┤──► Code Pruner ──► Best draft
         └─── Agent C ───┘         │
                                   ▼ (all pruned?)
                              Reflection
                              rewrite prompt
                              retry (up to MAX_REFLECT)
```

| Layer | What it does |
|---|---|
| **Parallel Drafting** | Multiple agents solve the same task simultaneously, best result wins |
| **Code Pruning** | Python code is executed in a sandboxed subprocess. Crashes or forbidden imports → rejected, agent EMA penalized |
| **Structural Reflection** | All drafts failed? Coordinator analyzes errors, rewrites prompt, retries with new approach |

> VISTA uses ~3x more LLM calls than classic mode. Adjust `SWARM_MAX_LLM_CALLS` accordingly.

## Built-in Agents

| Agent | Skills | Role |
|---|---|---|
| **Coder** | coding, python, typescript, debugging, testing | Implementation |
| **Researcher** | research, search, analysis, summarization | Information gathering |
| **Planner** | planning, strategy, architecture, reasoning | System design |
| **Critic** | review, qa, testing, critique, risk | Quality assurance |

## Configuration

<details>
<summary><strong>All environment variables</strong></summary>

| Variable | Default | Description |
|---|---|---|
| `LLM_API_KEY` | — | API key for your LLM provider |
| `LLM_PROVIDER` | — | `openrouter`, `openai`, `google`, `anthropic`, `ollama` |
| `LLM_MODEL` | `gemini/gemini-2.5-flash` | Default model for all agents |
| `SWARM_MAX_PARALLEL` | `4` | Max concurrent agent tasks |
| `SWARM_MAX_LLM_CALLS` | `30` | Hard budget limit on LLM calls per run |
| `SWARM_MAX_REVISIONS` | `1` | Max revision rounds per subtask |
| `SWARM_MODE` | `classic` | `classic` or `vista` |
| `SWARM_DRAFT_COUNT` | `3` | Parallel drafts per task (VISTA) |
| `SWARM_MAX_REFLECT` | `2` | Max reflection retries (VISTA) |
| `SWARM_CODE_TIMEOUT` | `5` | Code execution timeout in seconds (VISTA) |

**Per-agent model overrides:**

```env
SWARM_CODER_MODEL=openrouter/anthropic/claude-sonnet-4-6
SWARM_RESEARCH_MODEL=openrouter/google/gemini-2.5-flash
SWARM_PLANNER_MODEL=openrouter/anthropic/claude-sonnet-4-6
SWARM_CRITIC_MODEL=openrouter/google/gemini-2.5-flash
```

</details>

## Background

A confession: I'm not a professional software engineer. This framework wasn't born from textbook patterns — it came from a simple obsession: *how do you make AI agents actually work together without babysitting every step?*

It started as a side-experiment while I was working on something else entirely. I got curious — what if agents could figure out on their own who's good at what, team up naturally, and actually learn from their mistakes? So I just... tried it.

It's not polished. There's no full test suite. It hasn't been through production hell. It's raw, it's fresh, and honestly it exists because I couldn't stop thinking about the idea.

But the mechanics are there. The routing picks the right agent based on skills and score. The quality tracking and clustering are designed to kick in over many runs — I haven't stress-tested them enough to say "it works perfectly", but the logic is sound and the architecture is real.

If this sparks something for you — take it, break it, rebuild it, make it yours. I'd rather see someone turn this into something real than let it sit on my hard drive. And if you think it's garbage, tell me why — I'll learn from that too.

Issues, feedback, and PRs are all welcome.

## License

MIT
