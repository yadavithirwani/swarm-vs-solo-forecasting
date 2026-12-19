<div align="center">

# 🐝 swarm-vs-solo-forecasting

### Do forecasting agents work better as a team?

Solo agent vs majority vote vs a swarm on a shared message board,<br/>
with **cost counted**, a **confidently wrong teammate**, and the "better individuals ≠ better team" paradox.

[![tests](https://github.com/yadavithirwani/swarm-vs-solo-forecasting/actions/workflows/tests.yml/badge.svg)](https://github.com/yadavithirwani/swarm-vs-solo-forecasting/actions/workflows/tests.yml)
![Python](https://img.shields.io/badge/python-3.10+-3776AB?logo=python&logoColor=white)
![numpy only](https://img.shields.io/badge/core-numpy_only-013243?logo=numpy&logoColor=white)
![Pydantic AI](https://img.shields.io/badge/LLM_agents-Pydantic_AI-E92063)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

</div>

---

## Why

Hugging Face's **SmolSwarm** work found that small models working together on a shared message board beat both a single agent and majority voting, but only once agents were taught "study group" habits: *share early*, *verify independently*, *never agree blindly*. They also found a paradox: **training agents to be better solo problem-solvers made them worse teammates.**

I build multi-agent forecasting systems at work, so I wanted to know: **does any of this hold for forecasting?** This repo is a small, fast, fully reproducible testbed for that question. The same harness takes LLM agents (Pydantic AI) when you want to spend tokens.

## Setup

- **Data:** 60 synthetic weekly demand series (trend, yearly seasonality, promos, level shifts, noise), with an 8-week horizon. Metric: WAPE.
- **Agents:** each has *skills* (forecasting methods) and its *own validation window*:

  | Agent | Skills | Checks on |
  |---|---|---|
  | A | seasonal naive, Holt-Winters | the last 8 weeks |
  | B | Fourier regression, SES | 4 weeks earlier |
  | C | damped Holt, moving average | 8 weeks earlier |
  | D | Holt-Winters, Fourier, drift | 12 weeks earlier |

- **Topologies:** *Solo* (one generalist that knows every method), *Vote@N* (independent answers, median), *Swarm@N* (post to a board → read peers → re-check their method on your own window → combine).
- **Cost:** model fits, the analogue of tokens. Re-checking a peer costs real compute.

## Results

`python -m swarm_forecast.experiment` (≈4 s) writes [`results/RESULTS.md`](results/RESULTS.md):

| Setup | WAPE | vs solo | Cost |
|---|---|---|---|
| Solo generalist | 0.149 | – | 17 |
| Solo serial (checks 4 windows instead of 2) | 0.141 | −5.0% | 33 |
| **Vote@4** | **0.133** | **−10.9%** | 22 |
| Swarm@4 | 0.133 | −10.5% | 46 |
| Vote@8 | 0.132 | −11.6% | 44 |
| Swarm@8 | 0.132 | −11.2% | 156 |

**A confidently wrong teammate.** Agent E only knows the naive method but claims an error 5× better than its real one:

| Setup | WAPE |
|---|---|
| Vote@5 | 0.135 |
| **Swarm@5, verifies peers independently** | **0.134** |
| Swarm@5, trusts claimed errors | 0.148 (fooled) |

**Better individuals ≠ better team.**

| Team | Avg member, alone | Team |
|---|---|---|
| Diverse team (A, B, C, D) | 0.151 | **0.133** |
| 4 clones of the best individual | **0.135** | 0.135 |

## What I take from it

1. **Teams beat a solo agent by ~11%, even one that knows every method.** Picking "the best method" on a short backtest is noisy; combining answers isn't.
2. **For cheap, honest forecasters, talking doesn't beat voting.** Swarm@4 matches Vote@4 at **2× the cost**. A median of independent answers already captures most of the gain. Spend on more voters before more chatter.
3. **Communication earns its cost when someone is wrong and sure of it.** Trusting claimed errors lets one bluffer push the team 11% worse. Re-checking peers on your own data (*verify independently*) neutralises it. This is the habit that matters, and the one LLM agents most need: their stated confidence is the least reliable thing they say.
4. **The paradox replicates.** Clones of the strongest agent are individually far better (0.135 vs 0.151) but no better as a team. Diversity of methods *and* of validation windows is what makes the team work.
5. **Silent agents cost a little here** (0.133 → 0.135 at 84% silence) because the final answer still takes everyone's median. With LLM agents that must build on each other's messages, silence would hurt far more.

> These agents are statistical stand-ins, so the findings say how *collaboration structure* behaves, not how a particular LLM behaves. Swap in LLM agents and re-run to test the latter.

## Use LLM agents

```python
from swarm_forecast.llm_agent import LLMAgent
from swarm_forecast import swarm, StatAgent

team = [LLMAgent("L1", model="anthropic:claude-sonnet-5-5"), StatAgent("A", ["holt_winters", "fourier"])]
```

The LLM agent doesn't invent numbers. It **chooses** which method to run from a description of the series, and **how much weight** to give each teammate given their claimed vs independently verified errors. Its cost is counted in tokens. Tests run it offline with Pydantic AI's `TestModel`.

## Add your own

- New skill: add a `f(y, h) -> np.ndarray` to `forecasters.SKILLS`.
- New agent behaviour: subclass `StatAgent` (see `OverconfidentAgent`).
- New topology: a function `(agents, y, h) -> Result` in `topologies.py` (hierarchies, debate rounds, a manager agent...).

## Roadmap

- [ ] Run on M5 / M4 weekly subsets
- [ ] Multi-round debate and a manager-agent topology
- [ ] LLM swarm vs LLM vote with token-matched budgets

Related: [agentic-ai-handbook](https://github.com/yadavithirwani/agentic-ai-handbook) · [eval-atlas](https://github.com/yadavithirwani/eval-atlas) · [feature-forge](https://github.com/yadavithirwani/feature-forge)

---
<sub>MIT · built by <a href="https://github.com/yadavithirwani">Yadavi Thirwani</a></sub>
