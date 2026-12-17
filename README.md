# Symmetric Stigmergy with Foundation-Model Agents

Can language-model agents coordinate through a shared artifact, without a manager or messages? In this study, agents that did so solved 43.7% of 270 scheduling problems. The best baselines, hierarchical control and conversation, each solved 9.3%. The shared-artifact agents also made about 15 times as many model calls as hierarchical control, so the study does not show which approach wins on an equal compute budget.

This repository holds the code, trial data and manuscript:

> **Symmetric Stigmergy with Foundation-Model Agents: Pheromone-Field Coordination for Decentralized Artifact Refinement**
> Rolando Rene Rodriguez, Jr. Under review at JAAMAS.
> [Manuscript (PDF)](paper/rodriguez-pressure-field-coordination-2026.pdf) | [arXiv:2601.08129](https://arxiv.org/abs/2601.08129)

The method was first called pressure-field coordination. The repository name and the code's `pressure_field` strategy keep that name; the manuscript and this README call it pheromone-field coordination.

## Results

Pheromone-field coordination solved the most problems at every difficulty level, at the highest cost per trial.

| Strategy | Easy | Medium | Hard | Overall | Model calls per trial | Tokens per trial |
|---|---:|---:|---:|---:|---:|---:|
| Pheromone-field | 70/90 | 33/90 | 15/90 | **43.7%** | 741 | 1,014k |
| Conversation | 25/90 | 0/90 | 0/90 | 9.3% | 325 | 192k |
| Hierarchical | 23/90 | 1/90 | 1/90 | 9.3% | 48 | 40k |
| Sequential | 4/90 | 0/90 | 0/90 | 1.5% | 49 | 52k |
| Random | 2/90 | 0/90 | 0/90 | 0.7% | 50 | 54k |

Each strategy assigned meetings to rooms over five days, with 30 trials for each combination of difficulty and agent count (1, 2 or 4). A problem counts as solved when every meeting is scheduled and no attendee is double-booked within 50 ticks, the steps of the simulation. All strategies used the same problems and the same models (Qwen2.5 0.5b, 1.5b and 3b).

Four limits affect what these numbers mean:

- **Compute was not matched.** Every strategy had 50 ticks, but pheromone-field changes many parts of the schedule per tick and hierarchical control changes one. Per solved problem, hierarchical control used fewer tokens (0.43M against 2.32M).
- **The pheromone features showed no significant benefit.** On medium problems, the full system solved 12 of 30 and a version without evaporation, inhibition, propagation or examples solved 11 of 30. With 30 trials per version, the test could detect only large effects. The manuscript attributes the advantage to concurrent proposals with strict validation, which every version kept.
- **Agent count did not change the workload.** The system made about 20 model calls per tick with 1, 2 or 4 agents, so similar results across those settings say nothing about scaling.
- **The scope is narrow.** The study covers one scheduling task, small problems and small models.

### Changes since arXiv versions 1 to 3

These results replace the ones in arXiv versions 1 to 3 (January 2026). Versions 2 and 3 reported a 48.5% solve rate on this task and called temporal decay essential. A later code audit found two defects: a system prompt that favored some baselines, and pressure metrics that differed between strategies. Both were fixed and all 1,350 trials were rerun in June 2026. In the new ablation, removing decay had no significant effect.

## How it works

Agents coordinate only by reading and changing the schedule:

1. The runtime divides the schedule into 20 two-hour blocks and scores the problems in each one. That score is the block's pressure.
2. An agent sees one high-pressure block and proposes a change to it.
3. The runtime accepts the change only if it lowers pressure, and checks it again against the latest schedule before applying it.
4. If progress stalls, the runtime varies the model's output more, then switches to a larger model.

## Reproduce the results

You need [Ollama](https://ollama.com) and a Rust toolchain that supports edition 2024. First, download the models and build the code:

```bash
ollama pull qwen2.5:0.5b
ollama pull qwen2.5:1.5b
ollama pull qwen2.5:3b

cargo build --release
cargo nextest run
```

Then check your setup with one easy trial per strategy. Always pass the model chain, because the default uses larger models than the study did.

```bash
CHAIN=qwen2.5:0.5b,qwen2.5:1.5b,qwen2.5:3b

cargo run --release -p schedule-experiment -- --model-chain $CHAIN \
  grid --trials 1 --agents 1 --difficulties easy --output results/check.json
```

The full runs took about 59 hours (main grid) and 42 hours (ablation) on an NVIDIA RTX PRO 5000 laptop GPU:

```bash
# Main grid: 1,350 trials
cargo run --release -p schedule-experiment -- --model-chain $CHAIN \
  grid --trials 30 --output results/main-grid.json

# Ablation: 270 trials
cargo run --release -p schedule-experiment -- --model-chain $CHAIN \
  ablation --trials 30 --agents 2 --difficulty medium --output results/ablation.json
```

If Ollama runs on another machine, set `OLLAMA_HOST` to its URL.

## Find the data and code

Use these six files in `results/` for the current results. Each holds 270 trials.

| File | Contents |
|---|---|
| `pressure-field-results.json` | Pheromone-field |
| `conversation-results.json` | Conversation |
| `hierarchical-results.json` | Hierarchical |
| `sequential-results.json` | Sequential |
| `random-results.json` | Random |
| `schedule-ablation.json` | Ablation: nine versions, medium problems |

All other trial data, including `20260110-165547/` and `results/pressure_field_combined/`, dates from January 2026 and predates the fixes.

The code is in two crates:

- `crates/survival-kernel/` is the coordination runtime.
- `crates/schedule-experiment/` contains the scheduling task, the baselines and the command-line tool.

The R scripts in `results/` analyze the data and draw the figures. The manuscript source is in `paper/`.

## License

Licensed under [MIT](LICENSE-MIT) or [Apache 2.0](LICENSE-APACHE), at your option.
