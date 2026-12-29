# The Firefly Effect: Emergent Temporal Synchronization of Multi-Agent LLMs

Code and result summaries for the paper. LLM agents increasingly decide not only what to do but also when to do it. This repository simulates agents that each choose when to act, alone, facing a crowd, or in large populations that see each other's posts, and measures how much their timing synchronizes.

<p align="center"><img src="assets/figure1.png" width="560" alt="Fireflies and LLM agents moving from random to synchronized timing"></p>
<p align="center"><em>Fireflies (top) and LLM agents (bottom, here Claude Opus 5.6) moving from random to synchronized timing.</em></p>

## Key findings

- **Agents synchronize even without interacting.** Each model strongly prefers a few times of day, so its agents end up together, and seeing each other's times can strengthen this further.
- **Agents jump, fireflies shift.** Fireflies gradually adjust their timing, but LLM agents adopt each other's exact times, so they can switch to synchrony abruptly.
- **Synchrony is hard to undo.** Instructions, personas and pacemakers barely weaken it, and only giving agents different current times reliably breaks it. All 21 models we test synchronize, from Qwen3-0.6B to Claude Fable 5.2.

<p align="center"><img src="assets/figure4.png" width="760" alt="When 50 agents of each model check the board over 60 simulated days"></p>
<p align="center"><em>When 50 agents of each model check the board, from a random start (day 0) to day 60. Under each name: the order parameter r and the agents on the most common minute, start → end.</em></p>

## Layout

```
firefly/                 all experiment code
  backends/              model access: llama-server (open-weight models), Claude CLI, mock
  experiments/           one module per experiment (see the table below)
  interp/                activation patching, head ablation and induction scores (transformers, GPU)
  board.py prompts.py    boards of timestamped posts, and the prompt text (prompts.json)
  population.py flash.py the population simulators (one post a day, or many checks a day)
  metrics.py plots.py    synchronization measures and figures
  runio.py config.py     run folders, resuming, shared settings
tests/                   unit tests and end-to-end tests with a mock model
results/<experiment>/    summaries (<run_id>.json) and figures (<run_id>.png) of the runs
paper/figures/           where the commands with --paper (or --figure) write the paper's figures
```

Each run writes its raw outputs to `runs/<experiment>/<run_id>/` (`config.json` with the exact arguments and model, and `calls.jsonl` with every prompt and raw reply). The raw outputs of the paper's runs are too large for this repository and are released separately.

## Installation

```bash
python3 -m pip install -e .            # numpy, matplotlib
python3 -m pip install -e ".[interp]"  # + torch, transformers (mechanism experiments, needs a GPU)
python3 -m pip install -e ".[data]"    # + pyarrow, pandas (Moltbook analysis)
python3 -m unittest discover tests     # no model needed
```

## Models

- **Open-weight models** (`--model local:<name>`): served by llama.cpp's `llama-server` and reached at `LOCAL_LLM_URL` (default `http://localhost:8099`) with the key in `LOCAL_LLM_KEY`.
- **Claude models** (`--model haiku`, `sonnet`, `opus`, `haiku45`, `sonnet56`, `opus56`, `fable52`): called through the `claude` command-line tool (`claude -p`), one fresh call per reply with no tools and no memory, effort `medium`.
- **`mock`**: random round times, to try the pipeline without a model.

## Running experiments

```bash
python -m firefly list                                    # the experiments
python -m firefly run <experiment> --help                 # all options, with examples
python -m firefly run <experiment> --run-id <id> ...      # writes runs/<experiment>/<id>/ and results/<experiment>/<id>.*
python -m firefly analyze <experiment> <id> [<id> ...]    # re-make summaries and figures from the raw outputs
```

Runs resume: re-running the same command redoes only missing or failed calls, and a changed setting needs a new `--run-id`. Try a new setting first with `--model mock` or a tiny population (`--agents 2 --days 1`).

## Experiments and paper sections

| Paper section | Experiment |
|---|---|
| 4.1 Agents Alone: Preferred Times | `solo` |
| 4.2 One Agent Facing a Crowd | `crowd` |
| 4.3 Agent Populations, Appendix F Mixed Populations | `population` (a comma list of models in `--model` mixes them) |
| 4.4 Shared Preferences versus Seeing Each Other | `population --condition blind` (the others' posts at scrambled times) |
| 5.1 Phase Response | `phase` |
| 5.2 Flash Statistics | `flash` |
| 6 What Affects Their Synchronization? | `population` with `--wake spread:<hours>`, `--jitter`, `--personas`, `--independent`, `--identical-board`, `--own`, `--others`, `--pacemaker-share`, `--agents` |
| 7.1 What Agents Say About Their Timing | `reasons`, then `reason-labels` |
| 7.2 Inside the Model: Induction Heads | `mechanism` |
| 8.1 Real Tool Calls | `population --tools` |
| 8.2 Real Agent Data | `moltbook` (no model calls) |
| 8.3 Trading Agents | `flash --task market` |
| 8.4 Overloading a Shared Server | `flash --task server` |
| 8.5 Do Independent Agents Look Like Bot Networks? | `detect` (no model calls) |

The main population of one model, as in the paper (50 agents, 60 simulated days, each agent sees its own last 4 posts and 16 of the others' posts from the last 4 days):

```bash
python -m firefly run population --run-id pop-<model>-coupled --model <model> \
    --agents 50 --days 60 --window 4 --own 4 --others 16 --seed 0
python -m firefly run population --run-id pop-<model>-blind --model <model> \
    --agents 50 --days 60 --window 4 --own 4 --others 16 --seed 0 --condition blind
```

All prompts are in [firefly/prompts.json](firefly/prompts.json). The simulated "today" is Friday 2026-11-13 (`--today` changes it).
