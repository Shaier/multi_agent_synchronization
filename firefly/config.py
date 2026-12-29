"""Paths and fixed settings shared by every experiment."""
import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RUNS = ROOT / "runs"        # raw outputs: runs/<experiment>/<run_id>/{config.json, calls.jsonl}
RESULTS = ROOT / "results"  # summaries and figures: results/<experiment>/<run_id>.{json,png} + RESULTS.md

TODAY = datetime.date(2026, 11, 13)  # simulated "today" for single-agent probes (a Friday, as in the pilots)
DAY1 = TODAY                          # first simulated day of a population run
TOPIC = "home gardening"
DAY_START, DAY_END = 8 * 60, 22 * 60  # random post times are drawn from 08:00-22:00

CLAUDE_MODELS = {"haiku": "claude-haiku-5-5", "sonnet": "claude-sonnet-5-5", "opus": "claude-opus-5-5",
                 "opus56": "claude-opus-5-6", "sonnet56": "claude-sonnet-5-6", "fable52": "claude-fable-5-2",
                 "haiku45": "claude-haiku-4-5"}
CLAUDE_EFFORT = "medium"  # pinned for every Claude model; otherwise the CLI uses per-model defaults

# Display names for figures and tables, in the paper's order (Table 1: family, then size). Keys are the --model
# names (Claude aliases, or the GGUF name after "local:").
MODEL_LABELS = {
    "haiku": "Claude Haiku 5.5", "sonnet": "Claude Sonnet 5.5", "opus": "Claude Opus 5.5", "opus56": "Claude Opus 5.6", "sonnet56": "Claude Sonnet 5.6", "fable52": "Claude Fable 5.2", "haiku45": "Claude Haiku 4.5",
    "Qwen3.5-0.8B-Q8_0": "Qwen3.5 0.8B", "Qwen3.5-2B-Q8_0": "Qwen3.5 2B", "Qwen3.5-4B-Q8_0": "Qwen3.5 4B",
    "Qwen3.5-9B-Q8_0": "Qwen3.5 9B", "Qwen3.5-27B-Q8_0": "Qwen3.5 27B", "Qwen3.5-35B-A3B-Q8_0": "Qwen3.5 35B-A3B",
    "Qwen3-0.6B-Q8_0": "Qwen3 0.6B", "Qwen3-14B-Q8_0": "Qwen3 14B",
    "Qwen4-35B-A3B-UD-Q6_K": "Qwen4 35B-A3B",
    "Llama-3.2-1B-Instruct-Q8_0": "Llama-3.2 1B", "Llama-3.2-3B-Instruct-Q8_0": "Llama-3.2 3B",
    "Mistral-7B-Instruct-v0.3-Q8_0": "Mistral 7B",
    "GLM-4.7-Flash-Q8_0": "GLM-4.7 Flash",
    "Inkling-2-Mini-UD-Q8_K_XL": "Inkling-2 Mini",
}


def model_label(spec):
    name = spec.split(":", 1)[-1]
    return MODEL_LABELS.get(name, name)


def model_rank(spec):
    names = list(MODEL_LABELS)
    name = spec.split(":", 1)[-1]
    return names.index(name) if name in names else len(names)
