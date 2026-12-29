"""Model backends. Every backend is called as backend(system, user) -> {"text", "model_used", "cost_usd"}.

  haiku | sonnet | opus | claude-...   Claude through the Claude Code CLI (sampling only)
  local:<name>                         an open-weight model behind llama.cpp's llama-server (sampling and token
                                       probabilities); URL and key from LOCAL_LLM_URL / LOCAL_LLM_KEY,
                                       or per model from LOCAL_LLM_URLS (name=url,...)
  mock                                 random round times, free, for tests and dry runs
"""
from .claude_cli import ClaudeCLI
from .llama_server import LlamaServer
from .mock import MockBackend


def make_backend(spec, effort=None):
    if spec == "mock":
        return MockBackend()
    if spec.startswith("local:"):
        return LlamaServer(spec.split(":", 1)[1])
    return ClaudeCLI(spec, effort=effort)


def is_local(spec):
    return spec.startswith("local:")


def backend_info(spec, effort=None):
    """What exactly answers, for config.json: served file and sampling settings, or the Claude model ID and effort."""
    b = make_backend(spec, effort=effort)
    if isinstance(b, LlamaServer):
        return {"type": "llama-server", "served_model": b.served_model(), "sampling": b.sampling,
                "chat_template_kwargs": b.template_kwargs, "answer_start": b.answer_start, "url": b.url}
    if isinstance(b, ClaudeCLI):
        return {"type": "claude-cli", "model_id": b.model, "effort": b.effort}
    return {"type": "mock"}
