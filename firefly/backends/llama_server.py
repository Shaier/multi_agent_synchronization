"""An open-weight model served by llama.cpp's llama-server (OpenAI-compatible API), reached at
LOCAL_LLM_URL (for example through an SSH tunnel to a GPU machine).

Sampling follows Qwen's recommended non-thinking settings (temperature 0.7, top-p 0.8, top-k 20; thinking off).
For token probabilities, `next_token_probs` returns the raw softmax over the top tokens after a given text; the
server's prompt cache makes follow-up calls that add one token to the same prompt nearly free.
"""
import json
import math
import os
import time
import urllib.request

_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))  # never route localhost through a proxy


# How each model family's chat template turns thinking off. Most use enable_thinking; Inkling-2 uses
# reasoning_effort ("none" = 0) and would otherwise write its reasoning before the answer. Qwen4 accepts both, but
# rejects reasoning_effort values other than xhigh/high/low/off, so the extra key is only sent where needed.
THINKING_OFF = {"default": {"enable_thinking": False}, "Inkling": {"reasoning_effort": "none"}}


# Inkling-2 still reasons at effort 0 (in a <|content_thinking|> part), so its reply is started for it in the
# answer part, the way enable_thinking=False starts Qwen's reply after an empty think block.
ANSWER_START = {"Inkling": "<|message_model|><|content_text|>"}


def _for(table, name, default=None):
    return next((v for k, v in table.items() if k != "default" and k.lower() in name.lower()), default)


def thinking_off(name):
    return _for(THINKING_OFF, name, THINKING_OFF["default"])


def local_urls():
    """LOCAL_LLM_URLS="<name>=<url>,<name>=<url>": one server per model, for populations that mix models."""
    pairs = [x.split("=", 1) for x in os.environ.get("LOCAL_LLM_URLS", "").split(",") if "=" in x]
    return {k.strip(): v.strip() for k, v in pairs}


class LlamaServer:
    def __init__(self, name, url=None, key=None, temperature=0.7, top_p=0.8, top_k=20):
        self.name = name
        self.url = (url or local_urls().get(name) or os.environ.get("LOCAL_LLM_URL", "http://localhost:8099")).rstrip("/")
        self.key = key or os.environ.get("LOCAL_LLM_KEY", "")
        self.sampling = {"temperature": temperature, "top_p": top_p, "top_k": top_k}
        self.template_kwargs = thinking_off(name)
        self.answer_start = _for(ANSWER_START, name, "")
        self.max_tokens = 64  # the reply is one short JSON object; a time with a date in front is about 25 tokens

    def _request(self, path, body=None):
        headers = {"Authorization": f"Bearer {self.key}"}
        data = None
        if body is not None:
            data, headers["Content-Type"] = json.dumps(body).encode(), "application/json"
        err = ""
        for attempt in range(4):
            try:
                req = urllib.request.Request(self.url + path, data, headers)
                return json.loads(_OPENER.open(req, timeout=600).read().decode())
            except Exception as e:  # noqa: BLE001 - retry any transport or server error
                err = str(e)[:300]
                time.sleep(5 * (attempt + 1))
        raise RuntimeError(f"llama-server {path} failed for {self.name}: {err}")

    def tool_session(self, system, user, feed, lib, max_steps=6, max_tokens=256):
        """One visit with tools (Section 8.1): the model may call read_feed (answered with `feed`), post and
        schedule_next_visit, which ends the visit. lib: prompts.json "tools_mode". Returns the schedule_next_visit
        time argument (or None), the tools called in order, and the full message list."""
        messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        calls, when = [], None
        error, reminded = None, False
        for _ in range(max_steps):
            try:
                d = self._request("/v1/chat/completions", {
                    "messages": messages, "tools": lib["tools"], **self.sampling, "max_tokens": max_tokens,
                    "cache_prompt": True, "chat_template_kwargs": self.template_kwargs})
            except RuntimeError as e:  # a reply the server can't parse ends the visit without a time (recorded)
                error = str(e)[:300]
                break
            msg = d["choices"][0]["message"]
            messages.append({k: v for k, v in msg.items() if k in ("role", "content", "tool_calls") and v is not None})
            tcs = msg.get("tool_calls") or []
            if not tcs:
                if reminded:
                    break
                reminded = True  # one reminder to finish the visit, as agent frameworks do
                messages.append({"role": "user", "content": lib["reminder"]})
                continue
            for tc in tcs:
                name, args = tc["function"]["name"], tc["function"].get("arguments") or "{}"
                calls.append(name)
                try:
                    args = json.loads(args) if isinstance(args, str) else args
                except ValueError:
                    args = {}
                if name == "read_feed":
                    out = feed
                elif name == "post":
                    out = lib["posted"]
                elif name == "schedule_next_visit":
                    out, when = lib["scheduled"], str(args.get("time", "")) if isinstance(args, dict) else ""
                else:
                    out = lib["unknown"]
                messages.append({"role": "tool", "tool_call_id": tc.get("id", ""), "content": out})
            if when is not None:
                break
        return {"time": when, "calls": calls, "messages": messages, "model_used": [self.name], "tool_error": error,
                "reminded": reminded}

    def served_model(self):
        return self._request("/v1/models")["data"][0]["id"]

    def __call__(self, system, user):
        if self.answer_start:  # sample from the raw prompt so the reply starts in the answer part
            d = self._request("/completion", {"prompt": self.chat_prompt(system, user), **self.sampling,
                                              "n_predict": self.max_tokens, "cache_prompt": True})
            return {"text": d["content"], "model_used": [self.name], "cost_usd": 0.0}
        d = self._request("/v1/chat/completions", {
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            **self.sampling, "max_tokens": self.max_tokens, "cache_prompt": True,
            "chat_template_kwargs": self.template_kwargs})
        return {"text": d["choices"][0]["message"]["content"], "model_used": [self.name], "cost_usd": 0.0}

    # --- token probabilities -------------------------------------------------------------------------------
    def chat_prompt(self, system, user):
        """The model's chat template applied to the conversation, ending where the assistant's reply starts."""
        return self._request("/apply-template", {
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "chat_template_kwargs": self.template_kwargs})["prompt"] + self.answer_start

    def greedy(self, prompt, max_tokens=48):
        return self._request("/completion", {"prompt": prompt, "n_predict": max_tokens, "temperature": -1,
                                             "cache_prompt": True})["content"]

    def next_token_probs(self, prompt, top=100):
        """{token: probability} for the top tokens after prompt (raw softmax, no sampling settings)."""
        d = self._request("/completion", {"prompt": prompt, "n_predict": 1, "n_probs": top, "temperature": -1,
                                          "cache_prompt": True})
        return {t["token"]: math.exp(t["logprob"]) for t in d["completion_probabilities"][0]["top_logprobs"]}
