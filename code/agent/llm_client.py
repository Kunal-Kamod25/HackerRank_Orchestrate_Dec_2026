import json
import re
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import ollama

from agent.config import OLLAMA_HOST


@dataclass
class UsageStats:
    model_calls: Dict[str, int] = field(default_factory=dict)
    prompt_tokens: Dict[str, int] = field(default_factory=dict)
    completion_tokens: Dict[str, int] = field(default_factory=dict)
    latencies_sec: Dict[str, float] = field(default_factory=dict)

    def record(self, model: str, prompt_toks: int, comp_toks: int, elapsed: float) -> None:
        self.model_calls[model] = self.model_calls.get(model, 0) + 1
        self.prompt_tokens[model] = self.prompt_tokens.get(model, 0) + prompt_toks
        self.completion_tokens[model] = self.completion_tokens.get(model, 0) + comp_toks
        self.latencies_sec[model] = self.latencies_sec.get(model, 0.0) + elapsed

    def merge(self, other: "UsageStats") -> None:
        for m, c in other.model_calls.items():
            self.model_calls[m] = self.model_calls.get(m, 0) + c
        for m, t in other.prompt_tokens.items():
            self.prompt_tokens[m] = self.prompt_tokens.get(m, 0) + t
        for m, t in other.completion_tokens.items():
            self.completion_tokens[m] = self.completion_tokens.get(m, 0) + t
        for m, l in other.latencies_sec.items():
            self.latencies_sec[m] = self.latencies_sec.get(m, 0.0) + l

    def to_dict(self) -> Dict[str, Any]:
        return {
            "model_calls": dict(self.model_calls),
            "prompt_tokens": dict(self.prompt_tokens),
            "completion_tokens": dict(self.completion_tokens),
            "total_tokens_by_model": {
                m: self.prompt_tokens.get(m, 0) + self.completion_tokens.get(m, 0)
                for m in self.model_calls
            },
            "latencies_sec": {m: round(v, 3) for m, v in self.latencies_sec.items()},
        }


def extract_json_object(text: str) -> Optional[Dict[str, Any]]:
    """Parse a JSON object from model output, tolerating markdown fences or preamble."""
    text = text.strip()
    if not text:
        return None
    try:
        parsed = json.loads(text)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass

    fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
    if fence:
        try:
            parsed = json.loads(fence.group(1))
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            pass

    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end > start:
        try:
            parsed = json.loads(text[start : end + 1])
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            pass
    return None


class OllamaLLMClient:
    def __init__(self, host: str = OLLAMA_HOST) -> None:
        self.client = ollama.Client(host=host)
        self.usage = UsageStats()

    def chat_json(
        self,
        model: str,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.1,
        num_predict: int = 1200,
        num_ctx: int = 8192,
        retries: int = 2,
    ) -> Dict[str, Any]:
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
        last_err: Optional[str] = None
        for attempt in range(retries + 1):
            t0 = time.perf_counter()
            resp = self.client.chat(
                model=model,
                messages=messages,
                options={
                    "temperature": temperature,
                    "num_predict": num_predict,
                    "num_ctx": num_ctx,
                },
            )
            dt = time.perf_counter() - t0
            p_toks = int(resp.get("prompt_eval_count") or 0)
            c_toks = int(resp.get("eval_count") or 0)
            self.usage.record(model, p_toks, c_toks, dt)

            raw = resp["message"]["content"]
            parsed = extract_json_object(raw)
            if parsed is not None:
                return {
                    "parsed": parsed,
                    "raw": raw,
                    "prompt_tokens": p_toks,
                    "completion_tokens": c_toks,
                    "latency_sec": round(dt, 3),
                }
            last_err = f"Invalid JSON on attempt {attempt + 1}: {raw[:200]}"
            messages.append({"role": "assistant", "content": raw})
            messages.append(
                {
                    "role": "user",
                    "content": "Your previous reply was not valid JSON. Return ONLY a single valid JSON object.",
                }
            )
        raise RuntimeError(last_err or "Failed to obtain JSON from Ollama")

    def chat_text(
        self,
        model: str,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.1,
        num_predict: int = 200,
        num_ctx: int = 4096,
    ) -> Dict[str, Any]:
        t0 = time.perf_counter()
        resp = self.client.chat(
            model=model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            options={"temperature": temperature, "num_predict": num_predict, "num_ctx": num_ctx},
        )
        dt = time.perf_counter() - t0
        p_toks = int(resp.get("prompt_eval_count") or 0)
        c_toks = int(resp.get("eval_count") or 0)
        self.usage.record(model, p_toks, c_toks, dt)
        return {
            "text": resp["message"]["content"].strip(),
            "prompt_tokens": p_toks,
            "completion_tokens": c_toks,
            "latency_sec": round(dt, 3),
        }

    def chat_vision(
        self,
        model: str,
        prompt: str,
        image_bytes_list: List[bytes],
        temperature: float = 0.1,
        num_predict: int = 500,
    ) -> Dict[str, Any]:
        t0 = time.perf_counter()
        resp = self.client.chat(
            model=model,
            messages=[
                {
                    "role": "user",
                    "content": prompt,
                    "images": image_bytes_list,
                }
            ],
            options={"temperature": temperature, "num_predict": num_predict, "num_ctx": 2048},
        )
        dt = time.perf_counter() - t0
        p_toks = int(resp.get("prompt_eval_count") or 0)
        c_toks = int(resp.get("eval_count") or 0)
        self.usage.record(model, p_toks, c_toks, dt)
        return {
            "text": resp["message"]["content"].strip(),
            "prompt_tokens": p_toks,
            "completion_tokens": c_toks,
            "latency_sec": round(dt, 3),
        }
