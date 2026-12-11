"""Local HuggingFace Transformers provider executing tool-calling via SmolLM2-135M."""

from __future__ import annotations

import json
import os
import re
import time
import uuid
from functools import lru_cache
from typing import Any

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from forge_agent.core.models import LLMMessage, LLMResponse, TokenUsage, ToolCall
from forge_agent.providers.base import LLMProvider

_JSON_OBJ_RE = re.compile(r"\{.*\}", re.DOTALL)


@lru_cache(maxsize=2)
def _load_hf_model(model_name: str) -> tuple[Any, Any]:
    os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
    tok = AutoTokenizer.from_pretrained(model_name)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    model: Any = AutoModelForCausalLM.from_pretrained(
        model_name,
        dtype=torch.float32 if not torch.cuda.is_available() else torch.bfloat16,
    )
    model.eval()
    return tok, model


class LocalTransformersProvider(LLMProvider):
    """Zero-API-key HuggingFace local provider emitting structured ToolCalls."""

    def __init__(self, model: str = "HuggingFaceTB/SmolLM2-135M-Instruct") -> None:
        self.model = model

    async def complete(
        self,
        messages: list[LLMMessage],
        tools: list[dict[str, Any]] | None = None,
        temperature: float = 0.0,
        max_tokens: int = 128,
        stage: str = "agent",
    ) -> LLMResponse:
        started = time.perf_counter()
        tok, lm = _load_hf_model(self.model)

        tool_names = [
            str(t.get("function", {}).get("name", "")) for t in (tools or []) if isinstance(t, dict)
        ]
        prompt_parts = [f"[{m.role}] {m.content[:400]}" for m in messages[-4:]]
        if tool_names:
            prompt_parts.append(
                "Available tools: "
                + ", ".join(tool_names)
                + '. Respond with JSON {"tool":"<name>","arguments":{...}} or concise analysis.'
            )
        prompt_text = "\n".join(prompt_parts)
        enc = tok(prompt_text, return_tensors="pt", truncation=True, max_length=768)
        prompt_toks = int(enc["input_ids"].shape[1])

        with torch.inference_mode():
            out = lm.generate(
                **enc,
                max_new_tokens=min(max_tokens, 96),
                do_sample=temperature > 0.0,
                temperature=max(temperature, 1e-5) if temperature > 0.0 else None,
                pad_token_id=tok.pad_token_id,
            )
        gen_ids = out[0][prompt_toks:]
        text = str(tok.decode(gen_ids, skip_special_tokens=True)).strip()
        latency_ms = round((time.perf_counter() - started) * 1000.0, 2)

        parsed_calls: list[ToolCall] = []
        match = _JSON_OBJ_RE.search(text)
        if match:
            try:
                obj = json.loads(match.group(0))
                if isinstance(obj, dict) and str(obj.get("tool", "")) in set(tool_names):
                    parsed_calls.append(
                        ToolCall(
                            id=f"hf_{uuid.uuid4().hex[:8]}",
                            name=str(obj["tool"]),
                            arguments=(
                                obj["arguments"] if isinstance(obj.get("arguments"), dict) else {}
                            ),
                        )
                    )
            except json.JSONDecodeError:
                pass

        return LLMResponse(
            content=text,
            tool_calls=parsed_calls,
            usage=TokenUsage(
                prompt_tokens=prompt_toks,
                completion_tokens=int(len(gen_ids)),
            ),
            model=self.model,
            latency_ms=latency_ms,
        )
