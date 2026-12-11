"""Token-aware context window packer so agent prompts stay bounded and predictable."""

from __future__ import annotations

from pydantic import BaseModel, Field


class ContextItem(BaseModel):
    """Candidate file or snippet eligible for prompt inclusion."""

    path: str
    content: str
    score: float = 0.0


class PackedContext(BaseModel):
    """Context bundle packed strictly within a token budget."""

    rendered: str
    included_paths: list[str] = Field(default_factory=list)
    truncated_paths: list[str] = Field(default_factory=list)
    estimated_tokens: int = 0


def estimate_tokens(text: str) -> int:
    """Fast conservative token estimate (~3.6 chars/token for mixed code)."""
    if not text:
        return 0
    return max(1, (len(text) + 3) // 4)


def pack_context(items: list[ContextItem], max_tokens: int = 3500) -> PackedContext:
    """Pack highest-ranked context items up to `max_tokens`, truncating the tail safely."""
    sections: list[str] = []
    included: list[str] = []
    truncated: list[str] = []
    used_tokens = 0

    for item in items:
        header = f"### File: {item.path} (score={item.score:.4f})\n```python\n"
        footer = "\n```"
        block = f"{header}{item.content.rstrip()}{footer}"
        block_tokens = estimate_tokens(block)

        if used_tokens + block_tokens <= max_tokens:
            sections.append(block)
            included.append(item.path)
            used_tokens += block_tokens
            continue

        tail_marker = "\n# ... [truncated]"
        remaining = max_tokens - used_tokens - estimate_tokens(header + tail_marker + footer)
        if remaining >= 80:
            char_budget = remaining * 4
            clipped = item.content[:char_budget].rstrip()
            sections.append(f"{header}{clipped}\n# ... [truncated]{footer}")
            included.append(item.path)
            truncated.append(item.path)
            used_tokens = max_tokens
        break

    return PackedContext(
        rendered="\n\n".join(sections),
        included_paths=included,
        truncated_paths=truncated,
        estimated_tokens=used_tokens,
    )
