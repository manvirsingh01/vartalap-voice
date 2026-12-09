"""Text tokenizer (the 73,448-token MiniCPM vocabulary VoxCPM was trained with).

Matches VoxCPM's preprocessing: plain ``tokenize`` (no BOS/EOS) and multi-character CJK tokens split into single
characters, because the model only ever saw single-character Chinese ids.
"""

from __future__ import annotations

from pathlib import Path


def _is_cjk(c: str) -> bool:
    return (
        "一" <= c <= "鿿"
        or "㐀" <= c <= "䶿"
        or "豈" <= c <= "﫿"
        or "\U00020000" <= c <= "\U0002a6df"
    )


class TextTokenizer:
    def __init__(self, ckpt_dir: str | Path):
        from transformers import LlamaTokenizerFast

        ckpt_dir = Path(ckpt_dir)
        if not (ckpt_dir / "tokenizer.json").exists():
            raise FileNotFoundError(f"{ckpt_dir}/tokenizer.json not found (run `vartalap download` first)")
        self.tok = LlamaTokenizerFast.from_pretrained(str(ckpt_dir))
        self._multichar = {
            t for t in self.tok.get_vocab() if len(t) >= 2 and all("一" <= c <= "鿿" for c in t)
        }

    def tokenize(self, text: str) -> list[str]:
        out: list[str] = []
        for t in self.tok.tokenize(text):
            clean = t.replace("▁", "")
            out.extend(list(clean) if clean in self._multichar else [t])
        return out

    def __call__(self, text: str) -> list[int]:
        return self.tok.convert_tokens_to_ids(self.tokenize(text))

    def unk_ratio(self, text: str) -> float:
        """Share of tokens that map to <unk>; used by data prep to reject unsupported scripts."""
        ids = self(text)
        return sum(i == self.tok.unk_token_id for i in ids) / max(len(ids), 1)
