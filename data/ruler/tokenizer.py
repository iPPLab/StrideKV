"""Tokenizer adapter used by the bundled RULER generators."""

from typing import List


def select_tokenizer(tokenizer_type, tokenizer_path):
    if tokenizer_type != "hf":
        raise ValueError("StrideKV RULER generation supports tokenizer_type=hf only")
    return HFTokenizer(tokenizer_path)


class HFTokenizer:
    def __init__(self, model_path) -> None:
        from transformers import AutoTokenizer

        self.tokenizer = AutoTokenizer.from_pretrained(
            model_path,
            use_fast=True,
            legacy=False,
            trust_remote_code=True,
        )

    def text_to_tokens(self, text: str) -> List[str]:
        return self.tokenizer.tokenize(text)

    def tokens_to_text(self, tokens: List[str]) -> str:
        return self.tokenizer.convert_tokens_to_string(tokens)
