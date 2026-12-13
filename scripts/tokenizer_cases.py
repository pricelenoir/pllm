#!/usr/bin/env python3
"""Write tokenizer test cases (text + HF token ids) for pllm's C++ tokenizer tests.

Output: tests/golden/tokenizer_cases.json (small, committed). Each case has:
  text            the input string
  ids             HF `tokenizers` encoding (no special tokens added)
  nfc_sensitive   true if NFC-normalizing the text changes it. pllm does not implement NFC, so the C++ test
                  expects a mismatch on exactly these cases.

Usage:  .venv/bin/python scripts/tokenizer_cases.py
"""
import json
import os
import unicodedata

from tokenizers import Tokenizer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

CASES = [
    "",
    "Hello, world!",
    "The quick brown fox jumps over the lazy dog.",
    "hello",
    " hello",
    "  leading spaces",
    "trailing spaces   ",
    "multiple    spaces   between words",
    "tabs\tand\t\ttabs",
    "new\nlines\n\n\nmany",
    "\r\nwindows line endings\r\n",
    "   \n  \n   indented\n",
    "end with space ",
    "I'm don't we'll they've she'd you're it's",
    "I'M DON'T WE'LL THEY'VE SHE'D YOU'RE IT'S",
    "'s 'tis o'clock rock'n'roll",
    "1234567890 3.14159 1,000,000 -42 1e10 0x1F",
    "!!!??? ... --- ((( ))) {}[]<>@#$%^&*~`|\\/",
    "def foo(x):\n    return x * 2\n",
    "int main() { return 0; }",
    "for (int i = 0; i < n; ++i) {\n\tsum += a[i];\n}",
    "你好，世界！这是一个测试。",
    "こんにちは世界、カタカナ",
    "안녕하세요 세계",
    "Hello 😀👍🏽 🇺🇸 family 👨‍👩‍👧 ok",
    "café naïve résumé Ångström",
    "Привет мир! Ελληνικά",
    "مرحبا بالعالم",
    "नमस्ते दुनिया",
    "٣٤٥ ①②③ ½ Ⅻ",
    " nbsp　ideographic thin",
    "supercalifragilisticexpialidocious",
    "https://example.com/path?q=1&r=two#frag",
    "<|im_start|>user\nhi there<|im_end|>\n<|im_start|>assistant\n",
    "<think>\n\n</think>\n\nanswer",
    "<|endoftext|>",
    "a<|im_end|>b",
    "é decomposed accent",   # NFC-sensitive: NFC turns e + U+0301 into é
    "Ａｂｃ fullwidth",
    "x" * 300,
    "mixed123numbers456and789letters",
    "  \t  \n",
]


def main():
    tok = Tokenizer.from_file(os.path.join(ROOT, "models", "Qwen3-0.6B", "tokenizer.json"))
    out = []
    for text in CASES:
        ids = tok.encode(text, add_special_tokens=False).ids
        out.append({
            "text": text,
            "ids": ids,
            "nfc_sensitive": unicodedata.normalize("NFC", text) != text,
        })
    path = os.path.join(ROOT, "tests", "golden", "tokenizer_cases.json")
    with open(path, "w") as f:
        json.dump({"cases": out}, f, ensure_ascii=False, indent=1)
    print(f"wrote {len(out)} cases -> {path}")


if __name__ == "__main__":
    main()
