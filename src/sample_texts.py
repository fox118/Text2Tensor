"""Sample texts for experimenting with tokenizer behavior."""

from __future__ import annotations

ENGLISH_EXAMPLE = (
    "Tokenizers disagree about spaces, punctuation, and weirdlyLongCamelCaseWords."
)
WHITESPACE_EXAMPLE = "One space.  Two spaces.\tA tab.\nA new line with indentation."
SPANISH_EXAMPLE = "El niño pidió piñata, café, jalapeño y una explicación clara."
MIXED_LANGUAGE_EXAMPLE = "English + español + 日本語 + العربية + हिंदी in one sentence."
PYTHON_CODE_EXAMPLE = (
    "def encode_batch(texts: list[str]) -> list[list[int]]:\n"
    "    return [tokenizer.encode(text) for text in texts]"
)
MARKDOWN_EXAMPLE = "# Token Notes\n\n- **bold** text\n- `inline_code()`\n- [link](https://example.com?q=tokens)"
MATH_SYMBOLS_EXAMPLE = "E = mc^2; pi ~= 3.14159; x -> y; ∑ tokens_i / √d_model."
EMOJI_EXAMPLE = "Tiny robots 🤖 split text 🧩 into tokens ✨, sometimes surprisingly."
KUBERNETES_CLI_EXAMPLE = (
    "kubectl get pods -n kube-system --field-selector=status.phase=Running -o wide"
)
JSON_EXAMPLE = '{"model":"gpt-ish","temperature":0.7,"tokens":["hello"," world"]}'
URL_EXAMPLE = "https://docs.example.dev/tokenizers?q=byte-pair&lang=en#visualize"

SAMPLE_TEXTS = {
    "Tokenizer stress test": ENGLISH_EXAMPLE,
    "Whitespace and newlines": WHITESPACE_EXAMPLE,
    "Spanish accents": SPANISH_EXAMPLE,
    "Mixed languages": MIXED_LANGUAGE_EXAMPLE,
    "Python type hints": PYTHON_CODE_EXAMPLE,
    "Markdown and URL": MARKDOWN_EXAMPLE,
    "Math and symbols": MATH_SYMBOLS_EXAMPLE,
    "Emoji sequence": EMOJI_EXAMPLE,
    "Kubernetes CLI": KUBERNETES_CLI_EXAMPLE,
    "Compact JSON": JSON_EXAMPLE,
    "URL fragments": URL_EXAMPLE,
}
