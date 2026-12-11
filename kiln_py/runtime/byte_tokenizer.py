"""tokenizer.json where each byte 0-255 is its own token, no merges. For the toy model."""
from __future__ import annotations

import json
from pathlib import Path


def _byte_to_unicode_table() -> dict[int, str]:
    """GPT-2 byte -> character table. Must match csrc/tokenizer/bpe.cpp."""
    printable = (list(range(ord("!"), ord("~") + 1)) +
                 list(range(0xA1, 0xAC + 1)) +
                 list(range(0xAE, 0xFF + 1)))
    mapping: dict[int, str] = {}
    next_extra = 256
    for byte in range(256):
        if byte in printable:
            mapping[byte] = chr(byte)
        else:
            mapping[byte] = chr(next_extra)
            next_extra += 1
    return mapping


def write_byte_level_tokenizer_json(path: Path) -> None:
    """Token id N is byte N."""
    byte_to_char = _byte_to_unicode_table()
    vocab = {byte_to_char[byte]: byte for byte in range(256)}
    data = {"model": {"vocab": vocab, "merges": []}}
    path.write_text(json.dumps(data))
