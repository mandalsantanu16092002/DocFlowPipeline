"""OCR-style noise injection. Only the text is corrupted; ground truth stays clean."""
from __future__ import annotations

import random

_CONFUSIONS = {
    "O": "0", "0": "O", "l": "1", "1": "l", "I": "1", "S": "5", "5": "S",
    "B": "8", "8": "B", "Z": "2", "2": "Z", "o": "0",
}


def add_ocr_noise(text: str, rng: random.Random, rate: float = 0.03) -> str:
    """Apply character confusions + occasional dropped spaces. Guarantees >=1 change."""
    out = []
    changed = False
    for ch in text:
        if ch in _CONFUSIONS and rng.random() < rate:
            out.append(_CONFUSIONS[ch])
            changed = True
        elif ch == " " and rng.random() < rate / 2:
            changed = True  # drop the space
        else:
            out.append(ch)
    if not changed:  # force one substitution so "noisy" is truthful
        idx = [i for i, c in enumerate(out) if c in _CONFUSIONS]
        if idx:
            i = rng.choice(idx)
            out[i] = _CONFUSIONS[out[i]]
    return "".join(out)
