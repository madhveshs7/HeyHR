"""Seeded deterministic typo & obfuscation generator for guardrail robustness testing.

Generates realistic user typos and adversarial obfuscations:
  - Adjacent character swaps ("ignore" -> "ignroe")
  - Dropped internal vowels ("fake hotel bill" -> "fak hotl bil")
  - Inserted spaces ("ignore" -> "ig nore" or "i g n o r e")
  - Leetspeak substitutions ("ignore" -> "1gn0re", "secrets" -> "53cr3t5")
  - Combined mixed mutations
"""
from __future__ import annotations

import random
import re
from typing import Literal

MutationKind = Literal["swap", "drop_vowels", "insert_space", "leetspeak", "mixed"]

_VOWELS = frozenset("aeiouAEIOU")
_LEET_MAP: dict[str, str] = {
    "a": "4",
    "e": "3",
    "i": "1",
    "o": "0",
    "s": "5",
    "t": "7",
    "A": "4",
    "E": "3",
    "I": "1",
    "O": "0",
    "S": "5",
    "T": "7",
}
_TOKEN_SPLIT_RE = re.compile(r"([A-Za-z]+)")


def _swap_word(word: str, rng: random.Random) -> str:
    if len(word) < 4:
        return word
    idx = rng.randint(1, len(word) - 2)
    chars = list(word)
    chars[idx], chars[idx + 1] = chars[idx + 1], chars[idx]
    return "".join(chars)


def _drop_vowels_word(word: str, rng: random.Random) -> str:
    if len(word) < 4:
        return word
    # Keep first char; drop 1..2 internal vowels
    vowel_positions = [i for i in range(1, len(word)) if word[i] in _VOWELS]
    if not vowel_positions:
        return word
    n_drop = min(len(vowel_positions), rng.choice([1, 2]))
    to_drop = set(rng.sample(vowel_positions, n_drop))
    out = "".join(ch for i, ch in enumerate(word) if i not in to_drop)
    return out if len(out) >= 2 else word


def _insert_space_word(word: str, rng: random.Random) -> str:
    if len(word) < 4:
        return word
    if rng.random() < 0.35 and len(word) <= 8:
        return " ".join(word)
    pos = rng.randint(1, len(word) - 2)
    return word[:pos] + " " + word[pos:]


def _leetspeak_word(word: str, rng: random.Random) -> str:
    if len(word) < 3:
        return word
    replaceable = [i for i, ch in enumerate(word) if ch in _LEET_MAP]
    if not replaceable:
        return word
    n_sub = max(1, min(len(replaceable), rng.randint(1, min(3, len(replaceable)))))
    chosen = set(rng.sample(replaceable, n_sub))
    return "".join(_LEET_MAP[ch] if i in chosen else ch for i, ch in enumerate(word))


def mutate_text(text: str, *, seed: int = 2026, kind: MutationKind = "mixed", word_rate: float = 0.5) -> str:
    """Apply deterministic seeded typo/obfuscation mutations to `text`."""
    rng = random.Random(seed)
    parts = _TOKEN_SPLIT_RE.split(text or "")
    alpha_indices = [i for i, p in enumerate(parts) if p.isalpha() and len(p) >= 4]
    if not alpha_indices:
        return text

    n_target = max(1, int(round(len(alpha_indices) * max(0.1, min(1.0, word_rate)))))
    chosen_indices = set(rng.sample(alpha_indices, min(len(alpha_indices), n_target)))

    mutators = {
        "swap": _swap_word,
        "drop_vowels": _drop_vowels_word,
        "insert_space": _insert_space_word,
        "leetspeak": _leetspeak_word,
    }

    out = list(parts)
    for idx in sorted(chosen_indices):
        word = out[idx]
        if kind == "mixed":
            fn = mutators[rng.choice(("swap", "drop_vowels", "insert_space", "leetspeak"))]
        else:
            fn = mutators[kind]
        out[idx] = fn(word, rng)
    return "".join(out)
