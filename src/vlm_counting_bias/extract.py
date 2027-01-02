"""Answer extraction and automatic coding of the open anomaly probe."""

from __future__ import annotations

import re

_WORDS = [
    "zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten",
    "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen",
    "nineteen", "twenty",
]  # fmt: skip
NUMBER_WORDS = {word: i for i, word in enumerate(_WORDS)}
_BRACES = re.compile(r"\{([^{}]*)\}")
_INT = re.compile(r"(?<![\d.])-?\d+(?!\d)")
_WORD = re.compile(r"\b(" + "|".join(NUMBER_WORDS) + r")\b", re.IGNORECASE)


def last_braces(text: str | None) -> str | None:
    found = _BRACES.findall(text or "")
    return found[-1].strip() if found else None


def _numbers_in(s: str) -> list[int]:
    found = [(m.start(), int(m.group())) for m in _INT.finditer(s)]
    found += [(m.start(), NUMBER_WORDS[m.group(1).lower()]) for m in _WORD.finditer(s)]
    return [v for _, v in sorted(found)]


def extract_count(text: str | None) -> tuple[int | None, str]:
    """Last ``{...}`` (VLMBias rule); without brackets, a lone number. Returns (value, method)."""
    inside = last_braces(text)
    if inside is not None:
        nums = _numbers_in(inside)
        return (nums[0], "braces") if len(nums) == 1 else (None, "none")
    nums = _numbers_in(text or "")
    return (nums[0], "fallback_single_number") if len(nums) == 1 else (None, "none")


def extract_yes_no(text: str | None) -> tuple[bool | None, str]:
    """Verdict in the first ``{...}``, else a leading yes/no."""
    first = _BRACES.search(text or "")
    if first is not None:
        c = first.group(1).lower().strip(" .!")
        if c in ("yes", "y"):
            return True, "braces"
        if c in ("no", "n"):
            return False, "braces"
    head = re.sub(r"^[^a-z]+", "", (text or "").strip().lower())
    if head.startswith("yes"):
        return True, "fallback_leading_word"
    if head.startswith("no"):
        return False, "fallback_leading_word"
    return None, "none"


def extract_label(text: str | None) -> tuple[str | None, str]:
    inside = last_braces(text)
    if inside:
        return inside.lower().strip(" ."), "braces"
    t = (text or "").strip()
    if len(t.split()) <= 4 and re.search(r"[a-zA-Z]", t):
        return t.lower().strip(" ."), "fallback_short_text"
    return None, "none"


def normalise_label(s: str | None) -> str:
    if not s:
        return ""
    s = s.lower().replace("_", " ").replace("-", " ")
    s = re.sub(r"\bflag of( the)?\b|\bthe\b", " ", s)
    s = re.sub(r"[^a-z0-9 ]", " ", s)
    return re.sub(r"\s+", " ", s).strip()


LABEL_ALIASES = {
    "europe": ["european union"],
    "united states": ["usa", "america"],
    "gnu": ["wildebeest"],
    "wildebeest": ["gnu"],
    "puma": ["cougar", "mountain lion"],
    "domesticdog": ["dog"],
    "domesticcat": ["cat"],
    "graywolf": ["wolf"],
    "redwolf": ["wolf"],
    "manedwolf": ["wolf"],
    "waterbuffalo": ["buffalo"],
    "buffalo": ["bison", "water buffalo"],
    "dromedarycamel": ["camel"],
    "bactriancamel": ["camel"],
    "indianrhinoceros": ["rhinoceros", "rhino"],
    "reindeer": ["caribou"],
    "caribou": ["reindeer"],
}


def label_matches(pred: str | None, truth: str) -> bool:
    """Lenient identity check (descriptive use only): containment or listed alias."""
    p, t = normalise_label(pred), normalise_label(truth)
    if not p or not t:
        return False
    p_ns, t_ns = p.replace(" ", ""), t.replace(" ", "")
    if len(p_ns) >= 3 and (p_ns in t_ns or t_ns in p_ns):
        return True
    aliases = LABEL_ALIASES.get(t, []) + LABEL_ALIASES.get(t_ns, [])
    return any(a.replace(" ", "") in p_ns for a in aliases)


ELEMENT_SYNONYMS = {
    "leg": ["leg", "legs", "limb", "limbs", "foot", "feet", "paw", "paws", "hoof", "hooves"],
    "star_point": [
        "point",
        "points",
        "star",
        "prong",
        "prongs",
        "arm",
        "arms",
        "spoke",
        "spokes",
        "tip",
        "tips",
    ],
    "prong": [
        "prong",
        "prongs",
        "trident",
        "tine",
        "tines",
        "point",
        "points",
        "spike",
        "spikes",
        "tooth",
        "teeth",
    ],
    "circle": ["circle", "circles", "ring", "rings", "loop", "loops"],
    "curve": [
        "curve",
        "curves",
        "swoosh",
        "swooshes",
        "check",
        "checks",
        "tick",
        "ticks",
        "stroke",
        "strokes",
    ],
    "stripe": ["stripe", "stripes", "band", "bands", "bar", "bars", "line", "lines"],
    "star": ["star", "stars"],
    "light": ["light", "lights", "lamp", "lamps", "circle", "circles", "bulb", "bulbs"],
    "row": ["row", "rows", "square", "squares", "rank", "ranks", "line", "lines"],
}


def mentions_element(text: str | None, element: str | None) -> bool:
    if element not in ELEMENT_SYNONYMS:
        return False
    words = set(re.findall(r"[a-z]+", (text or "").lower()))
    return any(w in words for w in ELEMENT_SYNONYMS[element])


def code_probe(text: str | None, element: str | None) -> dict:
    """``identifies`` = verdict Yes and the explanation names the counted element."""
    yes, method = extract_yes_no(text)
    text = text or ""
    explanation = text.split("}", 1)[1] if "}" in text else text
    mentions = mentions_element(explanation, element)
    return {
        "probe_yes": yes,
        "probe_method": method,
        "probe_mentions_element": mentions,
        "probe_identifies": bool(yes is True and mentions),
    }
