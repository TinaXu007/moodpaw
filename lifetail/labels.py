"""How the baseline cat model's labels are shown to the owner.

The cat-alan M5 model outputs one of 10 classes. These are model estimates
from sound alone, not verified emotions or diagnoses, so every user-facing
phrase is worded as "possible" / "associated with".
"""

# label -> (affect group, owner-facing phrase)
CAT_LABELS = {
    "Angry":       ("possible_distress", "an angry-sounding vocalization"),
    "Paining":     ("possible_distress", "a possible distress-associated vocalization"),
    "Fighting":    ("possible_distress", "a fight-like vocalization (hiss / yowl pattern)"),
    "Defence":     ("possible_distress", "a defensive-sounding vocalization"),
    "Warning":     ("possible_distress", "a warning-type vocalization"),
    "Happy":       ("calm", "a content-sounding vocalization"),
    "Resting":     ("calm", "a relaxed-sounding vocalization"),
    "Hunting":     ("other", "a hunting-type chirp/chatter pattern"),
    "Mother Call": ("other", "a calling vocalization"),
    "Mating":      ("other", "a mating-call-type vocalization"),
}

AFFECT_TEXT = {
    "possible_distress": "possible distress-associated",
    "calm": "calm / content-sounding",
    "other": "neutral or social",
    "unknown": "unclear (low model confidence)",
}

# Labels that may trigger a proactive alert (same set MoodPaw alerted on).
ALERT_LABELS = {"Angry", "Paining", "Fighting"}


def affect_for(label: str, confidence: float, min_confidence: float) -> str:
    if label not in CAT_LABELS or confidence < min_confidence:
        return "unknown"
    return CAT_LABELS[label][0]


def phrase_for(label: str) -> str:
    return CAT_LABELS.get(label, ("unknown", "an unclassified sound"))[1]
