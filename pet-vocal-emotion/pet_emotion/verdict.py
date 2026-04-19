AGITATED_EMO = {"生气/angry", "恐惧/fearful", "吃惊/surprised", "厌恶/disgusted"}

DOG_MEANING = {
    "bark": "alert / excited",
    "growl": "aggressive / warning",
    "grunt": "content / relaxed",
}

CAT_DISTRESS = {"Angry", "Paining", "Fighting", "Warning", "Defence"}

# Narrower sets used for *alerting* (Telegram push). Other verdicts still
# appear in the live event table but don't ping the owner's phone.
ALERT_CAT_LABELS = {"Angry", "Paining", "Fighting"}
ALERT_DOG_LABELS = {"growl"}


def should_alert(event: dict) -> bool:
    """True if the owner should be pushed about this event.

    Based on the raw species-specific label (not the fused verdict), so we
    can say 'Fighting yes, Warning no' for cats even though both are cat
    distress. Unknown / missing labels never alert.
    """
    species = event.get("species")
    label = event.get("specific_label")
    if not label:
        return False
    if species == "dog":
        return label in ALERT_DOG_LABELS
    if species == "cat":
        return label in ALERT_CAT_LABELS
    return False


def arousal_score(emo_labels, emo_scores):
    return sum(s for l, s in zip(emo_labels, emo_scores) if l in AGITATED_EMO)


def fuse_verdict(species, dog_label=None, cat_label=None, arousal=0.0):
    if species == "dog":
        if dog_label == "growl":
            return "WARNING", "aggressive growl"
        if dog_label == "bark":
            return "AGITATED", "alert bark" if arousal > 0.5 else "bark"
        if dog_label == "grunt":
            return "CALM", "content grunt"
    if species == "cat" and cat_label is not None:
        state = "DISTRESS" if cat_label in CAT_DISTRESS else "CALM"
        return state, f"cat: {cat_label.lower()}"
    return ("AGITATED" if arousal > 0.5 else "CALM"), None
