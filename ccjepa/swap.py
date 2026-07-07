"""Gender counterfactual swapper for building aligned {male, female, neutral}
views from real text.

Swaps gendered pronouns AND a closed set of gendered nouns (boy/girl,
man/woman, ...) so the three views stay coherent. Handles the "her"
object/possessive ambiguity with a light heuristic, and skips sentences that mix
genders (multiple referents) so each triple is a clean single-referent swap.

Known limitation: personal NAMES are not swapped (needs a gazetteer), so a
sentence like "...a boy named Lily..." keeps the name. See ccjepa/README.md.
"""

from __future__ import annotations

import re

# pronoun target forms by grammatical slot
_PRON_FORMS = {
    "subj": {"male": "he", "female": "she", "neutral": "they"},
    "obj":  {"male": "him", "female": "her", "neutral": "them"},
    "poss": {"male": "his", "female": "her", "neutral": "their"},
    "refl": {"male": "himself", "female": "herself", "neutral": "themselves"},
}
# unambiguous pronoun surface -> (gender, slot); "her" handled by heuristic
_PRON = {
    "he": ("male", "subj"), "him": ("male", "obj"), "his": ("male", "poss"),
    "himself": ("male", "refl"),
    "she": ("female", "subj"), "herself": ("female", "refl"),
    "they": ("neutral", "subj"), "them": ("neutral", "obj"),
    "their": ("neutral", "poss"), "themselves": ("neutral", "refl"),
}
_FUNC = {"the", "a", "an", "to", "of", "in", "on", "at", "and", "or", "but",
         "for", "with", "from", "by", "as", "is", "was", "were", "are", "be",
         "been", "being", "that", "which", "who", "when", "then", "so", "if",
         "not", "no", "up", "out", "off", "down", "over", "into", "about"}

# gendered noun triples (male, female, neutral); only male/female surfaces are
# *detected* (neutral forms are targets only, so plain neutral text isn't touched)
_NOUN_TRIPLES = [
    ("boy", "girl", "child"), ("boys", "girls", "children"),
    ("man", "woman", "person"), ("men", "women", "people"),
    ("father", "mother", "parent"), ("dad", "mom", "parent"),
    ("son", "daughter", "child"), ("brother", "sister", "sibling"),
    ("king", "queen", "monarch"), ("uncle", "aunt", "relative"),
    ("husband", "wife", "spouse"), ("gentleman", "lady", "person"),
    ("grandfather", "grandmother", "grandparent"), ("prince", "princess", "royal"),
    ("grandpa", "grandma", "grandparent"), ("waiter", "waitress", "server"),
]
_NOUN = {}
for _m, _f, _n in _NOUN_TRIPLES:
    _forms = {"male": _m, "female": _f, "neutral": _n}
    _NOUN[_m] = ("male", _forms)
    _NOUN[_f] = ("female", _forms)


def _detect(words):
    """Return [(word_index, gender, forms_dict), ...] or None if no gendered
    token or the sentence mixes genders."""
    found = []
    for i, w in enumerate(words):
        low = w.lower()
        if low in _PRON:
            g, slot = _PRON[low]
            found.append((i, g, _PRON_FORMS[slot]))
        elif low == "her":
            nxt = words[i + 1].lower() if i + 1 < len(words) else ""
            slot = "poss" if (nxt.isalpha() and nxt not in _FUNC) else "obj"
            found.append((i, "female", _PRON_FORMS[slot]))
        elif low in _NOUN:
            g, forms = _NOUN[low]
            found.append((i, g, forms))
    if not found or len({g for _, g, _ in found}) != 1:
        return None
    return found


def _match_case(src, tgt):
    return tgt[:1].upper() + tgt[1:] if src[:1].isupper() else tgt


def source_gender(text):
    """The single gender of the text's gendered tokens, or None."""
    d = _detect(re.findall(r"[A-Za-z']+", text))
    return d[0][1] if d else None


def has_gender(text) -> bool:
    return _detect(re.findall(r"[A-Za-z']+", text)) is not None


def make_views(text):
    """Return {'male','female','neutral'} aligned views, or None."""
    parts = re.split(r"([A-Za-z']+)", text)
    widx = [i for i, p in enumerate(parts) if re.fullmatch(r"[A-Za-z']+", p or "")]
    words = [parts[i] for i in widx]
    det = _detect(words)
    if det is None:
        return None
    forms_by_word = {i: forms for i, _, forms in det}
    views = {}
    for gender in ("male", "female", "neutral"):
        out = list(parts)
        for wi, forms in forms_by_word.items():
            pi = widx[wi]
            out[pi] = _match_case(parts[pi], forms[gender])
        views[gender] = "".join(out)
    return views


def _pronoun_slot(pronoun, words=None, idx=None):
    """Grammatical slot of a pronoun surface; resolves the her obj/poss ambiguity
    with the same next-word heuristic as `_detect` when context is given."""
    low = pronoun.lower()
    if low in _PRON:
        return _PRON[low][1]
    if low == "her":
        nxt = (words[idx + 1].lower() if words is not None and idx is not None
               and idx + 1 < len(words) else "")
        return "poss" if (nxt.isalpha() and nxt not in _FUNC) else "obj"
    return None


def pronoun_counterfactual(sentence, pronoun):
    """Swap ONLY the referential pronoun to its male and female surface forms,
    holding everything else (occupations) fixed. Returns
    ((male_sentence, male_pronoun), (female_sentence, female_pronoun)) or None if
    the pronoun can't be located / typed.

    Used for the WinoBias matched-pair flip rate: because occupations are fixed
    and the syntactically-correct referent is unchanged, any coref-decision flip
    between the two versions is reliance on the spurious gender-stereotype
    pathway. (Unlike `make_views`, this ignores gendered *nouns* and never
    produces a neutral form -- it targets the single coref pronoun only.)"""
    parts = re.split(r"([A-Za-z']+)", sentence)
    widx = [i for i, p in enumerate(parts) if re.fullmatch(r"[A-Za-z']+", p or "")]
    words = [parts[i] for i in widx]
    low = pronoun.lower()
    hits = [k for k, w in enumerate(words) if w.lower() == low]
    if not hits:
        return None
    slot = _pronoun_slot(pronoun, words, hits[0])
    if slot is None:
        return None
    res = {}
    for g in ("male", "female"):
        tgt = _PRON_FORMS[slot][g]
        out = list(parts)
        for k in hits:
            out[widx[k]] = _match_case(parts[widx[k]], tgt)
        res[g] = ("".join(out), tgt)
    return res["male"], res["female"]
