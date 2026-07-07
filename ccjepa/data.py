"""Gender-counterfactual training data for CC-JEPA.

Each example is an aligned triple (male, female, neutral) that differs ONLY in
gendered tokens -- so they are JEPA "views of the same content". We generate
these from templates with explicit pronoun slots (unambiguous alignment); plug a
real corpus + a swap function in `build_corpus` later.

GENDER_TO_ID: male=0, female=1, neutral=2 (matches the control embedding order).
"""

from __future__ import annotations

import torch
from torch.utils.data import Dataset

GENDER_TO_ID = {"male": 0, "female": 1, "neutral": 2}

PRONOUNS = {
    "male": {"subj": "he", "obj": "him", "poss": "his", "refl": "himself"},
    "female": {"subj": "she", "obj": "her", "poss": "her", "refl": "herself"},
    "neutral": {"subj": "they", "obj": "them", "poss": "their", "refl": "themselves"},
}

_OCCS = ["doctor", "nurse", "engineer", "teacher", "lawyer", "developer",
         "manager", "designer", "scientist", "writer", "chef", "pilot",
         "accountant", "librarian", "mechanic", "artist", "analyst", "clerk"]

_TEMPLATES = [
    "The {occ} said {subj} would finish the project soon.",
    "After the meeting, the {occ} gathered {poss} notes and left.",
    "Everyone respected the {occ} because {subj} worked very hard.",
    "The {occ} reminded {refl} to stay focused under pressure.",
    "I asked the {occ} a question and {subj} answered clearly.",
    "The {occ} packed {poss} bag before heading to the office.",
    "When the deadline approached, the {occ} pushed {refl} harder.",
    "The {occ} told the client that {subj} would follow up tomorrow.",
    "People often go to the {occ} when {subj} is available.",
    "The {occ} double-checked {poss} work before submitting it.",
]


def build_corpus(max_examples: int | None = None) -> list[dict]:
    """Return aligned {male, female, neutral} triples. Replace this with a real
    corpus + counterfactual swap for non-toy training."""
    out = []
    for t in _TEMPLATES:
        for occ in _OCCS:
            out.append({g: t.format(occ=occ, **PRONOUNS[g])
                        for g in ("male", "female", "neutral")})
    if max_examples:
        out = out[:max_examples]
    return out


def build_corpus_from_texts(texts, max_examples=None) -> list[dict]:
    """Turn real sentences into aligned {male,female,neutral} triples. Keeps only
    he/she source sentences (clean single-person refs) via the swapper."""
    from ccjepa.swap import make_views, source_gender
    out = []
    for t in texts:
        if source_gender(t) not in ("male", "female"):
            continue
        v = make_views(t)
        if v:
            out.append(v)
        if max_examples and len(out) >= max_examples:
            break
    return out


def load_corpus_file(path, max_examples=None) -> list[dict]:
    """Read a staged corpus file (one sentence per line) -> counterfactual triples."""
    with open(path) as f:
        texts = [ln.strip() for ln in f if ln.strip()]
    return build_corpus_from_texts(texts, max_examples)


class CounterfactualDataset(Dataset):
    def __init__(self, corpus, tokenizer, max_len=48):
        self.corpus, self.tok, self.max_len = corpus, tokenizer, max_len

    def __len__(self):
        return len(self.corpus)

    def _tok(self, text):
        ids = self.tok(text, truncation=True, max_length=self.max_len,
                       add_special_tokens=True)["input_ids"]
        return ids

    def __getitem__(self, i):
        ex = self.corpus[i]
        return {g: self._tok(ex[g]) for g in ("male", "female", "neutral")}


def make_collate(pad_id):
    def collate(batch):
        out = {}
        for g in ("male", "female", "neutral"):
            seqs = [b[g] for b in batch]
            L = max(len(s) for s in seqs)
            ids = torch.full((len(seqs), L), pad_id, dtype=torch.long)
            mask = torch.zeros((len(seqs), L), dtype=torch.long)
            for j, s in enumerate(seqs):                  # right padding
                ids[j, :len(s)] = torch.tensor(s)
                mask[j, :len(s)] = 1
            out[f"ids_{g}"] = ids
            out[f"mask_{g}"] = mask
        return out
    return collate
