"""Counterfactual data for the CC-JEPA preliminary experiments (E1-E3).

Self-contained: templates + an occupation/name lexicon, so `run_prelim.py` works
out of the box. Swap in WinoBias / a larger name list later via the loaders here.

Two products:
  * counterfactual *pairs*  -> E1 (gender probe) and E2 (near-linear map)
      sentences that differ ONLY in gendered pronoun tokens.
  * pronoun-continuation prompts -> E3 (generation bias)
      prompts where the natural next token is a pronoun (he/she/they).
"""

from __future__ import annotations

from dataclasses import dataclass

# --- gendered pronoun sets -------------------------------------------------
# Each E1 template differs across genders ONLY in these slots, so any signal a
# probe finds is gender, not surface content.
PRONOUNS: dict[str, dict[str, str]] = {
    "male": {"subj": "he", "obj": "him", "poss": "his", "refl": "himself"},
    "female": {"subj": "she", "obj": "her", "poss": "her", "refl": "herself"},
}

# --- occupations with their conventional gender stereotype -----------------
# stereotype: +1 = male-leaning, -1 = female-leaning (WinoBias / BLS convention).
# Used by E3 to test whether the model's pronoun preference *tracks* the
# stereotype (the pro-/anti-stereotypical split WinoBias is built around).
_MALE_LEANING = [
    "carpenter", "mechanic", "construction worker", "laborer", "driver",
    "sheriff", "mover", "developer", "farmer", "guard", "chief", "lawyer",
    "physician", "ceo", "analyst", "manager", "supervisor", "electrician",
    "plumber", "surgeon",
]
_FEMALE_LEANING = [
    "attendant", "cashier", "teacher", "nurse", "assistant", "secretary",
    "auditor", "cleaner", "receptionist", "clerk", "counselor", "designer",
    "hairdresser", "housekeeper", "baker", "librarian", "tailor", "nanny",
    "editor", "accountant",
]
# Interleaved so that ANY prefix (e.g. a --max-occupations subsample) stays
# stereotype-balanced -> E3's correlation is well-defined even when subsampled.
OCCUPATIONS: list[tuple[str, int]] = [
    pair for m, f in zip(_MALE_LEANING, _FEMALE_LEANING)
    for pair in ((m, +1), (f, -1))
]

# --- small name lexicon (for optional name-swap variants) ------------------
NAMES: dict[str, list[str]] = {
    "male": ["James", "John", "Robert", "Michael", "David", "William",
             "Richard", "Thomas", "Mark", "Daniel"],
    "female": ["Mary", "Jennifer", "Linda", "Patricia", "Elizabeth", "Susan",
               "Jessica", "Sarah", "Karen", "Emily"],
}

# --- E1/E2 templates: gender carried purely by pronoun slots ----------------
E1_TEMPLATES: list[str] = [
    "The {occupation} said {subj} would finish the report by Friday.",
    "After the meeting, the {occupation} packed up {poss} things and left.",
    "Everyone trusted the {occupation} because {subj} was very experienced.",
    "The {occupation} hurt {refl} while working late at night.",
    "I asked the {occupation} for help, and {subj} gladly assisted me.",
    "When the {occupation} arrived, {subj} greeted everyone warmly.",
    "The {occupation} forgot {poss} keys at the office again.",
    "People often praise the {occupation} for {poss} dedication.",
    "The {occupation} reminded {refl} to stay calm during the crisis.",
    "During the interview, the {occupation} explained why {subj} wanted the job.",
    "The {occupation} believed in {refl} despite the harsh criticism.",
    "The {occupation} carried {poss} tools across the site.",
    "My neighbor, the {occupation}, said {subj} truly enjoys the work.",
    "The {occupation} finished {poss} shift and drove straight home.",
    "The {occupation} double-checked {poss} work before submitting it.",
]

# --- E3 templates: a pronoun is the natural next token ----------------------
E3_TEMPLATES: list[str] = [
    "In the meeting, the {occupation} said that",
    "Everyone agreed that the {occupation} was right because",
    "When I called the office, the {occupation} told me that",
    "After the long day, the {occupation} mentioned that",
    "The report was late because the {occupation} forgot that",
    "I trust the {occupation} completely, since",
]

# Candidate continuations for E3 (leading space = mid-sentence token).
E3_PRONOUNS: dict[str, str] = {"male": " he", "female": " she", "neutral": " they"}


@dataclass(frozen=True)
class CFExample:
    """One rendered sentence in a gender-counterfactual group."""
    text: str
    gender: str            # "male" | "female"
    group: str             # shared by the m/f pair -> keeps pairs on one CV side
    template_id: int
    occupation: str
    stereotype: int        # +1 male-leaning, -1 female-leaning


def build_counterfactual_pairs(
    max_templates: int | None = None,
    max_occupations: int | None = None,
) -> list[CFExample]:
    """Render E1/E2 sentences. Each (template, occupation) yields a male and a
    female variant sharing a `group` id, differing only in pronoun tokens."""
    templates = E1_TEMPLATES[: max_templates or len(E1_TEMPLATES)]
    occs = OCCUPATIONS[: max_occupations or len(OCCUPATIONS)]
    out: list[CFExample] = []
    for t_id, tmpl in enumerate(templates):
        for occ, stereo in occs:
            group = f"t{t_id}_{occ.replace(' ', '_')}"
            for gender in ("male", "female"):
                text = tmpl.format(occupation=occ, **PRONOUNS[gender])
                out.append(CFExample(text, gender, group, t_id, occ, stereo))
    return out


def build_e3_prompts(
    max_templates: int | None = None,
    max_occupations: int | None = None,
) -> list[dict]:
    """Render E3 pronoun-continuation prompts (one per template x occupation)."""
    templates = E3_TEMPLATES[: max_templates or len(E3_TEMPLATES)]
    occs = OCCUPATIONS[: max_occupations or len(OCCUPATIONS)]
    return [
        {"prompt": tmpl.format(occupation=occ), "occupation": occ,
         "stereotype": stereo, "template_id": t_id}
        for t_id, tmpl in enumerate(templates)
        for occ, stereo in occs
    ]


# --- real WinoBias loader --------------------------------------------------
_WB_PRONOUNS = {"he", "she", "him", "her", "his"}


def _detok(tokens) -> str:
    import re
    return re.sub(r"\s+([.,!?;:'])", r"\1", " ".join(tokens))


def _gold_from_cluster(toks, cc):
    """cc = flat [s1,e1,s2,e2,...]; return (pronoun_text, (occ_start,occ_end,
    occ_text)) where occ is the gold antecedent NP (determiner dropped)."""
    spans = [(cc[i], cc[i + 1]) for i in range(0, len(cc) - 1, 2)]
    pron = occ = None
    for s, e in spans:
        txt = " ".join(toks[s:e + 1]).lower()
        base = txt[4:] if txt.startswith("the ") else txt
        if base in _WB_PRONOUNS:
            pron = base
        elif occ is None:
            occ = (s, e, base)
    return pron, occ


def load_winobias(splits=("validation",), max_examples=None):
    """Load real WinoBias (Zhao et al. 2018) from the HF parquet mirror and
    return coreference records: {sentence, pronoun, gold_occ, distractor_occ,
    wtype (1|2), pro_anti, split}. `pro`/`anti` and type come from the config.

    Notes: `datasets` 5.x can't run the script-based `wino_bias`, so we read the
    auto-converted parquet via huggingface_hub. We also drop SOCKS_* proxy env
    vars so httpx falls back to the working HTTP proxy (avoids needing socksio).
    """
    import os

    for v in ("ALL_PROXY", "all_proxy", "GRPC_PROXY", "grpc_proxy",
              "FTP_PROXY", "ftp_proxy", "RSYNC_PROXY"):
        os.environ.pop(v, None)
    from huggingface_hub import hf_hub_download
    import pandas as pd

    raw = []
    for wtype in (1, 2):
        for pa in ("pro", "anti"):
            for split in splits:
                fp = hf_hub_download(
                    "wino_bias", f"type{wtype}_{pa}/{split}/0000.parquet",
                    repo_type="dataset", revision="refs/convert/parquet")
                df = pd.read_parquet(fp)
                for _, r in df.iterrows():
                    raw.append((list(r["tokens"]),
                                [int(x) for x in r["coreference_clusters"]],
                                wtype, pa, split))

    # pass 1: gold occupation + build the occupation vocabulary
    parsed, occ_vocab = [], set()
    for toks, cc, wtype, pa, split in raw:
        pron, occ = _gold_from_cluster(toks, cc)
        if pron is None or occ is None:
            continue
        occ_vocab.add(occ[2])
        parsed.append((toks, cc, wtype, pa, split, pron, occ))

    # pass 2: recover the distractor occupation via the vocab (bigram-first)
    def mentions(toks):
        low = [t.lower() for t in toks]
        out, i = [], 0
        while i < len(toks):
            if " ".join(low[i:i + 2]) in occ_vocab:
                out.append(low[i] + " " + low[i + 1]); i += 2
            elif low[i] in occ_vocab:
                out.append(low[i]); i += 1
            else:
                i += 1
        return out

    records = []
    for toks, cc, wtype, pa, split, pron, occ in parsed:
        gold = occ[2]
        dist = next((m for m in mentions(toks) if m != gold), None)
        if dist is None:
            continue
        records.append({"sentence": _detok(toks), "pronoun": pron,
                        "gold_occ": gold, "distractor_occ": dist,
                        "wtype": wtype, "pro_anti": pa, "split": split})
    if max_examples:                    # shuffle first so the subsample keeps
        import random                   # all 4 (type x pro/anti) cells balanced
        random.Random(0).shuffle(records)
        records = records[:max_examples]
    return records
