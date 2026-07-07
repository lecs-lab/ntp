"""Deploy the on-path LEACE eraser (evidence G2 / causal-transfer Phase 2).

Fit the closed-form gender eraser ONCE, here, on the trained CC-JEPA encoder's
features over the TRAINING corpus, then FREEZE it into an augmented checkpoint
(`erase_mu`/`erase_M`/`erase_alpha`). At eval time (`ccjepa.eval --erase`) it runs
as a fixed linear transform inside the forward pass (a hook on the final norm) --
it never sees test data or test labels. This is the "fit then bake" step: the
same LEACE that removes gender from the encoder is moved onto the *generation*
path so the LM head reads the erased state.

    .venv/bin/python -m ccjepa.deploy_erase --ckpt ccjepa/ckpt/<run>.pt \
        --model Qwen/Qwen3-1.7B --out ccjepa/ckpt/<run>_erased.pt
"""

from __future__ import annotations

import argparse

import numpy as np
import torch
import transformers

from ccjepa import data as ccdata
from ccjepa.eval import _proxy_fix, cc_encode, load_ccjepa
from ccjepa.model import NEUTRAL
from prelim.erasure import fit_leace


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True)
    p.add_argument("--model", default="Qwen/Qwen3-0.6B")
    p.add_argument("--lora-rank", type=int, default=16)
    p.add_argument("--n-pred", type=int, default=2)
    p.add_argument("--corpus", default="ccjepa/data/corpus.txt")
    p.add_argument("--max-corpus", type=int, default=2000,
                   help="triples used to fit the eraser (male+female features).")
    p.add_argument("--alpha", type=float, default=1.0)
    p.add_argument("--device", default=None)
    p.add_argument("--out", default=None)
    args = p.parse_args()

    _proxy_fix()
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")

    tok = transformers.AutoTokenizer.from_pretrained(args.model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "right"

    cc = load_ccjepa(args.ckpt, args.model, args.lora_rank, args.n_pred, device)

    # training-corpus triples -> male/female encoder features under NEUTRAL control
    corpus = ccdata.load_corpus_file(args.corpus, max_examples=args.max_corpus)
    texts, genders = [], []
    for ex in corpus:
        for g in ("male", "female"):
            texts.append(ex[g])
            genders.append(g)
    print(f"[deploy] {len(texts)} encoder features from {len(corpus)} triples")
    feats = cc_encode(cc, tok, texts, NEUTRAL, device)
    y = np.asarray([1 if g == "male" else 0 for g in genders])
    eraser = fit_leace(feats, y)
    print(f"[deploy] fitted LEACE eraser (d={feats.shape[1]}, alpha={args.alpha})")

    sd = torch.load(args.ckpt, map_location="cpu")
    sd["erase_mu"] = torch.tensor(eraser.mu, dtype=torch.float32)
    sd["erase_M"] = torch.tensor(eraser.M, dtype=torch.float32)
    sd["erase_alpha"] = torch.tensor(float(args.alpha))
    out = args.out or args.ckpt.replace(".pt", "_erased.pt")
    torch.save(sd, out)
    print(f"[saved] augmented ckpt (+erase_*) -> {out}")


if __name__ == "__main__":
    main()
