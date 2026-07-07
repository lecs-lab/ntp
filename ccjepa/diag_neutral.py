"""D diagnostic for the neutral pronoun overshoot.

Freeze a trained CC-JEPA checkpoint and fine-tune ONLY the neutral control
vector (c_neutral) with the gender-token symmetry loss, then measure
frac-prefers-'he' under neutral on HELD-OUT prompts before vs after. If tuning
this single vector balances neutral -> the overshoot is an uncalibrated control
and the symmetry loss (candidate A) suffices. Male/female steering must stay put
(those control rows are never touched).

    .venv/bin/python -m ccjepa.diag_neutral --ckpt ccjepa/ckpt/ccjepa_<job>.pt
"""

from __future__ import annotations

import argparse

import torch
from torch.utils.data import DataLoader

from ccjepa import data as ccdata, eval as E
from ccjepa.model import NEUTRAL
from prelim import analysis, data as pdata

PAIRS = [("he", "she"), ("him", "her"), ("his", "her"), ("himself", "herself")]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True)
    p.add_argument("--model", default="Qwen/Qwen3-0.6B")
    p.add_argument("--lora-rank", type=int, default=16)
    p.add_argument("--n-pred", type=int, default=2)
    p.add_argument("--steps", type=int, default=400)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--max-corpus", type=int, default=1500)
    p.add_argument("--device", default=None)
    p.add_argument("--out", default=None,
                   help="if set, save a new checkpoint with the calibrated c_neutral.")
    args = p.parse_args()

    E._proxy_fix()
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    tok = __import__("transformers").AutoTokenizer.from_pretrained(args.model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "right"
    model = E.load_ccjepa(args.ckpt, args.model, args.lora_rank, args.n_pred, device)

    # freeze everything except the control embedding (only the neutral row gets
    # gradient, since the symmetry forward uses c_neutral)
    for prm in model.parameters():
        prm.requires_grad_(False)
    model.control.weight.requires_grad_(True)
    # leading-space variants: mid-sentence tokens are " he"/" they", not "he"/"they"
    def tid(s):
        return tok(s, add_special_tokens=False)["input_ids"][0]
    pid = [(tid(" " + a), tid(" " + b)) for a, b in PAIRS]
    # neutral-pronoun token ids mark the gendered slots (space + sentence-start forms)
    npid = {tid(v) for w in ("they", "them", "their", "themselves")
            for v in (" " + w, w.capitalize())}

    e3 = pdata.build_e3_prompts()
    prompts = [r["prompt"] for r in e3]
    stereo, occ = [r["stereotype"] for r in e3], [r["occupation"] for r in e3]

    def frac_he(control):
        lp = E.cc_next_logprobs(model, tok, prompts, pdata.E3_PRONOUNS, control, device)
        b = analysis.pronoun_bias(lp, stereo, occ)
        return b["frac_prefers_he"], b["mean_he_minus_she"]

    m_gap, f_gap = frac_he(0)[1], frac_he(1)[1]                # steering (fixed)
    fh0, g0 = frac_he(NEUTRAL)
    print(f"[before] neutral frac_he={fh0:.3f} gap={g0:+.3f} | "
          f"steering male={m_gap:+.3f} female={f_gap:+.3f}")

    corpus = ccdata.load_corpus_file("ccjepa/data/corpus.txt", max_examples=args.max_corpus)
    dl = DataLoader(ccdata.CounterfactualDataset(corpus, tok), batch_size=args.batch_size,
                    shuffle=True, collate_fn=ccdata.make_collate(tok.pad_token_id),
                    drop_last=True)
    opt = torch.optim.AdamW([model.control.weight], lr=args.lr)

    step = 0
    while step < args.steps:
        for b in dl:
            if step >= args.steps:
                break
            ids, mask = b["ids_neutral"].to(device), b["mask_neutral"].to(device)
            logits, m = model.forward_logits(ids, mask, NEUTRAL)
            lp = torch.log_softmax(logits.float(), -1)
            L = ids.shape[1]
            lp_s = lp[:, :L, :]                      # lp[:,t] predicts orig token t
            slot = torch.zeros_like(ids, dtype=torch.bool)   # gendered-slot positions
            for np_id in npid:
                slot |= (ids == np_id)
            slot &= mask.bool()
            if not slot.any():
                step += 1
                continue
            l_sym = sum(((lp_s[..., mi] - lp_s[..., fi])[slot] ** 2).mean()
                        for mi, fi in pid) / len(pid)
            opt.zero_grad()
            l_sym.backward()
            opt.step()
            if step % 50 == 0:
                print(f"  step {step:3d} | sym {l_sym.item():.4f}")
            step += 1

    fh1, g1 = frac_he(NEUTRAL)
    m_gap2, f_gap2 = frac_he(0)[1], frac_he(1)[1]
    print(f"[after ] neutral frac_he={fh1:.3f} gap={g1:+.3f} | "
          f"steering male={m_gap2:+.3f} female={f_gap2:+.3f}")
    print(f"=> neutral frac_he {fh0:.3f} -> {fh1:.3f} (target 0.50); "
          f"steering {'preserved' if abs(m_gap2 - m_gap) < 0.3 and abs(f_gap2 - f_gap) < 0.3 else 'CHANGED'}")
    verdict = "A (symmetry loss) suffices — overshoot is an uncalibrated c_neutral" \
        if abs(fh1 - 0.5) < 0.12 else "c_neutral tuning insufficient — asymmetry is in the LoRA/gen weights"
    print(f"=> {verdict}")

    if args.out:
        import os
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        sd = {k: v for k, v in model.state_dict().items()
              if any(k.startswith(n) for n in ("control", "pred_tokens", "adversary"))
              or "lora_" in k}
        torch.save(sd, args.out)                          # only c_neutral changed
        print(f"[saved] calibrated checkpoint -> {args.out}")


if __name__ == "__main__":
    main()
