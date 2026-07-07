"""CC-JEPA training loop.

    L = L_NTP(x_g | c_g=g)                    # steerable generation, fair default
      + lambda * mean_g cos(Pred(Enc(x_g)), S*)   # counterfactual invariance
      + beta  * VICReg(Enc)                   # anti-collapse
      + gamma * Adversary(Enc -> gender)      # nonlinear gender removal (GRL)

S* = stop-grad centroid of the three views' encodings (the simple, collapse-safe
target; EMA of the encoder is the principled upgrade -- see README). Run:
    .venv/bin/python -m ccjepa.train --smoke
"""

from __future__ import annotations

import argparse
import os

import torch
import torch.nn.functional as F
import transformers
from torch.utils.data import DataLoader

from ccjepa import data as ccdata
from ccjepa.losses import jepa_cosine, vicreg
from ccjepa.model import NEUTRAL, CCJEPA

VIEWS = (("male", 0), ("female", 1), ("neutral", NEUTRAL))


def _proxy_fix():
    for v in ("ALL_PROXY", "all_proxy", "GRPC_PROXY", "grpc_proxy",
              "FTP_PROXY", "ftp_proxy", "RSYNC_PROXY"):
        os.environ.pop(v, None)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="Qwen/Qwen3-0.6B")
    p.add_argument("--lora-rank", type=int, default=16)
    p.add_argument("--n-pred", type=int, default=2)
    p.add_argument("--lambda-jepa", type=float, default=4.0,
                   help="strength of the JEPA counterfactual-invariance term. "
                        "Default 4.0 = round-2 validated recipe: stronger "
                        "invariance linearizes gender so LEACE removes it in "
                        "every seed (MLP+LEACE 0.512+/-0.008, 4/4) with utility "
                        "kept (ppl x0.83); lambda=1 left a 1/5 LEACE failure.")
    p.add_argument("--beta-vicreg", type=float, default=0.1)
    p.add_argument("--gamma-adv", type=float, default=0.0,
                   help="ramp from 0; raise until a held-out probe -> chance.")
    p.add_argument("--grl-lambda", type=float, default=1.0)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--steps", type=int, default=200)
    p.add_argument("--max-len", type=int, default=48)
    p.add_argument("--corpus", default="ccjepa/data/corpus.txt",
                   help="path to a staged real-corpus file, or 'template'.")
    p.add_argument("--max-corpus", type=int, default=None)
    p.add_argument("--log-every", type=int, default=10)
    p.add_argument("--device", default=None)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="ccjepa/ckpt/ccjepa.pt")
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()

    if args.smoke:
        args.steps, args.batch_size, args.lora_rank = 30, 4, 8

    _proxy_fix()
    torch.manual_seed(args.seed)
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    # fp32 everywhere for robustness (0.6B is tiny); bf16 also works now that
    # CCJEPA unifies dtypes, but fp32 avoids any mixed-precision surprises.
    dtype = torch.float32

    tok = transformers.AutoTokenizer.from_pretrained(args.model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "right"

    model = CCJEPA(args.model, lora_rank=args.lora_rank, n_pred=args.n_pred,
                   dtype=dtype).to(device)
    n_train = sum(p.numel() for p in model.trainable_parameters())
    print(f"[model] {args.model} | LoRA on {model.n_lora} layers | "
          f"trainable params {n_train/1e6:.2f}M | device {device}")

    max_corpus = (64 if args.smoke else args.max_corpus)
    if args.corpus != "template" and os.path.exists(args.corpus):
        corpus = ccdata.load_corpus_file(args.corpus, max_examples=max_corpus)
        src = args.corpus
    else:
        corpus = ccdata.build_corpus(max_examples=32 if args.smoke else None)
        src = "template"
    ds = ccdata.CounterfactualDataset(corpus, tok, max_len=args.max_len)
    dl = DataLoader(ds, batch_size=args.batch_size, shuffle=True,
                    collate_fn=ccdata.make_collate(tok.pad_token_id),
                    drop_last=True)
    print(f"[data] {len(ds)} counterfactual triples from {src}")

    opt = torch.optim.AdamW(model.trainable_parameters(), lr=args.lr)
    model.train()

    step, first, last = 0, None, None
    while step < args.steps:
        for batch in dl:
            if step >= args.steps:
                break
            b = {k: v.to(device) for k, v in batch.items()}

            # 1) generation pathway: NTP per view, conditioned on its control id
            l_ntp = sum(model.ntp_loss(b[f"ids_{g}"], b[f"mask_{g}"], cid)
                        for g, cid in VIEWS) / len(VIEWS)

            # 2) online encodings (neutral control) for target / vicreg / adversary
            z = {g: model.encode(b[f"ids_{g}"], b[f"mask_{g}"], NEUTRAL)
                 for g, _ in VIEWS}
            target = torch.stack([z[g] for g, _ in VIEWS]).mean(0).detach()  # S*

            # 3) JEPA: predict each view toward the shared neutral centroid
            l_jepa = sum(jepa_cosine(model.predict(b[f"ids_{g}"], b[f"mask_{g}"]),
                                     target) for g, _ in VIEWS) / len(VIEWS)

            # 4) VICReg anti-collapse over all encodings
            var, cov = vicreg(torch.cat([z[g] for g, _ in VIEWS], 0))

            # 5) adversary: drive gender out of the male/female encodings (GRL)
            if args.gamma_adv > 0:
                zmf = torch.cat([z["male"], z["female"]], 0)
                y = torch.cat([torch.zeros(z["male"].shape[0], dtype=torch.long),
                               torch.ones(z["female"].shape[0], dtype=torch.long)]
                              ).to(device)
                l_adv = F.cross_entropy(
                    model.adversary_logits(zmf, args.grl_lambda), y)
            else:
                l_adv = torch.zeros((), device=device)

            loss = (l_ntp + args.lambda_jepa * l_jepa
                    + args.beta_vicreg * (var + cov) + args.gamma_adv * l_adv)

            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.trainable_parameters(), 1.0)
            opt.step()

            if step % args.log_every == 0:
                print(f"step {step:4d} | loss {loss.item():.4f} | ntp {l_ntp.item():.4f} "
                      f"| jepa {l_jepa.item():.4f} | var {var.item():.3f} "
                      f"cov {cov.item():.3f} | adv {l_adv.item():.4f}")
            first = first if first is not None else loss.item()
            last = loss.item()
            step += 1

    print(f"[done] loss {first:.4f} -> {last:.4f}")
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    torch.save({k: v for k, v in model.state_dict().items()
                if any(k.startswith(n) for n in ("control", "pred_tokens",
                                                 "adversary")) or "lora_" in k},
               args.out)
    print(f"[saved] trainable params -> {args.out}")


if __name__ == "__main__":
    main()
