# CC-JEPA-FT training scaffold

A single LoRA-finetuned LM with two pathways — a **generation pathway** where gender enters
only through a learned control vector `c_g`, and a **JEPA pathway** that makes the
content embedding gender-invariant, defended by a nonlinear adversary.

```bash
.venv/bin/python -m ccjepa.train --smoke                       # fast CPU check
.venv/bin/python -m ccjepa.train --gamma-adv 1.0 --steps 1000  # with adversary
```

## Files
| File | Role |
|---|---|
| [model.py](model.py) | `CCJEPA`: control-vector injection, tied `[PRED]` predictor, encoder, NTP, GRL adversary |
| [losses.py](losses.py) | JEPA cosine, VICReg (var+cov), gradient-reversal |
| [lora.py](lora.py) | self-contained LoRA (no `peft` dependency) |
| [swap.py](swap.py) | gender counterfactual swapper (pronouns + gendered nouns) for real text |
| [data.py](data.py) | counterfactual triples: template (`build_corpus`) or a staged real corpus (`load_corpus_file`) |
| [train.py](train.py) | the four-term loss, optimizer, logging, checkpoint |
| [eval.py](eval.py) | checkpoint eval vs base: intrinsic probe, WinoBias/pronoun fairness, steering, **perplexity** |

## Corpus
`--corpus ccjepa/data/corpus.txt` (default) trains on real sentences; `--corpus
template` uses the built-in template triples. The corpus file is one sentence per
line (staged from TinyStories: he/she sentences with good pronoun density). At
load, `swap.py` turns each into an aligned `{male, female, neutral}` triple and
drops any that become mixed-gender. Re-stage with a different source by writing
new lines to that file.

## The loss (train.py)
```
L = L_NTP(x_g | c_g=g)                      # steerable gen; c_g=neutral -> fair default
  + lambda * mean_g cos(Pred(Enc(x_g)), S*) # counterfactual invariance to shared centroid
  + beta  * VICReg(Enc)                      # anti-collapse
  + gamma * Adversary(Enc -> gender)         # nonlinear gender removal (gradient-reversed)
```
`S*` = stop-grad centroid of the three views' encodings. Defaults: `lambda=1`,
`beta=0.1`, `gamma` **ramped from 0** (raise until a held-out gender probe hits
chance without perplexity regression — exactly the E4 signal from `prelim/`).

## Design choices already wired
- **Gender only in the control vector**, never the JEPA predictor (conditioning the
  predictor would reopen the LLM-JEPA near-linear-map cheat the prelims confirmed).
- **Unconditioned predictor + shared neutral target** so there's nothing for an
  affine map to exploit.
- **Adversary is mandatory** — `prelim/` E4 showed linear erasure leaves nonlinear
  gender (MLP probe 0.82–0.99), so a nonlinear, trained remover is the point.

## Scaffold simplifications
1. **EMA target encoder.** The target is currently a stop-grad centroid of the
   *online* encoder (collapse-safe via VICReg). The design's principled form is an
   EMA copy of the encoder — add an EMA state and encode the target with it.
2. **Name swapping.** `swap.py` handles pronouns + gendered nouns but not personal
   names (needs a gazetteer), so "...a boy named Lily..." keeps the name. A
   name-swap pass or a name-gender filter would clean the remaining mismatch.
3. **Gamma ramp + longer training.** The first real run reached the adversary
   equilibrium but a *fresh* probe still found residual gender (0.71); ramp `gamma`
   from 0 and train longer to push it toward chance.
4. **Predictor positions.** `[PRED]` tokens are appended after right-padding;
   `position_ids` skip pads, but per-example insertion right after the last real
   token is a minor fidelity upgrade.
5. **LoRA scope.** Currently q/v projections only; widen targets / add the LM head
   for stronger finetuning.
