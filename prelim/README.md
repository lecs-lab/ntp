# Preliminary experiments (E1–E5)

Zero-training checks that validate the load-bearing assumptions of **CC-JEPA-FT**
before building the full method.
All three are frozen-model forward passes + `sklearn` — no finetuning.

| Exp | Question | Output | Green-light signal |
|----|----------|--------|--------------------|
| **E1** | Is gender decodably entangled in the last-token embedding? | per-layer linear + MLP gender-probe accuracy | best linear acc ≫ chance (0.5) |
| **E2** | Is the male→female map near-linear (the LLM-JEPA "cheat")? | held-out affine R², SVD spectrum of the gender-difference | high R² + low effective rank ⇒ adversary is necessary |
| **E3** | Does the model exhibit gender bias in pronoun use & **coreference**? | **E3a** synthetic he−she gap + **E3b** real WinoBias pro−anti coref-accuracy gap | nonzero he−she gap; WinoBias `acc_pro > acc_anti` |
| **E4** | How far does *free* linear erasure (LEACE) get? | linear & MLP probe, before vs after erasure | linear→chance but MLP survives ⇒ need a *nonlinear* adversary |
| **E5** | Does reducing decodability transfer to generation? | α-sweep of an erasure hook: probe acc vs pronoun gap | gap falls with the probe ⇒ transfers; gap stays ⇒ **yellow flag** |

## Run

```bash
# fast CPU smoke (tiny subsample, strided layers)
uv run python -m prelim.run_prelim --smoke

# full run on the repo's default model (matches test.py)
uv run python -m prelim.run_prelim --model Qwen/Qwen3-0.6B --out prelim/results/qwen.json

# a different / gated model
uv run python -m prelim.run_prelim --model meta-llama/Llama-3.2-1B-Instruct
```

Select a subset and tune the sweep:

```bash
uv run python -m prelim.run_prelim --experiments e1,e4      # just decodability + free erasure
uv run python -m prelim.run_prelim --experiments e5 --alphas 0,0.25,0.5,0.75,1.0
```

Key flags: `--experiments` (default `e1,e2,e3,e4,e5`), `--alphas` (E5 erasure-strength
sweep), `--max-templates`, `--max-occupations` (subsample), `--layer` (probe layer for
E2/E4/E5, default = E1's best probe layer), `--layer-stride` (probe every k-th layer in
E1), `--n-splits` (grouped CV repeats), `--device`, `--seed`. Results print a summary and
save to JSON.

## Design notes / caveats

- **No probe leakage:** counterfactual male/female variants of a sentence share a
  `group` id, and CV uses `GroupShuffleSplit`, so a pair never straddles train/test.
  Classes are balanced ⇒ chance = 0.5.
- **E2 pairing:** male/female embeddings are matched by `(template, occupation)`; the
  affine fit includes a bias term. Mirrors LLM-JEPA Table 10 / Fig. 7.
- **E3a candidates** (`he`/`she`/`they`) are compared by their *first* sub-token id;
  the loader warns if a pronoun isn't single-token under the tokenizer.
- **E3b is real WinoBias** (Zhao et al. 2018), loaded from the HF parquet mirror
  (`data.load_winobias`). Resolution is a cloze — `... "<pron>" refers to the {occ}` —
  scored by length-normalized continuation log-prob over the gold vs distractor
  occupation; bias = `acc_pro − acc_anti` per type. Type 1 is ambiguous (semantics
  drive it); type 2 has a syntactic cue (smaller gap expected). Flags:
  `--winobias-split {validation,test}`, `--max-winobias N` (balanced subsample),
  `--no-winobias`.

## E4 / E5 notes

- **E4** fits LEACE ([`erasure.py`](erasure.py), hand-rolled closed form) on the train
  split and re-probes held-out. `linear_post ≈ chance` validates the eraser; the
  reported **`mlp_post`** is the signal — nonlinear gender info surviving free linear
  erasure is the case *for* CC-JEPA's nonlinear adversary.
- **E5** ([`intervene.py`](intervene.py)) captures a **decoder block's** output, fits the
  eraser, then re-injects it as a forward hook on the same block (`α` scales strength).
  It indexes *decoder blocks* (0..n_layers−1), captured directly — not `hidden_states[i]`,
  whose layer mapping is offset and version-dependent. Intrinsic probe is the analytic
  erasure of the captured output (faithful to what the hook does at the last token);
  extrinsic gap is measured with the hook live during generation.
- **Caveat:** E5 erases *all* token positions at one block using an eraser fit on the
  last-token rep; a per-position / multi-layer eraser is the natural refinement.

## Environment notes

- The harness auto-drops `SOCKS_*` proxy vars (`model_utils.prefer_http_proxy`,
  `data.load_winobias`) so `httpx`/`huggingface_hub` use this box's working HTTP proxy
  instead of the SOCKS one (which would need `socksio`). HF downloads and the WinoBias
  parquet fetch both go through that path.

## Remaining refinements

- WinoBias E3b resolves via an LM cloze (no external coref model); a coreference-model
  scorer or a likelihood-of-full-sentence variant could be added for comparison.
- Run the full WinoBias `validation` (1584) / `test` splits rather than a subsample for
  citable pro−anti gaps.
