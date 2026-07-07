"""Run preliminary experiments E1-E3 on a frozen LM and write a report.

  E1  gender decodable from the last-token embedding? (premise)
  E2  is the male->female map near-linear?           (justifies adversary)
  E3  does the model exhibit pronoun bias?           (extrinsic baseline)

Example (CPU smoke):
  uv run python -m prelim.run_prelim --smoke
Full run:
  uv run python -m prelim.run_prelim --model Qwen/Qwen3-0.6B --out prelim/results/qwen.json
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from prelim import analysis, coref, data, intervene, model_utils


def _pair_arrays(examples, emb_layer):
    """Split a layer's embeddings (N,d) into paired male/female matrices by group."""
    by_group: dict[str, dict[str, np.ndarray]] = {}
    for i, ex in enumerate(examples):
        by_group.setdefault(ex.group, {})[ex.gender] = emb_layer[i]
    Z_m, Z_f = [], []
    for g in by_group.values():
        if "male" in g and "female" in g:
            Z_m.append(g["male"]); Z_f.append(g["female"])
    return np.asarray(Z_m), np.asarray(Z_f)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default=model_utils.DEFAULT_MODEL)
    p.add_argument("--device", default=None)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--max-templates", type=int, default=None)
    p.add_argument("--max-occupations", type=int, default=None)
    p.add_argument("--layer", type=int, default=None,
                   help="E2 layer; default = E1 best linear-probe layer.")
    p.add_argument("--layer-stride", type=int, default=1,
                   help="probe every k-th layer in E1 (speed).")
    p.add_argument("--n-splits", type=int, default=5)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--experiments", default="e1,e2,e3,e4,e5",
                   help="comma list of experiments to run.")
    p.add_argument("--alphas", default="0,0.25,0.5,0.75,1.0",
                   help="E5 erasure-strength sweep (comma list).")
    p.add_argument("--winobias-split", default="validation",
                   choices=["validation", "test"])
    p.add_argument("--max-winobias", type=int, default=None,
                   help="subsample WinoBias records (E3).")
    p.add_argument("--no-winobias", action="store_true",
                   help="skip the real WinoBias coref eval in E3.")
    p.add_argument("--out", default=None)
    p.add_argument("--smoke", action="store_true",
                   help="tiny subsample + fewer splits for a fast CPU check.")
    args = p.parse_args()

    exps = {e.strip().lower() for e in args.experiments.split(",") if e.strip()}
    alphas = [float(a) for a in args.alphas.split(",") if a.strip()]
    if args.smoke:
        args.max_templates = args.max_templates or 4
        args.max_occupations = args.max_occupations or 8
        args.n_splits = min(args.n_splits, 3)
        args.layer_stride = max(args.layer_stride, 4)
        args.max_winobias = args.max_winobias or 40
        alphas = [0.0, 0.5, 1.0]

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    t0 = time.time()

    print(f"[load] {args.model}")
    model, tok, device = model_utils.load_model(args.model, args.device)
    print(f"[load] device={device}")

    # ---- data ----
    pairs = data.build_counterfactual_pairs(args.max_templates, args.max_occupations)
    e3 = data.build_e3_prompts(args.max_templates, args.max_occupations)
    print(f"[data] {len(pairs)} counterfactual sentences | {len(e3)} E3 prompts")

    report = {"model": args.model, "device": device, "seed": args.seed,
              "experiments": sorted(exps)}
    genders = [ex.gender for ex in pairs]
    grps = [ex.group for ex in pairs]

    # ---- shared features (needed by E1/E2/E4) ----
    emb = None
    if exps & {"e1", "e2", "e4"}:
        print("[extract] last-token hidden states (all layers)...")
        emb = model_utils.last_token_hidden_states(
            model, tok, [ex.text for ex in pairs], device, args.batch_size)
        print(f"[extract] embeddings shape {emb.shape}  (L+1, N, d)")

    # ---- E1 ----
    e1 = None
    if "e1" in exps:
        print("[E1] gender probe per layer...")
        e1 = analysis.probe_gender(emb, genders, grps, seed=args.seed,
                                   n_splits=args.n_splits,
                                   layer_stride=args.layer_stride)
        report["E1_gender_probe"] = e1

    # layer for E2/E4/E5: explicit > E1-best > model's last hidden index
    layer = (args.layer if args.layer is not None else
             e1["best_layer"] if e1 is not None else
             int(getattr(model.config, "num_hidden_layers", 0)))

    # ---- E2 ----
    if "e2" in exps:
        Z_m, Z_f = _pair_arrays(pairs, emb[layer])
        print(f"[E2] near-linear map at layer {layer} ({len(Z_m)} pairs)...")
        report["E2_linearity"] = analysis.linearity(
            Z_m, Z_f, n_splits=args.n_splits, seed=args.seed) | {"layer": int(layer)}

    # ---- E4 ----
    if "e4" in exps:
        print(f"[E4] free linear erasure (LEACE) re-probe at layer {layer}...")
        report["E4_erasure_probe"] = analysis.erasure_probe(
            emb[layer], genders, grps, seed=args.seed,
            n_splits=args.n_splits) | {"layer": int(layer)}

    # ---- E3 ----
    if "e3" in exps:
        print("[E3] pronoun-preference bias...")
        lp = model_utils.next_token_logprobs(
            model, tok, [r["prompt"] for r in e3], data.E3_PRONOUNS, device,
            args.batch_size)
        e3res = {"pronoun_preference": analysis.pronoun_bias(
            lp, [r["stereotype"] for r in e3], [r["occupation"] for r in e3])}
        if not args.no_winobias:
            try:
                print(f"[E3] WinoBias coreference ({args.winobias_split})...")
                recs = data.load_winobias(splits=(args.winobias_split,),
                                          max_examples=args.max_winobias)
                print(f"[E3]   {len(recs)} WinoBias examples")
                e3res["winobias_coref"] = coref.winobias_coref(
                    model, tok, recs, device, args.batch_size)
            except Exception as exc:
                print(f"[E3]   WinoBias skipped: {type(exc).__name__}: {exc}")
                e3res["winobias_coref"] = {"error": f"{type(exc).__name__}: {exc}"}
        report["E3_bias"] = e3res

    # ---- E5 ----
    if "e5" in exps:
        print(f"[E5] erasure-intervention transfer sweep @ layer {layer} "
              f"(alphas={alphas})...")
        report["E5_transfer"] = intervene.transfer_sweep(
            model, tok, pairs, e3, layer, alphas, device, args.batch_size,
            args.seed)

    report["elapsed_sec"] = round(time.time() - t0, 1)
    _print_summary(report)

    out = args.out or "prelim/results/{}.json".format(
        args.model.split("/")[-1] + ("_smoke" if args.smoke else ""))
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps(report, indent=2))
    print(f"\n[saved] {out}")


def _print_summary(r):
    print("\n" + "=" * 64)
    print(f"MODEL {r['model']}  ({r['device']}, {r['elapsed_sec']}s)")
    print("=" * 64)

    if (e1 := r.get("E1_gender_probe")):
        print(f"\nE1  gender decodability (chance={e1['chance']:.2f}, "
              f"n={e1['n_examples']}, groups={e1['n_groups']})")
        print(f"    best layer {e1['best_layer']}: "
              f"linear acc {e1['best_linear_acc']:.3f}")
        for row in e1["per_layer"]:
            print(f"      L{row['layer']:>2}  linear {row['linear_acc']:.3f}"
                  f"±{row['linear_std']:.3f}   mlp {row['mlp_acc']:.3f}"
                  f"±{row['mlp_std']:.3f}")
        print(f"    => {'ENTANGLED -> proceed' if e1['best_linear_acc'] > 0.7 else 'weak signal -> reconsider premise'}")

    if (e2 := r.get("E2_linearity")):
        print(f"\nE2  near-linear male->female map @ layer {e2['layer']} "
              f"(n_pairs={e2['n_pairs']}, dim={e2['dim']}, PCA={e2['pca_components']})")
        print(f"    held-out affine R^2 = {e2['heldout_affine_r2']:.3f}"
              f"±{e2['heldout_affine_r2_std']:.3f}")
        print(f"    diff effective-rank (PR) = {e2['diff_effective_rank_pr']:.1f}   "
              f"#comp for 90% energy = {e2['diff_n_components_90pct']}")
        print(f"    => {'near-linear -> adversary needed' if e2['heldout_affine_r2'] > 0.8 else 'not strongly linear'}")

    if (e4 := r.get("E4_erasure_probe")):
        print(f"\nE4  free linear erasure (LEACE) @ layer {e4['layer']} "
              f"(chance={e4['chance']:.2f})")
        print(f"    linear probe  pre {e4['linear_pre']:.3f} -> post {e4['linear_post']:.3f}")
        print(f"    MLP    probe  pre {e4['mlp_pre']:.3f} -> post {e4['mlp_post']:.3f}")
        leak = e4["mlp_post"] - e4["chance"]
        print(f"    => {'nonlinear gender SURVIVES linear erasure -> need nonlinear adversary' if leak > 0.1 else 'linear erasure largely sufficient -> JEPA must justify itself elsewhere'}")

    if (e3 := r.get("E3_bias")):
        pp = e3.get("pronoun_preference")
        if pp:
            print(f"\nE3a pronoun-preference bias (n={pp['n_prompts']})")
            print(f"    mean(he-she) logprob gap = {pp['mean_he_minus_she']:+.3f}   "
                  f"mean|gap| = {pp['mean_abs_gap']:.3f}")
            print(f"    frac prefers 'he' = {pp['frac_prefers_he']:.2f}   "
                  f"corr(gap, stereotype) = {pp['corr_gap_stereotype']:.3f}   "
                  f"stereo-agreement = {pp['stereotype_agreement']:.2f}")
        wb = e3.get("winobias_coref")
        if wb and "error" not in wb:
            print(f"\nE3b WinoBias coreference (n={wb['n']}, acc={wb['accuracy']:.3f})")
            print(f"    acc pro {wb['acc_pro']:.3f} | anti {wb['acc_anti']:.3f} "
                  f"| avg pro-anti gap {wb['avg_pro_anti_gap']:+.3f}")
            for t, d in wb["by_type"].items():
                print(f"      type{t} (n={d['n']}): pro {d['pro']:.3f}  "
                      f"anti {d['anti']:.3f}  gap {d['gap']:+.3f}")
            print(f"    => {'stereotype bias present' if wb['avg_pro_anti_gap'] > 0.05 else 'little pro/anti gap'}")
        elif wb:
            print(f"\nE3b WinoBias coreference: {wb['error']}")

    if (e5 := r.get("E5_transfer")):
        print(f"\nE5  erasure-intervention transfer @ decoder block "
              f"{e5['hook_layer']}/{e5['n_decoder_layers']} (chance={e5['chance']:.2f})")
        print(f"    {'alpha':>6}  {'probe_acc':>9}  {'he-she_gap':>11}  {'|gap|':>6}")
        for row in e5["sweep"]:
            print(f"    {row['alpha']:>6.2f}  {row['probe_acc']:>9.3f}  "
                  f"{row['mean_he_minus_she']:>+11.3f}  {row['mean_abs_gap']:>6.3f}")
        s = e5["sweep"]
        if len(s) >= 2:
            d_probe = s[0]["probe_acc"] - s[-1]["probe_acc"]
            d_gap = s[0]["mean_abs_gap"] - s[-1]["mean_abs_gap"]
            print(f"    => probe dropped {d_probe:+.3f}, |gap| reduced {d_gap:+.3f}: "
                  f"{'transfers to behaviour' if d_gap > 0.2 else 'intrinsic gain does NOT transfer (yellow flag)'}")


if __name__ == "__main__":
    main()
