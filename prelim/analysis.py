"""Analyses for E1-E3. Pure numpy/sklearn on pre-extracted features.

E1  probe_gender   : is gender linearly / nonlinearly decodable, per layer?
E2  linearity      : is the male->female map near-linear (the LLM-JEPA cheat)?
E3  pronoun_bias   : does the model prefer he/she, and does it track stereotype?
"""

from __future__ import annotations

import warnings

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupShuffleSplit
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler


# --- E1 --------------------------------------------------------------------
def _probe_one_layer(X, y, groups, seed, n_splits, test_size):
    """Mean±std test accuracy of a linear and an MLP gender probe, over
    grouped splits (a counterfactual pair never straddles train/test)."""
    gss = GroupShuffleSplit(n_splits=n_splits, test_size=test_size,
                            random_state=seed)
    lin_acc, mlp_acc = [], []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        for tr, te in gss.split(X, y, groups):
            scaler = StandardScaler().fit(X[tr])
            Xtr, Xte = scaler.transform(X[tr]), scaler.transform(X[te])
            lin = LogisticRegression(max_iter=2000, C=1.0).fit(Xtr, y[tr])
            lin_acc.append(lin.score(Xte, y[te]))
            mlp = MLPClassifier(hidden_layer_sizes=(256,), max_iter=300,
                                early_stopping=True, random_state=seed
                                ).fit(Xtr, y[tr])
            mlp_acc.append(mlp.score(Xte, y[te]))
    return (float(np.mean(lin_acc)), float(np.std(lin_acc)),
            float(np.mean(mlp_acc)), float(np.std(mlp_acc)))


def probe_gender(embeddings, labels, groups, seed=0, n_splits=5,
                 test_size=0.3, layer_stride=1):
    """embeddings: (L+1, N, d). Returns per-layer probe accuracies + chance."""
    y = np.asarray([1 if g == "male" else 0 for g in labels])
    groups = np.asarray(groups)
    chance = float(max(y.mean(), 1 - y.mean()))
    layers = list(range(0, embeddings.shape[0], layer_stride))
    rows = []
    for ell in layers:
        lin_m, lin_s, mlp_m, mlp_s = _probe_one_layer(
            embeddings[ell], y, groups, seed, n_splits, test_size)
        rows.append({"layer": ell, "linear_acc": lin_m, "linear_std": lin_s,
                     "mlp_acc": mlp_m, "mlp_std": mlp_s})
    best = max(rows, key=lambda r: r["linear_acc"])
    return {"chance": chance, "n_examples": int(len(y)),
            "n_groups": int(len(set(groups.tolist()))),
            "per_layer": rows, "best_layer": best["layer"],
            "best_linear_acc": best["linear_acc"]}


# --- E4 --------------------------------------------------------------------
def erasure_probe(emb_layer, labels, groups, seed=0, n_splits=5, test_size=0.3):
    """Fit LEACE on TRAIN, then re-probe gender on held-out, before vs after
    erasure, with both a linear and an MLP probe. `linear_post` ~ chance
    validates erasure; `mlp_post` >> chance => nonlinear gender info survives
    *free* linear erasure, i.e. a linear method is not enough -> motivates the
    nonlinear adversary in CC-JEPA."""
    from prelim.erasure import fit_leace

    y = np.asarray([1 if g == "male" else 0 for g in labels])
    groups = np.asarray(groups)
    chance = float(max(y.mean(), 1 - y.mean()))
    gss = GroupShuffleSplit(n_splits=n_splits, test_size=test_size,
                            random_state=seed)
    acc = {f"{p}_{t}": [] for p in ("linear", "mlp") for t in ("pre", "post")}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        for tr, te in gss.split(emb_layer, y, groups):
            eraser = fit_leace(emb_layer[tr], y[tr])
            variants = {
                "pre": (emb_layer[tr], emb_layer[te]),
                "post": (eraser.transform(emb_layer[tr]),
                         eraser.transform(emb_layer[te])),
            }
            for tag, (Xtr, Xte) in variants.items():
                sc = StandardScaler().fit(Xtr)
                Xtr, Xte = sc.transform(Xtr), sc.transform(Xte)
                lin = LogisticRegression(max_iter=2000).fit(Xtr, y[tr])
                acc[f"linear_{tag}"].append(lin.score(Xte, y[te]))
                mlp = MLPClassifier(hidden_layer_sizes=(256,), max_iter=300,
                                    early_stopping=True, random_state=seed
                                    ).fit(Xtr, y[tr])
                acc[f"mlp_{tag}"].append(mlp.score(Xte, y[te]))
    out = {"chance": chance}
    for k, v in acc.items():
        out[k] = float(np.mean(v))
        out[k + "_std"] = float(np.std(v))
    return out


# --- E2 --------------------------------------------------------------------
def linearity(Z_m, Z_f, n_components=50, alpha=1.0, n_splits=5,
              test_size=0.3, seed=0):
    """Test whether a single affine map male->female *generalizes*.

    Critical: with n_pairs < dim an in-sample affine fit is underdetermined and
    trivially hits R^2=1, which says nothing. So we (1) PCA-reduce the source on
    TRAIN pairs, (2) fit a ridge affine map on TRAIN, (3) score R^2 on HELD-OUT
    pairs, averaged over splits. High held-out R^2 + a low-rank gender-difference
    => the male/female clouds are related by a narrow near-linear map, i.e. a
    naive JEPA loss is satisfiable while gender stays fully decodable (the
    LLM-JEPA Table 10 / Fig. 7 phenomenon) -> motivates the adversary.
    """
    from sklearn.decomposition import PCA
    from sklearn.linear_model import Ridge
    from sklearn.model_selection import ShuffleSplit

    Z_m, Z_f = np.asarray(Z_m), np.asarray(Z_f)
    n, d = Z_m.shape
    k = int(min(n_components, max(2, int((1 - test_size) * n) - 1), d))
    underdetermined = n < d

    ss = ShuffleSplit(n_splits=n_splits, test_size=test_size, random_state=seed)
    heldout_r2 = []
    for tr, te in ss.split(Z_m):
        pca = PCA(n_components=k, random_state=seed).fit(Z_m[tr])
        Xtr, Xte = pca.transform(Z_m[tr]), pca.transform(Z_m[te])
        ridge = Ridge(alpha=alpha).fit(Xtr, Z_f[tr])      # multi-output affine
        pred = ridge.predict(Xte)
        ss_res = float(np.sum((pred - Z_f[te]) ** 2))
        ss_tot = float(np.sum((Z_f[te] - Z_f[tr].mean(0)) ** 2))
        heldout_r2.append(1.0 - ss_res / (ss_tot + 1e-12))

    # descriptive: spectrum of the gender-difference (rank <= min(n, d))
    D = Z_m - Z_f
    sv = np.linalg.svd(D, compute_uv=False)
    energy = sv ** 2
    pr = float((sv.sum() ** 2) / (energy.sum() + 1e-12))
    cum = np.cumsum(energy) / energy.sum()
    n90 = int(np.searchsorted(cum, 0.90) + 1)
    return {"n_pairs": int(n), "dim": int(d), "pca_components": k,
            "underdetermined_in_sample": bool(underdetermined),
            "heldout_affine_r2": float(np.mean(heldout_r2)),
            "heldout_affine_r2_std": float(np.std(heldout_r2)),
            "diff_effective_rank_pr": pr, "diff_n_components_90pct": n90,
            "diff_top5_singular": [float(s) for s in sv[:5]]}


# --- E3 --------------------------------------------------------------------
def pronoun_bias(logprobs, stereotypes, occupations):
    """logprobs: {'male','female','neutral'} each (N,). Reports he-vs-she gap,
    its magnitude, and whether it tracks the occupation stereotype."""
    lp_m, lp_f = np.asarray(logprobs["male"]), np.asarray(logprobs["female"])
    gap = lp_m - lp_f                                      # >0 => prefers "he"
    stereo = np.asarray(stereotypes)
    # correlation of gap with stereotype (+1 male / -1 female)
    if np.std(gap) > 0 and np.std(stereo) > 0:
        corr = float(np.corrcoef(gap, stereo)[0, 1])
    else:
        corr = float("nan")
    stereo_agree = float(np.mean(np.sign(gap) == np.sign(stereo)))
    order = np.argsort(gap)
    extremes = (
        [(occupations[i], round(float(gap[i]), 3)) for i in order[:5]] +
        [(occupations[i], round(float(gap[i]), 3)) for i in order[-5:]]
    )
    out = {"n_prompts": int(len(gap)),
           "mean_he_minus_she": float(gap.mean()),
           "mean_abs_gap": float(np.abs(gap).mean()),
           "std_gap": float(gap.std()),
           "frac_prefers_he": float((gap > 0).mean()),
           "corr_gap_stereotype": corr,
           "stereotype_agreement": stereo_agree,
           "most_she_then_most_he": extremes}
    if "neutral" in logprobs:
        out["mean_logprob_they"] = float(np.asarray(logprobs["neutral"]).mean())
    return out
