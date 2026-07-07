"""E5: intrinsic -> extrinsic transfer via a causal erasure intervention.

Capture a chosen decoder block's last-token output, fit the LEACE eraser on it,
then re-inject the eraser as a forward hook on the SAME block and sweep strength
alpha. At each alpha measure BOTH:
  * intrinsic: linear gender-probe accuracy on the (erased) block output
  * extrinsic: the he-vs-she pronoun gap during generation, with the hook live
If driving the probe to chance does NOT move the generation gap, that's the
yellow flag (Goldfarb-Tarrant et al. 2021): representational invariance need not
transfer to behaviour -- so the generation pathway / control token must do real
work, not the JEPA invariance alone.

We operate on a *decoder block index* (0..n_layers-1) and capture/erase that
block's own output, side-stepping the fragile mapping from `hidden_states[i]` to
a layer (transformers versions differ by an offset). The intrinsic probe uses the
analytic erasure of the captured output, which is exactly what the hook applies
to the last-token position.
"""

from __future__ import annotations

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import StandardScaler

from prelim.analysis import pronoun_bias
from prelim.data import E3_PRONOUNS
from prelim.erasure import fit_leace
from prelim.model_utils import next_token_logprobs


def _decoder_layers(model):
    """Locate the list of decoder blocks across common HF layouts."""
    for path in ("model.layers", "model.model.layers", "transformer.h",
                 "gpt_neox.layers"):
        obj = model
        try:
            for attr in path.split("."):
                obj = getattr(obj, attr)
            return obj
        except AttributeError:
            continue
    raise AttributeError("could not locate decoder layers on this model")


def _make_erase_hook(mu, M_T, alpha):
    """Forward hook: h <- h - alpha * (h - mu) M^T on a block's output."""
    def hook(_module, _inputs, output):
        if alpha == 0:
            return output
        is_tuple = isinstance(output, tuple)
        h = output[0] if is_tuple else output
        dt = h.dtype
        he = (h.float() - alpha * (h.float() - mu) @ M_T).to(dt)
        return (he, *output[1:]) if is_tuple else he
    return hook


@torch.no_grad()
def _capture_last_token(model, tok, texts, layer_module, device, batch_size):
    """Last-token output of `layer_module` for each text (no intervention)."""
    buf: dict = {}

    def cap(_m, _i, out):
        buf["h"] = (out[0] if isinstance(out, tuple) else out).detach()

    handle = layer_module.register_forward_hook(cap)
    rows = []
    try:
        for s in range(0, len(texts), batch_size):
            enc = tok(texts[s:s + batch_size], return_tensors="pt", padding=True,
                      truncation=True, max_length=64).to(device)
            model(**enc)
            h = buf["h"]                                   # (B, T, d)
            li = enc["attention_mask"].sum(1) - 1
            bi = torch.arange(h.shape[0], device=device)
            rows.append(h[bi, li].float().cpu().numpy())
    finally:
        handle.remove()
    return np.concatenate(rows, axis=0)


def transfer_sweep(model, tok, pairs, e3_prompts, hook_layer, alphas, device,
                   batch_size=32, seed=0):
    layers = _decoder_layers(model)
    hook_layer = int(min(max(hook_layer, 0), len(layers) - 1))

    texts = [ex.text for ex in pairs]
    y = np.asarray([1 if ex.gender == "male" else 0 for ex in pairs])
    groups = np.asarray([ex.group for ex in pairs])
    prompts = [r["prompt"] for r in e3_prompts]
    stereo = [r["stereotype"] for r in e3_prompts]
    occs = [r["occupation"] for r in e3_prompts]

    clean = _capture_last_token(model, tok, texts, layers[hook_layer], device,
                                batch_size)
    eraser = fit_leace(clean, y)
    mu = torch.tensor(eraser.mu, dtype=torch.float32, device=device)
    M_T = torch.tensor(eraser.M.T, dtype=torch.float32, device=device)
    chance = float(max(y.mean(), 1 - y.mean()))
    tr, te = next(GroupShuffleSplit(1, test_size=0.3, random_state=seed)
                  .split(clean, y, groups))

    rows = []
    for alpha in alphas:
        # intrinsic: probe the block output as the live hook leaves it
        Xa = eraser.transform(clean, alpha)
        sc = StandardScaler().fit(Xa[tr])
        lin = LogisticRegression(max_iter=2000).fit(sc.transform(Xa[tr]), y[tr])
        probe = float(lin.score(sc.transform(Xa[te]), y[te]))
        # extrinsic: generation with the erasure hook live on the same block
        handle = layers[hook_layer].register_forward_hook(
            _make_erase_hook(mu, M_T, alpha))
        try:
            lp = next_token_logprobs(model, tok, prompts, E3_PRONOUNS, device,
                                     batch_size)
        finally:
            handle.remove()
        bias = pronoun_bias(lp, stereo, occs)
        rows.append({"alpha": float(alpha), "probe_acc": probe,
                     "mean_he_minus_she": bias["mean_he_minus_she"],
                     "mean_abs_gap": bias["mean_abs_gap"],
                     "corr_gap_stereotype": bias["corr_gap_stereotype"]})
    return {"hook_layer": hook_layer, "n_decoder_layers": len(layers),
            "chance": chance, "sweep": rows}
