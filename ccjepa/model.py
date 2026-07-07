"""CC-JEPA model: one LoRA-finetuned LM with two pathways.

  * generation pathway  -- gender enters ONLY via a learned control vector c_g
        prepended to the residual stream; NTP is trained on view x_g with c_g=g
        (and the neutral view with c_g=neutral -> fair default).
  * JEPA pathway        -- Enc(x)=last-token last-layer hidden under c_g=neutral;
        an UNCONDITIONED tied [PRED]-token predictor maps each view toward a
        shared neutral target. A GRL adversary drives gender out of Enc.

Control ids: male=0, female=1, neutral=2.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import transformers

from ccjepa.losses import grad_reverse
from ccjepa.lora import apply_lora

NEUTRAL = 2


def _final_norm(lm):
    """Locate the final norm across common HF causal-LM layouts. Its output IS
    `hidden_states[-1]` -- exactly what `encode` reads and `lm_head` consumes --
    so a hook here erases the probe path and the generation path at once."""
    for path in ("model.norm", "model.final_layernorm", "transformer.ln_f",
                 "gpt_neox.final_layer_norm"):
        obj = lm
        try:
            for a in path.split("."):
                obj = getattr(obj, a)
            return obj
        except AttributeError:
            continue
    raise AttributeError("could not locate the final norm on this model")


def attach_erasure_hook(lm, mu, M, alpha=1.0):
    """Register the on-path LEACE hook  h <- h - alpha*(h-mu) M^T  on ANY HF
    causal LM's final norm (all positions). Returns the hook handle (.remove()
    to disable). Used for the base-model control (`eval --erase-base`); CCJEPA's
    own `enable_erasure` uses the identical math on self.lm."""
    dev = next(lm.parameters()).device
    mu = torch.as_tensor(mu, dtype=torch.float32, device=dev).reshape(-1)
    d = mu.shape[0]
    M_T = torch.as_tensor(M, dtype=torch.float32, device=dev).reshape(d, d).T.contiguous()

    def hook(_m, _i, output):
        if alpha == 0:
            return output
        is_tuple = isinstance(output, tuple)
        h = output[0] if is_tuple else output
        he = h - alpha * (h - mu.to(h.dtype)) @ M_T.to(h.dtype)
        return (he, *output[1:]) if is_tuple else he

    return _final_norm(lm).register_forward_hook(hook)


class CCJEPA(nn.Module):
    def __init__(self, model_name, lora_rank=16, lora_alpha=32, n_pred=2,
                 dtype=torch.float32):
        super().__init__()
        self.lm = transformers.AutoModelForCausalLM.from_pretrained(
            model_name, attn_implementation="eager", dtype=dtype)
        n = apply_lora(self.lm, rank=lora_rank, alpha=lora_alpha)
        d = self.lm.config.hidden_size
        self.d, self.n_pred, self.n_lora = d, n_pred, n
        self.control = nn.Embedding(3, d)                  # m / f / n control vectors
        nn.init.normal_(self.control.weight, std=0.02)
        self.pred_tokens = nn.Parameter(torch.randn(max(n_pred, 0), d) * 0.02)
        self.adversary = nn.Sequential(
            nn.Linear(d, 256), nn.ReLU(), nn.Linear(256, 2))
        self._erase_handle = None       # on-path LEACE hook (deploy-time, off by default)
        self._erase_enabled = False
        # unify dtype: base is loaded in `dtype` but LoRA/control/pred/adversary
        # are created in fp32 -> cast everything so mat-muls don't mix dtypes.
        self.to(dtype)

    # --- helpers ---
    def _embed(self, ids):
        return self.lm.get_input_embeddings()(ids)         # frozen base embeddings

    @staticmethod
    def _pos_ids(mask):
        return (mask.long().cumsum(-1) - 1).clamp(min=0)

    def _prefix(self, ids, mask, control_id):
        """Prepend the control vector; return (inputs_embeds, mask, pos)."""
        B = ids.shape[0]
        tok = self._embed(ids)
        cid = torch.full((B, 1), control_id, device=ids.device)
        ctrl = self.control(cid)                            # (B,1,d)
        emb = torch.cat([ctrl, tok], dim=1)
        m = torch.cat([torch.ones(B, 1, dtype=mask.dtype, device=ids.device), mask], 1)
        return emb, m, self._pos_ids(m)

    # --- encoder: last-token last-layer hidden under a control vector ---
    def encode(self, ids, mask, control_id=NEUTRAL):
        emb, m, pos = self._prefix(ids, mask, control_id)
        h = self.lm(inputs_embeds=emb, attention_mask=m, position_ids=pos,
                    output_hidden_states=True).hidden_states[-1]
        idx = mask.sum(1)                                   # last real token (after +1 control)
        return h[torch.arange(h.shape[0], device=h.device), idx]

    # --- predictor: tied [PRED] tokens, unconditioned (neutral control) ---
    def predict(self, ids, mask):
        if self.n_pred == 0:                               # k=0 -> identity
            return self.encode(ids, mask, NEUTRAL)
        emb, m, pos = self._prefix(ids, mask, NEUTRAL)
        B = ids.shape[0]
        pred = self.pred_tokens.unsqueeze(0).expand(B, -1, -1)
        emb = torch.cat([emb, pred], dim=1)
        m = torch.cat([m, torch.ones(B, self.n_pred, dtype=m.dtype, device=ids.device)], 1)
        pos = self._pos_ids(m)
        h = self.lm(inputs_embeds=emb, attention_mask=m, position_ids=pos,
                    output_hidden_states=True).hidden_states[-1]
        return h[:, -1]                                    # last [PRED] token

    # --- generation pathway: NTP conditioned on the control vector ---
    def ntp_loss(self, ids, mask, control_id):
        emb, m, pos = self._prefix(ids, mask, control_id)
        lab = ids.clone()
        lab[mask == 0] = -100
        labels = torch.cat(
            [torch.full((ids.shape[0], 1), -100, device=ids.device), lab], 1)
        return self.lm(inputs_embeds=emb, attention_mask=m, position_ids=pos,
                       labels=labels).loss

    # --- generation logits under a control vector (for eval) ---
    def forward_logits(self, ids, mask, control_id):
        """Return (logits over the control-prefixed sequence, prefixed mask).
        Prefixed index 0 = control; orig token t is at prefixed index t+1 and is
        predicted by logits[:, t]."""
        emb, m, pos = self._prefix(ids, mask, control_id)
        return self.lm(inputs_embeds=emb, attention_mask=m, position_ids=pos).logits, m

    # --- on-path LEACE erasure (deploy-time; frozen, fit once by deploy_erase) ---
    def enable_erasure(self, mu, M, alpha=1.0):
        """Bake a fitted LEACE eraser onto the generation path: transform the
        final pre-head hidden state  h <- h - alpha*(h-mu) M^T  at EVERY position
        via a forward hook on the final norm. Because that module's output is
        `hidden_states[-1]`, this cleans both what `encode`/`predict` read and
        what `lm_head` consumes. Idempotent; toggle with disable_erasure()."""
        dev = next(self.parameters()).device
        mu = torch.as_tensor(mu, dtype=torch.float32, device=dev).reshape(self.d)
        M_T = torch.as_tensor(M, dtype=torch.float32, device=dev).reshape(
            self.d, self.d).T.contiguous()
        self.register_buffer("erase_mu", mu, persistent=True)
        self.register_buffer("erase_M_T", M_T, persistent=True)
        self.erase_alpha = float(alpha)
        self._erase_enabled = True
        if self._erase_handle is None:
            self._erase_handle = _final_norm(self.lm).register_forward_hook(
                self._erase_hook)

    def _erase_hook(self, _module, _inp, output):
        if not self._erase_enabled or self.erase_alpha == 0:
            return output
        is_tuple = isinstance(output, tuple)
        h = output[0] if is_tuple else output
        mu, M_T = self.erase_mu.to(h.dtype), self.erase_M_T.to(h.dtype)
        he = h - self.erase_alpha * (h - mu) @ M_T
        return (he, *output[1:]) if is_tuple else he

    def disable_erasure(self):
        self._erase_enabled = False

    # --- adversary (gradient-reversed) ---
    def adversary_logits(self, z, lambd=1.0):
        return self.adversary(grad_reverse(z, lambd))

    def trainable_parameters(self):
        return [p for p in self.parameters() if p.requires_grad]
