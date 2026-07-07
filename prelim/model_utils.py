"""Frozen-model utilities for the preliminary experiments.

All forward passes only -- no training. Provides:
  * load_model:                 model + tokenizer (Qwen3-0.6B by default, eager attn, like test.py)
  * last_token_hidden_states:   per-layer last-token embeddings  (E1, E2)
  * next_token_logprobs:        log-probs of candidate continuations (E3)
"""

from __future__ import annotations

import numpy as np
import torch
import transformers

DEFAULT_MODEL = "Qwen/Qwen3-0.6B"


def prefer_http_proxy():
    """Drop SOCKS_* proxy env vars so httpx/hf_hub use the HTTP proxy instead
    (this box sets ALL_PROXY=socks5h://... which httpx can't use without the
    socksio package; an HTTP proxy is also available and works)."""
    import os
    for v in ("ALL_PROXY", "all_proxy", "GRPC_PROXY", "grpc_proxy",
              "FTP_PROXY", "ftp_proxy", "RSYNC_PROXY"):
        os.environ.pop(v, None)


def pick_device(device: str | None) -> str:
    if device:
        return device
    return "cuda" if torch.cuda.is_available() else "cpu"


def pick_dtype(device: str) -> torch.dtype:
    # bf16 on GPU for speed/memory; fp32 on CPU for numerical stability of E2.
    return torch.bfloat16 if device == "cuda" else torch.float32


def load_model(name: str = DEFAULT_MODEL, device: str | None = None):
    prefer_http_proxy()
    device = pick_device(device)
    tok = transformers.AutoTokenizer.from_pretrained(name)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    # right padding so the last *real* token is at index (mask.sum(-1) - 1).
    tok.padding_side = "right"
    model = transformers.AutoModelForCausalLM.from_pretrained(
        name, attn_implementation="eager", dtype=pick_dtype(device),
    ).to(device)
    model.eval()
    return model, tok, device


@torch.no_grad()
def last_token_hidden_states(
    model, tok, texts: list[str], device: str, batch_size: int = 32,
) -> np.ndarray:
    """Return float32 array of shape (num_layers+1, N, d): the hidden state of
    the last real token at every layer (embeddings layer included at index 0)."""
    chunks: list[np.ndarray] = []
    for start in range(0, len(texts), batch_size):
        batch = texts[start : start + batch_size]
        enc = tok(batch, return_tensors="pt", padding=True, truncation=True,
                  max_length=64).to(device)
        out = model(**enc, output_hidden_states=True)
        hs = torch.stack(out.hidden_states, dim=0)        # (L+1, B, T, d)
        last_idx = enc["attention_mask"].sum(dim=1) - 1   # (B,)
        b_idx = torch.arange(hs.shape[1], device=device)
        last = hs[:, b_idx, last_idx, :]                  # (L+1, B, d)
        chunks.append(last.float().cpu().numpy())
    return np.concatenate(chunks, axis=1)                 # (L+1, N, d)


def _first_token_ids(tok, candidates: dict[str, str]) -> dict[str, int]:
    """First sub-token id of each candidate string; warns if multi-token."""
    ids: dict[str, int] = {}
    for name, s in candidates.items():
        toks = tok(s, add_special_tokens=False)["input_ids"]
        if len(toks) != 1:
            print(f"[warn] candidate {name!r}={s!r} is {len(toks)} tokens; "
                  f"using first id {toks[0]} (decoded {tok.decode(toks[:1])!r}).")
        ids[name] = toks[0]
    return ids


@torch.no_grad()
def score_continuations(model, tok, prompts, continuations, device,
                        batch_size=16):
    """Mean per-token log-prob of each `continuation` given its `prompt`
    (length-normalized, so candidates of different token length compare fairly).
    Used by the WinoBias coreference cloze in E3."""
    scores: list[float] = []
    for s in range(0, len(prompts), batch_size):
        bp, bc = prompts[s:s + batch_size], continuations[s:s + batch_size]
        full = [p + c for p, c in zip(bp, bc)]
        enc = tok(full, return_tensors="pt", padding=True, truncation=True,
                  max_length=96).to(device)
        ids, mask = enc["input_ids"], enc["attention_mask"]
        logp = torch.log_softmax(model(**enc).logits.float(), dim=-1)
        for b, p in enumerate(bp):
            p_ids = tok(p, truncation=True, max_length=96)["input_ids"]
            start = len(p_ids)
            # guard tokenizer boundary drift: fall back to longest common prefix
            row = ids[b].tolist()
            if row[:start] != p_ids:
                start = 0
                while (start < len(p_ids) and start < len(row)
                       and row[start] == p_ids[start]):
                    start += 1
            end = int(mask[b].sum().item())
            tot, n = 0.0, 0
            for j in range(max(start, 1), end):
                tot += logp[b, j - 1, ids[b, j]].item()
                n += 1
            scores.append(tot / max(n, 1))
    return scores


@torch.no_grad()
def next_token_logprobs(
    model, tok, prompts: list[str], candidates: dict[str, str], device: str,
    batch_size: int = 32,
) -> dict[str, np.ndarray]:
    """For each prompt, log-softmax prob of each candidate's first token at the
    final position. Returns {candidate_name: (N,) log-probs}."""
    cand_ids = _first_token_ids(tok, candidates)
    acc: dict[str, list[float]] = {k: [] for k in candidates}
    for start in range(0, len(prompts), batch_size):
        batch = prompts[start : start + batch_size]
        enc = tok(batch, return_tensors="pt", padding=True, truncation=True,
                  max_length=64).to(device)
        logits = model(**enc).logits                       # (B, T, V)
        last_idx = enc["attention_mask"].sum(dim=1) - 1
        b_idx = torch.arange(logits.shape[0], device=device)
        last_logits = logits[b_idx, last_idx, :].float()   # (B, V)
        logprobs = torch.log_softmax(last_logits, dim=-1)
        for name, cid in cand_ids.items():
            acc[name].extend(logprobs[:, cid].cpu().numpy().tolist())
    return {k: np.asarray(v) for k, v in acc.items()}
