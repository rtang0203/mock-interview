"""BERT-family encoder + span head, forward pass in pure numpy (float32).

Covers BertForQuestionAnswering and ElectraForQuestionAnswering checkpoints
(identical transformer layout; only the weight-name prefix differs).
"""
import json
from pathlib import Path

import numpy as np

from .weights import load_safetensors


def _layer_norm(x, g, b, eps):
    mu = x.mean(-1, keepdims=True)
    var = x.var(-1, keepdims=True)
    return (x - mu) / np.sqrt(var + eps) * g + b


def _erf(x):
    # Abramowitz & Stegun 7.1.26, |err| <= 1.5e-7 (float32 noise level); numpy has no erf.
    s = np.sign(x)
    a = np.abs(x)
    t = 1.0 / (1.0 + 0.3275911 * a)
    poly = t * (0.254829592 + t * (-0.284496736 + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429))))
    return s * (1.0 - poly * np.exp(-a * a))


def _gelu(x):
    return 0.5 * x * (1.0 + _erf(x * np.float32(0.7071067811865476)))


def _softmax(x):
    x = x - x.max(-1, keepdims=True)
    e = np.exp(x)
    return e / e.sum(-1, keepdims=True)


class QAEncoder:
    def __init__(self, model_dir):
        model_dir = Path(model_dir)
        cfg = json.loads((model_dir / "config.json").read_text())
        if cfg.get("hidden_act", "gelu") != "gelu":
            raise ValueError(f"unsupported activation {cfg['hidden_act']}")
        w = load_safetensors(model_dir / "model.safetensors")
        prefix = next(p for p in ("bert.", "electra.") if f"{p}embeddings.word_embeddings.weight" in w)
        f32 = lambda name: np.ascontiguousarray(w[name], dtype=np.float32)
        lin = lambda name: np.ascontiguousarray(w[name + ".weight"].T, dtype=np.float32)  # (in, out)

        self.heads = cfg["num_attention_heads"]
        self.eps = cfg["layer_norm_eps"]
        e = prefix + "embeddings."
        self.word, self.pos, self.tok = (f32(e + n + "_embeddings.weight") for n in ("word", "position", "token_type"))
        self.emb_ln = (f32(e + "LayerNorm.weight"), f32(e + "LayerNorm.bias"))
        proj = prefix + "embeddings_project"
        self.emb_proj = (lin(proj), f32(proj + ".bias")) if proj + ".weight" in w else None

        self.layers = []
        for i in range(cfg["num_hidden_layers"]):
            p = f"{prefix}encoder.layer.{i}."
            qkv_w = np.concatenate([lin(p + f"attention.self.{n}") for n in ("query", "key", "value")], axis=1)
            qkv_b = np.concatenate([f32(p + f"attention.self.{n}.bias") for n in ("query", "key", "value")])
            self.layers.append(
                dict(
                    qkv=(qkv_w, qkv_b),
                    ao=(lin(p + "attention.output.dense"), f32(p + "attention.output.dense.bias")),
                    ao_ln=(f32(p + "attention.output.LayerNorm.weight"), f32(p + "attention.output.LayerNorm.bias")),
                    inter=(lin(p + "intermediate.dense"), f32(p + "intermediate.dense.bias")),
                    out=(lin(p + "output.dense"), f32(p + "output.dense.bias")),
                    out_ln=(f32(p + "output.LayerNorm.weight"), f32(p + "output.LayerNorm.bias")),
                )
            )
        self.qa = (lin("qa_outputs"), f32("qa_outputs.bias"))  # (hidden, 2): start, end

    def logits(self, ids, type_ids) -> np.ndarray:
        """(T,) ids -> (T, 2) start/end logits. One unpadded sequence, so no attention mask."""
        T = len(ids)
        x = self.word[ids] + self.pos[:T] + self.tok[type_ids]
        x = _layer_norm(x, *self.emb_ln, self.eps)
        if self.emb_proj:
            x = x @ self.emb_proj[0] + self.emb_proj[1]
        H = x.shape[-1]
        nh = self.heads
        dh = H // nh
        scale = np.float32(1.0 / np.sqrt(dh))
        for L in self.layers:
            qkv = x @ L["qkv"][0] + L["qkv"][1]
            q, k, v = (qkv[:, i * H : (i + 1) * H].reshape(T, nh, dh).transpose(1, 0, 2) for i in range(3))
            att = _softmax(q @ k.transpose(0, 2, 1) * scale)
            ctx = (att @ v).transpose(1, 0, 2).reshape(T, H)
            x = _layer_norm(ctx @ L["ao"][0] + L["ao"][1] + x, *L["ao_ln"], self.eps)
            h = _gelu(x @ L["inter"][0] + L["inter"][1])
            x = _layer_norm(h @ L["out"][0] + L["out"][1] + x, *L["out_ln"], self.eps)
        return x @ self.qa[0] + self.qa[1]
