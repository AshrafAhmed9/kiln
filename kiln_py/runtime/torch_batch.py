"""Batched Llama inference on Metal or CUDA. CPU is used for parity tests."""

from __future__ import annotations

import json
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors.torch import load_file

from kiln_py.runtime.batching import Row


class TorchBatch:
    def __init__(self, checkpoint: Path, device: str, slots: int, context: int):
        cfg = json.loads((checkpoint / "config.json").read_text())
        if (
            cfg["model_type"] != "llama"
            or cfg.get("rope_scaling")
            or cfg.get("rope_interleaved")
            or cfg.get("attention_bias")
            or cfg.get("mlp_bias")
            or cfg["hidden_act"] != "silu"
        ):
            raise ValueError("expected bias-free Llama with standard RoPE and SiLU")
        if not 0 < context <= cfg["max_position_embeddings"] or slots < 1:
            raise ValueError("invalid context length or slot count")
        self.device = device
        self.context = context
        self.slots = slots
        self.heads = cfg["num_attention_heads"]
        self.kv_heads = cfg["num_key_value_heads"]
        self.dim = cfg.get("head_dim") or cfg["hidden_size"] // self.heads
        self.eps = cfg["rms_norm_eps"]
        if self.heads % self.kv_heads or self.dim % 2:
            raise ValueError("incompatible attention dimensions")

        weights = load_file(checkpoint / "model.safetensors")

        def weight(name: str):
            return weights[name + ".weight"].to(device=device, dtype=torch.float32)

        self.embedding = weight("model.embed_tokens")
        self.output = self.embedding if cfg["tie_word_embeddings"] else weight("lm_head")
        self.norm = weight("model.norm")
        self.layers = []
        for i in range(cfg["num_hidden_layers"]):
            base = f"model.layers.{i}."
            qkv = torch.cat([weight(base + f"self_attn.{p}_proj") for p in "qkv"])
            gate_up = torch.cat([weight(base + f"mlp.{p}_proj") for p in ("gate", "up")])
            self.layers.append(
                (
                    weight(base + "input_layernorm"),
                    qkv,
                    weight(base + "self_attn.o_proj"),
                    weight(base + "post_attention_layernorm"),
                    gate_up,
                    weight(base + "mlp.down_proj"),
                )
            )
        # Each live request keeps its own slot, even when another row exits.
        self.cache = torch.zeros(
            len(self.layers), 2, slots * context, self.kv_heads, self.dim, device=device
        )
        freq = cfg["rope_theta"] ** (-torch.arange(0, self.dim, 2).float() / self.dim)
        angle = torch.outer(torch.arange(context).float(), freq)
        self.cos = angle.cos().to(device)
        self.sin = angle.sin().to(device)

    @torch.inference_mode()
    def forward(self, rows: list[Row]):
        """One step per active request. Only real tokens enter the KV cache."""
        if not rows or len({r.slot for r in rows}) != len(rows):
            raise ValueError("expected distinct active slots")
        if any(
            not 0 <= r.slot < self.slots
            or not r.tokens
            or r.start < 0
            or r.start + len(r.tokens) > self.context
            for r in rows
        ):
            raise ValueError("invalid slot or position")

        batch = len(rows)
        width = max(len(r.tokens) for r in rows)
        length = max(r.start + len(r.tokens) for r in rows)
        # Pack projections without padding. For attention, repeat the last
        # query of shorter rows and discard these extra outputs afterward.
        tokens: list[int] = []
        keep: list[int] = []
        positions, writes, queries, last = [], [], [], []
        for i, row in enumerate(rows):
            size = len(row.tokens)
            queries.append([len(tokens) + min(j, size - 1) for j in range(width)])
            keep.extend(range(i * width, i * width + size))
            tokens.extend(row.tokens)
            last.append(len(tokens) - 1)
            for p in range(row.start, row.start + size):
                positions.append(p)
                writes.append(row.slot * self.context + p)

        pos = torch.tensor(positions, device=self.device)
        write = torch.tensor(writes, device=self.device)
        gather = torch.tensor(queries, device=self.device)
        valid = torch.tensor(keep, device=self.device)
        slots = torch.tensor([r.slot for r in rows], device=self.device)
        mask = torch.arange(length, device=self.device) <= pos[gather][:, None, :, None]
        cos, sin = self.cos[pos][:, None], self.sin[pos][:, None]

        def rotate(x):
            a, b = x.view(len(tokens), -1, self.dim).chunk(2, dim=-1)
            return torch.cat((a * cos - b * sin, b * cos + a * sin), dim=-1)

        def read(cache):
            active = cache.view(self.slots, self.context, self.kv_heads, self.dim)
            kv = active[:, :length].index_select(0, slots).transpose(1, 2)
            return kv.repeat_interleave(self.heads // self.kv_heads, dim=1)

        x = self.embedding[torch.tensor(tokens, device=self.device)]
        dims = [self.heads * self.dim, self.kv_heads * self.dim, self.kv_heads * self.dim]
        for i, (norm, qkv, proj, post, gate_up, down) in enumerate(self.layers):
            y = F.rms_norm(x, (x.shape[-1],), norm, self.eps)
            q, k, v = F.linear(y, qkv).split(dims, dim=-1)
            keys, values = self.cache[i].unbind()
            keys.index_copy_(0, write, rotate(k))
            values.index_copy_(0, write, v.reshape(-1, self.kv_heads, self.dim))
            query = rotate(q)[gather].transpose(1, 2)
            attn = F.scaled_dot_product_attention(query, read(keys), read(values), mask)
            y = attn.transpose(1, 2).reshape(batch * width, -1).index_select(0, valid)
            x = x + F.linear(y, proj)
            y = F.rms_norm(x, (x.shape[-1],), post, self.eps)
            gate, up = F.linear(y, gate_up).chunk(2, dim=-1)
            x = x + F.linear(F.silu(gate) * up, down)
        x = x.index_select(0, torch.tensor(last, device=self.device))
        x = F.rms_norm(x, (x.shape[-1],), self.norm, self.eps)
        return F.linear(x, self.output).cpu().numpy()
