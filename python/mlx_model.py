#!/usr/bin/env python3
"""Persistent deterministic MLX-LM backend for Conversation Stenography on Apple Silicon."""

import argparse
import copy
import hashlib
import json
from pathlib import Path

from stego_backend import Backend


def weight_identity(model_name):
    path = Path(model_name).expanduser()
    if not path.is_dir():
        return model_name
    files = []
    for item in sorted(path.glob("model*.safetensors")):
        resolved = item.resolve()
        files.append(resolved.name + ":" + str(resolved.stat().st_size))
    return files


class CachedLogits:
    """Next-token logits with a KV cache that follows one canonical path.

    A request that extends the previous context by one token reuses the cache.
    Any other request prefills the context minus its last token in one batch
    (or restores the snapshot of an identical earlier prefill) and then feeds
    the last token alone, so both peers always compute identical scores.
    """

    def __init__(self, model, mx, make_prompt_cache):
        self.model = model
        self.mx = mx
        self.make_prompt_cache = make_prompt_cache
        self.cached_tokens = None
        self.cache = None
        self.start_tokens = None
        self.start_cache = None

    def __call__(self, ids):
        mx = self.mx
        if self.cached_tokens is not None and ids[:-1] == self.cached_tokens:
            pass
        elif self.start_tokens is not None and ids[:-1] == self.start_tokens:
            self.cache = copy.deepcopy(self.start_cache)
        else:
            self.cache = self.make_prompt_cache(self.model)
            self.start_tokens = None
            self.start_cache = None
            if len(ids) > 1:
                self.model(mx.array([ids[:-1]]), cache=self.cache)
                mx.eval()
                self.start_tokens = list(ids[:-1])
                self.start_cache = copy.deepcopy(self.cache)
        logits = self.model(mx.array([[ids[-1]]]), cache=self.cache)[0, -1]
        mx.eval(logits)
        self.cached_tokens = list(ids)
        return logits.astype(mx.float32)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--revision", default="main")
    args = parser.parse_args()

    import mlx.core as mx
    import mlx_lm
    from mlx_lm import load
    from mlx_lm.models.cache import make_prompt_cache

    model, tokenizer = load(args.model, revision=args.revision)
    tokenizer_impl = getattr(tokenizer, "_tokenizer", tokenizer)
    identity = json.dumps({
        "runtime": "mlx",
        "model": weight_identity(args.model),
        "revision": args.revision,
        "tokenizer": tokenizer_impl.__class__.__name__,
        "vocab_size": len(tokenizer_impl),
        "mlx": getattr(mx, "__version__", "unknown"),
        "mlx_lm": getattr(mlx_lm, "__version__", "unknown"),
    }, sort_keys=True).encode()
    fingerprint = "mlx:" + hashlib.sha256(identity).hexdigest()
    max_context = getattr(getattr(model, "args", None), "max_position_embeddings", None)
    Backend(tokenizer_impl, fingerprint, CachedLogits(model, mx, make_prompt_cache), max_context).serve()


if __name__ == "__main__":
    main()
