#!/usr/bin/env python3
"""Persistent deterministic Hugging Face backend for Conversation Stenography.

Install: python3 -m pip install torch transformers
Run indirectly through the conversation-stenography CLI.
"""

import argparse
import copy
import hashlib
import json

from stego_backend import Backend


class CachedLogits:
    """Next-token logits with a KV cache that follows one canonical path.

    A request that extends the previous context by one token reuses the cache.
    Any other request prefills the context minus its last token in one batch
    (or restores the snapshot of an identical earlier prefill) and then feeds
    the last token alone, so both peers always compute identical scores.
    """

    def __init__(self, model, torch, device):
        self.model = model
        self.torch = torch
        self.device = device
        self.cached_tokens = None
        self.past = None
        self.start_tokens = None
        self.start_past = None

    def forward(self, ids, past):
        with self.torch.inference_mode():
            return self.model(input_ids=self.torch.tensor([ids], device=self.device),
                              past_key_values=past, use_cache=True)

    def __call__(self, ids):
        if self.cached_tokens is not None and ids[:-1] == self.cached_tokens:
            past = self.past
        elif self.start_tokens is not None and ids[:-1] == self.start_tokens:
            past = copy.deepcopy(self.start_past)
        else:
            past = None
            self.start_tokens = None
            self.start_past = None
            if len(ids) > 1:
                past = self.forward(ids[:-1], None).past_key_values
                self.start_tokens = list(ids[:-1])
                self.start_past = copy.deepcopy(past)
        out = self.forward([ids[-1]], past)
        self.past = out.past_key_values
        self.cached_tokens = list(ids)
        return out.logits[0, -1].float().cpu().numpy()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--revision", default="main")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--dtype", choices=("float32", "float16", "bfloat16"), default="float32")
    args = parser.parse_args()

    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.use_deterministic_algorithms(True)
    tokenizer = AutoTokenizer.from_pretrained(args.model, revision=args.revision)
    dtype = getattr(torch, args.dtype)
    model = AutoModelForCausalLM.from_pretrained(args.model, revision=args.revision, torch_dtype=dtype)
    model.to(args.device)
    model.eval()
    resolved_revision = getattr(model.config, "_commit_hash", None) or args.revision
    identity = json.dumps({
        "model": args.model,
        "revision": resolved_revision,
        "tokenizer": tokenizer.__class__.__name__,
        "vocab_size": len(tokenizer),
        "dtype": args.dtype,
        "device": args.device,
        "torch": torch.__version__,
        "transformers": transformers.__version__,
    }, sort_keys=True).encode()
    fingerprint = "hf:" + hashlib.sha256(identity).hexdigest()
    # GPT-2 only has 1024 positions; fail with a clear message instead of an
    # opaque index error once a conversation outgrows the window.
    max_context = getattr(model.config, "max_position_embeddings", None)
    Backend(tokenizer, fingerprint, CachedLogits(model, torch, args.device), max_context).serve()


if __name__ == "__main__":
    main()
