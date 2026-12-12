"""Shared line-delimited JSON request loop for Conversation Stenography backends.

A backend supplies a tokenizer and a ``logits(ids)`` callable that returns the
next-token scores for a token context. Everything that decides which candidates
the Go codec sees lives here, so the MLX and Transformers runtimes cannot drift.

Sender and receiver must compute bit-identical scores. Backends therefore
compute every context the same way: the whole context minus its last token is
prefilled in one batch whenever the request is not a one-token extension of the
previous one, and every later token is fed alone.
"""

import json
import math
import sys

import numpy as np


def reply(**values):
    print(json.dumps({"ok": True, **values}, separators=(",", ":")), flush=True)


def fail(exc):
    print(json.dumps({"ok": False, "error": str(exc)}, separators=(",", ":")), flush=True)


class Backend:
    def __init__(self, tokenizer, fingerprint, logits, max_context=None):
        self.tokenizer = tokenizer
        self.fingerprint = fingerprint
        self.logits = logits
        self.max_context = max_context
        self.vocab_size = len(tokenizer)
        special = set(getattr(tokenizer, "all_special_ids", []) or [])
        for token, token_id in tokenizer.get_vocab().items():
            if token.startswith("<|") and token.endswith("|>"):
                special.add(token_id)
        self.special = np.array(sorted(i for i in special if i < self.vocab_size), dtype=np.int64)
        self.text_cache = {}
        # Named token sets defined by the Go codec (see GenerativeCodec.candidates).
        self.masks = {}

    def token_text(self, token_id):
        text = self.text_cache.get(token_id)
        if text is None:
            text = self.tokenizer.decode([token_id], skip_special_tokens=False,
                                         clean_up_tokenization_spaces=False)
            self.text_cache[token_id] = text
        return text

    def scores(self, ids):
        if not ids:
            raise ValueError("model context cannot be empty")
        if self.max_context and len(ids) > self.max_context:
            raise ValueError(
                f"context has {len(ids)} tokens but the model accepts at most {self.max_context}; "
                "lower history_messages in the config or send a shorter message")
        scores = np.array(self.logits(ids), dtype=np.float32, copy=True)
        # Some checkpoints pad the output layer beyond the tokenizer.
        scores[self.vocab_size:] = -np.inf
        return scores

    def retokenize(self, ids):
        text = self.tokenizer.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)
        return self.tokenizer.encode(text, add_special_tokens=False)

    def copy_safe(self, tail, base, token_id):
        """Whether appending token_id leaves the tail's tokenization intact.

        base is the re-tokenized tail. Comparing against it rather than the
        tail itself keeps SentencePiece tokenizers usable: they re-add a word
        marker when the tail starts mid-word, which says nothing about the
        candidate. The codec still verifies the whole carrier round-trips.
        """
        return self.retokenize(tail + [token_id]) == base + [token_id]

    def next(self, request):
        ids = request["tokens"]
        top_n = int(request["top_n"])
        visible = request.get("visible_tokens")
        end_tokens = request.get("end_tokens")
        scores = self.scores(ids)
        end_score = None
        if end_tokens:
            ends = [int(t) for t in end_tokens]
            if any(t < 0 or t >= len(scores) for t in ends):
                raise ValueError("end token id out of range")
            end_score = float(max(scores[t] for t in ends))
        if len(self.special):
            scores[self.special] = -np.inf
        for name in request.get("masks") or []:
            if name not in self.masks:
                raise ValueError(f"undefined token mask {name!r}")
            scores[self.masks[name]] = -np.inf
        tail = list(visible[-8:]) if visible else []
        base = self.retokenize(tail) if tail else []
        # Probe only as many tokens as needed; widen the pool (and start over,
        # so the result depends only on the scores) when copy-safety rejects
        # too many of them.
        pool = top_n if visible is None else top_n * 2
        while True:
            pool = min(len(scores), pool)
            indices = np.argpartition(-scores, pool - 1)[:pool]
            ordered = sorted((int(i) for i in indices), key=lambda i: (-float(scores[i]), i))
            candidates = []
            exhausted = False
            for i in ordered:
                if not math.isfinite(float(scores[i])):
                    exhausted = True
                    break
                if visible is not None and not self.copy_safe(tail, base, i):
                    continue
                candidates.append({"id": i, "score": float(scores[i]), "text": self.token_text(i)})
                if len(candidates) == top_n:
                    break
            if len(candidates) == top_n or exhausted or pool == len(scores):
                break
            pool *= 4
        if len(candidates) != top_n:
            raise ValueError(f"only {len(candidates)} usable candidates available; need {top_n}")
        response = {"candidates": candidates}
        if end_score is not None:
            response["end_score"] = end_score
        return response

    def dist(self, request):
        """Top-k tokens by raw score, the end token excluded, with the log of
        the normalizer over the whole vocabulary and the end token's score.
        Used to compress plaintext with the model; nothing is masked."""
        ids = request["tokens"]
        top_k = int(request["top_k"])
        end = int(request["end_token"])
        scores = self.scores(ids).astype(np.float64)
        if end < 0 or end >= self.vocab_size:
            raise ValueError("end token id out of range")
        finite = scores[np.isfinite(scores)]
        peak = finite.max()
        lse = float(peak + np.log(np.exp(finite - peak).sum()))
        end_score = float(scores[end])
        scores[end] = -np.inf
        top_k = min(top_k, self.vocab_size - 1)
        if top_k < 1:
            raise ValueError("top_k must be positive")
        pool = np.argpartition(-scores, top_k - 1)[:top_k]
        order = sorted(pool.tolist(), key=lambda i: (-scores[i], i))
        candidates = [{"id": int(i), "score": float(scores[i])} for i in order]
        return {"candidates": candidates, "lse": lse, "end_score": end_score}

    def serve(self):
        for line in sys.stdin:
            try:
                request = json.loads(line)
                op = request["op"]
                if op == "info":
                    reply(fingerprint=self.fingerprint, vocab_size=self.vocab_size)
                elif op == "tokenize":
                    reply(tokens=self.tokenizer.encode(request.get("text", ""), add_special_tokens=False))
                elif op == "detokenize":
                    reply(text=self.tokenizer.decode(request.get("tokens", []), skip_special_tokens=False,
                                                     clean_up_tokenization_spaces=False))
                elif op == "vocab":
                    reply(texts=[self.token_text(i) for i in range(self.vocab_size)])
                elif op == "mask":
                    ids = np.array(request.get("ids") or [], dtype=np.int64)
                    if len(ids) and (ids.min() < 0 or ids.max() >= self.vocab_size):
                        raise ValueError("mask contains an out-of-range token id")
                    self.masks[request["name"]] = ids
                    reply()
                elif op == "next":
                    reply(**self.next(request))
                elif op == "dist":
                    reply(**self.dist(request))
                else:
                    raise ValueError("unknown operation: " + str(op))
            except Exception as exc:
                fail(exc)
