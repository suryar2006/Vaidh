"""Torch-free embedding and classification via onnxruntime.

Why this exists: the target Windows machine runs an Application Control policy
that blocks torch's unsigned native DLL (`DLL load failed while importing _C`).
onnxruntime's binaries are signed and load normally, so every model is trained
or exported on Colab and executed here through ONNX. The same class is used on
Colab to build the passage matrix and locally to encode queries, so the two
pipelines cannot drift apart.

Local dependencies: onnxruntime, tokenizers, numpy. No torch, no transformers.
"""

import json
import os

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

# bge-* models are trained with this prefix on the QUERY side only. Applying it
# to passages too would hurt retrieval.
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
MAX_TOKENS = 512


class OnnxEncoder:
    """Shared plumbing: tokenise, run the graph, return raw token states."""

    def __init__(self, model_dir, max_tokens=MAX_TOKENS):
        self.tokenizer = Tokenizer.from_file(os.path.join(model_dir, "tokenizer.json"))
        self.tokenizer.enable_truncation(max_length=max_tokens)
        self.tokenizer.enable_padding()
        self.session = ort.InferenceSession(
            os.path.join(model_dir, "model.onnx"),
            providers=["CPUExecutionProvider"],
        )
        self.input_names = {i.name for i in self.session.get_inputs()}

    def _encode_batch(self, texts):
        encodings = self.tokenizer.encode_batch(texts)
        ids = np.array([e.ids for e in encodings], dtype=np.int64)
        mask = np.array([e.attention_mask for e in encodings], dtype=np.int64)
        feed = {"input_ids": ids, "attention_mask": mask}
        if "token_type_ids" in self.input_names:
            feed["token_type_ids"] = np.zeros_like(ids)
        feed = {k: v for k, v in feed.items() if k in self.input_names}
        return self.session.run(None, feed)[0], mask


class OnnxEmbedder(OnnxEncoder):
    """Sentence embeddings. bge-small-en-v1.5 pools the CLS token, then L2
    normalises, so a dot product between two vectors is their cosine."""

    def encode(self, texts, is_query=False, batch_size=32, progress=False):
        if isinstance(texts, str):
            texts = [texts]
        if is_query:
            texts = [QUERY_PREFIX + t for t in texts]

        out = []
        for start in range(0, len(texts), batch_size):
            batch = texts[start:start + batch_size]
            states, _mask = self._encode_batch(batch)
            cls = states[:, 0, :]                                   # CLS pooling
            cls = cls / np.linalg.norm(cls, axis=1, keepdims=True)  # L2 normalise
            out.append(cls.astype("float32"))
            if progress and (start // batch_size) % 10 == 0:
                print(f"  embedded {min(start + batch_size, len(texts))}/{len(texts)}",
                      flush=True)
        return np.vstack(out)


class OnnxClassifier(OnnxEncoder):
    """12-way meeting role classifier exported from the fine-tuned DistilBERT."""

    def __init__(self, model_dir, label_names, max_tokens=256):
        super().__init__(model_dir, max_tokens=max_tokens)
        self.label_names = label_names

    def predict(self, pairs, batch_size=32):
        """pairs: list of (text_a, text_b). Returns (labels, probabilities)."""
        labels, probs = [], []
        for start in range(0, len(pairs), batch_size):
            batch = pairs[start:start + batch_size]
            encodings = self.tokenizer.encode_batch(
                [(a, b) for a, b in batch]
            )
            ids = np.array([e.ids for e in encodings], dtype=np.int64)
            mask = np.array([e.attention_mask for e in encodings], dtype=np.int64)
            feed = {"input_ids": ids, "attention_mask": mask}
            feed = {k: v for k, v in feed.items() if k in self.input_names}
            logits = self.session.run(None, feed)[0]
            shifted = logits - logits.max(axis=1, keepdims=True)
            exp = np.exp(shifted)
            prob = exp / exp.sum(axis=1, keepdims=True)
            labels.extend(self.label_names[i] for i in logits.argmax(1))
            probs.extend(prob.max(1).tolist())
        return labels, probs


class DensePassageIndex:
    """Precomputed passage matrix + live query encoding."""

    def __init__(self, passages, matrix_path, embedder):
        self.passages = passages
        self.embedder = embedder
        self.matrix = np.load(matrix_path)
        if len(self.matrix) != len(passages):
            raise ValueError(
                f"{matrix_path} holds {len(self.matrix)} vectors but there are "
                f"{len(passages)} passages. Rebuild it — the chunker settings "
                "must match the ones used on Colab."
            )

    def search(self, query, top_k=20, allowed=None):
        vector = self.embedder.encode(query, is_query=True)[0]
        scores = self.matrix @ vector
        if allowed is not None:
            mask = np.full(len(scores), -1e9, dtype="float32")
            mask[np.fromiter(allowed, dtype="int64", count=len(allowed))] = 0.0
            scores = scores + mask
        order = np.argsort(-scores)[:top_k]
        return [(self.passages[i], float(scores[i])) for i in order]
