"""Run on Colab. Exports both models to ONNX, builds the passage matrix,
verifies the ONNX pipeline against sentence-transformers, and zips the result.

    !pip -q install sentence-transformers onnxruntime
    !python colab_export_onnx.py --pack /content/Applied_AI_Student_Pack \
        --meeting-model /content/out/artifacts/meeting_model --out /content/onnx_bundle

Exports with torch.onnx.export directly rather than optimum: optimum 2.x moved
the ONNX exporter into a separate package, and one dependency that can vanish
between versions is one too many the night before a deadline.

Produces onnx_bundle.zip containing:
    embedder/        bge-small-en-v1.5 as ONNX + tokenizer
    meeting_model/   fine-tuned role classifier as ONNX + tokenizer
    dense.npy        passage vectors, built with the ONNX graph itself
    manifest.json    chunker settings, so the local side can detect a mismatch
"""

import argparse
import json
import os
import shutil

import numpy as np

from corpus import PASSAGE_STRIDE, PASSAGE_WORDS, build_passages, load_corpus

EMBED_MODEL = "BAAI/bge-small-en-v1.5"
OPSET = 14


def export_onnx(model, tokenizer, destination, seq_axis_on_output):
    """Trace the model on a dummy batch and write model.onnx + tokenizer.json."""
    import torch

    os.makedirs(destination, exist_ok=True)
    model.eval()

    sample = tokenizer(["hello world", "second sequence here"],
                       return_tensors="pt", padding=True, truncation=True)
    inputs = {k: v for k, v in sample.items()
              if k in ("input_ids", "attention_mask", "token_type_ids")}
    names = list(inputs.keys())

    dynamic = {n: {0: "batch", 1: "sequence"} for n in names}
    dynamic["output"] = ({0: "batch", 1: "sequence"} if seq_axis_on_output
                         else {0: "batch"})

    path = os.path.join(destination, "model.onnx")
    args = tuple(inputs[n] for n in names)

    class Wrapper(torch.nn.Module):
        """Return a single tensor so the ONNX graph has one clean output."""

        def __init__(self, inner, keys):
            super().__init__()
            self.inner = inner
            self.keys = keys

        def forward(self, *values):
            out = self.inner(**dict(zip(self.keys, values)))
            return out[0]

    wrapped = Wrapper(model, names)
    with torch.no_grad():
        try:
            torch.onnx.export(wrapped, args, path, input_names=names,
                              output_names=["output"], dynamic_axes=dynamic,
                              opset_version=OPSET, dynamo=False)
        except TypeError:
            torch.onnx.export(wrapped, args, path, input_names=names,
                              output_names=["output"], dynamic_axes=dynamic,
                              opset_version=OPSET)

    tokenizer.save_pretrained(destination)
    if not os.path.exists(os.path.join(destination, "tokenizer.json")):
        raise FileNotFoundError(
            f"{destination} has no tokenizer.json — the local side needs a fast "
            "tokenizer, since it cannot import transformers without torch."
        )
    size = os.path.getsize(path) / 1e6
    print(f"  wrote {path} ({size:.0f} MB), inputs {names}")


def verify_embedder(onnx_dir):
    """The one bug worth catching is pooling. Wrong pooling would not crash --
    retrieval would just quietly rank badly -- so check numerically here."""
    from sentence_transformers import SentenceTransformer

    from dense_onnx import OnnxEmbedder

    probes = [
        "The measure of damages for breach of a penalty stipulation.",
        "A no-dues certificate signed before release of the final payment.",
    ]
    reference = SentenceTransformer(EMBED_MODEL).encode(
        probes, normalize_embeddings=True).astype("float32")
    produced = OnnxEmbedder(onnx_dir).encode(probes)

    cosine = float((reference * produced).sum(axis=1).min())
    delta = float(np.abs(reference - produced).max())
    print(f"\nembedder check: min cosine {cosine:.6f}, max abs delta {delta:.2e}")
    if cosine < 0.999:
        raise SystemExit(
            f"ONNX embedder disagrees with sentence-transformers (cosine {cosine:.4f}). "
            "Pooling is wrong — do not ship this bundle."
        )
    print("embedder matches sentence-transformers")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pack", required=True)
    parser.add_argument("--meeting-model", required=True)
    parser.add_argument("--out", default="/content/onnx_bundle")
    args = parser.parse_args()

    from transformers import (AutoModel, AutoModelForSequenceClassification,
                              AutoTokenizer)

    os.makedirs(args.out, exist_ok=True)
    embed_dir = os.path.join(args.out, "embedder")
    meeting_dir = os.path.join(args.out, "meeting_model")

    print(f"=== exporting {EMBED_MODEL} ===", flush=True)
    export_onnx(AutoModel.from_pretrained(EMBED_MODEL),
                AutoTokenizer.from_pretrained(EMBED_MODEL),
                embed_dir, seq_axis_on_output=True)

    print(f"\n=== exporting {args.meeting_model} ===", flush=True)
    export_onnx(AutoModelForSequenceClassification.from_pretrained(args.meeting_model),
                AutoTokenizer.from_pretrained(args.meeting_model),
                meeting_dir, seq_axis_on_output=False)

    verify_embedder(embed_dir)

    from dense_onnx import OnnxEmbedder

    records = load_corpus(args.pack)
    passages = build_passages(records)
    print(f"\nembedding {len(passages):,} passages", flush=True)
    matrix = OnnxEmbedder(embed_dir).encode([p["text"] for p in passages],
                                            batch_size=64, progress=True)
    np.save(os.path.join(args.out, "dense.npy"), matrix)
    print(f"dense.npy {matrix.shape}")

    with open(os.path.join(args.out, "manifest.json"), "w", encoding="utf-8") as fh:
        json.dump({
            "embed_model": EMBED_MODEL,
            "passage_words": PASSAGE_WORDS,
            "passage_stride": PASSAGE_STRIDE,
            "passages": len(passages),
            "records": len(records),
            "pooling": "cls+l2",
            "query_prefix": True,
            "opset": OPSET,
        }, fh, indent=2)

    shutil.make_archive(args.out, "zip", args.out)
    print(f"\nwrote {args.out}.zip — download this one file")


if __name__ == "__main__":
    main()
