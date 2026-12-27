"""Task 2 evaluation: Sparse / Dense / Hybrid over the ten supplied cases.

Dense runs through onnxruntime against the precomputed passage matrix built on
Colab (see colab_export_onnx.py), because torch cannot load on the target
machine. The passage matrix and the local chunker must agree -- manifest.json
records the chunker settings and this script refuses to run if they differ,
rather than silently looking up the wrong vectors.

    python run_retrieval_eval.py --pack Applied_AI_Student_Pack --bundle onnx_bundle
    python run_retrieval_eval.py --pack Applied_AI_Student_Pack --no-dense
"""

import argparse
import json
import os
import time

from corpus import (PASSAGE_STRIDE, PASSAGE_WORDS, BM25Index, build_passages,
                    load_corpus, reciprocal_rank_fusion)
from evaluate import (build_filter, load_queries, load_references, print_table,
                      score_run)

POOL = 20


def load_dense(bundle, passages):
    """Returns a DensePassageIndex, or None with a printed reason."""
    from dense_onnx import DensePassageIndex, OnnxEmbedder

    manifest_path = os.path.join(bundle, "manifest.json")
    if not os.path.exists(manifest_path):
        print(f"dense skipped: no manifest at {manifest_path}")
        return None

    with open(manifest_path, encoding="utf-8") as fh:
        manifest = json.load(fh)

    mismatches = []
    if manifest.get("passage_words") != PASSAGE_WORDS:
        mismatches.append(f"passage_words {manifest.get('passage_words')} != {PASSAGE_WORDS}")
    if manifest.get("passage_stride") != PASSAGE_STRIDE:
        mismatches.append(f"passage_stride {manifest.get('passage_stride')} != {PASSAGE_STRIDE}")
    if manifest.get("passages") != len(passages):
        mismatches.append(f"passages {manifest.get('passages')} != {len(passages)}")
    if mismatches:
        raise SystemExit(
            "The ONNX bundle was built with different chunker settings:\n  "
            + "\n  ".join(mismatches)
            + "\nRebuild dense.npy on Colab with the current corpus.py."
        )

    embedder = OnnxEmbedder(os.path.join(bundle, "embedder"))
    return DensePassageIndex(passages, os.path.join(bundle, "dense.npy"), embedder)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pack", required=True)
    parser.add_argument("--bundle", default="onnx_bundle")
    parser.add_argument("--out", default=".")
    parser.add_argument("--no-dense", action="store_true")
    args = parser.parse_args()

    for sub in ("reports", "artifacts"):
        os.makedirs(os.path.join(args.out, sub), exist_ok=True)

    records = load_corpus(args.pack)
    passages = build_passages(records)
    queries = load_queries(args.pack)
    references = load_references(args.pack)
    words = sum(len(r["text"].split()) for r in records)
    print(f"indexed {len(records)} records / {words:,} words / {len(passages):,} passages")

    t0 = time.time()
    sparse = BM25Index(passages)
    print(f"sparse index {time.time() - t0:.1f}s")

    dense = None
    if not args.no_dense:
        t0 = time.time()
        dense = load_dense(args.bundle, passages)
        if dense is not None:
            print(f"dense index loaded {time.time() - t0:.1f}s "
                  f"({dense.matrix.shape[0]:,} x {dense.matrix.shape[1]} vectors)")

    runs = {"sparse": {}, "dense": {}, "hybrid": {}}
    filter_notes, timings = {}, {"sparse": [], "dense": [], "hybrid": []}

    for query in queries:
        qid = query["query_id"]
        # Q10 is the petition case. The app derives its own question from
        # petition.pdf; scoring uses the supplied text so the question is
        # identical across all three methods, as the assignment requires.
        text = query.get("question") or query.get("prompt") or ""
        allowed, notes = build_filter(query, passages)
        if notes:
            filter_notes[qid] = notes

        t0 = time.time()
        sparse_hits = sparse.search(text, top_k=POOL, allowed=allowed)
        timings["sparse"].append(time.time() - t0)
        runs["sparse"][qid] = sparse_hits

        if dense is not None:
            t0 = time.time()
            dense_hits = dense.search(text, top_k=POOL, allowed=allowed)
            timings["dense"].append(time.time() - t0)
            runs["dense"][qid] = dense_hits

            t0 = time.time()
            runs["hybrid"][qid] = reciprocal_rank_fusion([sparse_hits, dense_hits],
                                                         top_k=POOL)
            timings["hybrid"].append(time.time() - t0)

    summaries = {}
    for name, per_query in runs.items():
        if not per_query:
            continue
        summaries[name] = score_run(per_query, references)
        print_table(f"{name.upper()}  (pool {POOL}, scored on top 5)", summaries[name])

    report = {
        "corpus": {"records": len(records), "words": words, "passages": len(passages)},
        "pool_size": POOL,
        "dense_backend": None if dense is None else "onnxruntime + bge-small-en-v1.5",
        "filter_notes": filter_notes,
        "mean_latency_seconds": {k: round(sum(v) / len(v), 4)
                                 for k, v in timings.items() if v},
        "methods": summaries,
    }
    path = os.path.join(args.out, "reports", "retrieval_eval.json")
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2)
    print(f"\nwrote {path}")

    if runs["hybrid"]:
        # Freeze the candidate pool. Task 3 must give BOTH rerankers this exact
        # pool -- rebuilding it there would make the comparison meaningless.
        pool_path = os.path.join(args.out, "artifacts", "hybrid_pools.json")
        with open(pool_path, "w", encoding="utf-8") as fh:
            json.dump({qid: [p["passage_id"] for p, _ in hits]
                       for qid, hits in runs["hybrid"].items()}, fh, indent=2)
        print(f"wrote frozen hybrid pools -> {pool_path}")


if __name__ == "__main__":
    main()
