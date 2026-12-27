"""Task 3: train a passage-relevance reranker, run one ablation, and score both
frozen configurations on the ten public cases.

Model
-----
score(q, p) = w . (e_q * e_p) + b        (e = frozen bge-small embedding, 384-d)

The features are the elementwise product of the two normalised embeddings, so
w = 1, b = 0 reproduces cosine similarity exactly. Training therefore learns a
per-dimension reweighting of cosine: which embedding dimensions matter for
*legal* relevance rather than general similarity. With only ~60 labelled rows
this is the largest model that is honestly supportable -- a cross-encoder would
memorise the training questions. The embeddings stay frozen, which the
assignment explicitly permits.

Trained with logistic loss (NumPy, see LogisticRegression below), but SELECTED
by MRR@5 on held-out
question families, because the assignment states that classification accuracy
alone is insufficient.

Ablation (one data choice changed, everything else fixed)
--------------------------------------------------------
  hard_negatives  the labelled 0s, which share vocabulary or topic with the
                  question but answer a different issue
  easy_negatives  the same positives, with the same number of negatives drawn
                  at random from other documents in the train split

Protocol
--------
1. Hold out whole validation families. Fit on the rest.
2. Choose C by mean MRR@5 over the held-out questions.
3. Refit BOTH configurations on all labelled pairs at the chosen C.
4. Freeze. Only then load the frozen hybrid pools and score the ten public
   cases. Public scores never influence selection.
"""

import argparse
import json
import os
import random

import numpy as np

from corpus import build_passages, load_corpus, load_splits
from dense_onnx import OnnxEmbedder
from evaluate import load_queries, load_references, mrr_at_k, recall_at_k

SEED = 20261226
C_GRID = [0.01, 0.1, 1.0, 10.0]


class LogisticRegression:
    """L2-regularised logistic regression, fitted with Adam in NumPy.

    Written by hand rather than taken from scikit-learn because scikit-learn's
    compiled extensions are blocked by the Application Control policy on the
    target machine (`DLL load failed while importing _seq_dataset`). NumPy
    loads, so the whole model lives here.

    Weights start at 1.0 and the bias at 0, so BEFORE any training the score is
    exactly the cosine similarity between the two normalised embeddings.
    Training moves the model away from cosine by reweighting dimensions, and
    the distance it travels is itself measurable.

    Objective (matching scikit-learn's parameterisation):
        C * sum(logistic loss) + 0.5 * ||w||^2
    so a smaller C regularises harder.
    """

    def __init__(self, C=1.0, max_iter=2000, learning_rate=0.05,
                 random_state=SEED):
        self.C = C
        self.max_iter = max_iter
        self.learning_rate = learning_rate
        self.random_state = random_state

    def fit(self, X, y):
        X = np.asarray(X, dtype="float64")
        y = np.asarray(y, dtype="float64")
        n, d = X.shape

        w = np.ones(d, dtype="float64")
        b = 0.0
        mw, vw = np.zeros(d), np.zeros(d)
        mb = vb = 0.0
        beta1, beta2, eps = 0.9, 0.999, 1e-8

        for step in range(1, self.max_iter + 1):
            z = X @ w + b
            p = 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))
            error = p - y
            grad_w = self.C * (X.T @ error) + w
            grad_b = self.C * error.sum()

            mw = beta1 * mw + (1 - beta1) * grad_w
            vw = beta2 * vw + (1 - beta2) * grad_w ** 2
            mb = beta1 * mb + (1 - beta1) * grad_b
            vb = beta2 * vb + (1 - beta2) * grad_b ** 2
            mw_hat = mw / (1 - beta1 ** step)
            vw_hat = vw / (1 - beta2 ** step)
            mb_hat = mb / (1 - beta1 ** step)
            vb_hat = vb / (1 - beta2 ** step)

            w -= self.learning_rate * mw_hat / (np.sqrt(vw_hat) + eps)
            b -= self.learning_rate * mb_hat / (np.sqrt(vb_hat) + eps)

        self.coef_ = w.reshape(1, -1)
        self.intercept_ = np.array([b])
        self.cosine_distance_ = float(np.linalg.norm(w - 1.0))
        return self

    def decision_function(self, X):
        return np.asarray(X, dtype="float64") @ self.coef_[0] + self.intercept_[0]


def load_labels(path):
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def features(question_vectors, passage_vectors):
    return question_vectors * passage_vectors


def sample_easy_negatives(rows, passages, rng):
    """Same positives, same negative count, but negatives drawn from documents
    the question's labelled rows never touch."""
    by_question = {}
    for row in rows:
        by_question.setdefault(row["question_id"], []).append(row)

    out = []
    for qid, group in by_question.items():
        positives = [r for r in group if r["label"] == 1]
        n_negatives = sum(1 for r in group if r["label"] == 0)
        used_docs = {r["document_id"] for r in group}
        pool = [p for p in passages if p["document_id"] not in used_docs]
        out.extend(positives)
        for passage in rng.sample(pool, min(n_negatives, len(pool))):
            out.append({
                "question_id": qid,
                "question": group[0]["question"],
                "passage_id": passage["passage_id"],
                "document_id": passage["document_id"],
                "case_family_id": passage["case_family_id"],
                "offset_start": passage["offset_start"],
                "offset_end": passage["offset_end"],
                "passage": passage["text"],
                "label": 0,
                "reason": "Randomly sampled from a document unrelated to this question (easy negative, ablation arm).",
            })
    return out


def rank_within_question(model, rows, embed_cache):
    """Rank each question's own labelled passages and return per-question MRR@5.

    Validation here ranks the labelled pool rather than the corpus: with three
    validation questions a full-corpus run would be noise, and the comparison
    between configurations is what matters.
    """
    by_question = {}
    for row in rows:
        by_question.setdefault(row["question_id"], []).append(row)

    scores = []
    for qid, group in by_question.items():
        qv = np.vstack([embed_cache["q"][r["question"]] for r in group])
        pv = np.vstack([embed_cache["p"][r["passage_id"]] for r in group])
        predicted = model.decision_function(features(qv, pv))
        order = np.argsort(-predicted)
        ranked = [group[i] for i in order]
        hit = next((i for i, r in enumerate(ranked[:5], start=1) if r["label"] == 1), None)
        scores.append(1.0 / hit if hit else 0.0)
    return float(np.mean(scores)) if scores else 0.0


def fit(rows, embed_cache, C):
    qv = np.vstack([embed_cache["q"][r["question"]] for r in rows])
    pv = np.vstack([embed_cache["p"][r["passage_id"]] for r in rows])
    X = features(qv, pv)
    y = np.array([r["label"] for r in rows])
    model = LogisticRegression(C=C, max_iter=2000, random_state=SEED)
    model.fit(X, y)
    return model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pack", required=True)
    parser.add_argument("--bundle", default="onnx_bundle")
    parser.add_argument("--labels", default="labels/relevance_pairs.jsonl")
    parser.add_argument("--validation-families", nargs="+", required=True)
    parser.add_argument("--out", default=".")
    args = parser.parse_args()

    rng = random.Random(SEED)
    np.random.seed(SEED)
    for sub in ("artifacts", "reports", "logs", "predictions"):
        os.makedirs(os.path.join(args.out, sub), exist_ok=True)

    rows = load_labels(args.labels)
    splits = load_splits(args.pack)
    records = load_corpus(args.pack)
    passages = build_passages(records)
    by_id = {p["passage_id"]: p for p in passages}

    banned_split = {d for d, v in splits.items() if v["split"] != "train"}
    leaked = [r for r in rows if r["document_id"] in banned_split]
    if leaked:
        raise SystemExit(f"{len(leaked)} labelled rows are not from the train split")

    # Whole families are held out, and whole QUESTIONS move with them. A single
    # question can draw passages from several families (QT08 spans four), so
    # splitting purely by family would put one question on both sides and the
    # validation score would be measuring memorisation.
    validation_families = set(args.validation_families)
    val_questions = {r["question_id"] for r in rows
                     if r["case_family_id"] in validation_families}
    val_rows = [r for r in rows if r["question_id"] in val_questions]
    candidate_train = [r for r in rows if r["question_id"] not in val_questions]

    # A train question may still have pulled a passage from a held-out family.
    # Drop those rows so the family is genuinely unseen during fitting.
    train_rows = [r for r in candidate_train
                  if r["case_family_id"] not in validation_families]
    dropped = len(candidate_train) - len(train_rows)

    train_questions = {r["question_id"] for r in train_rows}
    overlap = val_questions & train_questions
    if overlap:
        raise SystemExit(f"questions appear in both splits: {sorted(overlap)}")
    if not val_rows:
        raise SystemExit(
            f"no rows matched validation families {sorted(validation_families)}. "
            f"Available: {sorted({r['case_family_id'] for r in rows})}"
        )

    print(f"labelled rows {len(rows)}  train {len(train_rows)}  validation {len(val_rows)}")
    print(f"train questions {len(train_questions)}  validation questions "
          f"{len(val_questions)} {sorted(val_questions)}")
    if dropped:
        print(f"dropped {dropped} train rows that came from a held-out family")

    embedder = OnnxEmbedder(os.path.join(args.bundle, "embedder"))

    # Draw both easy-negative sets before caching, so every passage the run will
    # ever score is embedded exactly once.
    train_easy = sample_easy_negatives(train_rows, passages, rng)
    all_easy = sample_easy_negatives(rows, passages, rng)

    print("embedding questions and passages…")
    all_rows = rows + train_easy + all_easy
    questions = sorted({r["question"] for r in all_rows})
    q_vectors = embedder.encode(questions, is_query=True)
    embed_cache = {"q": dict(zip(questions, q_vectors)), "p": {}}

    passage_ids = sorted({r["passage_id"] for r in all_rows})
    texts = [by_id[pid]["text"] if pid in by_id
             else next(r["passage"] for r in all_rows if r["passage_id"] == pid)
             for pid in passage_ids]
    p_vectors = embedder.encode(texts, batch_size=32)
    embed_cache["p"] = dict(zip(passage_ids, p_vectors))

    # Both configurations are selected against the SAME held-out rows, so the
    # only thing that differs between them is the negatives they were fitted on.
    configs = {
        "hard_negatives": {"train": train_rows,
                           "all": rows},
        "easy_negatives": {"train": train_easy,
                           "all": all_easy},
    }

    log = []
    selected = {}
    for name, data in configs.items():
        print(f"\n=== {name} ===")
        best = {"C": None, "val_mrr": -1.0}
        for C in C_GRID:
            model = fit(data["train"], embed_cache, C)
            val_mrr = rank_within_question(model, val_rows, embed_cache)
            train_mrr = rank_within_question(model, data["train"], embed_cache)
            print(f"  C={C:<6} val MRR@5 {val_mrr:.4f}   (train {train_mrr:.4f})")
            log.append({"config": name, "C": C, "val_mrr_at_5": round(val_mrr, 4),
                        "train_mrr_at_5": round(train_mrr, 4)})
            if val_mrr > best["val_mrr"]:
                best = {"C": C, "val_mrr": val_mrr}
        print(f"  selected C={best['C']} on validation MRR@5 {best['val_mrr']:.4f}")
        selected[name] = best

    # Refit both on everything at the selected C, then freeze.
    frozen = {}
    for name, data in configs.items():
        model = fit(data["all"], embed_cache, selected[name]["C"])
        frozen[name] = model
        print(f"  {name}: weights moved {model.cosine_distance_:.3f} from cosine "
              f"(L2 over 384 dims)")
        np.savez(os.path.join(args.out, "artifacts", f"reranker_{name}.npz"),
                 coef=model.coef_, intercept=model.intercept_,
                 C=selected[name]["C"])
        print(f"froze {name} (C={selected[name]['C']}) -> "
              f"artifacts/reranker_{name}.npz")

    # ---- public evaluation: identical frozen pool for both configurations ----
    pool_path = os.path.join(args.out, "artifacts", "hybrid_pools.json")
    with open(pool_path, encoding="utf-8") as fh:
        pools = json.load(fh)
    queries = {q["query_id"]: q for q in load_queries(args.pack)}
    references = load_references(args.pack)

    pool_ids = sorted({pid for ids in pools.values() for pid in ids})
    pool_vectors = embedder.encode([by_id[pid]["text"] for pid in pool_ids],
                                   batch_size=32)
    pool_cache = dict(zip(pool_ids, pool_vectors))
    query_texts = {qid: queries[qid].get("question", "") for qid in pools}
    query_vectors = dict(zip(pools.keys(),
                             embedder.encode([query_texts[q] for q in pools],
                                             is_query=True)))

    # An untrained model (w = 1, b = 0) scores exactly cosine similarity. Adding
    # it as a third arm separates two different failures: "embeddings are the
    # wrong signal for this pool" from "training moved away from a good
    # starting point". Without it a bad score is uninterpretable.
    class CosineBaseline:
        coef_ = np.ones((1, 384))
        intercept_ = np.array([0.0])

        def decision_function(self, X):
            return np.asarray(X).sum(axis=1)

    frozen["untrained_cosine"] = CosineBaseline()

    results = {"hybrid": {}}
    for name in frozen:
        results[name] = {}

    for qid, ids in pools.items():
        ordered = [by_id[pid] for pid in ids]
        results["hybrid"][qid] = [(p, 0.0) for p in ordered]
        qv = np.vstack([query_vectors[qid]] * len(ids))
        pv = np.vstack([pool_cache[pid] for pid in ids])
        X = features(qv, pv)
        for name, model in frozen.items():
            scored = model.decision_function(X)
            order = np.argsort(-scored)
            results[name][qid] = [(ordered[i], float(scored[i])) for i in order]

    summary = {}
    print(f"\n{'method':<18}{'R@5':>8}{'MRR@5':>9}")
    for name, per_query in results.items():
        rows_out = []
        for qid, ranked in per_query.items():
            refs = references.get(qid, [])
            rows_out.append({
                "query_id": qid,
                "recall_at_5": round(recall_at_k(ranked, refs), 4),
                "mrr_at_5": round(mrr_at_k(ranked, refs), 4),
                "top5_documents": [p["document_id"] for p, _ in ranked[:5]],
            })
        mean_r = sum(r["recall_at_5"] for r in rows_out) / len(rows_out)
        mean_m = sum(r["mrr_at_5"] for r in rows_out) / len(rows_out)
        summary[name] = {"per_query": rows_out,
                         "mean_recall_at_5": round(mean_r, 4),
                         "mean_mrr_at_5": round(mean_m, 4)}
        label = name if name == "hybrid" else f"hybrid + {name}"
        print(f"{label:<18}{mean_r:>8.2f}{mean_m:>9.2f}")

    report = {
        "labelled_rows": len(rows),
        "validation_families": sorted(validation_families),
        "validation_questions": sorted(val_questions),
        "selected": {k: {"C": v["C"], "val_mrr_at_5": round(v["val_mrr"], 4)}
                     for k, v in selected.items()},
        "selection_metric": "MRR@5 averaged over held-out validation questions",
        "pool_size": len(next(iter(pools.values()))),
        "public_eval": summary,
    }
    with open(os.path.join(args.out, "reports", "reranker_eval.json"), "w",
              encoding="utf-8") as fh:
        json.dump(report, fh, indent=2)
    with open(os.path.join(args.out, "logs", "reranker_selection_log.jsonl"), "w",
              encoding="utf-8") as fh:
        for entry in log:
            fh.write(json.dumps(entry) + "\n")

    print("\nwrote reports/reranker_eval.json and logs/reranker_selection_log.jsonl")


if __name__ == "__main__":
    main()
