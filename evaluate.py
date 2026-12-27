"""Task 2 evaluation: Recall@5 and MRR@5 over the ten supplied cases.

Matching rule (fixed before any comparison, applied identically to every method,
as the metric guide requires):

  A retrieved passage matches a supplied reference passage when
    (a) it has the same document_id, AND
    (b) the character overlap between the retrieved passage's [start, end) and
        the reference's [start, end) covers at least MIN_OVERLAP of the
        reference span.

  Chunk boundaries need not line up -- they never will -- but a one-character
  touch is not a match. 0.5 means the retrieved passage must carry at least half
  the reference text. Results are deduplicated by passage_id before the top five
  are taken, and each reference counts once.

Filter rule: a null filter is NO filter. A filter is applied only to the field
the query actually sets. Court and decision_date are absent only on the three
statutory extracts; Q09 sets neither, so its statute is never excluded.
"""

import json
import os

MIN_OVERLAP = 0.5


def load_queries(pack_root):
    path = os.path.join(pack_root, "data/evaluation/retrieval_queries.jsonl")
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh]


def load_references(pack_root):
    path = os.path.join(pack_root, "data/evaluation/retrieval_reference_passages.jsonl")
    out = {}
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            row = json.loads(line)
            out[row["query_id"]] = row["relevant_passages"]
    return out


def passage_matches_reference(passage, reference):
    if passage["document_id"] != reference["document_id"]:
        return False
    lo = max(passage["offset_start"], reference["offset_start"])
    hi = min(passage["offset_end"], reference["offset_end"])
    overlap = max(0, hi - lo)
    ref_len = reference["offset_end"] - reference["offset_start"]
    if ref_len <= 0:
        return False
    return overlap / ref_len >= MIN_OVERLAP


def build_filter(query, passages):
    """Return the set of passage indices a query's metadata filters allow.

    None means no filter at all -- cheaper than materialising every index, and
    it keeps 'no filter' distinguishable from 'a filter that happens to allow
    everything', which matters when explaining Q09.
    """
    court = query.get("court")
    date_to = query.get("decision_date_to")
    date_from = query.get("decision_date_from")
    doc_type = query.get("document_type")
    if not any([court, date_to, date_from, doc_type]):
        return None, []

    notes = []
    allowed = set()
    dropped_missing = 0
    for idx, passage in enumerate(passages):
        if court and passage.get("court") != court:
            if passage.get("court") is None:
                dropped_missing += 1
            continue
        if doc_type and passage.get("document_type") != doc_type:
            continue
        date = passage.get("decision_date")
        if date_to:
            if date is None:
                dropped_missing += 1
                continue
            if date > date_to:
                continue
        if date_from and (date is None or date < date_from):
            continue
        allowed.add(idx)

    if dropped_missing:
        notes.append(
            f"{dropped_missing} passages excluded for missing court/date metadata "
            f"under an active filter on that field"
        )
    return allowed, notes


def recall_at_k(results, references, k=5):
    top = results[:k]
    found = 0
    for reference in references:
        if any(passage_matches_reference(p, reference) for p, _ in top):
            found += 1
    return found / len(references) if references else 0.0


def mrr_at_k(results, references, k=5):
    for rank, (passage, _score) in enumerate(results[:k], start=1):
        if any(passage_matches_reference(passage, r) for r in references):
            return 1.0 / rank
    return 0.0


def dedupe(results):
    seen = set()
    out = []
    for passage, score in results:
        if passage["passage_id"] in seen:
            continue
        seen.add(passage["passage_id"])
        out.append((passage, score))
    return out


def score_run(per_query_results, references, k=5):
    """per_query_results: {query_id: [(passage, score), ...]} already ranked."""
    rows = []
    for query_id, results in per_query_results.items():
        refs = references.get(query_id, [])
        results = dedupe(results)
        rows.append({
            "query_id": query_id,
            "recall_at_5": round(recall_at_k(results, refs, k), 4),
            "mrr_at_5": round(mrr_at_k(results, refs, k), 4),
            "top_document_ids": [p["document_id"] for p, _ in results[:5]],
            "reference_document_ids": [r["document_id"] for r in refs],
        })
    mean_recall = sum(r["recall_at_5"] for r in rows) / len(rows)
    mean_mrr = sum(r["mrr_at_5"] for r in rows) / len(rows)
    return {
        "per_query": rows,
        "mean_recall_at_5": round(mean_recall, 4),
        "mean_mrr_at_5": round(mean_mrr, 4),
        "match_rule": f"same document_id and >={MIN_OVERLAP} of reference span covered",
    }


def print_table(name, summary):
    print(f"\n{name}")
    print(f"{'query':<8}{'R@5':>7}{'MRR@5':>8}   top-1 document")
    for row in summary["per_query"]:
        top1 = row["top_document_ids"][0] if row["top_document_ids"] else "-"
        print(f"{row['query_id']:<8}{row['recall_at_5']:>7.2f}{row['mrr_at_5']:>8.2f}   {top1}")
    print(f"{'mean':<8}{summary['mean_recall_at_5']:>7.2f}{summary['mean_mrr_at_5']:>8.2f}")
