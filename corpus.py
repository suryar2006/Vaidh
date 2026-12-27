"""Task 1 (chunking) + Task 2 (sparse index): the foundation every other task sits on.

The one invariant: a passage always knows where it came from. Every passage carries
document_id plus exact character offsets into the supplied record text, so a UI
result can open its source and so retrieval can be scored against the supplied
reference spans, which are expressed in the same coordinates.

The corpus is used as supplied -- no recleaning, no OCR (the assignment forbids both
for data/clean_corpus).
"""

import json
import math
import os
import re
from collections import Counter

WORD_RE = re.compile(r"\S+")
TOKEN_RE = re.compile(r"[a-z0-9]+")

PASSAGE_WORDS = 350
PASSAGE_STRIDE = 270          # 80-word overlap, so a point of law split across a
                              # boundary still appears whole in one neighbour


def load_corpus(pack_root):
    path = os.path.join(pack_root, "data/clean_corpus/documents.jsonl")
    records = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            records.append(json.loads(line))
    return records


def load_splits(pack_root):
    """document_id -> {split, case_family_id}. Task 3 uses this to keep whole
    case families out of training."""
    path = os.path.join(pack_root, "data/clean_corpus/splits.jsonl")
    out = {}
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            row = json.loads(line)
            out[row["document_id"]] = {
                "split": row["split"],
                "case_family_id": row["case_family_id"],
            }
    return out


def chunk_document(record, size=PASSAGE_WORDS, stride=PASSAGE_STRIDE):
    """Window over whitespace-delimited words, taking character offsets from the
    word spans themselves so offsets are exact by construction rather than
    recomputed by searching for the text later."""
    text = record["text"]
    words = list(WORD_RE.finditer(text))
    if not words:
        return []

    passages = []
    for i in range(0, len(words), stride):
        window = words[i:i + size]
        if not window:
            break
        start = window[0].start()
        end = window[-1].end()
        passages.append({
            "passage_id": f"{record['document_id']}::{start}-{end}",
            "document_id": record["document_id"],
            "case_family_id": record.get("case_family_id"),
            "document_type": record.get("document_type"),
            "title": record.get("title"),
            "court": record.get("court"),
            "decision_date": record.get("decision_date"),
            "offset_start": start,
            "offset_end": end,
            "text": text[start:end],
        })
        if i + size >= len(words):
            break
    return passages


def build_passages(records, size=PASSAGE_WORDS, stride=PASSAGE_STRIDE):
    passages = []
    for record in records:
        passages.extend(chunk_document(record, size, stride))
    return passages


def tokenize(text):
    return TOKEN_RE.findall(text.lower())


class BM25Index:
    """Okapi BM25 over the passage list.

    score(q, p) = sum over query terms t of
        IDF(t) * f(t,p) * (k1 + 1) / ( f(t,p) + k1 * (1 - b + b * |p| / avgdl) )

    k1 controls how fast term frequency saturates; b controls length
    normalisation. The defaults (1.5, 0.75) are the standard Robertson values.
    """

    def __init__(self, passages, k1=1.5, b=0.75):
        self.passages = passages
        self.k1, self.b = k1, b
        self.doc_tokens = [tokenize(p["text"]) for p in passages]
        self.doc_len = [len(t) for t in self.doc_tokens]
        self.avgdl = sum(self.doc_len) / max(1, len(self.doc_len))

        self.tf = [Counter(t) for t in self.doc_tokens]
        df = Counter()
        for counts in self.tf:
            df.update(counts.keys())

        n = len(passages)
        self.idf = {
            term: math.log(1 + (n - freq + 0.5) / (freq + 0.5))
            for term, freq in df.items()
        }
        self.postings = {}
        for idx, counts in enumerate(self.tf):
            for term in counts:
                self.postings.setdefault(term, []).append(idx)

    def search(self, query, top_k=20, allowed=None):
        """allowed: optional set of passage indices (used for metadata filters)."""
        scores = {}
        for term in tokenize(query):
            idf = self.idf.get(term)
            if idf is None:
                continue
            for idx in self.postings[term]:
                if allowed is not None and idx not in allowed:
                    continue
                freq = self.tf[idx][term]
                denom = freq + self.k1 * (1 - self.b + self.b * self.doc_len[idx] / self.avgdl)
                scores[idx] = scores.get(idx, 0.0) + idf * freq * (self.k1 + 1) / denom
        ranked = sorted(scores.items(), key=lambda kv: -kv[1])[:top_k]
        return [(self.passages[i], s) for i, s in ranked]


def reciprocal_rank_fusion(result_lists, k=60, top_k=20):
    """Hybrid: fuse ranked lists by 1/(k + rank).

    Chosen over score interpolation because BM25 scores and cosine similarities
    live on different, corpus-dependent scales; RRF uses only rank, so it needs
    no per-corpus tuning and is reproducible across runs.
    """
    fused = {}
    carrier = {}
    for results in result_lists:
        for rank, (passage, _score) in enumerate(results, start=1):
            pid = passage["passage_id"]
            fused[pid] = fused.get(pid, 0.0) + 1.0 / (k + rank)
            carrier[pid] = passage
    ranked = sorted(fused.items(), key=lambda kv: -kv[1])[:top_k]
    return [(carrier[pid], score) for pid, score in ranked]


if __name__ == "__main__":
    import argparse
    import time

    parser = argparse.ArgumentParser()
    parser.add_argument("--pack", required=True)
    args = parser.parse_args()

    t0 = time.time()
    records = load_corpus(args.pack)
    splits = load_splits(args.pack)
    words = sum(len(r["text"].split()) for r in records)
    passages = build_passages(records)
    t_chunk = time.time() - t0

    print(f"records   {len(records)}")
    print(f"words     {words:,}")
    print(f"passages  {len(passages):,}   ({t_chunk:.1f}s to chunk)")
    print(f"types     {Counter(r['document_type'] for r in records)}")
    print(f"splits    {Counter(v['split'] for v in splits.values())}")
    print(f"families  {len({v['case_family_id'] for v in splits.values()})}")

    covered = {p["document_id"] for p in passages}
    print(f"coverage  {len(covered)}/{len(records)} records represented in the index")

    bad = [p for p in passages
           if records[0]["document_id"] == p["document_id"]
           and records[0]["text"][p["offset_start"]:p["offset_end"]] != p["text"]]
    print(f"offset check on first record: {'FAIL' if bad else 'all passages exact'}")

    t0 = time.time()
    index = BM25Index(passages)
    print(f"\nbm25 built in {time.time() - t0:.1f}s, vocab {len(index.idf):,}")
