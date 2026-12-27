"""Task 2 Part 2: a small knowledge graph over public corpus records, and a
graph-off / graph-on comparison on three of the supplied cases.

Scope, per the assignment: one graph over 10-15 public records reused for three
cases including Q09. Full-library search still uses all 244 records.

Plain dicts rather than NetworkX. The graph has tens of nodes, so a dependency
would buy nothing -- and on this machine every added native library is a
candidate for the Application Control block that already stopped torch and
scikit-learn.

Two link types, both requiring an exact supporting passage:

  judgment --cites_section--> section --defined_in--> statutory extract
  judgment --cites_case-----> judgment

A `cites` link records only that a source was mentioned. It does not record
that the court agreed with it, or that the law is unchanged.

Disambiguation: "Section 56" means different things in the Contract Act and in
FERA, and the corpus contains both. A section link is only created when an Act
name appears within ACT_WINDOW characters of the mention. Mentions without a
nearby Act are recorded as ambiguous and excluded from the graph.

Filters are applied to graph-retrieved passages exactly as to ordinary results.
A link may not be used to return a passage the query's own court, date or type
filter would have excluded.
"""

import argparse
import json
import os
import re

from corpus import BM25Index, build_passages, load_corpus, reciprocal_rank_fusion
from evaluate import (build_filter, load_queries, load_references, mrr_at_k,
                      recall_at_k)

POOL = 20
ACT_WINDOW = 220

ACTS = {
    "contract": re.compile(r"Contract Act", re.I),
    "arbitration": re.compile(r"Arbitration(?: and Conciliation)? Act", re.I),
    "limitation": re.compile(r"Limitation Act", re.I),
}
ACT_DOCUMENTS = {
    "contract": "statute-contract-extract",
    "arbitration": "statute-arbitration-extract",
    "limitation": "statute-limitation-extract",
}
SECTION_MENTION = re.compile(r"\bSections?\s+(\d+[A-Z]?)\b")
SECTION_HEADING = re.compile(r"(?m)^\s*(\d+[A-Z]?)\.\s*[A-Z][^\n]{10,}")


def sentence_around(text, position, span=260):
    lo = max(0, position - span)
    hi = min(len(text), position + span)
    return lo, hi, text[lo:hi].replace("\n", " ").strip()


def short_case_name(title):
    """A conservative key for citation matching: the first party's distinctive
    name. Over-matching would merge two different cases into one node, which is
    worse than missing a link."""
    cleaned = re.sub(r"^(M/S\.?|M/s\.?|Smt\.?|Shri|State of)\s+", "", title).strip()
    head = re.split(r"\s+(?:vs?\.?|versus)\s+", cleaned, flags=re.I)[0]
    words = [w for w in re.findall(r"[A-Za-z]+", head) if len(w) > 3]
    return " ".join(words[:2]) if len(words) >= 2 else (words[0] if words else "")


class LegalGraph:
    def __init__(self):
        self.nodes = {}
        self.edges = []
        self.ambiguous = []

    def add_node(self, node_id, kind, **attributes):
        self.nodes.setdefault(node_id, {"id": node_id, "kind": kind, **attributes})

    def add_edge(self, source, relation, target, evidence):
        self.edges.append({"source": source, "relation": relation,
                           "target": target, "evidence": evidence})

    def out_edges(self, node_id, relation=None):
        return [e for e in self.edges
                if e["source"] == node_id and (relation is None or e["relation"] == relation)]


def build_graph(records, selected_ids):
    """records: {document_id: record}. selected_ids: the 10-15 graph records."""
    graph = LegalGraph()
    selected = {d: records[d] for d in selected_ids}

    for document_id, record in selected.items():
        graph.add_node(f"doc:{document_id}", "document",
                       document_type=record["document_type"],
                       title=record["title"], court=record.get("court"),
                       decision_date=record.get("decision_date"))

    # section -> statutory extract, from the extract's own section headings
    for act, extract_id in ACT_DOCUMENTS.items():
        if extract_id not in selected:
            continue
        text = records[extract_id]["text"]
        for match in SECTION_HEADING.finditer(text):
            number = match.group(1)
            node = f"section:{act}:{number}"
            graph.add_node(node, "section", act=act, number=number)
            lo, hi = match.start(), min(len(text), match.end())
            graph.add_edge(node, "defined_in", f"doc:{extract_id}", {
                "document_id": extract_id, "offset_start": lo, "offset_end": hi,
                "exact_text": text[lo:hi].replace("\n", " ").strip(),
            })

    defined = {e["source"] for e in graph.edges if e["relation"] == "defined_in"}

    # judgment -> section, only where an Act is named nearby
    for document_id, record in selected.items():
        if record["document_type"] != "judgment":
            continue
        text = record["text"]
        seen = set()
        for match in SECTION_MENTION.finditer(text):
            number = match.group(1)
            lo, hi, quote = sentence_around(text, match.start(), ACT_WINDOW // 2)
            window = text[max(0, match.start() - ACT_WINDOW):
                          match.start() + ACT_WINDOW]
            acts = [act for act, pattern in ACTS.items() if pattern.search(window)]
            if len(acts) != 1:
                graph.ambiguous.append({
                    "document_id": document_id, "section": number,
                    "offset_start": match.start(),
                    "reason": ("no Act named within the window"
                               if not acts else f"several Acts named: {acts}"),
                    "exact_text": quote,
                })
                continue
            node = f"section:{acts[0]}:{number}"
            if node not in defined:
                continue
            key = (document_id, node)
            if key in seen:
                continue
            seen.add(key)
            graph.add_edge(f"doc:{document_id}", "cites_section", node, {
                "document_id": document_id, "offset_start": lo, "offset_end": hi,
                "exact_text": quote,
            })

    # judgment -> judgment, by distinctive party name
    names = {d: short_case_name(r["title"]) for d, r in selected.items()
             if r["document_type"] == "judgment"}
    for source_id, record in selected.items():
        if record["document_type"] != "judgment":
            continue
        text = record["text"]
        for target_id, name in names.items():
            if target_id == source_id or len(name) < 6:
                continue
            match = re.search(re.escape(name), text)
            if not match:
                continue
            lo, hi, quote = sentence_around(text, match.start())
            graph.add_edge(f"doc:{source_id}", "cites_case", f"doc:{target_id}", {
                "document_id": source_id, "offset_start": lo, "offset_end": hi,
                "exact_text": quote,
            })
    return graph


def graph_expand(graph, base_results, passages_by_document, allowed_ids, limit=2):
    """Insert graph-reached passages directly after the passage that reached
    them, so they can actually affect the top five. Additions are subject to the
    same metadata filter as ordinary results."""
    expanded = []
    added = []
    seen = {p["passage_id"] for p, _ in base_results}

    for passage, score in base_results:
        expanded.append((passage, score))
        node = f"doc:{passage['document_id']}"

        reached = []
        for edge in graph.out_edges(node, "cites_section"):
            for onward in graph.out_edges(edge["target"], "defined_in"):
                reached.append((onward["target"], edge, onward))
        for edge in graph.out_edges(node, "cites_case"):
            reached.append((edge["target"], edge, None))

        count = 0
        for target_node, edge, onward in reached:
            if count >= limit:
                break
            target_id = target_node.split("doc:")[1]
            for candidate in passages_by_document.get(target_id, []):
                if candidate["passage_id"] in seen:
                    continue
                if allowed_ids is not None and candidate["index"] not in allowed_ids:
                    continue
                seen.add(candidate["passage_id"])
                expanded.append((candidate, 0.0))
                added.append({
                    "query_trigger_document": passage["document_id"],
                    "relation": edge["relation"],
                    "target_document": target_id,
                    "passage_id": candidate["passage_id"],
                    "link_evidence": edge["evidence"],
                    "definition_evidence": onward["evidence"] if onward else None,
                })
                count += 1
                break
    return expanded, added


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pack", required=True)
    parser.add_argument("--bundle", default="onnx_bundle")
    parser.add_argument("--out", default=".")
    parser.add_argument("--cases", nargs="+", default=["Q09", "Q02", "Q06"])
    parser.add_argument("--no-dense", action="store_true")
    args = parser.parse_args()

    for sub in ("reports", "artifacts"):
        os.makedirs(os.path.join(args.out, sub), exist_ok=True)

    records_list = load_corpus(args.pack)
    records = {r["document_id"]: r for r in records_list}
    passages = build_passages(records_list)
    for index, passage in enumerate(passages):
        passage["index"] = index
    by_document = {}
    for passage in passages:
        by_document.setdefault(passage["document_id"], []).append(passage)

    queries = {q["query_id"]: q for q in load_queries(args.pack)}
    references = load_references(args.pack)
    sparse = BM25Index(passages)

    dense = None
    if not args.no_dense:
        try:
            from dense_onnx import DensePassageIndex, OnnxEmbedder
            embedder = OnnxEmbedder(os.path.join(args.bundle, "embedder"))
            dense = DensePassageIndex(passages,
                                      os.path.join(args.bundle, "dense.npy"),
                                      embedder)
        except Exception as exc:
            print(f"dense unavailable, using sparse only: {exc}")

    # --- choose the graph's records: the three cases' reference documents,
    # every statutory extract, and the top retrieved documents for each case.
    selected = set()
    for query_id in args.cases:
        selected.update(r["document_id"] for r in references.get(query_id, []))
    selected.update(d for d, r in records.items()
                    if r["document_type"] == "statutory_extract")
    for query_id in args.cases:
        text = queries[query_id].get("question", "")
        for passage, _ in sparse.search(text, top_k=60):
            if len(selected) >= 14:
                break
            selected.add(passage["document_id"])
    selected = sorted(selected)[:14]

    graph = build_graph(records, selected)
    print(f"graph records: {len(selected)}")
    print(f"nodes {len(graph.nodes)} · edges {len(graph.edges)} · "
          f"ambiguous mentions excluded {len(graph.ambiguous)}")
    for relation in ("cites_section", "defined_in", "cites_case"):
        n = sum(1 for e in graph.edges if e["relation"] == relation)
        print(f"  {relation}: {n}")

    # --- one examined path
    path = None
    for edge in graph.edges:
        if edge["relation"] != "cites_section":
            continue
        onward = graph.out_edges(edge["target"], "defined_in")
        if onward:
            path = (edge, onward[0])
            break
    if path:
        edge, onward = path
        print("\n=== examined path ===")
        print(f"  {edge['source']} --cites_section--> {edge['target']} "
              f"--defined_in--> {onward['target']}")
        print(f"  link support   : …{edge['evidence']['exact_text'][:190]}…")
        print(f"  section heading: {onward['evidence']['exact_text'][:140]}")

    # --- graph off vs on
    rows = []
    print("\n=== graph off vs on ===")
    print(f"{'case':<7}{'R@5 off':>9}{'R@5 on':>9}{'MRR off':>10}{'MRR on':>9}"
          f"{'added':>8}")
    for query_id in args.cases:
        query = queries[query_id]
        text = query.get("question", "")
        allowed, _notes = build_filter(query, passages)

        hits = sparse.search(text, top_k=POOL, allowed=allowed)
        if dense is not None:
            dense_hits = dense.search(text, top_k=POOL, allowed=allowed)
            hits = reciprocal_rank_fusion([hits, dense_hits], top_k=POOL)

        expanded, added = graph_expand(graph, hits, by_document, allowed)
        refs = references.get(query_id, [])
        row = {
            "query_id": query_id,
            "method": "hybrid" if dense is not None else "sparse",
            "filters": {"court": query.get("court"),
                        "document_type": query.get("document_type"),
                        "decision_date_to": query.get("decision_date_to")},
            "graph_off": {"recall_at_5": round(recall_at_k(hits, refs), 4),
                          "mrr_at_5": round(mrr_at_k(hits, refs), 4)},
            "graph_on": {"recall_at_5": round(recall_at_k(expanded, refs), 4),
                         "mrr_at_5": round(mrr_at_k(expanded, refs), 4)},
            "passages_added": added,
        }
        rows.append(row)
        print(f"{query_id:<7}{row['graph_off']['recall_at_5']:>9.2f}"
              f"{row['graph_on']['recall_at_5']:>9.2f}"
              f"{row['graph_off']['mrr_at_5']:>10.2f}"
              f"{row['graph_on']['mrr_at_5']:>9.2f}{len(added):>8}")

    mean = lambda key, side: sum(r[side][key] for r in rows) / len(rows)
    print(f"{'mean':<7}{mean('recall_at_5','graph_off'):>9.2f}"
          f"{mean('recall_at_5','graph_on'):>9.2f}"
          f"{mean('mrr_at_5','graph_off'):>10.2f}"
          f"{mean('mrr_at_5','graph_on'):>9.2f}")

    report = {
        "graph_records": selected,
        "node_count": len(graph.nodes),
        "edge_count": len(graph.edges),
        "edges": graph.edges,
        "ambiguous_mentions_excluded": graph.ambiguous[:40],
        "examined_path": ({"link": path[0], "definition": path[1]} if path else None),
        "cases": rows,
        "means": {
            "recall_at_5_graph_off": round(mean("recall_at_5", "graph_off"), 4),
            "recall_at_5_graph_on": round(mean("recall_at_5", "graph_on"), 4),
            "mrr_at_5_graph_off": round(mean("mrr_at_5", "graph_off"), 4),
            "mrr_at_5_graph_on": round(mean("mrr_at_5", "graph_on"), 4),
        },
    }
    path_out = os.path.join(args.out, "reports", "graphrag_eval.json")
    with open(path_out, "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2, ensure_ascii=False)
    with open(os.path.join(args.out, "artifacts", "legal_graph.json"), "w",
              encoding="utf-8") as fh:
        json.dump({"nodes": list(graph.nodes.values()), "edges": graph.edges},
                  fh, indent=2, ensure_ascii=False)
    print(f"\nwrote {path_out} and artifacts/legal_graph.json")


if __name__ == "__main__":
    main()
