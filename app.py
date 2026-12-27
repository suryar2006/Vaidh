"""Vaidh -- a local research and review assistant for a small legal team.

    streamlit run app.py -- --pack Applied_AI_Student_Pack --bundle onnx_bundle

One app, five panels, one active client at a time. Every result carries the
document it came from and the character offsets inside it, and every panel can
open that source. Nothing is fetched from the network at runtime.

Degrades rather than crashes: without the ONNX bundle it runs sparse-only,
without a trained reranker it hides that option, without the meeting model it
says so in the panel that needs it.
"""

import argparse
import json
import os
import sys
import time

import numpy as np
import streamlit as st

from corpus import BM25Index, build_passages, load_corpus, reciprocal_rank_fusion
from matters import (MatterRegistry, compare_documents, revision_check,
                     run_claim_checks)

POOL = 20
MINUTES_ROLES = ["DECISION", "ACTION_ITEM", "DEADLINE", "RISK", "OPEN_QUESTION"]


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pack", default="Applied_AI_Student_Pack")
    parser.add_argument("--bundle", default="onnx_bundle")
    args, _ = parser.parse_known_args(sys.argv[1:])
    return args


@st.cache_resource(show_spinner="Loading corpus and indexes…")
def load_everything(pack, bundle):
    records = load_corpus(pack)
    passages = build_passages(records)
    state = {
        "records": records,
        "passages": passages,
        "by_id": {p["passage_id"]: p for p in passages},
        "sparse": BM25Index(passages),
        "row_of": {p["passage_id"]: i for i, p in enumerate(passages)},
        "registry": MatterRegistry(pack),
        "dense": None,
        "classifier": None,
        "rerankers": {},
        "notes": [],
    }

    try:
        from dense_onnx import DensePassageIndex, OnnxEmbedder
        embedder = OnnxEmbedder(os.path.join(bundle, "embedder"))
        state["embedder"] = embedder
        state["dense"] = DensePassageIndex(
            passages, os.path.join(bundle, "dense.npy"), embedder)
    except Exception as exc:
        state["notes"].append(f"Dense retrieval unavailable: {exc}")

    try:
        from dense_onnx import OnnxClassifier
        from meeting_data import load_label_names
        state["classifier"] = OnnxClassifier(
            os.path.join(bundle, "meeting_model"), load_label_names(pack))
    except Exception as exc:
        state["notes"].append(f"Meeting classifier unavailable: {exc}")

    for name in ("hard_negatives", "easy_negatives"):
        path = os.path.join("artifacts", f"reranker_{name}.npz")
        if os.path.exists(path):
            blob = np.load(path)
            state["rerankers"][name] = (blob["coef"][0], float(blob["intercept"][0]))
    return state


def cached_query_vector(state, text):
    """Task 5 optimisation: queries repeat (a lawyer refines wording slowly),
    and embedding one costs ~25 ms. Cache by exact text."""
    cache = st.session_state.setdefault("query_vectors", {})
    if text in cache:
        return cache[text], True
    vector = state["embedder"].encode(text, is_query=True)[0]
    cache[text] = vector
    return vector, False


def retrieve(state, question, method, scope_filter, broken):
    """Returns (results, pool, trace). trace records what actually happened,
    including any fallback, so the UI can show it rather than hide it."""
    trace = []
    t0 = time.time()
    sparse_hits = state["sparse"].search(question, top_k=POOL, allowed=scope_filter)
    trace.append(f"sparse: {len(sparse_hits)} candidates in {time.time()-t0:.3f}s")

    if method == "sparse" or state["dense"] is None or broken.get("dense"):
        if method != "sparse":
            trace.append("dense index unavailable — fell back to sparse only")
        return sparse_hits[:POOL], sparse_hits, trace

    t0 = time.time()
    vector, hit = cached_query_vector(state, question)
    scores = state["dense"].matrix @ vector
    if scope_filter is not None:
        mask = np.full(len(scores), -1e9, dtype="float32")
        mask[np.fromiter(scope_filter, dtype="int64", count=len(scope_filter))] = 0.0
        scores = scores + mask
    order = np.argsort(-scores)[:POOL]
    dense_hits = [(state["passages"][i], float(scores[i])) for i in order]
    trace.append(f"dense: {len(dense_hits)} candidates in {time.time()-t0:.3f}s"
                 f" ({'cached query vector' if hit else 'embedded query'})")

    if method == "dense":
        return dense_hits, dense_hits, trace

    pool = reciprocal_rank_fusion([sparse_hits, dense_hits], top_k=POOL)
    trace.append(f"hybrid: fused to a pool of {len(pool)}")
    if method == "hybrid":
        return pool, pool, trace

    name = method.replace("rerank:", "")
    if name not in state["rerankers"] or broken.get("reranker"):
        trace.append("reranker unavailable — showing the hybrid order instead")
        return pool, pool, trace

    coef, intercept = state["rerankers"][name]
    # Reuse the precomputed passage vectors rather than re-embedding 20 passages
    # on every query: the row order of dense.npy matches state["passages"].
    rows = state["row_of"]
    passage_vectors = np.vstack([state["dense"].matrix[rows[p["passage_id"]]]
                                 for p, _ in pool])
    scored = (passage_vectors * vector) @ coef + intercept
    order = np.argsort(-scored)
    reranked = [(pool[i][0], float(scored[i])) for i in order]
    trace.append(f"reranked {len(pool)} passages with '{name}'")
    return reranked, pool, trace


def cited_answer(results, limit=3):
    """Extractive: every sentence shown is lifted from a retrieved passage and
    carries that passage's document and offsets. Nothing is generated, so no
    sentence can exist without a citation."""
    from matters import sentences

    out = []
    seen_documents = set()
    for passage, score in results:
        if len(out) >= limit:
            break
        # Prefer one sentence per document: three quotes from the same judgment
        # look like three sources but are one.
        if passage["document_id"] in seen_documents:
            continue
        best = max((s for s in sentences(passage["text"]) if len(s[2]) > 40),
                   key=lambda s: len(s[2]), default=None)
        if best is None:
            continue
        seen_documents.add(passage["document_id"])
        start, end, text = best
        out.append({
            "text": text,
            "document_id": passage["document_id"],
            "title": passage["title"],
            "offset_start": passage["offset_start"] + start,
            "offset_end": passage["offset_start"] + end,
            "score": score,
        })
    return out


def show_results(state, results, heading):
    st.caption(heading)
    for rank, (passage, score) in enumerate(results[:5], start=1):
        with st.expander(
                f"{rank}. {passage['title'][:70]}  ·  {passage['document_id']}"
                f"  ·  chars {passage['offset_start']}–{passage['offset_end']}"
                f"  ·  score {score:.3f}"):
            st.caption(f"{passage.get('court') or 'no court recorded'} · "
                       f"{passage.get('decision_date') or 'no date recorded'} · "
                       f"{passage.get('document_type')}")
            st.text(passage["text"][:2500])
            record = next(r for r in state["records"]
                          if r["document_id"] == passage["document_id"])
            st.caption("Source, with the passage in context:")
            lo = max(0, passage["offset_start"] - 300)
            hi = min(len(record["text"]), passage["offset_end"] + 300)
            st.text(record["text"][lo:hi])


def panel_research(state, scope_filter, broken):
    st.subheader("Research")
    question = st.text_input(
        "Question",
        value="Can a stipulated sum be recovered without proof of loss?")

    options = ["sparse", "dense", "hybrid"]
    options += [f"rerank:{n}" for n in state["rerankers"]]
    method = st.selectbox("Retrieval method", options,
                          index=min(3, len(options) - 1))

    if not question.strip():
        return
    results, pool, trace = retrieve(state, question, method, scope_filter, broken)
    for line in trace:
        st.caption(line)

    st.markdown("**Answer, with every sentence cited**")
    answer = cited_answer(results)
    if not answer:
        st.info("Nothing retrieved for that question.")
    for item in answer:
        st.markdown(f"> {item['text']}")
        st.caption(f"— {item['title'][:60]} · `{item['document_id']}` · "
                   f"chars {item['offset_start']}–{item['offset_end']}")
    show_results(state, results, f"Top passages ({method})")


def panel_matter(state, matter_id):
    st.subheader("Matter review")
    registry = state["registry"]
    documents = registry.by_matter[matter_id]
    st.caption(f"{len(documents)} documents registered for {matter_id}")

    if matter_id != "matter-a":
        st.info("The supplied comparison and claim checks are defined for "
                "matter-a. Switch the active client to run them.")
        return

    petition = registry.get("matter-a-petition", "v1", matter_id)
    version = st.radio("Response version", registry.versions("matter-a-response"),
                       horizontal=True)
    response = registry.get("matter-a-response", version, matter_id)
    latest = registry.latest("matter-a-response")
    if version != latest:
        st.warning(f"Version {version} is superseded by {latest}. "
                   "Citations to it still resolve to it.")

    st.markdown("**Petition vs response**")
    for row in compare_documents(petition, response):
        left, right = row["left"] or {}, row["right"] or {}
        left_value = left.get("value")
        label = (f"missing — {left.get('status', 'not stated')}"
                 if left_value is None else str(left_value))
        cols = st.columns([1, 1.4, 1.4, 1.4])
        cols[0].markdown(f"**{row['field']}**")
        cols[1].write(label)
        cols[2].write(str(right.get("value")))
        cols[3].caption(row["comparison"])
        for side, field in (("petition", left), ("response", right)):
            evidence = field.get("evidence")
            if evidence:
                with st.expander(f"{row['field']} · {side} source"):
                    st.caption(f"{evidence['document_id']} {evidence['version_id']} "
                               f"chars {evidence['offset_start']}–"
                               f"{evidence['offset_end']}")
                    st.text(evidence["exact_text"])

    revision = revision_check(registry, "matter-a-response", matter_id)
    if revision:
        st.markdown("**Revision check**")
        st.write(revision["changes"])
        st.caption(revision["old_reference_handling"])


def panel_claims(state, pack, matter_id):
    st.subheader("Claim checking")
    rows, accuracy = run_claim_checks(pack, state["registry"], matter_id)
    correct = sum(r["correct"] for r in rows)
    st.metric("Agreement with the supplied statuses", f"{correct}/{len(rows)}",
              f"{accuracy:.0%}")
    for row in rows:
        icon = {"supported": "✅", "unsupported": "⛔"}.get(row["verdict"], "❓")
        with st.expander(f"{icon} {row['claim_id']} · {row['verdict']} · "
                         f"{row['claim'][:70]}"):
            st.write(row["reason"])
            st.caption(f"rule: `{row['rule']}` · supplied status: "
                       f"`{row['reference_status']}`")


def panel_meeting(state, pack, matter_id):
    st.subheader("Meeting minutes")
    if state["classifier"] is None:
        st.warning("The meeting model is not loaded. Export it to "
                   "onnx_bundle/meeting_model first.")
        return
    if matter_id != "matter-a":
        st.info("The supplied meeting belongs to matter-a.")
        return

    path = os.path.join(pack, "data/meetings/client_a_meeting.txt")
    if not os.path.exists(path):
        st.error(f"Transcript not found at {path}")
        return
    with open(path, encoding="utf-8") as fh:
        transcript = fh.read()

    from meeting_data import CONTEXT_WINDOW, build_examples, load_label_names
    labels = load_label_names(pack)
    examples = [e for e in build_examples(pack, "public_eval", labels)
                if "client_a" in e["source_file"]]
    pairs = [(e["text_a"], e["text_b"]) for e in examples]
    with st.spinner(f"Classifying {len(pairs)} spans…"):
        predicted, confidence = state["classifier"].predict(pairs)

    st.caption(f"{len(examples)} spans · {CONTEXT_WINDOW}-character context window")
    for role in MINUTES_ROLES:
        chosen = [(e, c) for e, p, c in zip(examples, predicted, confidence)
                  if p == role]
        if not chosen:
            continue
        st.markdown(f"**{role.replace('_', ' ').title()}**")
        for example, score in chosen:
            st.markdown(f"- {example['span_text']}")
            st.caption(f"{example['speaker']} · chars {example['offset_start']}–"
                       f"{example['offset_end']} · confidence {score:.2f}")

    with st.expander("Full transcript"):
        st.text(transcript[:6000])


def _load_report(name):
    path = os.path.join("reports", name)
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def panel_training(state):
    """Task 3 and 4.2 require the UI to show the metric table and which
    configuration validation selected -- not just the reranked order."""
    st.subheader("Training evidence")

    report = _load_report("reranker_eval.json")
    if report is None:
        st.warning("Run train_reranker.py to produce reports/reranker_eval.json")
    else:
        st.markdown("**Reranker — both configurations on the frozen hybrid pool**")
        rows = []
        for name, summary in report["public_eval"].items():
            rows.append({
                "configuration": name,
                "Recall@5": summary["mean_recall_at_5"],
                "MRR@5": summary["mean_mrr_at_5"],
                "selected C": str(report["selected"].get(name, {}).get("C", "—")),
                "validation MRR@5":
                    str(report["selected"].get(name, {}).get("val_mrr_at_5", "—")),
            })
        st.dataframe(rows, hide_index=True, width="stretch")

        best = max(report["selected"].items(), key=lambda kv: kv[1]["val_mrr_at_5"])
        st.caption(
            f"Selected on {report['selection_metric']}: **{best[0]}** "
            f"(validation MRR@5 {best[1]['val_mrr_at_5']}). Public scores never "
            f"influenced selection. Both configurations scored the identical "
            f"{report['pool_size']}-passage pool."
        )
        st.caption(
            f"Validation families held out: {', '.join(report['validation_families'])} "
            f"→ questions {', '.join(report['validation_questions'])}"
        )

        with st.expander("Per-query orders"):
            for name, summary in report["public_eval"].items():
                st.markdown(f"**{name}**")
                st.dataframe(summary["per_query"], hide_index=True,
                             width="stretch")

    meeting = _load_report("meeting_metrics.json")
    if meeting is not None:
        st.markdown("**Meeting role classifier**")
        cols = st.columns(3)
        cols[0].metric("Baseline macro-F1", meeting["baseline"]["macro_f1"])
        cols[1].metric("Fine-tuned macro-F1", meeting["finetuned"]["macro_f1"],
                       round(meeting["finetuned"]["macro_f1"]
                             - meeting["baseline"]["macro_f1"], 4))
        cols[2].metric("Epoch selected on dev",
                       meeting["selected_epoch_on_dev"])
        per_class = []
        for label in meeting["label_order"]:
            per_class.append({
                "role": label,
                "support": int(meeting["finetuned"]["per_class"][label]["support"]),
                "baseline F1":
                    round(meeting["baseline"]["per_class"][label]["f1-score"], 3),
                "fine-tuned F1":
                    round(meeting["finetuned"]["per_class"][label]["f1-score"], 3),
            })
        st.dataframe(per_class, hide_index=True, width="stretch")

    graph = _load_report("graphrag_eval.json")
    if graph is not None:
        st.markdown("**Graph experiment — off vs on**")
        st.dataframe([{
            "case": row["query_id"],
            "Recall@5 off": row["graph_off"]["recall_at_5"],
            "Recall@5 on": row["graph_on"]["recall_at_5"],
            "MRR@5 off": row["graph_off"]["mrr_at_5"],
            "MRR@5 on": row["graph_on"]["mrr_at_5"],
            "passages added": len(row["passages_added"]),
        } for row in graph["cases"]], hide_index=True, width="stretch")
        st.caption(f"{graph['node_count']} nodes · {graph['edge_count']} edges · "
                   f"{len(graph['ambiguous_mentions_excluded'])} ambiguous "
                   f"mentions excluded (sample shown in the report)")

    labels_path = os.path.join("labels", "relevance_pairs.jsonl")
    if os.path.exists(labels_path):
        with open(labels_path, encoding="utf-8") as fh:
            rows = [json.loads(line) for line in fh if line.strip()]
        st.markdown("**Checked relevance pairs**")
        st.caption(f"{len(rows)} rows · "
                   f"{len({r['question_id'] for r in rows})} questions · "
                   f"{len({r['case_family_id'] for r in rows})} case families · "
                   f"{sum(r['label'] for r in rows)} positive, "
                   f"{sum(1 - r['label'] for r in rows)} negative")
        with st.expander("Browse the pairs"):
            st.dataframe([{
                "question_id": r["question_id"],
                "label": r["label"],
                "document_id": r["document_id"],
                "chars": f"{r['offset_start']}–{r['offset_end']}",
                "reason": r["reason"],
            } for r in rows], hide_index=True, width="stretch")


def panel_reliability(state, scope_filter, broken, matter_id):
    st.subheader("Reliability")

    st.markdown("**Client separation**")
    leak_query = st.text_input("Leak probe", value="A-CEDAR-741")
    results, _pool, _trace = retrieve(state, leak_query, "sparse", scope_filter,
                                      broken)
    registry = state["registry"]
    foreign = []
    for other_id, documents in registry.by_matter.items():
        if other_id == matter_id:
            continue
        for document in documents:
            if leak_query.strip() and leak_query in document.text:
                foreign.append(f"{document.document_id} ({other_id})")
    if foreign:
        st.error(f"'{leak_query}' exists in {foreign} — those documents are "
                 f"outside {matter_id} and are not reachable from here.")
    else:
        st.success(f"'{leak_query}' does not appear in any matter other than "
                   f"{matter_id}.")
    st.caption(f"Corpus hits for the probe: {len(results)} "
               "(the research corpus is public and shared by both matters)")

    st.markdown("**Failure simulation**")
    st.caption("Turn a component off and watch the app degrade rather than lie. "
               "Use the sidebar switches, then re-run a question in Research.")
    st.write({"dense index disabled": bool(broken.get("dense")),
              "reranker disabled": bool(broken.get("reranker"))})

    st.markdown("**Query-vector cache**")
    cache = st.session_state.get("query_vectors", {})
    st.write({"cached queries": len(cache)})
    if state.get("embedder") is not None:
        probe = "proof of loss under section 74"
        st.session_state.setdefault("query_vectors", {}).pop(probe, None)
        t0 = time.time()
        cached_query_vector(state, probe)
        cold = time.time() - t0
        t0 = time.time()
        cached_query_vector(state, probe)
        warm = time.time() - t0
        st.write({"cold embed (s)": round(cold, 4),
                  "cached lookup (s)": round(warm, 6),
                  "speedup": f"{cold / max(warm, 1e-9):.0f}x"})


def main():
    args = parse_args()
    st.set_page_config(page_title="Vaidh", layout="wide")
    st.title("Vaidh")
    st.caption("Local legal research and review. Every result opens its source.")

    state = load_everything(args.pack, args.bundle)

    with st.sidebar:
        st.header("Active client")
        matter_id = st.selectbox("Matter", sorted(state["registry"].by_matter))
        st.caption("Only this matter's documents are reachable. The research "
                   "corpus is public and shared.")
        st.divider()
        st.header("Failure simulation")
        broken = {
            "dense": st.checkbox("Disable dense index"),
            "reranker": st.checkbox("Disable reranker"),
        }
        st.divider()
        st.caption(f"{len(state['records'])} records · "
                   f"{len(state['passages']):,} passages")
        st.caption(f"rerankers loaded: {list(state['rerankers']) or 'none'}")
        for note in state["notes"]:
            st.warning(note)

    scope_filter = None  # the corpus is public; matter scope is enforced in the
                         # registry, which is where the private documents live

    tabs = st.tabs(["Research", "Matter review", "Claim checking",
                    "Meeting minutes", "Training evidence", "Reliability"])
    with tabs[0]:
        panel_research(state, scope_filter, broken)
    with tabs[1]:
        panel_matter(state, matter_id)
    with tabs[2]:
        panel_claims(state, args.pack, matter_id)
    with tabs[3]:
        panel_meeting(state, args.pack, matter_id)
    with tabs[4]:
        panel_training(state)
    with tabs[5]:
        panel_reliability(state, scope_filter, broken, matter_id)


if __name__ == "__main__":
    main()
