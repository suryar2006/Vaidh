"""Task 3 Part 2: build the checked question-passage relevance dataset.

Run:  streamlit run label_pairs.py -- --pack Applied_AI_Student_Pack

Needs no torch -- BM25 only -- so it works regardless of the DLL problem.

Safety rules enforced in code, not by hand (handwritten answer 5 cites
assert_training_safe):
  * only train-split records are offered as candidates
  * the 10 documents referenced by the public evaluation queries are excluded
    outright, so no public reference passage can enter training
  * every saved row records document_id and exact offsets, so any label can be
    reopened against its source
"""

import argparse
import json
import os
import sys
from collections import defaultdict

import streamlit as st

from corpus import BM25Index, build_passages, load_corpus, load_splits

LABEL_PATH = os.path.join("labels", "relevance_pairs.jsonl")
CANDIDATES_PER_QUESTION = 8

# Draft questions grounded in actual train-split passages. Edit them freely in
# the UI -- they are starting points, and the assignment expects you to read the
# source before accepting any of them.
SEED_QUESTIONS = [
    ("QT01", "Can earnest money be forfeited when the party in breach caused no actual loss?"),
    ("QT02", "Is a stipulated sum recoverable under Section 74 without proof of loss?"),
    ("QT03", "Can a company be punished as a 'person' under Section 56 of the FERA?"),
    ("QT04", "Who must the parties to a dispute be for an arbitration clause in a licence to apply?"),
    ("QT05", "Does an arbitration clause survive where the existence of the contract itself is disputed?"),
    ("QT06", "Can the rights under a contract be assigned without the other party's consent?"),
    ("QT07", "When may a counter-claim in a written statement be treated as a plaint in a cross-suit?"),
    ("QT08", "Can a pleading be amended after the limitation period has expired?"),
    ("QT09", "Does accepting a final payment bar a party from pursuing a further claim?"),
    ("QT10", "What must a claimant prove to recover compensation for breach of contract?"),
    ("QT11", "Is a penalty clause enforceable as written, or capped at reasonable compensation?"),
    ("QT12", "Does a statutory authority forfeiting a deposit have to show the loss it suffered?"),
]


def banned_document_ids(pack_root):
    """Documents cited by the ten public evaluation queries. Keeping these out of
    training is what stops Task 3 from being evaluated on text it trained on."""
    path = os.path.join(pack_root, "data/evaluation/retrieval_reference_passages.jsonl")
    banned = set()
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            row = json.loads(line)
            for passage in row["relevant_passages"]:
                banned.add(passage["document_id"])
    return banned


def assert_training_safe(rows, splits, banned):
    """Raise if any saved row would contaminate training or evaluation."""
    problems = []
    for row in rows:
        doc = row["document_id"]
        if doc in banned:
            problems.append(f"{row['question_id']}: {doc} is a public reference document")
        info = splits.get(doc)
        if info is None:
            problems.append(f"{row['question_id']}: {doc} is not in splits.jsonl")
        elif info["split"] != "train":
            problems.append(f"{row['question_id']}: {doc} is split={info['split']}, not train")
    if problems:
        raise ValueError("unsafe training rows:\n  " + "\n  ".join(problems))
    return True


@st.cache_resource(show_spinner="Indexing train split…")
def load_index(pack_root):
    records = load_corpus(pack_root)
    splits = load_splits(pack_root)
    banned = banned_document_ids(pack_root)
    train = [r for r in records
             if splits.get(r["document_id"], {}).get("split") == "train"
             and r["document_id"] not in banned]
    passages = build_passages(train)
    return splits, banned, passages, BM25Index(passages)


def read_rows():
    if not os.path.exists(LABEL_PATH):
        return []
    with open(LABEL_PATH, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def write_rows(rows):
    os.makedirs("labels", exist_ok=True)
    with open(LABEL_PATH, "w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def requirements(rows, validation_families):
    questions = {r["question_id"] for r in rows}
    families = {r["case_family_id"] for r in rows}
    by_question = defaultdict(set)
    for row in rows:
        by_question[row["question_id"]].add(row["label"])
    balanced = {q for q, labels in by_question.items() if labels == {0, 1}}

    val_rows = [r for r in rows if r["case_family_id"] in validation_families]
    val_questions = {r["question_id"] for r in val_rows}
    val_by_question = defaultdict(set)
    for row in val_rows:
        val_by_question[row["question_id"]].add(row["label"])
    val_balanced = {q for q, labels in val_by_question.items() if labels == {0, 1}}

    return [
        ("at least 60 rows", len(rows), 60),
        ("at least 10 distinct questions", len(questions), 10),
        ("at least 5 case families", len(families), 5),
        ("questions with both a 1 and a 0", len(balanced), 10),
        ("validation families held out", len(validation_families), 2),
        ("validation questions, both labels", len(val_balanced), 3),
    ]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pack", default="Applied_AI_Student_Pack")
    args, _ = parser.parse_known_args(sys.argv[1:])

    st.set_page_config(page_title="Vaidh · relevance labelling", layout="wide")
    st.title("Task 3 · checked relevance pairs")

    splits, banned, passages, index = load_index(args.pack)
    rows = read_rows()

    families_present = sorted({r["case_family_id"] for r in rows})
    with st.sidebar:
        st.subheader("Progress")
        validation_families = st.multiselect(
            "Validation families (hold out whole families)",
            options=families_present,
            default=st.session_state.get("val_fams", []),
            help="Pick 2 once you have labelled a few questions. Every row from "
                 "these families is held out of training.",
        )
        st.session_state["val_fams"] = validation_families

        for name, have, need in requirements(rows, set(validation_families)):
            ok = have >= need
            st.write(f"{'✅' if ok else '⬜'} {name} — **{have}/{need}**")

        st.caption(f"{len(passages):,} train passages indexed · "
                   f"{len(banned)} public reference documents excluded")
        if rows:
            st.download_button("Download relevance_pairs.jsonl",
                               "\n".join(json.dumps(r, ensure_ascii=False) for r in rows),
                               file_name="relevance_pairs.jsonl")

    labelled_qids = {r["question_id"] for r in rows}
    options = [f"{qid} · {text[:70]}{' ✓' if qid in labelled_qids else ''}"
               for qid, text in SEED_QUESTIONS]
    choice = st.selectbox("Question", options)
    qid = choice.split(" · ")[0]
    default_text = dict(SEED_QUESTIONS)[qid]

    question = st.text_input("Edit the question if the draft does not fit the source",
                             value=default_text, key=f"q_{qid}")

    st.caption("Label each candidate. A hard negative shares words or topic but "
               "answers a different issue — label it 0 and say why.")

    results = index.search(question, top_k=CANDIDATES_PER_QUESTION)
    if not results:
        st.warning("No candidates. Try different wording.")
        return

    existing = {(r["question_id"], r["passage_id"]): r for r in rows}
    decisions = []

    for n, (passage, score) in enumerate(results, start=1):
        prior = existing.get((qid, passage["passage_id"]))
        with st.container(border=True):
            head, body = st.columns([1, 3])
            with head:
                st.markdown(f"**{n}** · bm25 `{score:.1f}`")
                st.caption(passage["title"][:60])
                st.caption(f"`{passage['document_id']}`")
                st.caption(f"family `{passage['case_family_id'][:18]}`")
                st.caption(f"chars {passage['offset_start']}–{passage['offset_end']}")
            with body:
                st.text_area("passage", passage["text"][:1400], height=150,
                             key=f"t_{qid}_{n}", disabled=True,
                             label_visibility="collapsed")
                pick = st.radio(
                    "label", ["skip", "relevant (1)", "irrelevant (0)"],
                    index={None: 0, 1: 1, 0: 2}[prior["label"] if prior else None],
                    key=f"l_{qid}_{n}", horizontal=True, label_visibility="collapsed")
                reason = st.text_input(
                    "reason", value=prior["reason"] if prior else "",
                    key=f"r_{qid}_{n}", label_visibility="collapsed",
                    placeholder="Why? e.g. shares 'Section 56' but discusses FERA, not frustration")
            decisions.append((passage, pick, reason))

    if st.button("Save this question's labels", type="primary"):
        kept = [r for r in rows if r["question_id"] != qid]
        added = 0
        missing_reason = 0
        for passage, pick, reason in decisions:
            if pick == "skip":
                continue
            if not reason.strip():
                missing_reason += 1
                continue
            kept.append({
                "question_id": qid,
                "question": question,
                "passage_id": passage["passage_id"],
                "document_id": passage["document_id"],
                "case_family_id": passage["case_family_id"],
                "document_title": passage["title"],
                "offset_start": passage["offset_start"],
                "offset_end": passage["offset_end"],
                "passage": passage["text"],
                "label": 1 if pick.startswith("relevant") else 0,
                "reason": reason.strip(),
            })
            added += 1

        try:
            assert_training_safe(kept, splits, banned)
        except ValueError as exc:
            st.error(str(exc))
            return

        write_rows(kept)
        if missing_reason:
            st.warning(f"{missing_reason} skipped — every label needs a reason.")
        st.success(f"Saved {added} rows for {qid}. Total {len(kept)}.")
        st.rerun()


if __name__ == "__main__":
    main()
