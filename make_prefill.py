"""Generate DRAFT labels for review in label_pairs.py.

These are suggestions, not a dataset. The assignment permits them
("AI may suggest examples; read their source context") on the condition that
you read each source passage, correct what is wrong, and disclose the help.
Open every row in the labelling UI before you ship it.

Decisions are keyed by (question_id, document_id, offset_start). If BM25 does
not return a keyed passage for a question, that row is simply skipped and the
candidate is left blank for you to judge -- the prefill degrades to nothing
rather than inventing a label for a passage nobody looked at.
"""

import json
import os

from corpus import BM25Index, build_passages, load_corpus, load_splits
from label_pairs import banned_document_ids

QUESTIONS = {
    "QT01": "Can earnest money be forfeited when the party in breach caused no actual loss?",
    "QT02": "Is a stipulated sum recoverable under Section 74 without proof of loss?",
    "QT03": "Can a company be punished as a 'person' under Section 56 of the FERA?",
    "QT04": "Who must the parties to a dispute be for an arbitration clause in a licence to apply?",
    "QT05": "Does an arbitration clause survive where the existence of the contract itself is disputed?",
    "QT06": "Can the rights under a contract be assigned without the other party's consent?",
    "QT07": "When may a counter-claim in a written statement be treated as a plaint in a cross-suit?",
    "QT08": "Can a pleading be amended after the limitation period has expired?",
    "QT10": "What must a claimant prove to recover compensation for breach of contract?",
    "QT12": "Does a statutory authority forfeiting a deposit have to show the loss it suffered?",
}

K = "sc-a2ed0c333c005b26"   # Kailash Nath v DDA
X = "sc-f779aac6b4d00d4a"   # Khardah v Raymon
G = "sc-8dc1834aef48911f"   # Gujarat Electricity Board
L = "sc-1efc9b85b708eafe"   # Laxmidas Kabarwala
A = "sc-03d72be4fab2889e"   # ANZ Grindlays
M = "sc-3654c4d3fa93d4e0"   # Mumtaz Hussain Ansari
P = "sc-1b274f17b9d58518"   # Palanichamy Chettiar
R = "sc-1834b6bd92570f3f"   # Gotan Lime Stone
O = "sc-dc50696b7d88392f"   # A-One Granites
S = "sc-f28f8bd84b889bdf"   # Anand Swarup
F = "sc-4e616e891a724755"   # Fulchand Munda

DECISIONS = {
    "QT01": [
        (K, 54757, 1, "Holds the forfeiture happened with no loss shown, and that DDA in fact profited on re-auction. Directly answers the question."),
        (K, 14659, 1, "States that as no loss was caused, forfeiture of earnest money would not accord with the agreement or with law."),
        (K, 40804, 1, "Draws the line this question turns on: forfeiting a reasonable earnest sum is not a penalty, but a forfeiture in the nature of a penalty attracts Section 74."),
        (K, 45491, 0, "Hard negative. Same case and same vocabulary, but the Court expressly declines to decide whether the forfeited amount was reasonable."),
        (K, 47032, 0, "Hard negative. Sets out Sections 73 and 74 in general terms; says nothing about forfeiture where no loss was caused."),
        (K, 50166, 0, "Hard negative. Concerns liquidated damages clauses and when they bind, not forfeiture of earnest money absent loss."),
    ],
    "QT02": [
        (K, 34393, 1, "Quotes Section 74 itself, including 'whether or not actual damage or loss is proved', which is the statutory answer."),
        (K, 56286, 1, "Holds loss is a sine qua non, and that where loss can be proved such proof is not dispensed with. Directly on point."),
        (K, 35962, 1, "States compensation under Section 74 is payable only where damage or loss is caused by the breach."),
        (K, 32931, 0, "Hard negative. Recites the Division Bench reasoning under review rather than the Court's own holding on proof of loss."),
        (K, 40804, 0, "Hard negative. Distinguishes earnest money from a penalty; does not address whether loss must be proved."),
        (K, 47032, 0, "Hard negative. Describes the ceiling on compensation, not the proof requirement the question asks about."),
    ],
    "QT03": [
        (A, 61144, 1, "Directly construes 'person' in Section 56 of the FERA and concludes it includes a company."),
        (A, 21104, 1, "States the contention under decision: whether criminal proceedings under Section 56 can be initiated against the appellant company."),
        (A, 59477, 1, "Reasons that on the appellants' construction corporations would escape liability for graver offences, which cannot be the statute's object."),
        (A, 19514, 0, "Hard negative. Concerns a section of the MRTP Act relied on by counsel, which the Court holds does not advance the argument. Not a holding on Section 56."),
        (A, 29144, 0, "Hard negative. Surveys statutes prescribing minimum imprisonment and expressly declines to express an opinion on the issue."),
        (A, 67523, 0, "Hard negative. General principles for construing penal statutes, quoting Balram Kumawat; does not decide whether a company is a 'person' here."),
        (A, 53063, 0, "Hard negative. Administrative paragraph about posting the remaining appeals for hearing. Matches on case vocabulary alone."),
    ],
    "QT04": [
        (G, 25741, 1, "Holds that on the plain construction of the clause the dispute must be between the two parties to the licence."),
        (G, 24110, 1, "Holds the parties to the licence remain the State Government and the Electricity Company despite the Sixth Schedule."),
        (G, 27311, 1, "Holds that a body which is not a party to the licence cannot use its arbitration clause."),
        (X, 11239, 0, "Hard negative. Also about when an arbitration clause is unenforceable, but the issue is denial that the contract was made, not who the parties to a licence are."),
        (X, 15892, 0, "Hard negative. States the general scope of an arbitration agreement; does not address parties to a statutory licence."),
        (X, 9716, 0, "Hard negative. Concerns the breadth of the words in clause 14, a different question from party identity."),
    ],
    "QT05": [
        (X, 14393, 1, "Addresses precisely this: whether parties may submit to arbitration the question whether the contract ever bound them."),
        (X, 15892, 1, "States the rule that where the dispute is whether the contract was entered into at all, or was void ab initio, the clause does not apply."),
        (X, 11239, 1, "Viscount Simon's formulation that a party denying it ever made the contract thereby denies it joined in the submission."),
        (X, 12855, 1, "Holds a claim to set aside a contract for fraud, duress or essential error cannot be referred under the clause in that same contract."),
        (X, 9716, 0, "Hard negative. About the amplitude of the clause's wording, not survival of the clause when existence is denied."),
        (X, 8138, 0, "Hard negative. Lists the questions for decision, including the non-transferable specific delivery point — a different issue in the same case."),
        (X, 17486, 0, "Hard negative. Traces the scope and legislative history of Section 33 rather than deciding whether the clause survives."),
        (X, 33355, 0, "Hard negative. Concerns the parties' membership status and clause 14, not whether the contract was made at all."),
    ],
    "QT06": [
        (X, 34857, 1, "Distinguishes an unassignable claim for damages from an assignable benefit under the agreement. Directly on point."),
        (X, 36354, 1, "States that substituted performance by a third person is unobjectionable where the duties are not personal."),
        (X, 44098, 1, "Holds that where the parties' agreement was that the contract not be transferred, effect is given to that."),
        (R, 35666, 0, "Hard negative. 'Transfer without consent is void' — but of statutory mining rights requiring a regulator's consent, not assignment of contractual rights."),
        (K, 19324, 0, "Hard negative. Shares 'consensus' and 'unilateral act', but concerns waiver of time as the essence of a contract."),
        (K, 9843, 0, "Hard negative. 'Consent' here is administrative approval for Nazul land, an entirely different sense."),
    ],
    "QT07": [
        (L, 23356, 1, "States the Court sees no bar to treating a counter-claim as a plaint in a cross-suit, and why non-conformity with plaint requirements is not decisive."),
        (L, 58000, 1, "Holds the cross-suit plaint is deemed filed when the written statement containing the counter-claim was filed."),
        (L, 21780, 1, "Contrary authority, where such an order was set aside. Opposing evidence is still relevant — the assignment says so explicitly."),
        (L, 14064, 0, "Hard negative. Procedural history reciting that the application was made; states no rule about when it may be granted."),
        (L, 0, 0, "Hard negative. Case header and catchwords. Matches on vocabulary because the headnote lists the topic."),
        (L, 1681, 0, "Hard negative. Narrates what the courts below did, not the principle."),
    ],
    "QT08": [
        (L, 29381, 1, "Addresses the correct date for computing limitation where a counter-claim is converted."),
        (L, 3198, 1, "Holds the crucial date is when the written statement was filed, not when conversion was ordered — which is what decides the limitation point."),
        (L, 30876, 0, "Hard negative. Same case, but about valuation and court fee rather than limitation."),
        (O, 1575, 0, "Hard negative. 'Expired' refers to a mining lease term, not a limitation period."),
        (S, 14216, 0, "Hard negative. Statutory 30-day periods, but for a rent demand notice, not amendment of pleadings."),
        (F, 11131, 0, "Hard negative. 'Amendment' here is amendment of a statute, not of a pleading."),
    ],
    "QT10": [
        (K, 47032, 1, "States the Section 73 measure: loss which the parties knew when contracting was likely to result from breach."),
        (K, 48589, 1, "Addresses what happens where exact loss is difficult to prove and the parties pre-estimated it."),
        (K, 42321, 1, "Explains when a court may take a genuine pre-estimate as the measure and when it may not."),
        (K, 34393, 0, "Hard negative. Reproduces the text of Section 74 without setting out what a claimant must prove."),
        (K, 35962, 0, "Hard negative. Structural commentary on where Section 74 sits between Sections 73 and 75."),
        (K, 40804, 0, "Hard negative. The earnest money and penalty distinction, not the claimant's burden."),
    ],
    "QT12": [
        (K, 57780, 1, "'If damage or loss is not suffered, the law does not provide for a windfall' — directly answers whether loss must be shown."),
        (K, 56286, 1, "Holds damage or loss caused is a sine qua non for applying Section 74."),
        (M, 1794, 0, "Hard negative. A government authority and a deposit, but the issue is natural justice in a service matter."),
        (M, 16348, 0, "Hard negative. 'Deposit' means a sum lodged for witnesses' travelling allowances — a different sense entirely."),
        (M, 3433, 0, "Hard negative. Same unrelated deposit, discussing the appellant's means rather than forfeiture."),
        (K, 47032, 0, "Hard negative. General statement of Sections 73 and 74 without the no-loss-no-forfeiture holding."),
    ],
}


def main():
    pack = os.environ.get("PACK", "Applied_AI_Student_Pack")
    splits = load_splits(pack)
    banned = banned_document_ids(pack)
    records = load_corpus(pack)
    train = [r for r in records
             if splits.get(r["document_id"], {}).get("split") == "train"
             and r["document_id"] not in banned]
    index = BM25Index(build_passages(train))

    rows, missed = [], []
    for qid, question in QUESTIONS.items():
        hits = {(p["document_id"], p["offset_start"]): p
                for p, _ in index.search(question, top_k=8)}
        for doc, offset, label, reason in DECISIONS.get(qid, []):
            passage = hits.get((doc, offset))
            if passage is None:
                missed.append((qid, doc, offset))
                continue
            rows.append({
                "question_id": qid,
                "question": question,
                "passage_id": passage["passage_id"],
                "document_id": passage["document_id"],
                "case_family_id": passage["case_family_id"],
                "document_title": passage["title"],
                "offset_start": passage["offset_start"],
                "offset_end": passage["offset_end"],
                "passage": passage["text"],
                "label": label,
                "reason": reason,
                "origin": "ai_draft_pending_human_review",
            })

    os.makedirs("labels", exist_ok=True)
    with open("labels/relevance_pairs.jsonl", "w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    families = {r["case_family_id"] for r in rows}
    print(f"drafted {len(rows)} rows across {len({r['question_id'] for r in rows})} questions")
    print(f"families: {len(families)}")
    print(f"positives {sum(r['label'] for r in rows)}, negatives {sum(1 - r['label'] for r in rows)}")
    if missed:
        print(f"\n{len(missed)} keyed passages not returned by BM25 — left blank for you:")
        for qid, doc, offset in missed:
            print(f"  {qid} {doc} @{offset}")
    print("\nwrote labels/relevance_pairs.jsonl — now REVIEW every row in the UI")


if __name__ == "__main__":
    main()
