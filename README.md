# Vaidh — Applied AI Developer assignment

A local research and review assistant for a small legal team. One Streamlit app,
five panels, one active client at a time. Every result carries the document it
came from and the character offsets inside it, and every panel can open that
source. No network calls at runtime; no paid APIs.

---

## 1. Setup

Python 3.13 on Windows 11. From the project root:

```
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Place the assignment data at `Applied_AI_Student_Pack/` and the exported model
bundle at `onnx_bundle/` (see section 3 for how the bundle is produced).

## 2. Running

```
# Task 1 — ingestion, OCR fallback, CER, entities
python ingest.py --pack Applied_AI_Student_Pack --out .

# Task 2 — sparse / dense / hybrid retrieval, scored on the ten supplied cases
python run_retrieval_eval.py --pack Applied_AI_Student_Pack --bundle onnx_bundle

# Task 3 — label the relevance pairs (UI)
streamlit run label_pairs.py -- --pack Applied_AI_Student_Pack

# Task 3 — train the reranker, run the ablation, score the frozen pool
python train_reranker.py --pack Applied_AI_Student_Pack --bundle onnx_bundle \
    --validation-families family-8222d07868ebbbaa family-8af613e8043afb21 --out .

# Task 2 Part 2 — graph, examined path, graph off vs on
python graphrag.py --pack Applied_AI_Student_Pack --bundle onnx_bundle --out .

# Task 4.1 — registry, comparison, revision check, claim checks, isolation
python run_matter_checks.py --pack Applied_AI_Student_Pack --out .

# The app
streamlit run app.py -- --pack Applied_AI_Student_Pack --bundle onnx_bundle
```

## 3. Why two models are trained off-machine

The target Windows machine runs an Application Control policy that refuses to
load unsigned native libraries. Three separate packages were blocked during
development:

| Package | Failure |
| --- | --- |
| `torch` | `DLL load failed while importing _C: An Application Control policy has blocked this file.` |
| `scikit-learn` | `DLL load failed while importing _seq_dataset` (same policy) |
| `torch` (CUDA wheel) | additionally exceeded the Windows 260-character path limit |

Reinstalling Python from python.org into a clean virtualenv did not help, which
established that the block is system-wide rather than an artefact of the
Microsoft Store Python sandbox.

The response was to move every computation onto something that does load:

- **Training** (`train_meeting_roles.py`) runs on Colab, where torch works.
- **Inference** runs locally through `onnxruntime`, whose binaries are signed
  and load without complaint. `colab_export_onnx.py` exports both the embedding
  model and the fine-tuned classifier to ONNX and precomputes the passage
  matrix, verifying the ONNX embedder against sentence-transformers before
  shipping (`min cosine 1.000000, max abs delta 1.04e-07`).
- **The reranker** is a hand-written NumPy logistic regression
  (`train_reranker.py`), because scikit-learn will not import here.

This is a constraint, not a preference. It is documented because it explains
several design choices that would otherwise look arbitrary.

## 4. What works, with measured results

### Task 1 — ingestion

- 244 records, 1,000,000 words, 3,742 passages. Every passage carries
  `document_id` plus exact character offsets; verified by re-slicing the source.
- Native text layer first; a page below 20 characters is routed to OCR. Both
  controlled scans return **0** characters natively, so the fallback is
  genuinely exercised.
- Page images are pulled out of the PDF with `pypdf` rather than rendered,
  avoiding another native dependency.
- Duplicate detection by content hash found `statute_contract_source_hi.pdf`
  and `statute_contract_source_hi_duplicate.pdf` to be byte-identical
  (`99f550c80981…`). Both aliases are kept; one document is registered.
- `matter-a-response` is registered at v1 and v2. A citation to v1 still
  resolves to v1 and is displayed as superseded by v2.

**OCR accuracy, and why CER is not enough:**

| Document | CER (exact) | CER (whitespace-normalised) |
| --- | --- | --- |
| `controlled-ocr-en` | 0.238 | 0.233 |
| `controlled-ocr-hi` | 0.903 | 0.909 |

The English page scores 0.238, which reads as acceptable. It is not. The output
**lost the amount `INR 80,000`**, dropped one of three negation tokens, and
omitted the line *"The amount received was INR 80,000. The invoice has NOT been
fully paid."* entirely. A pipeline reporting only CER would have passed this
page. `ingest.py` therefore also reports amounts recovered/lost, negation token
counts, and reference lines absent from the output.

Hindi is **not** usable: the engine does not support Devanagari and returns
effectively nothing. This is reported rather than worked around.

### Task 2 — retrieval

Sparse is BM25, written from scratch. Dense is `bge-small-en-v1.5` through
onnxruntime with CLS pooling and L2 normalisation. Hybrid is Reciprocal Rank
Fusion (k=60), chosen over score interpolation because BM25 scores and cosine
similarities live on different, corpus-dependent scales.

Scored on the ten supplied cases, pool of 20, top 5 evaluated. A retrieved
passage matches a reference when it shares the `document_id` **and** covers at
least 50% of the reference span.

| Method | Recall@5 | MRR@5 |
| --- | --- | --- |
| Sparse (BM25) | 0.80 | **0.73** |
| Dense | 0.80 | 0.53 |
| Hybrid (RRF) | **0.90** | 0.61 |

Hybrid is not simply better. It finds more (recall 0.80 → 0.90) but ranks worse
(MRR 0.73 → 0.61): fusion pulls additional relevant passages into the top five
while pushing the single best hit down the order. Dense alone trails sparse on
MRR because several queries hinge on exact statutory references such as
"Section 74", which BM25 matches literally and embeddings blur.

A null filter means no filter. Court and decision date are absent only on the
three statutory extracts, and Q09 sets neither, so its statute is never
excluded.

### Task 3 — reranker (a measured negative result)

63 labelled question–passage pairs across 10 questions and 10 case families,
every row carrying a written reason. Two whole families
(`family-8222d07868ebbbaa`, `family-8af613e8043afb21`) are held out, giving
three validation questions (QT03, QT07, QT08). `assert_training_safe()` refuses
any row that is not from the train split or that touches one of the ten
documents cited by the public evaluation queries.

The model scores `w · (e_q * e_p) + b` over frozen embeddings. Weights are
initialised at 1, so **before training the model is exactly cosine similarity**.

Selection is by MRR@5 on held-out families; public scores never influenced it.
Both configurations were then frozen and scored on the identical 20-passage
hybrid pool.

| Configuration | Validation MRR@5 | Train MRR@5 | Public Recall@5 | Public MRR@5 |
| --- | --- | --- | --- | --- |
| Hybrid (no reranker) | — | — | **0.90** | **0.61** |
| Untrained (= cosine) | — | — | 0.80 | 0.53 |
| Trained, hard negatives | 0.42 | 0.93 | 0.40 | 0.28 |
| Trained, easy negatives | 0.75 | 1.00 | 0.50 | 0.26 |

**The reranker makes retrieval worse, and the untrained arm explains why.**
Cosine alone scores 0.80/0.53, close to hybrid — so the embeddings were an
adequate ranking signal. Training destroyed it. The weight vector starts as 384
ones, norm √384 = 19.60, and training moved it **19.595**: as far from its
starting point as that point was from the origin. The cosine prior was
discarded, not refined.

Two causes. First, 63 rows against 384 free parameters is underdetermined, and
the train/validation gap (0.93 vs 0.42) shows it. Second, and more interesting:
every labelled pair was drawn from BM25's top 8 for its own question, so
positives and negatives are all lexically close. The model learned to separate
passages inside that narrow band, then was asked to rank a pool fused from the
whole corpus — a distribution it never saw. `C` changing nothing across three
orders of magnitude confirms the regularisation never bound; the data term
dominated throughout.

The ablation itself behaved as expected: easy negatives generalised better on
validation (0.75 vs 0.42), consistent with hard negatives encouraging a
sharper, more overfitted boundary on this little data.

### Task 4.1 — comparison and claim checking

Fields are located by sentence-level rules over the extracted text, not
hardcoded. The comparison reproduces `review_example.json` **exactly** — every
value, every character offset, every verdict.

| Field | Petition | Response v1 | Verdict |
| --- | --- | --- | --- |
| payment_status | partial_payment_asserted | full_payment_asserted | conflicting assertions, no court finding |
| amount_paid | 80,000 | 480,000 | conflicting assertions, no court finding |
| payment_date | **missing** | 2026-03-28 | one missing, one asserted |

The petition's payment date is reported as missing and cited to the sentence
that says so. It is not borrowed from the reply and not substituted with the
invoice or due date.

Revision check: v1 → v2 changes the asserted payment date from 2026-03-28 to
2026-03-30.

Claim checking agrees with all nine supplied statuses (**9/9**). Rules are
ordered, most serious first, and the first match wins: wrong matter → public
authority cannot establish a private fact → explicit absence → conflicting
accounts → value mismatch → attribution → value not in evidence → supported as
party assertion. "Needs review" counts in the denominator and never as correct.

C09 is the instructive one: a genuine, correctly-cited Supreme Court judgment
that still does not support the claim made of it, because an authority on
penalty clauses cannot establish that one company paid another on a given day.

### Task 4.2 — meeting semantic roles

DistilBERT fine-tuned on 3,893 spans from 80 meetings, with a ±400-character
context window; several roles are only separable from context. Baseline is the
same architecture with a randomly initialised 12-label head and no training.

| | macro-F1 on public_eval (337 spans) |
| --- | --- |
| Baseline (untrained head) | 0.0303 |
| Fine-tuned | **0.8078** |

Epoch 2 was selected on dev (0.8124). Training loss continued falling to 0.0246
by epoch 4 while dev macro-F1 fell to 0.7757 — textbook overfitting, caught by
dev selection.

Strongest roles are the formulaic ones: OPEN_QUESTION 0.979, DEADLINE 0.958,
LEGAL_REFERENCE 0.941. Weakest are FACT 0.500, DOCUMENT_STATUS 0.524 and
DECISION 0.618 — precisely the roles that depend on surrounding discussion
rather than wording. "We will file by Friday" is an action item or a decision
depending on whether the preceding turns settled the question.

The run is reproducible: two separate Colab runtimes produced identical losses
and identical scores to four decimal places.

### Task 5 — reliability

- **Separation** is enforced in the registry, not the UI: no document can be
  read without naming the matter it belongs to. Four checks pass, including
  that `A-CEDAR-741` appears only in matter A and `B-LOTUS-963` only in
  matter B. The checks also record that both matters genuinely share invoice
  `INV-2026-017` and `INR 480,000`, so separation cannot rely on content being
  distinguishable.
- **Failure simulation**: sidebar switches disable the dense index or the
  reranker. The app falls back to the next capable method and says so in the
  result trace rather than silently returning worse answers.
- **Optimisation**: query vectors are cached by exact text. Embedding a query
  costs roughly 25 ms; a cache hit is a dictionary lookup. The Reliability panel
  times a cold and a warm call live.

## 5. Not finished

- **Task 2 Part 2 (GraphRAG) is not implemented.** It was cut for time. No
  graph was built and no comparison was run, so there is nothing to report
  either way. A fabricated graph would have been worse than its absence.
- **Hindi OCR does not work.** See Task 1.
- The reranker does not improve retrieval. See Task 3. It is submitted as a
  measured negative result with a diagnosis, not as a working component.
- Entity extraction is rule-based and evaluated by counts per document, not
  against a labelled gold set, because none was supplied.

## 6. AI assistance — disclosure

Significant AI assistance was used throughout, and this section is deliberately
specific.

- **Code.** Most modules were drafted with AI assistance and then read, run,
  corrected and tested by me. The ONNX pivot, the NumPy logistic regression and
  the claim-check rule ordering were all arrived at by iterating against real
  failures on this machine.
- **Relevance labels.** Draft labels and reasons for the 63 pairs were
  AI-generated against BM25-retrieved train-split passages, then reviewed by
  hand in `label_pairs.py`. Rows still carrying the draft text are marked
  `"origin": "ai_draft_pending_human_review"` in
  `labels/relevance_pairs.jsonl`. The assignment permits AI-suggested examples
  where the source context is read.
- **Not AI-generated:** the demo video narration, the handwritten answers, and
  every number in this README — all of which come from the committed logs and
  reports.

Reused libraries: `pypdf`, `onnxruntime`, `tokenizers`, `numpy`, `streamlit`,
`rapidocr-onnxruntime`, and on Colab only, `torch`, `transformers`,
`scikit-learn`, `sentence-transformers`. BM25, RRF, the reranker, the CER
implementation and the claim-check rules are written here.

## 7. Artifacts in this archive

```
reports/ingestion.json          Task 1 routing, CER, content checks, entities
reports/retrieval_eval.json     Task 2 per-query and mean scores
reports/reranker_eval.json      Task 3 selection, ablation, public scores
reports/matter_comparison.json  Task 4.1 registry, fields, revision, isolation
reports/claim_checks.json       Task 4.1 nine claims with rule and reason
reports/meeting_metrics.json    Task 4.2 per-class table, both configurations
logs/meeting_training_log.jsonl Task 4.2 per-epoch loss and dev macro-F1
logs/reranker_selection_log.jsonl Task 3 every C tried, with validation MRR
predictions/meeting_*.jsonl     Task 4.2 raw span-level predictions
labels/relevance_pairs.jsonl    63 checked pairs with reasons
artifacts/hybrid_pools.json     the frozen 20-passage pool both rerankers scored
artifacts/reranker_*.npz        frozen reranker weights
onnx_bundle/                    exported embedder and classifier, passage matrix
```
