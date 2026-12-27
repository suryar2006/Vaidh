# Vaidh — technical report

## System

One Streamlit application over the supplied corpus (244 records, 1,000,000
words) and two client matters. Documents are chunked into 3,742 passages of 350
words with 80 words of overlap; every passage carries its `document_id` and
exact character offsets, which is what makes "open the source" work and what
lets retrieval be scored against the supplied reference spans in their own
coordinates. Retrieval is BM25, a `bge-small-en-v1.5` dense index, and
Reciprocal Rank Fusion over both. Two models are trained: a passage reranker
and a 12-way meeting semantic-role classifier.

## Design decisions

**Everything runs through ONNX.** The target machine enforces an Application
Control policy that refuses unsigned native libraries. `torch` and
`scikit-learn` both failed to load (`DLL load failed … An Application Control
policy has blocked this file`), and a clean python.org virtualenv did not fix
it, establishing the block as system-wide. Training therefore runs on Colab and
inference locally through `onnxruntime`, whose binaries are signed. The export
verifies itself numerically against sentence-transformers before shipping
(min cosine 1.000000, max abs delta 1.04e-07). The reranker is a hand-written
NumPy logistic regression for the same reason.

**RRF over score interpolation.** BM25 scores and cosine similarities live on
different, corpus-dependent scales, so fusing by rank needs no per-corpus
tuning and reproduces exactly across runs.

**A diagonal reweighting of cosine, not a cross-encoder.** With 63 labelled
pairs, a cross-encoder would memorise the training questions. The reranker
scores `w · (e_q * e_p) + b` over frozen embeddings — 384 parameters, weights
initialised at 1 so the untrained model *is* cosine similarity. This makes the
training effect directly measurable.

**Rules, not a model, for claim checking.** The nine failure modes are
structural (wrong matter, absent information, changed value, misattribution).
Ordered rules are reproducible at interview and explain themselves; a
classifier on nine examples would do neither.

## Results

| Task | Metric | Result |
| --- | --- | --- |
| 1 | CER, English scan (exact / normalised) | 0.238 / 0.233 |
| 1 | CER, Hindi scan | 0.903 / 0.909 |
| 2 | Recall@5 / MRR@5 — sparse | 0.80 / 0.73 |
| 2 | Recall@5 / MRR@5 — dense | 0.80 / 0.53 |
| 2 | Recall@5 / MRR@5 — hybrid | 0.90 / 0.61 |
| 2.2 | Graph off → on, three cases, Recall@5 | 1.00 → 1.00 |
| 2.2 | Graph off → on, three cases, MRR@5 | 0.61 → 0.51 |
| 3 | Reranker, hard negatives (public) | 0.40 / 0.28 |
| 3 | Reranker, easy negatives (public) | 0.50 / 0.26 |
| 3 | Untrained (cosine) control | 0.80 / 0.53 |
| 4.1 | Claim checks agreeing with supplied status | 9 / 9 |
| 4.2 | Meeting macro-F1, baseline → fine-tuned | 0.0303 → 0.8078 |

Hybrid is not uniformly better than sparse: it raises recall (0.80 → 0.90) and
lowers MRR (0.73 → 0.61). Fusion pulls more relevant passages into the top five
while displacing the single best hit. Dense alone trails sparse on MRR because
several queries turn on exact statutory references such as "Section 74".

## The graph adds nothing, for two separate reasons

A 14-record, 33-node graph over judgments and statutory extracts, every link
carrying an exact supporting passage. Section links are created only where an
Act is named within 220 characters, because "Section 56" belongs to both the
Contract Act and FERA in this corpus; 206 ambiguous mentions were excluded.

Recall is unchanged and MRR falls from 0.61 to 0.51. Q09 gains nothing at all:
its filter admits only statutory extracts, so the judgment→statute link would
have to bypass the query's own filter to fire, which is not permitted — graph
additions are filtered exactly as ordinary results are. On the other two cases
the inserted passages displace the relevant one, costing rank without adding
coverage. The examined path, `judgment --cites_section--> section:contract:74
--defined_in--> extract`, resolves correctly; the passages it reaches are
simply not the ones these questions need.

## The reranker fails, and the control says why

Both trained configurations rank worse than plain hybrid. The untrained arm is
what makes this diagnosable: cosine alone scores 0.80 / 0.53, close to hybrid,
so the embeddings were an adequate signal and training destroyed it rather than
failing to find one.

The magnitude is precise. The weight vector starts as 384 ones, whose norm is
√384 = 19.60. Training moved it 19.595 — as far from its starting point as that
point was from the origin. The cosine prior was discarded, not refined.

Two causes. 63 rows against 384 free parameters is underdetermined, and the
train/validation gap (0.93 against 0.42 for hard negatives) shows it. More
interesting: every labelled pair came from BM25's top 8 for its own question, so
all positives and negatives are lexically close to the query. The model learned
to separate passages within that narrow band and was then asked to rank a pool
fused from the whole corpus — a distribution it never saw. That `C` changed
nothing across three orders of magnitude confirms the penalty never bound.

The ablation behaved sensibly: easy negatives generalised better on held-out
families (0.75 against 0.42), consistent with hard negatives sharpening an
already overfitted boundary on this little data. The fix is not more
regularisation; it is labelling pairs drawn from the same fused pool the model
will rank at inference, and more of them.

## CER hides the errors that matter

The English scan scores CER 0.238, which reads as acceptable. The output has
lost the amount `INR 80,000`, dropped one of three negation tokens, and omitted
the line *"The amount received was INR 80,000. The invoice has NOT been fully
paid."* entirely. For a document about whether an invoice was paid, that is the
only line that matters. The pipeline therefore reports amounts recovered and
lost, negation token counts, and reference lines absent from the output
alongside CER. Hindi OCR does not work at all — the engine has no Devanagari
support — and is reported rather than worked around.

## Meeting classifier

Baseline is the same architecture with a randomly initialised 12-label head and
no training, giving 0.0303 — this is an untrained random projection, not a
judgement on DistilBERT. Fine-tuning reaches 0.8078. Epoch 2 was selected on
dev; loss kept falling to 0.0246 by epoch 4 while dev macro-F1 fell to 0.7757,
and dev selection caught it. Per-class results split cleanly: formulaic roles
score highest (OPEN_QUESTION 0.979, DEADLINE 0.958), context-dependent roles
lowest (FACT 0.500, DOCUMENT_STATUS 0.524, DECISION 0.618). Two separate Colab
runtimes reproduced the run to four decimal places.

## Limits and unfinished work

The graph lowers MRR and is reported as such. Hindi OCR is unusable. The reranker does not improve
retrieval and is submitted as a negative result. Entity extraction is
rule-based and reported by counts, as no labelled gold set was supplied. The
evaluation rests on ten queries with one reference passage each, so a single
query moving changes Recall@5 by 0.10; the differences between methods here are
indicative, not significant.

Relevance labels were AI-drafted against retrieved passages and then reviewed
by hand; rows still carrying draft text are marked
`origin: ai_draft_pending_human_review`. Full disclosure is in the README.
