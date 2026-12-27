# Where to run what

Three environments. Nothing else is needed.

| | What it is | How you open it |
| --- | --- | --- |
| **A — Colab** | GPU notebook at colab.research.google.com, T4 runtime | browser |
| **B — Terminal** | PowerShell in `C:\Users\Surya\downloads\vaidh`, venv active | `.\.venv\Scripts\Activate.ps1` |
| **C — App** | Streamlit in your browser, launched from B | `streamlit run …` |

Everything runs in **B** except two GPU jobs, which run in **A**.

---

## A — Colab (already done; only repeat if you lose `onnx_bundle` or `out`)

Upload into `/content/`: `Applied_AI_Student_Pack.zip`, `meeting_data.py`,
`train_meeting_roles.py`, `corpus.py`, `dense_onnx.py`, `colab_export_onnx.py`.

**Cell 1 — train the meeting model (Task 4.2), ~4 min**
```
!pip -q install transformers torch scikit-learn onnx sentence-transformers onnxruntime
!unzip -qo /content/Applied_AI_Student_Pack.zip -d /content/
!python /content/train_meeting_roles.py \
    --pack /content/Applied_AI_Student_Pack --out /content/out
```

**Cell 2 — export both models to ONNX, ~3 min**
```
!python /content/colab_export_onnx.py \
    --pack /content/Applied_AI_Student_Pack \
    --meeting-model /content/out/artifacts/meeting_model \
    --out /content/onnx_bundle
```

**Cell 3 — package the logs so they can be downloaded**
```
!cd /content && zip -qr out_logs.zip out -x "out/artifacts/*"
```

Download `onnx_bundle.zip` and `out_logs.zip`, extract both into `vaidh`.

---

## B — Terminal, one command per task

Always start with:
```
cd C:\Users\Surya\downloads\vaidh
.\.venv\Scripts\Activate.ps1
```

**Task 1 — ingestion, OCR, CER, entities, duplicates**
```
python ingest.py --pack Applied_AI_Student_Pack --out .
```
→ `reports/ingestion.json`

**Task 2 Part 1 — sparse / dense / hybrid, scored on the ten cases**
```
python run_retrieval_eval.py --pack Applied_AI_Student_Pack --bundle onnx_bundle
```
→ `reports/retrieval_eval.json`, `artifacts/hybrid_pools.json`

**Task 2 Part 2 — graph, examined path, off vs on**
```
python graphrag.py --pack Applied_AI_Student_Pack --bundle onnx_bundle --out .
```
→ `reports/graphrag_eval.json`, `artifacts/legal_graph.json`

**Task 3 — train the reranker, ablation, public scores**
```
python train_reranker.py --pack Applied_AI_Student_Pack --bundle onnx_bundle --validation-families family-8222d07868ebbbaa family-8af613e8043afb21 --out .
```
→ `reports/reranker_eval.json`, `logs/reranker_selection_log.jsonl`,
`artifacts/reranker_*.npz`

Must run **after** Task 2 Part 1 — it reranks the pool that run froze.

**Task 4.1 — registry, comparison, revision, claim checks, isolation**
```
python run_matter_checks.py --pack Applied_AI_Student_Pack --out .
```
→ `reports/matter_comparison.json`, `reports/claim_checks.json`

**Task 4.2 — nothing to run locally.** Trained in A, loaded by the app from
`onnx_bundle/meeting_model`.

**Task 5 — nothing to run separately.** Isolation is asserted inside
`run_matter_checks.py`; failure simulation and cache timing live in the app.

---

## C — The two Streamlit apps

**Task 3 labelling UI** (only if you want to revise labels)
```
streamlit run label_pairs.py -- --pack Applied_AI_Student_Pack
```

**The app itself — this is what the video shows**
```
streamlit run app.py -- --pack Applied_AI_Student_Pack --bundle onnx_bundle
```
Six tabs: Research · Matter review · Claim checking · Meeting minutes ·
Training evidence · Reliability. Failure switches are in the sidebar.

Stop either with `Ctrl + C` in the terminal that launched it.

---

## Order, if starting from nothing

1. A cell 1 → A cell 2 → A cell 3, download and extract both archives
2. B: `ingest.py`
3. B: `run_retrieval_eval.py` ← freezes the pools
4. B: `graphrag.py`
5. B: `train_reranker.py` ← needs step 3's pools
6. B: `run_matter_checks.py`
7. C: `app.py`

Everything up to step 6 is already done and its output is in `reports/`,
`logs/`, `predictions/` and `artifacts/`.
