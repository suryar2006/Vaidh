"""Regenerate the fine-tuned model's span-level predictions on public_eval.

    python make_predictions.py --pack Applied_AI_Student_Pack --bundle onnx_bundle

Runs the exported ONNX classifier over the same spans, with the same context
rule, as training used. Writes predictions/meeting_finetuned_public_eval.jsonl
and prints the macro-F1 so it can be checked against reports/meeting_metrics.json.

The baseline predictions cannot be regenerated here: the baseline is a randomly
initialised head that was never exported. Its scores are in meeting_metrics.json.
"""

import argparse
import json
import os
from collections import defaultdict

from dense_onnx import OnnxClassifier
from meeting_data import build_examples, load_label_names


def macro_f1(rows, labels):
    tp = defaultdict(int)
    fp = defaultdict(int)
    fn = defaultdict(int)
    for row in rows:
        if row["predicted"] == row["gold"]:
            tp[row["gold"]] += 1
        else:
            fp[row["predicted"]] += 1
            fn[row["gold"]] += 1
    scores = []
    for label in labels:
        precision = tp[label] / (tp[label] + fp[label]) if tp[label] + fp[label] else 0.0
        recall = tp[label] / (tp[label] + fn[label]) if tp[label] + fn[label] else 0.0
        f1 = (2 * precision * recall / (precision + recall)
              if precision + recall else 0.0)
        scores.append(f1)
    return sum(scores) / len(scores)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pack", required=True)
    parser.add_argument("--bundle", default="onnx_bundle")
    parser.add_argument("--out", default=".")
    args = parser.parse_args()

    os.makedirs(os.path.join(args.out, "predictions"), exist_ok=True)
    labels = load_label_names(args.pack)
    examples = build_examples(args.pack, "public_eval", labels)
    print(f"{len(examples)} spans across "
          f"{len({e['meeting_id'] for e in examples})} meetings")

    classifier = OnnxClassifier(os.path.join(args.bundle, "meeting_model"), labels)
    predicted, confidence = classifier.predict(
        [(e["text_a"], e["text_b"]) for e in examples])

    rows = []
    for example, label, score in zip(examples, predicted, confidence):
        rows.append({
            "span_id": example["span_id"],
            "meeting_id": example["meeting_id"],
            "source_file": example["source_file"],
            "offset_start": example["offset_start"],
            "offset_end": example["offset_end"],
            "speaker": example["speaker"],
            "span_text": example["span_text"],
            "gold": example["label"],
            "predicted": label,
            "confidence": round(score, 4),
            "correct": label == example["label"],
        })

    path = os.path.join(args.out, "predictions",
                        "meeting_finetuned_public_eval.jsonl")
    with open(path, "w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    score = macro_f1(rows, labels)
    correct = sum(r["correct"] for r in rows)
    print(f"macro-F1 {score:.4f}  ·  {correct}/{len(rows)} spans correct")
    print(f"wrote {path}")
    print("\nCompare that macro-F1 against reports/meeting_metrics.json. If they "
          "agree, the ONNX export matches the model that was scored on Colab.")

    for role in ("DECISION", "ACTION_ITEM"):
        picks = [r for r in rows if r["predicted"] == role and r["correct"]]
        if picks:
            row = picks[0]
            print(f"\nfor handwritten answer 8 — {role}: {row['span_id']} "
                  f"chars {row['offset_start']}-{row['offset_end']}")
            print(f'  "{row["span_text"][:100]}"')


if __name__ == "__main__":
    main()
