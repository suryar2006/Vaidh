"""Task 4.2: fine-tune a compact pretrained model for 12-way semantic role
classification of supplied meeting spans.

Runs on a Colab T4 in roughly 4 minutes, or on CPU in roughly 50 minutes.

Both configurations share one architecture, one label mapping, one set of spans
and one context rule. The only difference is whether the weights were trained:

  baseline   pretrained encoder + randomly initialised 12-label head, NO training
             (the assignment explicitly permits this as the initial model)
  finetuned  the same model, all weights updated on the 80 training meetings,
             epoch selected by macro-F1 on the 10 dev meetings

public_eval is touched exactly once per configuration, at the end.

Usage
    python train_meeting_roles.py --pack /content/Applied_AI_Student_Pack --out /content/out
    python train_meeting_roles.py --pack ... --out ... --epochs 4 --batch-size 32
"""

import argparse
import json
import os
import random
import time

import numpy as np
import torch
from sklearn.metrics import classification_report, f1_score
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from meeting_data import (
    CONTEXT_WINDOW,
    assert_no_meeting_overlap,
    build_examples,
    load_label_names,
)

MODEL_NAME = "distilbert-base-uncased"
MAX_LENGTH = 256
SEED = 20261226


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class SpanDataset(Dataset):
    def __init__(self, examples, tokenizer):
        self.examples = examples
        self.tokenizer = tokenizer

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, idx):
        ex = self.examples[idx]
        enc = self.tokenizer(
            ex["text_a"],
            ex["text_b"],
            truncation="only_second",
            max_length=MAX_LENGTH,
            padding="max_length",
            return_tensors="pt",
        )
        item = {k: v.squeeze(0) for k, v in enc.items()}
        item["labels"] = torch.tensor(ex["label_id"], dtype=torch.long)
        return item


@torch.no_grad()
def predict(model, loader, device):
    model.eval()
    preds, golds = [], []
    for batch in loader:
        labels = batch.pop("labels")
        batch = {k: v.to(device) for k, v in batch.items()}
        logits = model(**batch).logits
        preds.extend(logits.argmax(-1).cpu().tolist())
        golds.extend(labels.tolist())
    return preds, golds


def score(preds, golds, label_names):
    """macro-F1 plus per-class precision/recall/F1/support.

    zero_division=0 implements the assignment's "use 0 for an undefined F1":
    a class the model never predicts and that has no support still gets 0.0,
    not a silently dropped row.
    """
    macro = f1_score(golds, preds, average="macro", labels=list(range(len(label_names))),
                     zero_division=0)
    report = classification_report(
        golds, preds,
        labels=list(range(len(label_names))),
        target_names=label_names,
        output_dict=True,
        zero_division=0,
    )
    return macro, report


def write_predictions(path, examples, preds, label_names):
    with open(path, "w", encoding="utf-8") as fh:
        for ex, pred in zip(examples, preds):
            fh.write(json.dumps({
                "span_id": ex["span_id"],
                "meeting_id": ex["meeting_id"],
                "source_file": ex["source_file"],
                "offset_start": ex["offset_start"],
                "offset_end": ex["offset_end"],
                "span_text": ex["span_text"],
                "gold": ex["label"],
                "predicted": label_names[pred],
                "correct": label_names[pred] == ex["label"],
            }, ensure_ascii=False) + "\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pack", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--model", default=MODEL_NAME)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=3e-5)
    args = parser.parse_args()

    set_seed(SEED)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    for sub in ("artifacts", "logs", "predictions", "reports"):
        os.makedirs(os.path.join(args.out, sub), exist_ok=True)

    label_names = load_label_names(args.pack)
    splits = {s: build_examples(args.pack, s, label_names)
              for s in ("train", "dev", "public_eval")}
    owners = assert_no_meeting_overlap(splits)
    print(f"device={device}  labels={len(label_names)}")
    for name, exs in splits.items():
        print(f"  {name:12s} {len(exs):5d} spans / {len({e['meeting_id'] for e in exs}):3d} meetings")

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    loaders = {
        name: DataLoader(SpanDataset(exs, tokenizer),
                         batch_size=args.batch_size,
                         shuffle=(name == "train"))
        for name, exs in splits.items()
    }

    log_path = os.path.join(args.out, "logs", "meeting_training_log.jsonl")
    log = open(log_path, "w", encoding="utf-8")

    def record(event, **fields):
        row = {"ts": time.strftime("%Y-%m-%dT%H:%M:%S"), "event": event, **fields}
        log.write(json.dumps(row) + "\n")
        log.flush()
        return row

    record("config", model=args.model, epochs=args.epochs, batch_size=args.batch_size,
           lr=args.lr, max_length=MAX_LENGTH, context_window=CONTEXT_WINDOW, seed=SEED,
           device=device, split_owner_count=len(owners))

    # ---- baseline: pretrained encoder, randomly initialised head, no training ----
    set_seed(SEED)
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model, num_labels=len(label_names)).to(device)

    t0 = time.time()
    base_preds, golds = predict(model, loaders["public_eval"], device)
    base_macro, base_report = score(base_preds, golds, label_names)
    record("baseline_public_eval", macro_f1=base_macro, seconds=round(time.time() - t0, 1))
    print(f"\nbaseline (untrained head) public_eval macro-F1 = {base_macro:.4f}")
    write_predictions(os.path.join(args.out, "predictions",
                                   "meeting_baseline_public_eval.jsonl"),
                      splits["public_eval"], base_preds, label_names)

    # ---- fine-tune, selecting the epoch on dev ----
    optimiser = torch.optim.AdamW(model.parameters(), lr=args.lr)
    best = {"dev_macro": -1.0, "epoch": None}
    ckpt_dir = os.path.join(args.out, "artifacts", "meeting_model")

    for epoch in range(1, args.epochs + 1):
        model.train()
        started, total_loss, steps = time.time(), 0.0, 0
        for batch in loaders["train"]:
            batch = {k: v.to(device) for k, v in batch.items()}
            loss = model(**batch).loss
            loss.backward()
            optimiser.step()
            optimiser.zero_grad()
            total_loss += loss.item()
            steps += 1

        dev_preds, dev_golds = predict(model, loaders["dev"], device)
        dev_macro, _ = score(dev_preds, dev_golds, label_names)
        row = record("epoch", epoch=epoch, train_loss=round(total_loss / steps, 4),
                     dev_macro_f1=round(dev_macro, 4),
                     seconds=round(time.time() - started, 1))
        print(f"epoch {epoch}  loss {row['train_loss']:.4f}  dev macro-F1 {dev_macro:.4f}"
              f"  ({row['seconds']}s)")

        if dev_macro > best["dev_macro"]:
            best = {"dev_macro": dev_macro, "epoch": epoch}
            model.save_pretrained(ckpt_dir)
            tokenizer.save_pretrained(ckpt_dir)
            record("checkpoint_saved", epoch=epoch, dev_macro_f1=round(dev_macro, 4))

    print(f"\nselected epoch {best['epoch']} on dev (macro-F1 {best['dev_macro']:.4f})")

    # ---- fine-tuned: reload the dev-selected checkpoint, score public_eval once ----
    model = AutoModelForSequenceClassification.from_pretrained(ckpt_dir).to(device)
    ft_preds, golds = predict(model, loaders["public_eval"], device)
    ft_macro, ft_report = score(ft_preds, golds, label_names)
    record("finetuned_public_eval", macro_f1=ft_macro, selected_epoch=best["epoch"])
    print(f"fine-tuned public_eval macro-F1 = {ft_macro:.4f}"
          f"  (baseline {base_macro:.4f}, delta {ft_macro - base_macro:+.4f})")
    write_predictions(os.path.join(args.out, "predictions",
                                   "meeting_finetuned_public_eval.jsonl"),
                      splits["public_eval"], ft_preds, label_names)

    metrics = {
        "model": args.model,
        "label_order": label_names,
        "context_window_chars": CONTEXT_WINDOW,
        "max_length": MAX_LENGTH,
        "seed": SEED,
        "selected_epoch_on_dev": best["epoch"],
        "dev_macro_f1_at_selection": round(best["dev_macro"], 4),
        "public_eval_spans": len(splits["public_eval"]),
        "baseline": {"macro_f1": round(base_macro, 4), "per_class": base_report},
        "finetuned": {"macro_f1": round(ft_macro, 4), "per_class": ft_report},
    }
    with open(os.path.join(args.out, "reports", "meeting_metrics.json"), "w",
              encoding="utf-8") as fh:
        json.dump(metrics, fh, indent=2)

    print(f"\nper-class F1 on public_eval ({len(splits['public_eval'])} spans)")
    print(f"{'role':<22}{'support':>8}{'baseline':>10}{'finetuned':>11}")
    for name in label_names:
        b = base_report[name]
        f = ft_report[name]
        print(f"{name:<22}{int(f['support']):>8}{b['f1-score']:>10.3f}{f['f1-score']:>11.3f}")

    log.close()
    print(f"\nwrote checkpoint  {ckpt_dir}")
    print(f"wrote metrics     {os.path.join(args.out, 'reports', 'meeting_metrics.json')}")
    print(f"wrote log         {log_path}")


if __name__ == "__main__":
    main()
