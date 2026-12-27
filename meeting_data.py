"""Task 4.2 data preparation: turn supplied semantic spans into model inputs.

Each row of train/dev/public_eval.jsonl is one meeting with pre-segmented spans.
We do NOT re-segment: the assignment supplies the boundaries and asks only for
single-label classification of each span.

Context strategy (document this in the README):
  text_a = "<speaker>: <span text>"          -- the span itself, plus who said it
  text_b = transcript[start-W : end+W] with the span wrapped in << >> markers
           -- local meeting context, with the span's position made explicit

Rationale: spans are short (median 63 chars) and several roles are only separable
from context. "We will file by Friday" is an ACTION_ITEM or a DECISION depending on
whether the surrounding turns settled the question; a bare span cannot tell them
apart. The markers let the model attend to the span inside its own neighbourhood.
"""

import json
import os

CONTEXT_WINDOW = 400


def load_label_names(pack_root):
    with open(os.path.join(pack_root, "data/meetings/label_schema.json"), encoding="utf-8") as fh:
        schema = json.load(fh)
    labels = sorted(schema["labels"], key=lambda item: item["id"])
    names = [item["name"] for item in labels]
    assert [item["id"] for item in labels] == list(range(len(names))), "label ids must be 0..N-1"
    return names


def _read_transcript(pack_root, source_file, cache):
    if source_file not in cache:
        with open(os.path.join(pack_root, source_file), encoding="utf-8") as fh:
            cache[source_file] = fh.read()
    return cache[source_file]


def build_examples(pack_root, split, label_names, window=CONTEXT_WINDOW, strict=True):
    """Return a list of example dicts for one split.

    strict=True verifies every supplied offset against the transcript and raises
    on mismatch. This is the check that caught nothing on the supplied data, but
    it is what stops a silent corruption from being trained on.
    """
    label_to_id = {name: idx for idx, name in enumerate(label_names)}
    path = os.path.join(pack_root, "data/meetings", f"{split}.jsonl")
    transcripts = {}
    examples = []

    with open(path, encoding="utf-8") as fh:
        for line in fh:
            meeting = json.loads(line)
            if meeting.get("split") not in (None, split):
                raise ValueError(
                    f"{split}.jsonl contains a row marked split={meeting['split']}"
                )
            text = _read_transcript(pack_root, meeting["source_file"], transcripts)

            for span in meeting["spans"]:
                start, end = span["offset_start"], span["offset_end"]
                surface = text[start:end]
                if strict and surface != span["text"]:
                    raise ValueError(
                        f"offset mismatch in {meeting['meeting_id']} span {span['span_id']}: "
                        f"transcript has {surface!r}, jsonl has {span['text']!r}"
                    )

                left = text[max(0, start - window):start]
                right = text[end:end + window]
                context = f"{left}<< {span['text']} >>{right}".replace("\n", " ").strip()

                examples.append({
                    "span_id": span["span_id"],
                    "meeting_id": meeting["meeting_id"],
                    "source_file": meeting["source_file"],
                    "offset_start": start,
                    "offset_end": end,
                    "speaker": span.get("speaker", ""),
                    "span_text": span["text"],
                    "text_a": f"{span.get('speaker', '')}: {span['text']}".strip(": "),
                    "text_b": context,
                    "label": span["label"],
                    "label_id": label_to_id[span["label"]],
                })

    return examples


def assert_no_meeting_overlap(splits):
    """Whole-meeting splits: no meeting_id may appear in two splits.

    Handwritten answer 8 can cite this function. If a meeting leaked across
    splits the dev/public_eval scores would be measuring memorisation.
    """
    seen = {}
    for split_name, examples in splits.items():
        for meeting_id in {ex["meeting_id"] for ex in examples}:
            if meeting_id in seen:
                raise ValueError(
                    f"meeting {meeting_id} appears in both {seen[meeting_id]} and {split_name}"
                )
            seen[meeting_id] = split_name
    return seen


if __name__ == "__main__":
    import argparse
    import collections

    parser = argparse.ArgumentParser()
    parser.add_argument("--pack", required=True, help="path to Applied_AI_Student_Pack")
    args = parser.parse_args()

    names = load_label_names(args.pack)
    splits = {s: build_examples(args.pack, s, names) for s in ("train", "dev", "public_eval")}
    owners = assert_no_meeting_overlap(splits)

    print(f"labels ({len(names)}): {names}")
    for split_name, examples in splits.items():
        meetings = len({ex['meeting_id'] for ex in examples})
        print(f"{split_name:12s} {len(examples):5d} spans  {meetings:3d} meetings")
        counts = collections.Counter(ex["label"] for ex in examples)
        print("   " + "  ".join(f"{n}={counts.get(n, 0)}" for n in names))

    client_a = [m for m, s in owners.items() if "client_a" in m or "client-a" in m]
    print(f"\nclient A meeting split: {[(m, owners[m]) for m in client_a]}")
    sample = splits["train"][3]
    print(f"\nexample text_a: {sample['text_a']!r}")
    print(f"example text_b: {sample['text_b'][:220]!r}...")
