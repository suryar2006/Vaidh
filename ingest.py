"""Task 1: ingestion, OCR fallback, CER, and entity extraction.

Routing rule: try the native PDF text layer first; if a page yields effectively
no text, treat it as a scan and route it to OCR. Both controlled scans return
exactly 0 characters natively, so the fallback is genuinely exercised rather
than asserted.

The page image is pulled straight out of the PDF with pypdf rather than
rendered with pdfium: these pages each embed a single PNG, and avoiding a
rendering library avoids another native dependency on a machine whose
Application Control policy has already blocked torch and scikit-learn.

OCR runs on rapidocr-onnxruntime, which uses the same onnxruntime that already
works here. If it is unavailable the module reports that and continues; it does
not fabricate an OCR result.
"""

import argparse
import hashlib
import json
import os
import re

NATIVE_TEXT_THRESHOLD = 20   # characters on a page below which we assume a scan

AMOUNT_RE = re.compile(r"(?:INR|Rs\.?)\s*([\d,]+(?:\.\d+)?)", re.I)
DATE_RE = re.compile(
    r"\b(\d{1,2}\s+(?:January|February|March|April|May|June|July|August|"
    r"September|October|November|December)\s+\d{4})\b", re.I)
SECTION_RE = re.compile(r"\bSections?\s+(\d+[A-Z]?)\b", re.I)
INVOICE_RE = re.compile(r"\b((?:INV|OCR|PO|TXN)-[A-Z0-9-]+)\b")
MATTER_REF_RE = re.compile(r"\b([A-Z]-[A-Z]{3,}-\d{2,})\b")
CITATION_RE = re.compile(r"\b(\d{4}\s*\(\d+\)\s*[A-Z]{2,}\s*\d+|AIR\s+\d{4}\s+SC\s+\d+)\b")
NEGATION_RE = re.compile(r"\b(not|never|no|nor|without)\b", re.I)


# ----------------------------------------------------------------- extraction

def native_text(path):
    import pypdf

    reader = pypdf.PdfReader(path)
    pages = []
    for page in reader.pages:
        pages.append(page.extract_text() or "")
    return pages


def embedded_images(path, page_number=0):
    """Page images straight out of the PDF -- no renderer required."""
    import pypdf

    page = pypdf.PdfReader(path).pages[page_number]
    try:
        return [(image.name, image.data) for image in page.images]
    except Exception:
        return []


def ocr_page(path, page_number=0, scratch="artifacts/ocr"):
    """Returns (text, lines, note). text is None when OCR is unavailable."""
    try:
        from rapidocr_onnxruntime import RapidOCR
    except Exception as exc:
        return None, [], f"OCR engine unavailable: {exc}"

    images = embedded_images(path, page_number)
    if not images:
        return None, [], "no embedded image on this page to OCR"

    os.makedirs(scratch, exist_ok=True)
    name = f"{os.path.basename(path)}.p{page_number}.png"
    image_path = os.path.join(scratch, name)
    with open(image_path, "wb") as fh:
        fh.write(images[0][1])

    engine = RapidOCR()
    result, _ = engine(image_path)
    lines = [row[1] for row in (result or [])]
    return "\n".join(lines), lines, f"ocr on {image_path}"


def extract_document(path):
    """Native first, OCR only where the page has no usable text layer."""
    pages = native_text(path)
    out = []
    for index, text in enumerate(pages):
        if len(text.strip()) >= NATIVE_TEXT_THRESHOLD:
            out.append({"page": index + 1, "method": "native_pdf_page_text",
                        "text": text, "note": f"{len(text)} characters natively"})
            continue
        ocr_text, lines, note = ocr_page(path, index)
        out.append({
            "page": index + 1,
            "method": "ocr" if ocr_text is not None else "failed",
            "text": ocr_text or "",
            "lines": lines,
            "note": f"native layer had {len(text.strip())} characters; {note}",
        })
    return out


# ---------------------------------------------------------------------- CER

def levenshtein(a, b):
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    previous = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        current = [i]
        for j, cb in enumerate(b, start=1):
            current.append(min(previous[j] + 1,
                               current[j - 1] + 1,
                               previous[j - 1] + (ca != cb)))
        previous = current
    return previous[-1]


def normalise(text):
    return re.sub(r"\s+", " ", text).strip()


def character_error_rate(hypothesis, reference):
    """CER = edit distance / reference length, reported two ways.

    Exact CER counts every difference including line breaks. Whitespace-
    normalised CER collapses runs of whitespace first, which is the fairer
    comparison when OCR returns one line per detected text box rather than the
    original line structure. Both are reported because they can differ a lot
    and quoting only the flattering one would be misleading.
    """
    exact = levenshtein(hypothesis, reference) / max(1, len(reference))
    hypothesis_n, reference_n = normalise(hypothesis), normalise(reference)
    normalised = levenshtein(hypothesis_n, reference_n) / max(1, len(reference_n))
    return {"cer_exact": round(exact, 4),
            "cer_whitespace_normalised": round(normalised, 4),
            "reference_chars": len(reference),
            "hypothesis_chars": len(hypothesis)}


def content_checks(hypothesis, reference):
    """CER is not enough. A dropped 'not' or a dropped amount barely moves the
    rate but reverses the meaning, so check those directly."""
    reference_amounts = set(AMOUNT_RE.findall(reference))
    hypothesis_amounts = set(AMOUNT_RE.findall(hypothesis))
    reference_negations = len(NEGATION_RE.findall(reference))
    hypothesis_negations = len(NEGATION_RE.findall(hypothesis))
    missing_lines = [line for line in reference.splitlines()
                     if line.strip() and normalise(line) not in normalise(hypothesis)]
    return {
        "amounts_in_reference": sorted(reference_amounts),
        "amounts_recovered": sorted(reference_amounts & hypothesis_amounts),
        "amounts_lost": sorted(reference_amounts - hypothesis_amounts),
        "negation_tokens_reference": reference_negations,
        "negation_tokens_hypothesis": hypothesis_negations,
        "reference_lines_absent_from_output": missing_lines,
    }


# ----------------------------------------------------------------------- NER

def extract_entities(text):
    """Rule-based entity extraction with offsets, so every entity opens its
    source. Rules rather than a model: the entity types here are regular
    (amounts, dates, statutory sections, document references) and a 60-example
    model would be worse and unexplainable."""
    found = []
    for label, pattern in (("AMOUNT", AMOUNT_RE), ("DATE", DATE_RE),
                           ("SECTION", SECTION_RE), ("DOC_REFERENCE", INVOICE_RE),
                           ("MATTER_REFERENCE", MATTER_REF_RE),
                           ("CITATION", CITATION_RE)):
        for match in pattern.finditer(text):
            found.append({"label": label, "text": match.group(0),
                          "value": match.group(1) if match.groups() else match.group(0),
                          "offset_start": match.start(), "offset_end": match.end()})
    return sorted(found, key=lambda e: e["offset_start"])


# ------------------------------------------------------------------- duplicates

def file_hashes(paths):
    by_hash = {}
    for path in paths:
        with open(path, "rb") as fh:
            digest = hashlib.sha256(fh.read()).hexdigest()
        by_hash.setdefault(digest, []).append(path)
    return by_hash


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pack", required=True)
    parser.add_argument("--out", default=".")
    args = parser.parse_args()
    os.makedirs(os.path.join(args.out, "reports"), exist_ok=True)

    raw = os.path.join(args.pack, "data/raw_pdfs")
    paths = sorted(os.path.join(raw, f) for f in os.listdir(raw) if f.endswith(".pdf"))

    print("=== duplicate detection over raw_pdfs ===")
    duplicates = {h: p for h, p in file_hashes(paths).items() if len(p) > 1}
    for digest, group in duplicates.items():
        print(f"  identical content ({digest[:12]}): "
              f"{[os.path.basename(p) for p in group]}")
    if not duplicates:
        print("  none")

    with open(os.path.join(args.pack, "data/references/ocr_ground_truth.jsonl"),
              encoding="utf-8") as fh:
        truth = [json.loads(line) for line in fh]

    results = []
    print("\n=== extraction routing and CER ===")
    for entry in truth:
        path = os.path.join(args.pack, entry["path"])
        pages = extract_document(path)
        page = pages[entry["page"] - 1]
        reference = entry["reference_text"]

        row = {
            "document_id": entry["document_id"],
            "language": entry["language"],
            "method": page["method"],
            "routing_note": page["note"],
        }
        if page["method"] == "ocr":
            row.update(character_error_rate(page["text"], reference))
            row["content_checks"] = content_checks(page["text"], reference)
            row["ocr_text"] = page["text"]
        results.append(row)

        print(f"\n  {entry['document_id']} ({entry['language']}) -> {page['method']}")
        print(f"    {page['note']}")
        if page["method"] == "ocr":
            print(f"    CER exact {row['cer_exact']:.3f} · "
                  f"whitespace-normalised {row['cer_whitespace_normalised']:.3f}")
            checks = row["content_checks"]
            print(f"    amounts recovered {checks['amounts_recovered']} · "
                  f"lost {checks['amounts_lost']}")
            print(f"    negation tokens: reference {checks['negation_tokens_reference']}, "
                  f"output {checks['negation_tokens_hypothesis']}")
            for line in checks["reference_lines_absent_from_output"]:
                print(f"    MISSING LINE: {line}")

    print("\n=== entity extraction (matter documents) ===")
    entity_rows = []
    matters = os.path.join(args.pack, "data/matters")
    for matter_id in sorted(os.listdir(matters)):
        folder = os.path.join(matters, matter_id)
        if not os.path.isdir(folder):
            continue
        for filename in sorted(os.listdir(folder)):
            if not filename.endswith(".pdf"):
                continue
            path = os.path.join(folder, filename)
            text = native_text(path)[0]
            entities = extract_entities(text)
            entity_rows.append({"matter_id": matter_id, "file": filename,
                                "entities": entities})
            counts = {}
            for entity in entities:
                counts[entity["label"]] = counts.get(entity["label"], 0) + 1
            print(f"  {matter_id}/{filename}: {counts}")

    report = {
        "native_text_threshold_chars": NATIVE_TEXT_THRESHOLD,
        "duplicates": {h: [os.path.basename(p) for p in g]
                       for h, g in duplicates.items()},
        "ocr": results,
        "entities": entity_rows,
    }
    path = os.path.join(args.out, "reports", "ingestion.json")
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2, ensure_ascii=False)
    print(f"\nwrote {path}")


if __name__ == "__main__":
    main()
