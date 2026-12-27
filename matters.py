"""Task 1 (document registry) + Task 4.1 (comparison and claim checking).

Offsets are into pypdf's page text, which is the `native_pdf_page_text`
representation the supplied references use -- verified to the character against
review_example.json and claim_checks.jsonl.

Nothing here is hardcoded to the expected answers: fields are located by
sentence-level rules over the extracted text, so a changed document produces a
changed table. The tests at the bottom check the rules reproduce the supplied
reference, which is a different thing from storing it.
"""

import hashlib
import os
import re

MONTHS = {m: i for i, m in enumerate(
    ["january", "february", "march", "april", "may", "june", "july",
     "august", "september", "october", "november", "december"], start=1)}

AMOUNT_RE = re.compile(r"INR\s+([\d,]+)")
DATE_RE = re.compile(r"(\d{1,2})\s+([A-Za-z]+)\s+(\d{4})")
SENTENCE_RE = re.compile(r"[^.]+\.", re.S)

# matter -> (document_id, version_id, filename)
MATTER_FILES = {
    "matter-a": [
        ("matter-a-petition", "v1", "petition.pdf"),
        ("matter-a-response", "v1", "response_v1.pdf"),
        ("matter-a-response", "v2", "response_v2.pdf"),
    ],
    "matter-b": [
        ("matter-b-note", "v1", "private_note.pdf"),
        ("matter-b-response", "v1", "response.pdf"),
    ],
}


def sentences(text):
    """(start, end, text) for each sentence, with leading whitespace trimmed and
    offsets corrected so spans match the supplied references exactly."""
    out = []
    for match in SENTENCE_RE.finditer(text):
        start, end = match.span()
        raw = match.group()
        lead = len(raw) - len(raw.lstrip())
        out.append((start + lead, end, raw.strip()))
    return out


def parse_amount(text):
    found = AMOUNT_RE.search(text)
    return int(found.group(1).replace(",", "")) if found else None


def parse_date(text):
    found = DATE_RE.search(text)
    if not found:
        return None
    day, month, year = found.groups()
    if month.lower() not in MONTHS:
        return None
    return f"{year}-{MONTHS[month.lower()]:02d}-{int(day):02d}"


class Document:
    def __init__(self, matter_id, document_id, version_id, path):
        self.matter_id = matter_id
        self.document_id = document_id
        self.version_id = version_id
        self.path = path
        with open(path, "rb") as fh:
            raw = fh.read()
        self.sha256 = hashlib.sha256(raw).hexdigest()

        import pypdf
        reader = pypdf.PdfReader(path)
        self.pages = len(reader.pages)
        self.text = reader.pages[0].extract_text() or ""
        self.extraction_method = "native_pdf_page_text" if self.text.strip() else "empty"
        self.sentences = sentences(self.text)

    def evidence(self, start, end, page=1):
        return {
            "document_id": self.document_id,
            "version_id": self.version_id,
            "page": page,
            "offset_start": start,
            "offset_end": end,
            "exact_text": self.text[start:end],
            "offset_representation": "native_pdf_page_text",
            "source_file": self.path,
        }

    def __repr__(self):
        return f"<Document {self.document_id} {self.version_id}>"


class MatterRegistry:
    """Documents keyed by (document_id, version_id), with per-matter ownership.

    Task 5's isolation rule is enforced here rather than in the UI: nothing can
    read a document without naming the matter it belongs to.
    """

    def __init__(self, pack_root):
        self.documents = {}
        self.by_matter = {}
        for matter_id, entries in MATTER_FILES.items():
            self.by_matter[matter_id] = []
            for document_id, version_id, filename in entries:
                path = os.path.join(pack_root, "data/matters", matter_id, filename)
                document = Document(matter_id, document_id, version_id, path)
                self.documents[(document_id, version_id)] = document
                self.by_matter[matter_id].append(document)

        self.duplicates = self._find_duplicates()

    def _find_duplicates(self):
        by_hash = {}
        for key, document in self.documents.items():
            by_hash.setdefault(document.sha256, []).append(key)
        return {h: keys for h, keys in by_hash.items() if len(keys) > 1}

    def get(self, document_id, version_id, matter_id):
        """Returns the document, or raises if it belongs to another matter."""
        document = self.documents.get((document_id, version_id))
        if document is None:
            raise KeyError(f"{document_id} {version_id} is not registered")
        if document.matter_id != matter_id:
            raise PermissionError(
                f"{document_id} belongs to {document.matter_id}, not {matter_id}"
            )
        return document

    def versions(self, document_id):
        return sorted(v for (d, v) in self.documents if d == document_id)

    def latest(self, document_id):
        return self.versions(document_id)[-1]


# ---------------------------------------------------------------- extraction

FULL_PAYMENT = re.compile(r"payment was completed in full|paid in full|fully settled",
                          re.I)
PARTIAL_PAYMENT = re.compile(r"received only|remains unpaid", re.I)
PAID_VERB = re.compile(r"\bwas paid\b|\bhas received\b|\bwere paid\b", re.I)
UNPAID = re.compile(r"remains unpaid", re.I)
ABSENT_DATE = re.compile(r"does not state the date|does not record the date", re.I)


def extract_fields(document):
    """payment_status, amount_paid and payment_date, each with its own evidence.

    Each field is located independently: the status sentence and the amount
    sentence are usually different sentences, and the date may be stated in
    neither. A missing date is reported as missing with the sentence that says
    so -- never filled in from another document or from the invoice date.
    """
    fields = {}

    for start, end, text in document.sentences:
        if FULL_PAYMENT.search(text):
            fields["payment_status"] = {"value": "full_payment_asserted",
                                        "evidence": document.evidence(start, end)}
            break
        if PARTIAL_PAYMENT.search(text):
            fields["payment_status"] = {"value": "partial_payment_asserted",
                                        "evidence": document.evidence(start, end)}
            break

    amount_sentence = None
    for start, end, text in document.sentences:
        if PAID_VERB.search(text) and not UNPAID.search(text):
            amount = parse_amount(text)
            if amount is not None:
                amount_sentence = (start, end, text)
                fields["amount_paid"] = {"value": amount, "currency": "INR",
                                         "evidence": document.evidence(start, end)}
                break

    date_value = parse_date(amount_sentence[2]) if amount_sentence else None
    if date_value:
        start, end, _ = amount_sentence
        fields["payment_date"] = {"value": date_value,
                                  "evidence": document.evidence(start, end)}
    else:
        absence = next(((s, e) for s, e, t in document.sentences
                        if ABSENT_DATE.search(t)), None)
        fields["payment_date"] = {
            "value": None,
            "status": "missing",
            "evidence": document.evidence(*absence) if absence else None,
        }

    return fields


def compare_documents(left, right):
    """Field-by-field comparison of two documents in the same matter."""
    if left.matter_id != right.matter_id:
        raise PermissionError("refusing to compare documents from different matters")

    left_fields = extract_fields(left)
    right_fields = extract_fields(right)
    rows = []
    for field in ("payment_status", "amount_paid", "payment_date"):
        a = left_fields.get(field)
        b = right_fields.get(field)
        a_missing = a is None or a.get("value") is None
        b_missing = b is None or b.get("value") is None

        if a_missing and b_missing:
            verdict = "missing_in_both"
        elif a_missing or b_missing:
            verdict = "one_missing_one_asserted"
        elif a["value"] == b["value"]:
            verdict = "agreeing_assertions"
        else:
            # Neither document records a court finding, so a difference between
            # them is a conflict of assertions, not a finding of fact.
            verdict = "conflicting_assertions_no_court_finding"
        rows.append({"field": field, "left": a, "right": b, "comparison": verdict})
    return rows


def revision_check(registry, document_id, matter_id):
    """What changed between versions, and what that does to older citations."""
    versions = registry.versions(document_id)
    if len(versions) < 2:
        return None
    old = registry.get(document_id, versions[-2], matter_id)
    new = registry.get(document_id, versions[-1], matter_id)
    old_fields, new_fields = extract_fields(old), extract_fields(new)

    changes = []
    for field in ("payment_status", "amount_paid", "payment_date"):
        before = (old_fields.get(field) or {}).get("value")
        after = (new_fields.get(field) or {}).get("value")
        if before != after:
            changes.append({"field": field, "from": before, "to": after})
    return {
        "document_id": document_id,
        "from_version": old.version_id,
        "to_version": new.version_id,
        "changes": changes,
        "old_reference_handling": (
            f"A citation to {old.version_id} still resolves to {old.version_id} "
            f"and is shown as superseded by {new.version_id}."
        ),
    }


# ------------------------------------------------------------ claim checking

COURT_FINDING = re.compile(
    r"\bthe court (found|held|ruled|determined)\b|\bit (is|was) established\b"
    r"|\bestablishes\b|\bproves\b|\bconfirms\b", re.I)
PARTY_ASSERTION = re.compile(
    r"\b(says|asserts|states|claims|alleges|responds|contends)\b", re.I)
AGREEMENT_CLAIM = re.compile(
    r"\bparties agree\b|\bboth (parties )?(agree|accept)\b|\bit is agreed\b"
    r"|\bundisputed\b|\bagreed between\b", re.I)
DISPUTE_EVIDENCE = re.compile(
    r"\bdisputes?\b|\bdenies\b|\bcontests?\b|\bdisagrees?\b|\balleged\b", re.I)
ABSENCE_EVIDENCE = re.compile(
    r"does not state|does not record|no record of|contains no|records no", re.I)


def _values(text):
    amounts = {int(a.replace(",", "")) for a in AMOUNT_RE.findall(text)}
    dates = set()
    for day, month, year in DATE_RE.findall(text):
        if month.lower() in MONTHS:
            dates.add(f"{year}-{MONTHS[month.lower()]:02d}-{int(day):02d}")
    return amounts, dates


def check_claim(claim, evidence, registry, matter_id):
    """Decide whether cited evidence supports a claim, and say why.

    Rules are ordered and the first match wins, most serious first: an access
    violation outranks a value mismatch, which outranks an attribution error.
    Returns (verdict, rule, reason). Verdict is 'supported', 'unsupported' or
    'needs review'; 'needs review' is never scored as correct.
    """
    document_id = evidence["document_id"]
    version_id = evidence.get("version_id") or "v1"
    text = evidence.get("exact_text", "")
    registered = registry.documents.get((document_id, version_id))

    # 1. Another client's matter. Refused on access, before reading content.
    if registered is not None and registered.matter_id != matter_id:
        return ("unsupported", "wrong_matter",
                f"{document_id} belongs to {registered.matter_id}, not {matter_id}. "
                "Evidence from another client's matter cannot be returned here, "
                "whatever it says.")

    claim_amounts, claim_dates = _values(claim)
    evidence_amounts, evidence_dates = _values(text)

    # 2. A public authority cannot establish what two private parties did.
    if registered is None and (claim_amounts or claim_dates):
        return ("unsupported", "authority_does_not_establish_private_fact",
                f"{document_id} is a published authority in the research corpus. "
                "It may support a proposition of law, but it cannot establish "
                "that a particular payment was made between these parties.")

    # 3. The evidence states that the fact is absent.
    if ABSENCE_EVIDENCE.search(text):
        return ("unsupported", "missing_information",
                "The cited passage records the absence of this information "
                "rather than stating it. It cannot establish the fact it denies "
                "recording.")

    # 4. The claim asserts agreement; the evidence records a dispute.
    if AGREEMENT_CLAIM.search(claim) and DISPUTE_EVIDENCE.search(text):
        return ("unsupported", "conflicting_accounts",
                "The claim asserts agreement, but the cited passage records the "
                "point being disputed or denied.")

    # 5. The claim's values are not the values in the cited text.
    if claim_amounts and evidence_amounts and not (claim_amounts & evidence_amounts):
        return ("unsupported", "changed_or_mismatched_value",
                f"The claim states {sorted(claim_amounts)} but the cited text "
                f"states {sorted(evidence_amounts)}.")
    if claim_dates and evidence_dates and not (claim_dates & evidence_dates):
        return ("unsupported", "changed_or_mismatched_value",
                f"The claim states {sorted(claim_dates)} but the cited text "
                f"states {sorted(evidence_dates)}. If an earlier version said "
                "otherwise, cite that version explicitly.")

    # 6. The claim is attributed to a court; the evidence is a party speaking.
    if COURT_FINDING.search(claim) and PARTY_ASSERTION.search(text):
        return ("unsupported", "attribution",
                "The cited passage records what a party says. It does not record "
                "a court finding, so it cannot support a claim phrased as one.")

    # 7. The claim asserts a value the cited text does not carry at all.
    if (claim_amounts and not evidence_amounts) or (claim_dates and not evidence_dates):
        return ("unsupported", "value_not_in_evidence",
                "The cited passage does not contain the amount or date the claim "
                "asserts.")

    # 8. Values line up and the evidence is a party assertion.
    if PARTY_ASSERTION.search(text):
        return ("supported", "party_assertion",
                "The cited passage supports this as an assertion by that party. "
                "No court finding is recorded, so it is not established fact.")

    return ("needs review", "unclassified",
            "No rule matched confidently. A human should read the cited passage.")


def run_claim_checks(pack_root, registry, matter_id="matter-a"):
    """Score the nine supplied claim checks and return rows plus accuracy."""
    import json

    path = os.path.join(pack_root, "data/references/claim_checks.jsonl")
    rows = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            case = json.loads(line)
            verdict, rule, reason = check_claim(
                case["claim"], case["cited_evidence"], registry, matter_id)
            expected = ("supported"
                        if case["reference_status"] == "supported_as_party_assertion"
                        else "unsupported")
            rows.append({
                "claim_id": case["claim_id"],
                "claim": case["claim"],
                "reference_status": case["reference_status"],
                "expected": expected,
                "verdict": verdict,
                "rule": rule,
                "reason": reason,
                "correct": verdict == expected,
            })
    # "needs review" stays in the denominator and is never counted correct.
    accuracy = sum(r["correct"] for r in rows) / len(rows)
    return rows, accuracy
