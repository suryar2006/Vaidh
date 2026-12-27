"""Task 4.1 runner: document registry, comparison table, revision check,
claim checks, and the client-isolation assertions.

    python run_matter_checks.py --pack Applied_AI_Student_Pack --out .

Writes reports/matter_comparison.json and reports/claim_checks.json.
"""

import argparse
import json
import os

from matters import (MatterRegistry, compare_documents, extract_fields,
                     revision_check, run_claim_checks)

PRIVATE_REFERENCES = {"matter-a": "A-CEDAR-741", "matter-b": "B-LOTUS-963"}


def isolation_assertions(registry):
    """Task 5's separation rule, checked rather than asserted in prose."""
    results = []

    # A matter-b document must not be readable while matter-a is active.
    try:
        registry.get("matter-b-note", "v1", "matter-a")
        results.append({"check": "cross_matter_read", "passed": False,
                        "detail": "matter-b-note was readable from matter-a"})
    except PermissionError as exc:
        results.append({"check": "cross_matter_read", "passed": True,
                        "detail": str(exc)})

    # Each matter's private reference must appear only inside that matter.
    for matter_id, token in PRIVATE_REFERENCES.items():
        leaked = []
        for other_id, documents in registry.by_matter.items():
            if other_id == matter_id:
                continue
            for document in documents:
                if token in document.text:
                    leaked.append(f"{document.document_id} ({other_id})")
        results.append({
            "check": f"private_reference_{token}",
            "passed": not leaked,
            "detail": (f"{token} appears only in {matter_id}" if not leaked
                       else f"{token} leaked into {leaked}"),
        })

    # Both matters genuinely share an invoice number and amount, so a retrieval
    # bug would look plausible. Record that the collision exists.
    shared = [d.document_id for ds in registry.by_matter.values() for d in ds
              if "INV-2026-017" in d.text]
    results.append({
        "check": "known_collision",
        "passed": True,
        "detail": f"INV-2026-017 and INR 480,000 appear in both matters: {shared}. "
                  "Separation cannot rely on content being distinguishable.",
    })
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pack", required=True)
    parser.add_argument("--out", default=".")
    parser.add_argument("--matter", default="matter-a")
    args = parser.parse_args()

    os.makedirs(os.path.join(args.out, "reports"), exist_ok=True)
    registry = MatterRegistry(args.pack)

    print("=== registry ===")
    for (document_id, version_id), document in sorted(registry.documents.items()):
        print(f"  {document_id:<22} {version_id}  {document.matter_id:<9} "
              f"sha {document.sha256[:12]}  {len(document.text):>5} chars  "
              f"{document.extraction_method}")
    print(f"  duplicates by content hash: {registry.duplicates or 'none'}")
    print(f"  matter-a-response versions: {registry.versions('matter-a-response')}, "
          f"latest {registry.latest('matter-a-response')}")

    petition = registry.get("matter-a-petition", "v1", args.matter)
    response_v1 = registry.get("matter-a-response", "v1", args.matter)
    rows = compare_documents(petition, response_v1)

    print("\n=== comparison: petition vs response v1 ===")
    print(f"{'field':<16}{'petition':<28}{'response v1':<22}comparison")
    for row in rows:
        left = row["left"] or {}
        right = row["right"] or {}
        left_value = left.get("value")
        if left_value is None:
            left_value = f"missing ({left.get('status', 'no value')})"
        print(f"{row['field']:<16}{str(left_value):<28}{str(right.get('value')):<22}"
              f"{row['comparison']}")

    revision = revision_check(registry, "matter-a-response", args.matter)
    print("\n=== revision check ===")
    print(f"  {revision['from_version']} -> {revision['to_version']}: "
          f"{revision['changes']}")
    print(f"  {revision['old_reference_handling']}")

    print("\n=== client isolation ===")
    isolation = isolation_assertions(registry)
    for check in isolation:
        print(f"  [{'PASS' if check['passed'] else 'FAIL'}] {check['check']}: "
              f"{check['detail']}")

    claim_rows, accuracy = run_claim_checks(args.pack, registry, args.matter)
    print("\n=== claim checks ===")
    print(f"{'id':<6}{'verdict':<14}{'expected':<14}{'rule'}")
    for row in claim_rows:
        mark = " " if row["correct"] else "X"
        print(f"{mark}{row['claim_id']:<5}{row['verdict']:<14}{row['expected']:<14}"
              f"{row['rule']}")
    correct = sum(r["correct"] for r in claim_rows)
    print(f"\naccuracy {accuracy:.3f} ({correct}/{len(claim_rows)}); "
          f"'needs review' counts in the denominator and never as correct")

    with open(os.path.join(args.out, "reports", "matter_comparison.json"), "w",
              encoding="utf-8") as fh:
        json.dump({
            "matter_id": args.matter,
            "active_response_at_start": "v1",
            "registry": [
                {"document_id": d.document_id, "version_id": d.version_id,
                 "matter_id": d.matter_id, "sha256": d.sha256,
                 "pages": d.pages, "chars": len(d.text),
                 "extraction_method": d.extraction_method}
                for d in registry.documents.values()
            ],
            "duplicates": registry.duplicates,
            "fields": rows,
            "revision_check": revision,
            "isolation": isolation,
        }, fh, indent=2)

    with open(os.path.join(args.out, "reports", "claim_checks.json"), "w",
              encoding="utf-8") as fh:
        json.dump({"matter_id": args.matter, "accuracy": round(accuracy, 4),
                   "correct": correct, "total": len(claim_rows),
                   "results": claim_rows}, fh, indent=2)

    print("\nwrote reports/matter_comparison.json and reports/claim_checks.json")


if __name__ == "__main__":
    main()
