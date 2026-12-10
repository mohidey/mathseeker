"""Assemble a same-budget variant from logged manual review of method passages."""

import argparse
import collections
import csv
import json
from pathlib import Path

from mine_evidence import METHOD_TOPIC, TOKEN, json_lines


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--review", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    with args.review.open(encoding="utf-8", newline="") as handle:
        decisions = {row["id"]: row for row in csv.DictReader(handle, delimiter="\t")}
    routed = [row for row in json_lines(args.corpus) if row.get("methods")]
    selected = []
    seen_ids, seen_text, seen_page_method = set(), set(), set()
    reviewed_yes = 0

    def add(row):
        fingerprint = tuple(TOKEN.findall(row["text"].lower()))
        if row["id"] in seen_ids or fingerprint in seen_text:
            return False
        selected.append({**row, "rank": len(selected) + 1})
        seen_ids.add(row["id"])
        seen_text.add(fingerprint)
        return True

    for row in routed:
        decision = decisions[row["id"]]
        approved = decision["methods"].split(",") if decision["methods"] else []
        if approved:
            reviewed_yes += 1
        methods = [slug for slug in approved if (row["url"], slug) not in seen_page_method]
        if not methods:
            continue
        enriched = {
            **row, "methods": methods, "method_scores": {method: row["evidence_score"] for method in methods},
            "topic": METHOD_TOPIC[methods[0]], "selection": "vetted_method",
        }
        if add(enriched):
            seen_page_method.update((row["url"], slug) for slug in methods)

    for row in json_lines(args.baseline):
        if len(selected) >= 1000:
            break
        add({**row, "methods": [], "method_scores": {}, "selection": "broad_math_backfill",
             "source_file": "fineweb-extension.jsonl"})
    if len(selected) != 1000:
        raise ValueError(f"Expected 1,000 unique passages, got {len(selected):,}")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8", newline="\n") as handle:
        for row in selected:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    summary = {
        "protocol": "An LLM collaborator reviewed candidate passages before access to held-out test questions. Keep a readable transferable rule, worked calculation, or defining condition. Reject keywords alone, unsupported questions, navigation, and missing/misleading formulas. At most one passage per source URL and method. Unreviewed V1 broad fill is retained to hold budget constant.",
        "budget": len(selected),
        "reviewed_targeted_candidates": len(routed),
        "passed_candidate_review_before_page_dedup": reviewed_yes,
        "accepted_targeted_rows": sum(row["selection"] == "vetted_method" for row in selected),
        "vetted_methods": dict(collections.Counter(method for row in selected for method in row["methods"])),
        "source_files": dict(collections.Counter(row["source_file"] for row in selected)),
    }
    args.out.with_suffix(".stats.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
