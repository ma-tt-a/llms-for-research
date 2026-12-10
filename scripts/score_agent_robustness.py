"""Compare paired verdicts and evidence sets against agreed original labels."""

import argparse
import json
from collections import defaultdict
from pathlib import Path


def index(path, key="instance_id"):
    result = {}
    for line in path.read_text().splitlines():
        row = json.loads(line)
        if row[key] in result:
            raise ValueError(f"Duplicate {key} in {path}: {row[key]}")
        result[row[key]] = row
    return result


def compare(manifest, originals, variants, gold):
    groups = defaultdict(list)
    if set(manifest) != set(variants):
        raise ValueError("Missing or unexpected variant predictions")
    expected = {r["source_instance_id"] for r in manifest.values()}
    if not expected or expected - originals.keys() or expected - gold.keys():
        raise ValueError("Missing originals or final annotations")
    for vid, row in manifest.items():
        if row["semantic_equivalence_checked"] is not True or not row["checked_by"]:
            raise ValueError(f"Equivalence review pending: {vid}")
        source = row["source_instance_id"]
        old, new, ref = originals[source], variants[vid], gold[source]
        if ref.get("method") != "final" or ref.get("review_status") not in {"agreed", "resolved"}:
            raise ValueError(f"Final annotation required for {source}")
        kind = row["transformation"]
        if kind == "article_formatting":
            kind = "article_format"
        groups[kind].append(dict(source=source, same_verdict=old["verdict"] == new["verdict"],
            same_bids=set(old["predicted_eids"]) == set(new["predicted_eids"]),
            correct_before=old["verdict"] == ref["verdict"], correct_after=new["verdict"] == ref["verdict"]))
    if set(groups) != {"claim_paraphrase", "article_format"}:
        raise ValueError("Expected both transformations")
    result = {}
    for kind, pairs in groups.items():
        if len(pairs) != len(expected) or {p["source"] for p in pairs} != expected:
            raise ValueError(f"Incomplete or duplicated pairs in {kind}")
        stats = {}
        for name in ("same_verdict", "same_bids", "correct_before", "correct_after"):
            n = sum(p[name] for p in pairs)
            stats[name] = {"numerator": n, "denominator": len(pairs), "fraction": n / len(pairs)}
        result[kind] = {"metrics": stats, "cases": pairs}
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("manifest", "originals", "variants", "gold"):
        parser.add_argument(arg, type=Path)
    a = parser.parse_args()
    result = compare(index(a.manifest, "variant_instance_id"), index(a.originals), index(a.variants), index(a.gold))
    print(json.dumps(result, indent=2))
