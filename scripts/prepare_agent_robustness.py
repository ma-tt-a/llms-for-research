"""Build paired, isolated robustness inputs from a team-selected paraphrase file."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory


def read_rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def write_rows(path, rows):
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))


def prepare(inputs_path, choices_path, destination):
    rows = read_rows(inputs_path)
    originals = {row["instance_id"]: row for row in rows}
    choices = read_rows(choices_path)
    ids = [row["source_instance_id"] for row in choices]
    if len(originals) != len(rows) or len(set(ids)) != len(ids) or not choices:
        raise ValueError("Expected unique IDs and a nonempty selection")
    if destination.exists() and any(destination.iterdir()):
        raise ValueError(f"Use an empty output directory: {destination}")

    variants, manifest, sources = [], [], []
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as tmp:
        temp = Path(tmp)
        papers = temp / "papers"
        papers.mkdir()
        copies = {}
        for choice in choices:
            source = originals[choice["source_instance_id"]]
            text = choice["paraphrase"].strip()
            if not text or text == source["claim"]["text"].strip():
                raise ValueError(f"Missing distinct paraphrase for {source['instance_id']}")
            sources.append(source)
            path = Path(source["article_path"])
            if path not in copies:
                paper = json.loads(path.read_text())
                if paper["paper_id"] != source["paper_id"]:
                    raise ValueError(f"Incorrect paper_id in {path}")
                for block in paper["blocks"]:
                    # Indent nonempty lines, preserving table rows, wording and block order.
                    block["text"] = "\n".join("  " + line if line else "" for line in block["text"].split("\n"))
                filename = f"paper_{len(copies) + 1}.json"
                (papers / filename).write_text(json.dumps(paper, ensure_ascii=False, indent=2) + "\n")
                copies[path] = str(destination / "papers" / filename)
            for transform in ("claim_paraphrase", "article_formatting"):
                variant = dict(source, instance_id=f"{source['instance_id']}_{transform}")
                if transform == "claim_paraphrase":
                    variant["claim"] = dict(source["claim"], text=text)
                else:
                    variant["article_path"] = copies[path]
                variants.append(variant)
                checker = choice.get(transform + "_checked_by")
                manifest.append(dict(source_instance_id=source["instance_id"], variant_instance_id=variant["instance_id"],
                                     transformation=transform, semantic_equivalence_checked=bool(checker), checked_by=checker))
        write_rows(temp / "originals.jsonl", sources)
        write_rows(temp / "inputs.jsonl", variants)
        write_rows(temp / "manifest.jsonl", manifest)
        temp.replace(destination)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("choices", type=Path)
    parser.add_argument("--inputs", type=Path, default=Path("data/submission/inputs.jsonl"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/robustness"))
    args = parser.parse_args()
    prepare(args.inputs, args.choices, args.output_dir)
