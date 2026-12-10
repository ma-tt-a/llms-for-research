"""Validate the selected pairs and write the eight original inputs."""

import json
from pathlib import Path

from score_agent_robustness import index


ROOT = Path("data/robustness")
SELECTED = ("adalora_01", "adalora_03", "adalora_06", "cub_01", "cub_02", "cub_06", "rft_03", "rft_07")
KINDS = ("claim_paraphrase", "article_format")


def check_format(source_path, variant_path, paper_id):
    source = json.loads(Path(source_path).read_text(encoding="utf-8"))
    variant = json.loads(Path(variant_path).read_text(encoding="utf-8"))
    if source == variant or source["paper_id"] != paper_id:
        raise ValueError(f"Expected a formatted copy of paper {paper_id} at {variant_path}")
    for paper in (source, variant):
        for block in paper["blocks"]:
            block["text"] = block["text"].split()
    if source != variant:
        raise ValueError(f"Formatting changed article content or block order in {variant_path}")


def prepare():
    sources = index(Path("data/submission/inputs.jsonl"))
    variants = index(ROOT / "inputs.jsonl")
    manifest = index(ROOT / "manifest.jsonl", "variant_instance_id")
    if manifest.keys() != variants.keys():
        raise ValueError("Variant inputs and manifest have different IDs")
    expected = {(source, kind) for source in SELECTED for kind in KINDS}
    checked_articles = set()
    for vid, row in manifest.items():
        sid, kind = row["source_instance_id"], row["transformation"]
        if (sid, kind) not in expected:
            raise ValueError(f"Unexpected or duplicate pair: {sid}, {kind}")
        expected.remove((sid, kind))
        source, variant = sources[sid], variants[vid]
        target = dict(source, instance_id=vid)
        if kind == "claim_paraphrase":
            text = variant["claim"]["text"]
            if not isinstance(text, str) or not text.strip() or text.split() == source["claim"]["text"].split():
                raise ValueError(f"Missing distinct paraphrase for {vid}")
            target["claim"] = dict(source["claim"], text=text)
        else:
            target["article_path"] = variant["article_path"]
            pair = (source["article_path"], variant["article_path"], source["paper_id"])
            if pair not in checked_articles:
                check_format(*pair)
                checked_articles.add(pair)
        if target != variant:
            raise ValueError(f"Unexpected changes in {vid}")
    if expected:
        raise ValueError(f"Missing pairs: {sorted(expected)}")
    output = ROOT / "originals.jsonl"
    content = "".join(json.dumps(sources[sid], ensure_ascii=False) + "\n" for sid in SELECTED)
    output.write_text(content, encoding="utf-8")
    print(f"{output}: {len(SELECTED)} originals, {len(variants)} variants, {len(checked_articles)} article copies")


if __name__ == "__main__":
    prepare()
