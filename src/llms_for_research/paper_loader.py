import json
from pathlib import Path


def load_paper(article_path, expected_paper_id):
    """Read an article and preserve the original order and contents of its blocks."""
    path = Path(article_path)
    paper = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(paper, dict) or paper.get("paper_id") != expected_paper_id:
        raise ValueError(f"Incorrect paper_id for {path}: expected {expected_paper_id!r}")
    blocks = paper.get("blocks")
    if not isinstance(blocks, list) or not blocks:
        raise ValueError(f"No article blocks in {path}")
    bids = set()
    for block in blocks:
        bid = block.get("bid") if isinstance(block, dict) else None
        if not isinstance(bid, str) or not bid.strip() or bid in bids:
            raise ValueError(f"Invalid or duplicate bid {bid!r} in {path}")
        bids.add(bid)
    return paper
