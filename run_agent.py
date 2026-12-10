import argparse
import fcntl
import json
import sys
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import monotonic

from llms_for_research.agent import predict
from llms_for_research.paper_loader import load_paper
from llms_for_research.retrieval import ArticleIndex
from llms_for_research.validation import validate_prediction


def read_records(path):
    records = {}
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        record = json.loads(line)
        instance = record["instance_id"]
        if instance in records:
            raise ValueError(f"{path}:{number}: duplicate {instance}")
        records[instance] = record
    return records


def write_predictions(path, predictions):
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as tmp:
        for record in predictions.values():
            print(json.dumps(record, ensure_ascii=False), file=tmp)
    Path(tmp.name).replace(path)


def run(input_path, output_path, log_dir=Path("logs")):
    records = read_records(input_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    log_dir = Path(log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / (output_path.stem + ".jsonl")
    if len({p.resolve() for p in (input_path, output_path, log_path)}) != 3:
        raise ValueError("Input, output and log must be distinct files")
    articles = {}

    def article_for(record):
        path = Path(record["article_path"]).resolve()
        key = (path, record["paper_id"])
        if key not in articles:
            paper = load_paper(path, record["paper_id"])
            articles[key] = (paper, ArticleIndex(paper["blocks"]))
        return articles[key]

    failed = 0
    with log_path.open("a", encoding="utf-8") as log:
        fcntl.flock(log, fcntl.LOCK_EX | fcntl.LOCK_NB)
        predictions = read_records(output_path) if output_path.exists() else {}
        if predictions.keys() - records.keys():
            raise ValueError("Output contains IDs outside this input")
        for instance, prediction in predictions.items():
            paper, _ = article_for(records[instance])
            validate_prediction(prediction, paper, expected_instance_id=instance)
        for instance, record in records.items():
            if instance in predictions:
                continue
            trace = {"instance_id": instance, "article_path": record["article_path"]}
            start = monotonic()
            try:
                paper, index = article_for(record)
                print(f"{instance}: searching and checking evidence...", flush=True)
                decision = predict(index, record, trace)
                validate_prediction(decision, paper, expected_instance_id=instance)
            except (OSError, ValueError, KeyError, TypeError) as exc:
                trace["error"] = str(exc)
                failed += 1
                print(f"{instance}: {exc}", file=sys.stderr)
            else:
                trace["prediction"] = decision
            finally:
                trace["seconds"] = round(monotonic() - start, 3)
                print(json.dumps(trace, ensure_ascii=False), file=log, flush=True)
            if "prediction" in trace:
                predictions[instance] = decision
                write_predictions(output_path, predictions)
                print(json.dumps(decision, ensure_ascii=False), flush=True)
    print(f"{len(predictions)}/{len(records)} predictions | {log_path}")
    return int(bool(failed))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run the team's evidence agent from the repository root.")
    parser.add_argument("--method", required=True, choices=["agent"])
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--log-dir", type=Path, default=Path("logs"))
    args = parser.parse_args()
    sys.exit(run(args.input, args.output, args.log_dir))
