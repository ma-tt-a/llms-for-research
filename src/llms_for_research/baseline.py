"""One independent generation per claim. Input, retrieval and output validation are offline."""
import fcntl
import hashlib
import json
import os
import re
import sys
import tempfile
import time
from pathlib import Path

from . import validation
from .bm25 import bm25
from .paper_loader import load_paper
from .validation import VERDICTS

ROOT = Path(__file__).resolve().parents[2]
MODEL = "Qwen/Qwen3.5-9B"
REVISION = "c202236235762e1c871ad0ccb60c8ee5ba337b9a"
PROMPT = ROOT / "prompts/baseline.txt"


def check_inputs(path, *, paper_loader=None):
    """Load and validate each article once for all claims that cite it."""
    loader = load_paper if paper_loader is None else paper_loader
    cases = []
    papers = {}
    rows = validation.read_jsonl(path)
    if not rows:
        raise ValueError(f"{path}: empty inputs")

    for line_no, row in enumerate(rows, 1):
        try:
            validation.validate_claim_input(row)
            pid = row["paper_id"]
            paper_path = (ROOT / row["article_path"]).resolve()
            if paper_path not in papers:
                paper = loader(paper_path, pid)
                papers[paper_path] = validation.validate_paper(paper, pid)
            paper = papers[paper_path]
            if paper["paper_id"] != pid:
                raise ValueError(f"paper_id mismatch for {paper_path}")
            cases.append((row, paper))
        except (OSError, ValueError) as exc:
            raise ValueError(f"{path}:{line_no}: {exc}") from exc
    return cases


def block_text(b):
    heading = f"[{b['bid']}] p.{b['page']} | {b['section']} | {b['kind']}"
    if b.get("label"):
        heading += " | " + b["label"]
    return heading + "\n" + b["text"]


def render_chat(tokenizer, instruction, user):
    # CUB quotes literal Qwen chat delimiters in its appendix. Keep them inside the user turn.
    user = user.replace("<|", r"\u003c|")
    messages = [{"role": "system", "content": instruction}, {"role": "user", "content": user}]
    prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                           enable_thinking=False)
    return prompt, tokenizer.encode(prompt, add_special_tokens=False)


def fit_blocks(tokenizer, formatted, order, budget):
    chosen = []
    for i in order:
        size = len(tokenizer.encode(formatted[i] + "\n\n", add_special_tokens=False))
        if size <= budget:
            chosen.append(i)
            budget -= size
    return chosen


def context(tokenizer, instruction, row, paper, budget):
    blocks = paper["blocks"]
    formatted = [block_text(b) for b in blocks]

    def render(indices):
        article = "\n\n".join(formatted[i] for i in indices)
        user = f"Paper: {paper['title']}\n\n{article}\n\nInstance ID: {row['instance_id']}\nClaim: {row['claim']['text']}"
        return render_chat(tokenizer, instruction, user)

    indices = list(range(len(blocks)))
    prompt, ids = render(indices)
    if len(ids) <= budget:
        return prompt, ids, [b["bid"] for b in blocks], "full"
    _, empty = render([])
    chosen = fit_blocks(tokenizer, formatted, bm25(row["claim"]["text"], blocks), budget - len(empty))
    # Retokenize the exact final chat, accounting for merges across block boundaries.
    while chosen:
        indices = sorted(chosen)
        prompt, ids = render(indices)
        if len(ids) <= budget:
            return prompt, ids, [blocks[i]["bid"] for i in indices], "bm25"
        chosen.pop()
    raise ValueError(f"{row['instance_id']}: no complete block fits the context budget")


def canonical_bid(value, cid, bids):
    if not isinstance(value, str) or value in bids:
        return value
    prefix = re.escape(cid.rpartition("_")[0])
    match = re.fullmatch(rf"(?:b|{prefix}_)([0-9]+)", value)
    if match is None:
        return value
    number = match[1].lstrip("0")
    candidates = [bid for bid in bids if re.fullmatch(r"b[0-9]+", bid) and bid[1:].lstrip("0") == number]
    return candidates[0] if len(candidates) == 1 else value


def prediction(raw, cid, bids, paper=None):
    # A single Markdown code fence changes presentation only. The verbatim reply stays in the log.
    fenced = re.fullmatch(r"```(?:json)?[ \t]*\n(.*?)\n```", raw.strip(), flags=re.DOTALL | re.IGNORECASE)
    source = fenced[1] if fenced else raw
    try:
        obj = validation.parse_json(source)
    except json.JSONDecodeError as exc:
        # Quote a bare explanation only when it is a single line and the final field.
        match = re.search(r'^[ \t]*"rationale_short"[ \t]*:[ \t]*(?P<value>[^\W\d_][^\r\n]*)\r?\n[ \t]*\}\s*\Z',
                          source, flags=re.MULTILINE)
        if match is None or exc.pos != match.start("value"):
            raise
        start, end = match.span("value")
        source = source[:start] + json.dumps(match["value"].rstrip(), ensure_ascii=False) + source[end:]
        obj = validation.parse_json(source)
    if isinstance(obj, dict) and isinstance(obj.get("predicted_eids"), list):
        obj["predicted_eids"] = [canonical_bid(value, cid, bids) for value in obj["predicted_eids"]]
    return validation.validate_prediction(obj, paper, expected_instance_id=cid, allowed_bids=bids)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def json_bytes(obj):
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, allow_nan=False).encode("utf-8")


def publish(path, data):
    """Atomically create an immutable file, tolerating an identical previous publication."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent) as tmp:
        tmp.write(data)
        tmp.flush()
        os.fsync(tmp.fileno())
        try:
            os.link(tmp.name, path)
        except FileExistsError:
            if path.read_bytes() != data:
                raise ValueError(f"{path} already exists with different content")


class Qwen:
    def __init__(self, args):
        import accelerate
        import torch
        import transformers
        from huggingface_hub import snapshot_download

        device = args.device
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
        if device == "cuda" and not torch.cuda.is_available():
            raise ValueError("CUDA is unavailable. Select a GPU accelerator for this run.")
        if device == "cuda":
            dtype = torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16
        else:
            dtype = torch.float32 if device == "cpu" else torch.float16
        load_options = {}
        bnb_version = None
        quantization = args.quantization
        if quantization == "auto":
            quantization = "nf4" if device == "cuda" else "none"
        if quantization == "nf4":
            if device != "cuda":
                raise ValueError("NF4 requires a CUDA GPU in this pipeline")
            import bitsandbytes

            bnb_version = bitsandbytes.__version__
            load_options["quantization_config"] = transformers.BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=dtype)

        if args.model_dir:
            source = args.model_dir.resolve()
            if not source.is_dir():
                raise ValueError(f"missing local snapshot: {source}")
        else:
            source = Path(snapshot_download(MODEL, revision=args.revision, allow_patterns=[
                "*.safetensors", "*.json", "*.jinja", "merges.txt", "tokenizer.model"]))
        cfg = transformers.AutoConfig.from_pretrained(source, local_files_only=True)
        if cfg.model_type != "qwen3_5" or cfg.text_config.hidden_size != 4096:
            raise ValueError("expected a Qwen3.5-9B checkpoint")
        if args.context > cfg.text_config.max_position_embeddings:
            raise ValueError("context exceeds the checkpoint's supported length")
        self.tokenizer = transformers.AutoTokenizer.from_pretrained(source, local_files_only=True)
        self.model = transformers.Qwen3_5ForConditionalGeneration.from_pretrained(
            source, dtype=dtype, device_map={"": device}, attn_implementation="sdpa",
            local_files_only=True, **load_options).eval()
        self.device = device
        self.torch = torch
        # A Hub snapshot directory names the exact revision. For custom directories also
        # fingerprint the files, so replacing weights cannot silently mix runs on resume.
        if args.model_dir:
            weights = {}
            for file in sorted(source.glob("*.safetensors")):
                with file.open("rb") as stream:
                    weights[file.name] = hashlib.file_digest(stream, "sha256").hexdigest()
        else:
            weights = None
        self.info = dict(model=MODEL, snapshot=source.name, local_weight_sha256=weights,
                         config_sha256=digest((source / "config.json").read_bytes()),
                         tokenizer_sha256=digest(self.tokenizer.backend_tokenizer.to_str().encode()),
                         chat_template_sha256=digest(json_bytes(self.tokenizer.chat_template)),
                         quantization=quantization, bitsandbytes=bnb_version, attention="sdpa",
                         gpu=torch.cuda.get_device_name() if device == "cuda" else None,
                         cuda=torch.version.cuda if device == "cuda" else None,
                         dtype=str(dtype), device=device, torch=torch.__version__,
                         transformers=transformers.__version__, accelerate=accelerate.__version__)

    def generate(self, ids, limit):
        torch = self.torch
        with torch.inference_mode():
            inputs = torch.tensor([ids], device=self.device)
            result = self.model.generate(input_ids=inputs, attention_mask=torch.ones_like(inputs),
                                         do_sample=False, num_beams=1, max_new_tokens=limit)
        generated = result[0, len(ids):].tolist()
        answer = self.tokenizer.decode(generated, skip_special_tokens=True, clean_up_tokenization_spaces=False)
        return answer, generated


def generate_record(model, prompt, tokens, limit):
    start = time.monotonic()
    answer, generated = model.generate(tokens, limit)
    return dict(prompt=prompt, raw_text=answer, output_token_ids=generated, input_tokens=len(tokens),
                output_tokens=len(generated), seconds=round(time.monotonic() - start, 3))


def run(args, cases):
    args.log_dir.mkdir(parents=True, exist_ok=True)
    with (args.log_dir / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run_locked(args, cases)


def run_locked(args, cases):
    previous = args.resume_from
    if previous is not None and not (previous / "run.json").is_file():
        raise ValueError(f"missing run.json in checkpoint directory: {previous}")
    model = Qwen(args)
    instruction = PROMPT.read_text(encoding="utf-8").strip()
    manifest = dict(**model.info, context_window=args.context, max_new_tokens=args.max_new_tokens,
                    method="baseline", do_sample=False, enable_thinking=False,
                    selection="full, else BM25(k1=1.2,b=0.75)",
                    prompt_sha256=digest(instruction.encode()), inputs_sha256=digest(args.input.read_bytes()),
                    instance_ids=[r["instance_id"] for r, _ in cases],
                    code_sha256=digest(Path(__file__).read_bytes()),
                    retrieval_sha256=digest(Path(__file__).with_name("bm25.py").read_bytes()),
                    validation_sha256=digest(Path(validation.__file__).read_bytes()),
                    paper_sha256={r["article_path"]: digest(json_bytes(p)) for r, p in cases})
    manifest_bytes = json_bytes(manifest) + b"\n"
    if previous is not None and (previous / "run.json").read_bytes() != manifest_bytes:
        raise ValueError(f"checkpoint at {previous} uses different settings, inputs, model or runtime")
    publish(args.log_dir / "run.json", manifest_bytes)
    rows, invalid = [], []
    for row, paper in cases:
        cid = row["instance_id"]
        path = args.log_dir / (cid + ".response.json")
        if previous is not None and (previous / path.name).is_file():
            publish(path, (previous / path.name).read_bytes())
        if not path.exists():
            prompt, tokens, bids, mode = context(model.tokenizer, instruction, row, paper,
                                                  args.context - args.max_new_tokens)
            print(f"{cid}: {mode}, {len(bids)}/{len(paper['blocks'])} blocks, {len(tokens)} tokens", flush=True)
            record = generate_record(model, prompt, tokens, args.max_new_tokens)
            record.update(instance_id=cid, paper_id=row["paper_id"], llm_calls=1, selection=mode,
                          selected_bids=bids, total_blocks=len(paper["blocks"]),
                          block_fraction=len(bids) / len(paper["blocks"]))
            publish(path, json_bytes(record) + b"\n")
        record = json.loads(path.read_bytes())
        if record["instance_id"] != cid or record["paper_id"] != row["paper_id"]:
            raise ValueError(f"{path}: checkpoint belongs to a different claim or paper")
        try:
            rows.append(prediction(record["raw_text"], cid, set(record["selected_bids"]), paper))
        except ValueError as exc:
            invalid.append(f"{cid}: {exc}")
            print(invalid[-1], file=sys.stderr)
    if invalid:
        partial = args.output.with_suffix(".partial.jsonl")
        publish(partial, b"".join(json_bytes(r) + b"\n" for r in rows))
        raise ValueError(f"{len(invalid)} invalid raw responses; originals in {args.log_dir}. "
                         f"{len(rows)} valid predictions in {partial}. Submission JSONL was not published.")
    publish(args.output, b"".join(json_bytes(r) + b"\n" for r in rows))
    print(f"{len(rows)} predictions in {args.output}")
