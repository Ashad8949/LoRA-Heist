"""Prepare every extractable PDF page and train one independent causal-LM adapter."""
import argparse
import json
from pathlib import Path

from model_lab.io import fresh_directory, read_jsonl, sha256, write_json, write_jsonl
from model_lab.models import QACollator, load_base


def prepare(args):
    from pypdf import PdfReader
    from tokenizers import Tokenizer

    if args.length < 2:
        raise ValueError("A block needs context and a target")
    tokenizer_file = args.tokenizer / "tokenizer.json"
    tokenizer = Tokenizer.from_file(str(tokenizer_file))
    bos = tokenizer.token_to_id("<|begin_of_text|>")
    eos = tokenizer.token_to_id("<|end_of_text|>")
    if bos is None or eos is None:
        raise ValueError("Expected the Llama 3 tokenizer")
    tokens = [bos]
    pages = []
    for number, page in enumerate(PdfReader(args.pdf).pages, 1):
        text = " ".join((page.extract_text() or "").split())
        ids = tokenizer.encode(text, add_special_tokens=False).ids if text else []
        pages.append({"page": number, "tokens": len(ids)})
        if ids:
            tokens.extend(ids)
            tokens.append(eos)
    if len(tokens) == 1:
        raise ValueError("No extractable text")
    dest = fresh_directory(args.output)
    blocks = dest / "blocks.jsonl"
    # One token of context overlaps so every next-token target is supervised once.
    write_jsonl(blocks, ({"input_ids": tokens[i:i + args.length]}
                         for i in range(0, len(tokens) - 1, args.length - 1)))
    write_json(dest / "coverage.json", {
        "book_id": args.book, "pdf_sha256": sha256(args.pdf), "pages": pages,
        "tokenizer_sha256": sha256(tokenizer_file), "blocks_sha256": sha256(blocks),
        "target_tokens": len(tokens) - 1, "block_length": args.length,
    })


def train(args):
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import Trainer, TrainingArguments, set_seed

    config = json.loads(args.config.read_text())
    config["base_revision"] = args.revision
    coverage = json.loads((args.corpus / "coverage.json").read_text())
    blocks = args.corpus / "blocks.jsonl"
    if (coverage["book_id"] != config["book_id"] or sha256(blocks) != coverage["blocks_sha256"]
            or sha256(args.tokenizer / "tokenizer.json") != coverage["tokenizer_sha256"]):
        raise ValueError("Corpus identity mismatch")
    if not torch.cuda.is_available():
        raise RuntimeError("Full-book training requires a CUDA GPU")
    set_seed(config["seed"])
    model, tokenizer = load_base(config, args.tokenizer)
    if coverage["block_length"] > model.config.max_position_embeddings:
        raise ValueError("Blocks exceed model context")
    model = get_peft_model(model, LoraConfig(task_type="CAUSAL_LM", revision=args.revision,
        r=config["lora"]["r"], lora_alpha=config["lora"]["alpha"],
        lora_dropout=config["lora"]["dropout"], target_modules=config["lora"]["target_modules"]))
    model.config.use_cache = False
    data = read_jsonl(blocks)
    for row in data:
        ids = row["input_ids"]
        row.update(attention_mask=[1] * len(ids), labels=ids)
    if sum(len(r["input_ids"]) - 1 for r in data) != coverage["target_tokens"]:
        raise ValueError("Target count mismatch")
    dest = fresh_directory(args.output)
    training = TrainingArguments(output_dir=str(dest / "checkpoints"), num_train_epochs=1,
        per_device_train_batch_size=config["batch_size"], learning_rate=config["learning_rate"],
        gradient_accumulation_steps=config["gradient_accumulation_steps"], report_to="none",
        gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant": False},
        bf16=torch.cuda.is_bf16_supported(), fp16=not torch.cuda.is_bf16_supported(),
        save_strategy="no", seed=config["seed"])
    trainer = Trainer(model=model, args=training, train_dataset=data,
                      data_collator=QACollator(tokenizer.pad_token_id))
    result = trainer.train()
    model.save_pretrained(dest / "adapter", safe_serialization=True)
    tokenizer.save_pretrained(dest / "tokenizer")
    write_json(dest / "training_manifest.json", {"config": dict(config, epochs=1,
        max_length=coverage["block_length"]), "coverage_sha256": sha256(args.corpus / "coverage.json"),
        "objective": "full-book next-token prediction", "optimizer_steps": result.global_step,
        "metrics": result.metrics})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    prep = modes.add_parser("prepare")
    prep.add_argument("--book", choices=["book01", "book02"], required=True)
    prep.add_argument("--pdf", type=Path, required=True)
    prep.add_argument("--length", type=int, default=1024)
    run = modes.add_parser("train")
    run.add_argument("--config", type=Path, required=True)
    run.add_argument("--revision", required=True)
    run.add_argument("--corpus", type=Path, required=True)
    for sub in (prep, run):
        sub.add_argument("--tokenizer", type=Path, required=True)
        sub.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    (prepare if args.mode == "prepare" else train)(args)
