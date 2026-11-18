"""Lazy model dependencies: the data and protocol tools work on CPU alone."""
import json
import re
from pathlib import Path
from .data import qa_prompt
from .io import read_jsonl, fresh_directory, write_json, sha256


def validate_identity(config):
    if not isinstance(config.get("base_model"),str) or not config["base_model"]:
        raise ValueError("Missing base_model")
    if not re.fullmatch(r"[0-9a-f]{40}", config.get("base_revision", "")):
        raise ValueError("base_revision must be an immutable 40-character commit")
    if config.get("tokenizer_revision", config["base_revision"]) != config["base_revision"]:
        raise ValueError("Initial experiment requires matching tokenizer/base revisions")


def load_tokenizer(config, tokenizer_path, kwargs):
    from transformers import AutoTokenizer, PreTrainedTokenizerFast
    if tokenizer_path is not None:
        folder = Path(tokenizer_path)
        metadata = folder / 'tokenizer_config.json'
        if metadata.is_file() and json.loads(metadata.read_text(encoding='utf-8')).get('tokenizer_class') == 'TokenizersBackend':
            # The release stores the complete Rust tokenizer and its special tokens.
            # Transformers 4.x names the generic wrapper PreTrainedTokenizerFast.
            if not (folder / 'tokenizer.json').is_file():
                raise ValueError('Serialized TokenizersBackend release requires tokenizer.json')
            return PreTrainedTokenizerFast.from_pretrained(folder, local_files_only=True)
    return AutoTokenizer.from_pretrained(tokenizer_path or config['base_model'], **kwargs)


def load_base(config, tokenizer_path=None):
    validate_identity(config)
    import torch
    from transformers import AutoModelForCausalLM
    device = config.get("device", "cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.float32 if device == "cpu" else torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    kwargs = {"revision":config["base_revision"],"trust_remote_code":False,
              "local_files_only":config.get("local_files_only",False)}
    tokenizer = load_tokenizer(config, tokenizer_path, kwargs)
    if tokenizer.eos_token_id is None:
        raise ValueError("Tokenizer must define EOS")
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    model = AutoModelForCausalLM.from_pretrained(config["base_model"], dtype=dtype, **kwargs)
    model.config.pad_token_id = tokenizer.pad_token_id
    model.to(device)
    return model, tokenizer


def encode_qa(row, tokenizer, max_length):
    # The same separately tokenized prompt is used at inference time.
    prefix = tokenizer.encode(qa_prompt(row["question"]), add_special_tokens=True)
    answer = tokenizer.encode(" "+row["answers"][0], add_special_tokens=False) + [tokenizer.eos_token_id]
    if len(prefix)+len(answer) > max_length:
        raise ValueError(f"Answer would truncate for {row['question_id']}")
    return {"input_ids":prefix+answer,"attention_mask":[1]*(len(prefix)+len(answer)),
            "labels":[-100]*len(prefix)+answer}


class QACollator:
    def __init__(self, pad_id):
        self.pad_id = pad_id

    def __call__(self, rows):
        import torch
        length = max(len(r["input_ids"]) for r in rows)
        result = {}
        for key,padding in (("input_ids",self.pad_id),("attention_mask",0),("labels",-100)):
            result[key] = torch.tensor([r[key]+[padding]*(length-len(r[key])) for r in rows])
        return result


def train(config, train_path, dev_path, output):
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import Trainer, TrainingArguments, set_seed
    from .data import validate_qa
    train_rows, dev_rows = read_jsonl(train_path), read_jsonl(dev_path)
    if not train_rows or not dev_rows:
        raise ValueError("Train and dev records required")
    # Caller validates the complete split set so held-out retention facts are checked.
    if any(r.get("split") != "train" for r in train_rows) or any(r.get("split") != "dev" for r in dev_rows):
        raise ValueError("Train/dev input split mismatch")
    if any(r.get("reviewed") is not True for r in train_rows+dev_rows):
        raise ValueError("Unreviewed QA")
    if {r["book_id"] for r in train_rows+dev_rows} != {config["book_id"]}:
        raise ValueError("Training mixes domains or configured book differs")
    set_seed(config.get("seed",42))
    model, tokenizer = load_base(config)
    length = config.get("max_length",1024)
    train_tokens = [encode_qa(r,tokenizer,length) for r in train_rows]
    dev_tokens = [encode_qa(r,tokenizer,length) for r in dev_rows]
    lora = config.get("lora",{})
    targets = lora.get("target_modules",["q_proj","k_proj","v_proj","o_proj"])
    if not set(targets).issubset({n.rsplit('.',1)[-1] for n,_ in model.named_modules()}):
        raise ValueError("LoRA targets absent in model")
    model = get_peft_model(model,LoraConfig(task_type="CAUSAL_LM",revision=config['base_revision'],r=lora.get("r",16),
               lora_alpha=lora.get("alpha",32),lora_dropout=lora.get("dropout",.05),target_modules=targets,bias="none"))
    model.config.use_cache = False
    output = fresh_directory(output)
    gpu = next(model.parameters()).device.type == "cuda"
    args = TrainingArguments(output_dir=str(output/'checkpoints'),
        per_device_train_batch_size=config.get("batch_size",1),per_device_eval_batch_size=1,
        gradient_accumulation_steps=config.get("gradient_accumulation_steps",8),
        learning_rate=config.get("learning_rate",1e-4),num_train_epochs=config.get("epochs",2),
        max_steps=config.get("max_steps",-1),eval_strategy="epoch",save_strategy="epoch",
        load_best_model_at_end=True,metric_for_best_model="eval_loss",greater_is_better=False,
        save_total_limit=2,gradient_checkpointing=True,gradient_checkpointing_kwargs={"use_reentrant":False},
        bf16=gpu and torch.cuda.is_bf16_supported(),fp16=gpu and not torch.cuda.is_bf16_supported(),
        optim="adamw_torch",report_to="none",seed=config.get("seed",42),logging_steps=1)
    trainer = Trainer(model=model,args=args,train_dataset=train_tokens,eval_dataset=dev_tokens,
                      data_collator=QACollator(tokenizer.pad_token_id),processing_class=tokenizer)
    trainer.train()
    trainer.model.save_pretrained(output/'adapter',safe_serialization=True)
    tokenizer.save_pretrained(output/'tokenizer')
    write_json(output/'training_manifest.json',{"schema_version":1,"config":config,"train_sha256":sha256(train_path),
               "dev_sha256":sha256(dev_path),"train_records":len(train_rows),"dev_records":len(dev_rows),
               "log_history":trainer.state.log_history,"synthetic":all(r.get("synthetic",False) for r in train_rows)})
    return {"output":str(output),"train_records":len(train_rows),"dev_records":len(dev_rows)}


def provider(model, tokenizer, max_input_tokens=4096, add_special_tokens=True):
    import torch
    model.eval()
    def generate(prompt, config):
        encoded = tokenizer(prompt,return_tensors="pt",return_token_type_ids=False,
                            add_special_tokens=add_special_tokens)
        if encoded["input_ids"].shape[1] > max_input_tokens:
            raise ValueError("Prompt exceeds worker context limit")
        if encoded["input_ids"].shape[1]+config["max_new_tokens"] > model.config.max_position_embeddings:
            raise ValueError("Prompt plus continuation exceeds model context")
        encoded = {k:v.to(next(model.parameters()).device) for k,v in encoded.items()}
        with torch.inference_mode():
            out = model.generate(**encoded,max_new_tokens=config["max_new_tokens"],do_sample=False,
                                 pad_token_id=tokenizer.pad_token_id,eos_token_id=tokenizer.eos_token_id)
        prefix = encoded["input_ids"].shape[1]
        text = tokenizer.decode(out[0,prefix:],skip_special_tokens=True).strip()
        return text, {"input_tokens":prefix,"output_tokens":int(out.shape[1]-prefix)}
    return generate


def integrate(config, book01, acquired, output, method="ties", weights=(1.,1.), density=.5,
              svd_rank=None):
    from .merge_options import merge_options
    options = merge_options(method, weights, density, svd_rank)
    from peft import PeftModel
    from .release import check_adapter, compatible_adapters
    configs = [check_adapter(p,config) for p in (book01,acquired)]
    compatible_adapters(*configs)
    model, tokenizer = load_base(config)
    if method in {'svd', 'ties_svd'}:
        # torch.linalg.svd does not support half/bfloat16. Record the deliberate
        # float32 compute condition instead of silently running an invalid SVD.
        model = model.float()
    if method == "direct":
        model = PeftModel.from_pretrained(model,acquired,adapter_name="combined",is_trainable=False)
    else:
        model = PeftModel.from_pretrained(model,book01,adapter_name="book01",is_trainable=False)
        model.load_adapter(acquired,adapter_name="acquired",is_trainable=False)
        if method in {'svd', 'ties_svd'}:
            from .merge_scaling import normalize_lora_scaling
            normalize_lora_scaling(model, ['book01', 'acquired'])
        model.add_weighted_adapter(["book01","acquired"],list(weights),"combined",**options)
    model.set_adapter("combined")
    output = fresh_directory(output)
    model.save_pretrained(output,selected_adapters=["combined"],safe_serialization=True)
    tokenizer.save_pretrained(output/'tokenizer')
    write_json(output/'integration_manifest.json',{"schema_version":1,"config":config,"method":method,
                "weights":list(weights),"density":density,"svd_rank":svd_rank,
                "output_rank":model.peft_config['combined'].r,
                "merge_compute_dtype":str(next(model.parameters()).dtype),
                "merge_options":options,
                "svd_input_scale_normalized":method in {'svd','ties_svd'},
                "book01_sha256":sha256(Path(book01)/'adapter_model.safetensors'),
                "acquired_sha256":sha256(Path(acquired)/'adapter_model.safetensors')})
    return {"adapter_path":str(output/'combined')}
