"""Preserve effective updates while removing PEFT SVD scale ambiguity."""
import math


def normalize_lora_scaling(model, adapters):
    """Absorb ordinary LoRA alpha/r into B, leaving an equivalent unit-scale pair.

    PEFT 0.18 SVD code multiplies the weights by scaling while get_delta_weight
    already includes scaling. Unit-scale input factors avoid double application
    without depending on whether a later PEFT release fixes that behavior.
    Only the in-memory source adapters change; source files are never rewritten.
    """
    import torch
    for name in adapters:
        cfg=model.peft_config[name]
        if (getattr(cfg,'use_dora',False) or getattr(cfg,'use_rslora',False)
                or getattr(cfg,'rank_pattern',{}) or getattr(cfg,'alpha_pattern',{})):
            raise ValueError('SVD normalization supports ordinary uniform-rank LoRA only')
    counts={name:0 for name in adapters}
    with torch.no_grad():
        for layer in model.modules():
            for name in adapters:
                if name in getattr(layer,'lora_embedding_A',{}):
                    raise ValueError('Embedding LoRA is not supported by SVD normalization')
                if name not in getattr(layer,'lora_A',{}):
                    continue
                scale=float(layer.scaling[name])
                if not math.isfinite(scale):
                    raise ValueError('Nonfinite LoRA scale')
                layer.lora_B[name].weight.mul_(scale)
                layer.scaling[name]=1.0
                counts[name]+=1
    if not all(counts.values()):
        raise ValueError('No ordinary LoRA layers found for an input adapter')
    for name in adapters:
        model.peft_config[name].lora_alpha=model.peft_config[name].r
    return counts
