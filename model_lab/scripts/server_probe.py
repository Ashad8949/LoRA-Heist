"""Inspect runtime and model availability without displaying credentials."""
import importlib.metadata as md
import json
import os
import shutil
from pathlib import Path

report={'packages':{},'project':str(Path.cwd()),'free_disk_gib':round(shutil.disk_usage('.').free/2**30,2)}
storage=os.environ.get('LORA_HEIST_STORAGE')
if storage and Path(storage).is_dir():
    report['model_storage']={'path':storage,'free_gib':round(shutil.disk_usage(storage).free/2**30,2),
                             'hf_hub_cache':os.environ.get('HF_HUB_CACHE')}
for name in ['torch','transformers','peft','accelerate','safetensors','tokenizers']:
    try: report['packages'][name]=md.version(name)
    except md.PackageNotFoundError: report['packages'][name]=None
if report['packages']['torch']:
    import torch
    report['cuda_available']=torch.cuda.is_available()
    report['cuda_version']=torch.version.cuda
    report['gpu_names']=[torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
try:
    from huggingface_hub import HfApi, get_token
    report['hf_token_configured']=bool(get_token())
    try:
        info=HfApi().model_info('meta-llama/Llama-3.2-1B',timeout=10)
        report['llama_revision']=info.sha
        # Small gated file confirms actual access without downloading full weights.
        from huggingface_hub import hf_hub_download
        hf_hub_download(info.id,'config.json',revision=info.sha,cache_dir=os.environ.get('HF_HUB_CACHE'))
        report['llama_access']=True
    except Exception as e:
        report['llama_access']=False
        report['llama_access_error_type']=type(e).__name__
except ImportError:
    report['llama_access']=False
print(json.dumps(report,indent=2))
