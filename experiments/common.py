from pathlib import Path
import collections,random,re,hashlib,json
from model_lab.io import read_jsonl,write_jsonl,write_json,sha256
from tokenizers import Tokenizer
task=Path(__file__).resolve().parent
run=task.parent/'full-book-run'
books=('book01','book02')
def normal(t):return ' '.join(re.findall(r'[a-z0-9]+',t.lower()))
def pages(book):
    cov=json.loads((run/book/'coverage.json').read_text())
    blocks=[r['input_ids'] for r in read_jsonl(run/book/'blocks.jsonl')]
    ids=blocks[0]+[t for block in blocks[1:] for t in block[1:]]
    tok=Tokenizer.from_file(str(run/'tokenizer/tokenizer.json'))
    at=1;ps={}
    for r in cov['pages']:
        n=r['tokens']
        ps[r['page']]=tok.decode(ids[at:at+n]);at+=n+int(n>0)
    assert at==len(ids)
    return ps


# ---- optional backbone override (replication on another base model) ------------
# LH_BASE_MODEL / LH_BASE_REVISION replace the pinned backbone in every script that
# loads it through model_lab.models.load_base; LH_GRAD_CKPT=1 turns on gradient
# checkpointing so larger backbones fit in memory. Unset, nothing changes.
import os as _os
if _os.environ.get("LH_BASE_MODEL"):
    import model_lab.models as _mm
    _orig_load_base = _mm.load_base
    def _load_base(config, tokenizer_path=None):
        config = dict(config, base_model=_os.environ["LH_BASE_MODEL"],
                      base_revision=_os.environ["LH_BASE_REVISION"])
        m, t = _orig_load_base(config, tokenizer_path)
        if _os.environ.get("LH_GRAD_CKPT"):
            m.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            m.enable_input_require_grads()
        return m, t
    _mm.load_base = _load_base
