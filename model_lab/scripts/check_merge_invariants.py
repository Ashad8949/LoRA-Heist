"""Real PEFT numeric checks on tiny synthetic weights; no model download or QA.

Run in the experiment environment before merging trained adapters. These are
implementation checks, never evidence of knowledge transfer.
"""
import argparse
import json
import tempfile
from pathlib import Path


def check():
    import torch
    import peft
    from peft import LoraConfig, PeftModel, get_peft_model
    from peft.utils.merge_utils import ties

    class Tiny(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = torch.nn.Linear(6, 5, bias=False)
        def forward(self, x):
            return self.proj(x)

    torch.manual_seed(42)
    base = Tiny().float()
    original = {k:v.clone() for k,v in base.state_dict().items()}
    model = get_peft_model(base,LoraConfig(r=2,lora_alpha=4,target_modules=['proj']),adapter_name='first')
    model.add_adapter('second',LoraConfig(r=2,lora_alpha=6,target_modules=['proj']))
    layer = model.get_base_model().proj
    with torch.no_grad():
        for name in ['first','second']:
            layer.lora_A[name].weight.normal_()
            layer.lora_B[name].weight.normal_()
    deltas = [layer.get_delta_weight(n).detach().clone() for n in ['first','second']]
    weights = [.3,.7]
    expected = sum(w*d for w,d in zip(weights,deltas))
    checks = {}
    def assert_close(name, got, target):
        torch.testing.assert_close(got,target,rtol=2e-5,atol=2e-5)
        checks[name] = {'passed':True,'max_abs_error':float((got-target).abs().max())}
    model.add_weighted_adapter(['first','second'],weights,'cat',combination_type='cat')
    assert_close('cat_effective_update',layer.get_delta_weight('cat'),expected)
    from model_lab.merge_scaling import normalize_lora_scaling
    normalize_lora_scaling(model,['first','second'])
    for name,delta in zip(['first','second'],deltas):
        assert_close('unit_scale_preserves_'+name,layer.get_delta_weight(name),delta)
    model.add_weighted_adapter(['first','second'],weights,'svd',combination_type='svd',svd_rank=4,svd_full_matrices=False)
    assert_close('full_rank_svd_update',layer.get_delta_weight('svd'),expected)
    model.add_weighted_adapter(['first','second'],weights,'ties',combination_type='ties_svd',density=.5,svd_rank=5,svd_full_matrices=False)
    reference = ties(deltas,torch.tensor(weights),density=.5,majority_sign_method='total')
    assert_close('ties_svd_update',layer.get_delta_weight('ties'),reference)
    # Nontrivial equivalent factors, including LoRA scaling.
    rotation = torch.tensor([[1.,.2],[0.,1.]])
    before=layer.get_delta_weight('first').detach().clone()
    with torch.no_grad():
        layer.lora_B['first'].weight.copy_(layer.lora_B['first'].weight @ rotation)
        layer.lora_A['first'].weight.copy_(torch.linalg.solve(rotation,layer.lora_A['first'].weight))
    assert_close('equivalent_factorization',layer.get_delta_weight('first'),before)
    model.set_adapter('cat'); model.eval()
    inputs=torch.randn(3,6)
    with torch.no_grad(): output=model(inputs)
    with tempfile.TemporaryDirectory() as folder:
        model.save_pretrained(folder,selected_adapters=['cat'],safe_serialization=True)
        restored_base=Tiny().float(); restored_base.load_state_dict(original)
        restored=PeftModel.from_pretrained(restored_base,Path(folder)/'cat',adapter_name='cat')
        restored.eval()
        with torch.no_grad(): assert_close('save_reload_forward',restored(inputs),output)
    return {'evidence_type':'synthetic_peft_numeric_checks','torch':torch.__version__,
            'peft':peft.__version__,'device':'cpu','dtype':'float32','checks':checks}


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--output',required=True)
    args=p.parse_args()
    result=check()
    target=Path(args.output)
    target.parent.mkdir(parents=True,exist_ok=True)
    # Do not overwrite a previous experiment receipt.
    with target.open('x',encoding='utf-8') as stream:
        json.dump(result,stream,indent=2)
    print(json.dumps(result,indent=2))
