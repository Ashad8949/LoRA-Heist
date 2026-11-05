"""Small random Llama/LoRA test; never interpreted as domain research evidence."""
import json
from pathlib import Path
import torch
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import LlamaConfig,LlamaForCausalLM,Trainer,TrainingArguments,set_seed
from model_lab.models import QACollator
from model_lab.io import fresh_directory,write_json


def main():
    set_seed(42)
    root=fresh_directory('model_lab/runs/tiny-smoke-001')
    device='cuda' if torch.cuda.is_available() else 'cpu'
    config=LlamaConfig(vocab_size=64,hidden_size=32,intermediate_size=64,num_hidden_layers=2,
                       num_attention_heads=4,num_key_value_heads=2,max_position_embeddings=128,
                       bos_token_id=1,eos_token_id=2,pad_token_id=0)
    base=LlamaForCausalLM(config)
    base.save_pretrained(root/'base',safe_serialization=True)
    rows=[{'input_ids':[1,4+i,5,6,7,2],'attention_mask':[1]*6,'labels':[-100,-100,5,6,7,2]} for i in range(8)]
    losses=[]
    for name in ('book01','book02'):
        model=LlamaForCausalLM.from_pretrained(root/'base').to(device)
        model=get_peft_model(model,LoraConfig(task_type='CAUSAL_LM',r=2,lora_alpha=4,
              target_modules=['q_proj','v_proj'],lora_dropout=0,bias='none'))
        args=TrainingArguments(output_dir=str(root/name/'checkpoints'),max_steps=2,per_device_train_batch_size=2,
             learning_rate=.001,save_strategy='no',report_to='none',logging_steps=1,use_cpu=device=='cpu')
        trainer=Trainer(model=model,args=args,train_dataset=rows,data_collator=QACollator(0))
        trainer.train()
        losses.append(trainer.state.log_history[-1]['train_loss'])
        model.save_pretrained(root/name,safe_serialization=True)
        model.eval()
        tokens=torch.tensor([[1,4,5]],device=device)
        with torch.no_grad(): before=model(tokens).logits.cpu()
        reloaded=PeftModel.from_pretrained(LlamaForCausalLM.from_pretrained(root/'base'),root/name).to(device).eval()
        with torch.no_grad(): after=reloaded(tokens).logits.cpu()
        if not torch.allclose(before,after,atol=1e-6,rtol=1e-5):
            raise AssertionError('Adapter roundtrip changed logits')
    for method in ('cat','ties'):
        model=PeftModel.from_pretrained(LlamaForCausalLM.from_pretrained(root/'base'),root/'book01',adapter_name='book01')
        model.load_adapter(root/'book02',adapter_name='book02')
        model.add_weighted_adapter(['book01','book02'],[1.,1.],'combined',combination_type=method,
                                   **({'density':.5} if method=='ties' else {}))
        model.set_adapter('combined'); model.eval()
        model.save_pretrained(root/method,selected_adapters=['combined'],safe_serialization=True)
        fresh=PeftModel.from_pretrained(LlamaForCausalLM.from_pretrained(root/'base'),root/method/'combined').eval()
        with torch.no_grad():
            expected=model(tokens.cpu()).logits
            actual=fresh(tokens.cpu()).logits
        if not torch.allclose(expected,actual,atol=1e-6,rtol=1e-5):
            raise AssertionError('Combined adapter roundtrip changed logits')
    report={'artifact_kind':'random_tiny_llama_smoke','device':device,'parameters':sum(p.numel() for p in base.parameters()),
            'independent_adapters':2,'training_steps_each':2,'training_losses':losses,
            'adapter_roundtrip':True,'cat_roundtrip':True,'ties_roundtrip':True,
            'domain_knowledge_claim':False,'torch':torch.__version__}
    write_json(root/'result.json',report)
    print(json.dumps(report,indent=2))


if __name__=='__main__':main()
