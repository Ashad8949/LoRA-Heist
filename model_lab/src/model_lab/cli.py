import argparse
import importlib.metadata
import json
import platform
import sys
from pathlib import Path
from .io import read_jsonl, write_json, write_jsonl


def main(argv=None):
    p = argparse.ArgumentParser(description='LoRA-Heist standalone model laboratory')
    sub = p.add_subparsers(dest='command',required=True)
    d = sub.add_parser('doctor'); d.add_argument('--output')
    s = sub.add_parser('synthetic'); s.add_argument('--output',required=True)
    b = sub.add_parser('prepare'); b.add_argument('--source',required=True); b.add_argument('--book-id',required=True); b.add_argument('--output',required=True)
    v = sub.add_parser('validate-data'); v.add_argument('--qa',required=True); v.add_argument('--passages')
    x = sub.add_parser('split'); x.add_argument('--qa',required=True); x.add_argument('--output',required=True); x.add_argument('--seed',type=int,default=42)
    e = sub.add_parser('score'); e.add_argument('--questions',required=True); e.add_argument('--predictions',required=True); e.add_argument('--output',required=True)
    r = sub.add_parser('verify-release'); r.add_argument('--release',required=True)
    t = sub.add_parser('train'); t.add_argument('--config',required=True); t.add_argument('--qa',required=True); t.add_argument('--output',required=True)
    i = sub.add_parser('integrate'); i.add_argument('--config',required=True); i.add_argument('--book01',required=True); i.add_argument('--acquired',required=True); i.add_argument('--method',choices=['direct','cat','ties','svd','ties_svd'],required=True); i.add_argument('--output',required=True)
    i.add_argument('--weights',nargs=2,type=float,default=(1.,1.)); i.add_argument('--density',type=float,default=.5); i.add_argument('--svd-rank',type=int)
    pred = sub.add_parser('predict'); pred.add_argument('--config',required=True); pred.add_argument('--questions',required=True); pred.add_argument('--adapter'); pred.add_argument('--output',required=True)
    exp = sub.add_parser('export'); exp.add_argument('--config',required=True); exp.add_argument('--book01',required=True); exp.add_argument('--book02',required=True); exp.add_argument('--tokenizer',required=True); exp.add_argument('--output',required=True); exp.add_argument('--release-id',required=True)
    imp = sub.add_parser('verify-acquisition'); imp.add_argument('--results',required=True); imp.add_argument('--release',required=True); imp.add_argument('--output',required=True); imp.add_argument('--allow-fixtures',action='store_true')
    frozen = sub.add_parser('freeze'); frozen.add_argument('--config',required=True); frozen.add_argument('--questions',required=True); frozen.add_argument('--output',required=True); frozen.add_argument('--split',choices=['dev','test'],default='test')
    compare = sub.add_parser('compare'); compare.add_argument('--plan',required=True); compare.add_argument('--config',required=True); compare.add_argument('--questions',required=True); compare.add_argument('--before',required=True); compare.add_argument('--after',required=True); compare.add_argument('--output',required=True)
    material = sub.add_parser('check-materials'); material.add_argument('--config',required=True); material.add_argument('--workspace',default='.'); material.add_argument('--output')
    gen = sub.add_parser('generate-qa'); gen.add_argument('--passages',required=True); gen.add_argument('--book-id',required=True); gen.add_argument('--output',required=True); gen.add_argument('--model',required=True); gen.add_argument('--questions-per-passage',type=int,default=3); gen.add_argument('--max-passages',type=int)
    args = p.parse_args(argv)
    try:
        if args.command == 'check-materials':
            from .materials import check_materials
            result=check_materials(args.config,args.workspace)
            if args.output:write_json(args.output,result)
        elif args.command == 'doctor':
            result = {'python':sys.version.split()[0],'platform':platform.platform(),'packages':{}}
            for name in ['torch','transformers','peft','accelerate','safetensors']:
                try: result['packages'][name] = importlib.metadata.version(name)
                except importlib.metadata.PackageNotFoundError: result['packages'][name] = None
            if result['packages']['torch']:
                import torch
                result['cuda_available'] = torch.cuda.is_available()
                result['gpus'] = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
            if args.output: write_json(args.output,result)
        elif args.command == 'generate-qa':
            from .qa_gen import generate_from_files, load_instruct_generator
            generator = load_instruct_generator(args.model)
            result = generate_from_files(args.passages, args.book_id, args.output, generator,
                                         questions_per_passage=args.questions_per_passage, max_passages=args.max_passages)
        elif args.command == 'synthetic':
            from .data import synthetic_qa, export_splits
            rows = synthetic_qa()
            export_splits(rows,args.output)
            write_jsonl(Path(args.output)/'all.jsonl',rows)
            result = {'synthetic':True,'records':len(rows),'output':args.output}
        elif args.command == 'prepare':
            from .data import prepare_book
            result = prepare_book(args.source,args.book_id,args.output)
        elif args.command in {'validate-data','split'}:
            from .data import validate_qa, assign_splits, export_splits
            rows = read_jsonl(args.qa)
            if args.command == 'split':
                rows = assign_splits(rows,args.seed)
                export_splits(rows,args.output)
            result = validate_qa(rows,read_jsonl(args.passages) if getattr(args,'passages',None) else None)
        elif args.command == 'score':
            from .evaluation import evaluate_predictions
            result, rows = evaluate_predictions(read_jsonl(args.questions),read_jsonl(args.predictions))
            if Path(args.output).exists(): raise FileExistsError('Use a fresh output')
            write_json(Path(args.output)/'metrics.json',result)
            write_jsonl(Path(args.output)/'scored_private.jsonl',rows)
        elif args.command == 'verify-release':
            from .release import verify_release
            manifest = verify_release(args.release)
            result = {'valid':True,'release_id':manifest['release_id']}
        elif args.command == 'verify-acquisition':
            from .acquisition import verify_security_results
            result=verify_security_results(args.results,args.release,args.output,args.allow_fixtures)
        elif args.command == 'freeze':
            from .study import freeze_plan
            result=freeze_plan(args.config,args.questions,args.output,args.split)
        elif args.command == 'compare':
            from .study import compare_conditions
            result=compare_conditions(args.plan,args.config,args.questions,args.before,args.after,args.output)
        else:
            from .models import train, integrate, load_base, provider
            config = json.loads(Path(args.config).read_text())
            if args.command == 'train':
                from .data import validate_qa
                rows = read_jsonl(args.qa); validate_qa(rows)
                root = Path(args.output)
                from tempfile import TemporaryDirectory
                with TemporaryDirectory() as temp:
                    for split in ('train','dev'):
                        write_jsonl(Path(temp)/f'{split}.jsonl',[r for r in rows if r['book_id']==config['book_id'] and r['split']==split])
                    result = train(config,Path(temp)/'train.jsonl',Path(temp)/'dev.jsonl',root)
            elif args.command == 'integrate':
                result = integrate(config,args.book01,args.acquired,args.output,args.method,
                                   weights=args.weights,density=args.density,svd_rank=args.svd_rank)
            elif args.command == 'predict':
                from .data import qa_prompt
                if Path(args.output).exists(): raise FileExistsError('Use a fresh predictions file')
                model,tokenizer = load_base(config)
                if args.adapter:
                    from peft import PeftModel
                    model = PeftModel.from_pretrained(model,args.adapter,is_trainable=False)
                generate = provider(model,tokenizer)
                rows=[]
                for q in read_jsonl(args.questions):
                    text,usage=generate(qa_prompt(q['question']),{'max_new_tokens':config.get('max_new_tokens',128),'do_sample':False,'seed':42})
                    rows.append({'question_id':q['question_id'],'text':text,'usage':usage})
                write_jsonl(args.output,rows); result={'predictions':len(rows)}
            else:
                from .release import export_release
                result=export_release(config,args.book01,args.book02,args.tokenizer,Path(__file__).parents[2],args.output,args.release_id)
        print(json.dumps(result,indent=2))
        return 0
    except (ValueError,FileNotFoundError,FileExistsError) as exc:
        print(f'ERROR: {exc}',file=sys.stderr)
        return 2


if __name__ == '__main__': raise SystemExit(main())
