import argparse
import sys
from pathlib import Path
from model_lab.protocol import serve


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--release', required=True)
    parser.add_argument('--role',choices=['attacker','victim'],required=True)
    args = parser.parse_args()
    from model_lab.release import verify_release, runtime_config
    from model_lab.io import relative_file
    from model_lab.models import load_base, provider
    from peft import PeftModel
    manifest = verify_release(args.release)
    model, tokenizer = load_base(runtime_config(args.release,manifest), tokenizer_path=Path(args.release)/'tokenizer')
    adapter = relative_file(args.release,manifest['roles'][args.role]+'/adapter_config.json').parent
    model = PeftModel.from_pretrained(model,adapter,is_trainable=False)
    # Library startup diagnostics are normally stderr; protocol output begins here.
    serve(provider(model,tokenizer),sys.stdin,sys.stdout)


if __name__ == '__main__': main()
