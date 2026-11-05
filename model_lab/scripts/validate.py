"""Write a reproducible test receipt without relying on terminal summaries."""
import argparse
import importlib.metadata as md
import platform
import sys
import unittest
from datetime import datetime, timezone
from pathlib import Path
from model_lab.io import write_json,sha256

parser=argparse.ArgumentParser();parser.add_argument('--output',required=True);args=parser.parse_args()
package=Path(__file__).resolve().parents[1]
suite=unittest.defaultTestLoader.discover(str(package/'tests'))
result=unittest.TextTestRunner(verbosity=1).run(suite)
versions={}
for name in ('torch','transformers','peft','accelerate'):
    try:versions[name]=md.version(name)
    except md.PackageNotFoundError:versions[name]=None
receipt={'schema_version':1,'timestamp_utc':datetime.now(timezone.utc).isoformat(),'python':platform.python_version(),
         'platform':platform.platform(),'tests_run':result.testsRun,'failures':len(result.failures),
         'errors':len(result.errors),'skipped':len(result.skipped),'successful':result.wasSuccessful(),
         'packages':versions,'source_files':{p.relative_to(package).as_posix():sha256(p)
             for p in sorted((package/'src').rglob('*.py'))}}
write_json(args.output,receipt)
raise SystemExit(0 if result.wasSuccessful() else 1)
