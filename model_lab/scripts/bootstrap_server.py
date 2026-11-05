"""Create a project-local environment using a verified existing GPU runtime."""
import subprocess
import sys
from pathlib import Path

root=Path('/home/siddhant/ashad/LoRA-Heist')
if Path.cwd().resolve()!=root:
    raise SystemExit('Run only in the named LoRA-Heist project directory')
venv=root/'.venv'
if sys.version_info < (3,10):
    raise SystemExit('Use a Python 3.10+ GPU runtime')
if venv.exists():
    version=subprocess.check_output([str(venv/'bin/python'),'-c','import sys; print(sys.version_info.major,sys.version_info.minor)'],text=True).strip()
    if version!='%s %s' % sys.version_info[:2]:
        backup=root/'.venv-incompatible-first-attempt'
        if backup.exists(): raise SystemExit('Existing incompatible environment needs review')
        venv.rename(backup)
if not venv.exists():
    subprocess.run([sys.executable,'-m','venv','--system-site-packages',str(venv)],check=True)
python=venv/'bin/python'
subprocess.run([str(python),'-m','pip','install','--no-cache-dir','peft==0.18.1','accelerate==1.12.0','-e',str(root/'model_lab')],check=True)
freeze=subprocess.check_output([str(python),'-m','pip','freeze'],text=True)
(root/'model_lab/requirements.server.lock.txt').write_text('\n'.join(line for line in freeze.splitlines()
    if not line.startswith('-e ') and 'lora-heist-model-lab' not in line)+'\n')
