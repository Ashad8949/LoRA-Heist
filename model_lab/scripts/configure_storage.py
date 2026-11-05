"""Run after /mnt/data/ashad has been created for the SSH user."""
import json
from pathlib import Path
from model_lab.storage import configure

project=Path(__file__).resolve().parents[2]
print(json.dumps(configure(project,'/mnt/data/ashad/LoRA-Heist'),indent=2))
