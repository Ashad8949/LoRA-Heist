"""Print the selected deliverable adapter path for one book."""
from common import *
import sys
sel = json.loads((task / 'final_selection.json').read_text())
print(sel[sys.argv[1]]['chosen']['adapter'])
