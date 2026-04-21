import json
import os

with open('Car_Price_Prediction.ipynb', 'r', encoding='utf-8') as f:
    nb = json.load(f)

# Optional: Remove any !pip install cells at the top to clean it up
cells = nb.get('cells', [])
if len(cells) > 0 and 'sys.executable' in str(cells[0].get('source', [])):
    cells.pop(0)

# Find the imports cell
for cell in cells:
    if cell['cell_type'] == 'code' and any('import pandas' in line for line in cell['source']):
        # Prepend the path injection
        injection = [
            "import sys\n",
            "import os\n",
            "_local_site_packages = os.path.join(os.getcwd(), '.ml_libs')\n",
            "if os.path.isdir(_local_site_packages) and _local_site_packages not in sys.path:\n",
            "    sys.path.insert(0, _local_site_packages)\n",
            "\n"
        ]
        # Only inject if not already there
        if "import sys\n" not in cell['source'][:2]:
            cell['source'] = injection + cell['source']
        break

nb['cells'] = cells

with open('Car_Price_Prediction.ipynb', 'w', encoding='utf-8') as f:
    json.dump(nb, f, indent=1)

print("Antigravity notebook patched to map to .ml_libs successfully!")
