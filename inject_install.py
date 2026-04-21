import json

with open('Car_Price_Prediction.ipynb', 'r', encoding='utf-8') as f:
    nb = json.load(f)

install_cell = {
  "cell_type": "code",
  "execution_count": None,
  "metadata": {},
  "outputs": [],
  "source": [
    "# Run this cell FIRST to permanently install the missing packages directly into this specific VS Code kernel!\n",
    "import sys\n",
    "!{sys.executable} -m pip install matplotlib seaborn scikit-learn pandas numpy joblib"
  ]
}

nb['cells'].insert(0, install_cell)

with open('Car_Price_Prediction.ipynb', 'w', encoding='utf-8') as f:
    json.dump(nb, f, indent=1)
