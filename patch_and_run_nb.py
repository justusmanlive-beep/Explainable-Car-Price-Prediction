import json
import subprocess
import sys
import os

nb_path = 'Car_Price_Prediction.ipynb'

with open(nb_path, 'r', encoding='utf-8') as f:
    nb = json.load(f)

for cell in nb.get('cells', []):
    if cell['cell_type'] == 'code':
        new_source = []
        for line in cell['source']:
            # Patch dataset
            line = line.replace("/content/cars_dataset.csv", "used_car.csv")
            # Patch .astype(float) string subtraction bug on quantile
            line = line.replace(
                "df['price'].astype(str).str.replace(r'[^0-9.]', '', regex=True).replace('', '0').astype(float)",
                "pd.to_numeric(df['price'].astype(str).str.replace(r'[^0-9.]', '', regex=True).replace('', '0'), errors='coerce').fillna(0).astype(float)"
            )
            line = line.replace(
                "df['milage'].astype(str).str.replace(r'[^0-9]', '', regex=True).replace('', '0').astype(float)",
                "pd.to_numeric(df['milage'].astype(str).str.replace(r'[^0-9]', '', regex=True).replace('', '0'), errors='coerce').fillna(0).astype(float)"
            )
            new_source.append(line)
        cell['source'] = new_source

with open(nb_path, 'w', encoding='utf-8') as f:
    json.dump(nb, f, indent=1)

print("Notebook patched successfully! Executing...")
sys.stdout.flush()

try:
    env = os.environ.copy()
    env["PYTHONPATH"] = os.path.join(os.getcwd(), ".ml_libs")
    
    cmd = [sys.executable, "-m", "jupyter", "nbconvert", "--to", "notebook", "--execute", "--inplace", nb_path]
    result = subprocess.run(cmd, env=env, capture_output=True, text=True)
    
    print("Execution Finished!")
    if result.returncode == 0:
        print("Success: Notebook fully executed step by step!")
    else:
        print(f"Failed with code {result.returncode}")
        print("STDERR:")
        print(result.stderr[-2000:])  # Print last 2000 chars of stderror
    
except Exception as e:
    print("Error running nbconvert:", e)
