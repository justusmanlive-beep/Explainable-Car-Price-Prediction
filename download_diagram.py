import base64
import zlib
import urllib.request
import os

mermaid_code = """
graph LR
    classDef green fill:#d5e8d4,stroke:#82b366,stroke-width:2px;
    classDef blue fill:#dae8fc,stroke:#6c8ebf,stroke-width:2px;
    classDef yellow fill:#fff2cc,stroke:#d6b656,stroke-width:2px;
    classDef pink fill:#f8cecc,stroke:#b85450,stroke-width:2px;
    
    A[(Raw Dataset<br>used_cars.csv)]:::green --> B[Data Preprocessing<br>Clean nulls, extract numbers]:::blue
    B --> C[Feature Engineering<br>One-hot encoding, scaling]:::blue
    C --> D{Data Split}:::yellow
    D -->|80% train| E[Model Training<br>Linear / Lasso / Random Forest]:::blue
    D -->|20% test| F[Model Evaluation<br>MAE, RMSE, R-squared]:::blue
    E --> F
    F --> X[Explainable AI Engine<br>Feature Impact Translation]:::yellow
    F --> G[Save Best Model<br>RandomForestModel.pkl]:::blue
    X --> G
    G --> H[Web Deployment<br>Flask Application]:::blue
    H --> I([User Web Interface<br>Interactive Analytics Dashboard]):::pink
    I -->|User inputs car features| J[Live Prediction Algorithm]:::blue
    J -->|Returns Price & XAI Transparency| I
"""

def generate_kroki_url(diagram_code, diagram_type="mermaid", output_format="png"):
    data = diagram_code.encode('utf-8')
    compressed = zlib.compress(data, 9)
    encoded = base64.urlsafe_b64encode(compressed).decode('utf-8')
    return f"https://kroki.io/{diagram_type}/{output_format}/{encoded}"

try:
    print("Generating flowchart image...")
    url = generate_kroki_url(mermaid_code.strip())
    output_path = os.path.join(os.getcwd(), "Architecture_Diagram_Final.png")
    
    req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0'})
    with urllib.request.urlopen(req) as response, open(output_path, 'wb') as out_file:
        out_file.write(response.read())
        
    print(f"SUCCESS: Saved successfully to {output_path}")
except Exception as e:
    print(f"Error: {str(e)}")
