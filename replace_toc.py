import docx

def replace_text_in_doc(docx_file, output_file, replacements):
    doc = docx.Document(docx_file)

    def replace_in_run(run):
        for old_txt, new_txt in replacements.items():
            if old_txt in run.text:
                run.text = run.text.replace(old_txt, new_txt)

    def replace_in_paragraph(paragraph):
        for old_txt, new_txt in replacements.items():
            if old_txt in paragraph.text:
                # If text is spanning across multiple runs, it is complex,
                # we'll do a simple replace on the paragraph's text 
                # but doing so wipes formatting. We try to replace inside runs first.
                for run in paragraph.runs:
                    replace_in_run(run)
                
                # If it's still there (meaning it spanned across runs), wipe and replace paragraph text
                if old_txt in paragraph.text:
                    paragraph.text = paragraph.text.replace(old_txt, new_txt)

    for paragraph in doc.paragraphs:
        replace_in_paragraph(paragraph)

    for table in doc.tables:
        for row in table.rows:
            for cell in row.cells:
                for paragraph in cell.paragraphs:
                    replace_in_paragraph(paragraph)
                    
    doc.save(output_file)

replacements = {
    "1.1 Evolution of HAR Systems and Privacy Concerns": "1.1 Evolution of Automotive Predictive Valuation Systems",
    "1.2 Federated Learning Architectures for HAR": "1.2 Regression Architectures for Price Prediction",
    "1.3 Neural Network Architectures and Performance": "1.3 Ensemble Learning and Random Forest Performance",
    "1.4 Addressing Non-IID Challenges": "1.4 Addressing Data Normalization and Categorical Encoding",
    "1.5 Privacy Mechanisms and Trade-offs": "1.5 Explainable AI (XAI) in Financial Predictions",
    "1.6 Communication Efficiency and Scalability": "1.6 Computational Efficiency of Web Deployment",
    "7.1 Intermediate Techniques of Personalization": "7.1 Dynamic API Market Integrations for Real-Time Pricing",
    "7.2 Multimodal Sensor Fusion and In-the-Wild Validation": "7.2 Expanding XAI Metrics and Interpretability Visualizations",
    "7.3 Mobile Privacy and Adaptive Compression": "7.3 Advanced Hyperparameter Optimization",
    "7.4 Longitudinal Security Analysis": "7.4 Deep Learning and Neural Network Exploration"
}

replace_text_in_doc('Supporting_Material_Converted.docx', 'Supporting_Material_Final.docx', replacements)
print("Replacement Complete")
