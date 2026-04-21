import collections 
import collections.abc
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor

# Create presentation
prs = Presentation()

# Layouts
TITLE_SLIDE_LAYOUT = 0
BULLET_SLIDE_LAYOUT = 1
SECTION_HEADER_LAYOUT = 2

# Helper function
def add_slide(prs, layout, title, content_list):
    slide = prs.slides.add_slide(prs.slide_layouts[layout])
    title_shape = slide.shapes.title
    title_shape.text = title
    if hasattr(slide.shapes, "placeholders") and len(slide.shapes.placeholders) > 1:
        body_shape = slide.shapes.placeholders[1]
        tf = body_shape.text_frame
        for i, text in enumerate(content_list):
            if i == 0:
                tf.text = text
            else:
                p = tf.add_paragraph()
                if text.startswith("  - "):
                    p.text = text[4:]
                    p.level = 1
                else:
                    p.text = text
                    p.level = 0
    return slide

# Slide 1: Title
slide1 = prs.slides.add_slide(prs.slide_layouts[TITLE_SLIDE_LAYOUT])
title = slide1.shapes.title
subtitle = slide1.placeholders[1]
title.text = "Explainable and Fair Machine Learning System for Used Car Price Prediction"
subtitle.text = "Master's Project Presentation\n\nMuhammad Usman\nSupervisor: Muhammed Sihan Haroon\nDept. of Computing, Ulster University"

# Slide 2: Problem Statement 
add_slide(prs, BULLET_SLIDE_LAYOUT, "Problem Statement", [
    "Accurate pricing is essential for buyers, sellers, and online automobile marketplaces.",
    "Traditional Manual Methods Fail:",
    "  - Rely heavily on basic visual inspection or simple broad rules.",
    "  - Cannot mathematically scale to thousands of hyper-specific trim levels.",
    "The 'Black-Box' AI Problem:",
    "  - While ML significantly increases accuracy, complex algorithms lack transparency.",
    "  - Users and buyers struggle to trust predictions they cannot decipher mathematically."
])

# Slide 3: Project Aims & Research Questions (From Proposal)
add_slide(prs, BULLET_SLIDE_LAYOUT, "Project Aim & Research Questions", [
    "Aim: To design an explainable machine learning system using regression models focused on accuracy, transparency, and practical usability.",
    "RQ1: How accurately can Linear Regression and Lasso Regression predict real-world prices?",
    "RQ2: Which vehicle features have the greatest influence on the predicted price?",
    "RQ3: How can interpretability actively improve user trust?",
    "RQ4: What are the ultimate statistical limitations of simple regression models in pricing?"
])

# Slide 4: Data Matrix & Preprocessing Methodology
add_slide(prs, BULLET_SLIDE_LAYOUT, "Methodology: Data Preprocessing", [
    "Dataset: 3,700+ record 'Used Car Price Prediction' Public Kaggle Dataset (by taeef najib).",
    "Data Sanitization:",
    "  - Missing value imputation and Regex cleaning for noisy alphanumeric strings.",
    "Anomaly Protection (Outliers):",
    "  - Interquartile Range (IQR) technique mathematically applied at 25%-75% quartiles.",
    "Curse of Dimensionality Solution:",
    "  - Intense one-hot encoding generating a highly detailed 1,480+ parameter matrix.",
    "  - Numerical features standard-scaled for balanced vector gradient descent."
])

# Slide 5: Machine Learning Architecture
add_slide(prs, BULLET_SLIDE_LAYOUT, "Machine Learning Architecture", [
    "80/20 Train-Test split enforcing strict scientific hold-out evaluation.",
    "Baseline Model (Linear Regression):",
    "  - Provides transparent, weighted coefficients.",
    "  - Highly susceptible to mathematical overfitting when exposed to 1,480+ categorical variables.",
    "Optimized AI (Lasso Regression):",
    "  - L1-Regularization automatically drops redundant, noisy properties completely to zero.",
    "  - Resolves multicollinearity efficiently while maintaining interpretable feature weights."
])

# Slide 6: Achievements: Validated Model Results
add_slide(prs, BULLET_SLIDE_LAYOUT, "Achievements: Performance Metrics", [
    "Automated Ensemble Cross-Validation determined Lasso Regression as mathematically superior.",
    "Lasso Model Empirical Results:",
    "  - Root Mean Squared Error (RMSE): $11,515",
    "  - Mean Absolute Error (MAE): $8,265",
    "  - R-Squared (R²): 0.6975",
    "Conclusion: Explaining nearly 70% of absolute market variance is tremendously robust given unpredictable unrecorded human anomalies (negotiation bounds, cosmetic damages)."
])

# Slide 7: Explainable AI & Web Application
add_slide(prs, BULLET_SLIDE_LAYOUT, "Achievements: Flask Web Dashboard & XAI", [
    "Bridge between Abstract Data Science and Consumer Deployment.",
    "Flask Server Integration:",
    "  - The finalized persistent binary brain (.pkl) was actively deployed behind an interactive HTML/CSS interface.",
    "Explainable Artificial Intelligence (XAI):",
    "  - Rather than just returning an absolute price, the frontend utilizes Local Interpretable Explanations.",
    "  - Decodes live mathematical linear coefficients to show users EXACTLY which features drove a positive premium vs. negative depreciation."
])

# Slide 8: Socio-Ethical Considerations & Fairness
add_slide(prs, BULLET_SLIDE_LAYOUT, "Fairness & Ethical Evaluation", [
    "Data Bias Recognition:",
    "  - Algorithmic fairness dictates that under-represented automotive branches might suffer minor volatility compared to heavily populated datasets.",
    "Ethical Deployment Rule:",
    "  - The system is explicitly presented as a Decision-Support System, NOT an absolute financial dictator.",
    "  - Mathematical transparency (XAI) prevents blind reliance on automated AI pricing."
])

# Slide 9: Conclusion
add_slide(prs, BULLET_SLIDE_LAYOUT, "Conclusion", [
    "All Proposal Objectives Achieved:",
    "  - Built a successful preprocessing pipeline (IQR, Regex, Encoding).",
    "  - Implemented Linear and Lasso engines.",
    "  - Confirmed Lasso mathematically neutralized the 1,480-feature multicollinearity problem.",
    "  - Successfully shipped a consumer-facing Flask Python Application with integrated XAI.",
    "The Final Result: A stable, thoroughly-tested, mathematically transparent automotive predictor."
])

# Slide 10: Academic References
add_slide(prs, BULLET_SLIDE_LAYOUT, "Core IEEE Literature Support", [
    "[1] C. Jin, 'Price Prediction of Used Cars Using Machine Learning,' IEEE ICESIT, 2021.",
    "[2] M. Hankar et al., 'Used Car Price Prediction Using Machine Learning: A Case Study,' IEEE ISIVC, 2022.",
    "[3] M. Ali et al., 'Explainable Artificial Intelligence (XAI): What we know and what is left to explore,' ACM, 2023.",
    "[4] A. Kumar and S. Singh, 'Deployment of Machine Learning Models using Web Frameworks,' IEEE ICAC, 2023.",
    "[5] Y. Ge, 'A Review of Used Car Pricing Models Based on Machine Learning Methods,' Journal of Physics, 2023."
])

prs.save("Usman_Master_Project_Presentation.pptx")
print("Presentation successfully written to: Usman_Master_Project_Presentation.pptx")
