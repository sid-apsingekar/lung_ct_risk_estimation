# Lung CT Risk Estimation System

A research-oriented web application for estimating lung cancer risk from single CT scan slices using a custom Convolutional Neural Network (CNN).  
The system produces **probabilistic risk estimates** and maps them into **Low, Moderate, and High risk categories**, rather than making direct medical diagnoses.

> ⚠️ **Disclaimer**  
> This project is intended strictly for research and educational purposes.  
> It is **not** a medical device and must not be used for clinical diagnosis or treatment decisions.

---

## Overview

This project implements an end-to-end lung CT risk estimation pipeline consisting of:

- A **custom CNN model** trained on grayscale lung CT slices  
- A **Flask backend** for model inference  
- A **web-based frontend** (HTML, CSS, JavaScript) for image upload and result visualization  
- Risk-based interpretation designed for **screening-style analysis**, not binary diagnosis  

The model outputs a continuous cancer probability, which is then interpreted into clinically safer risk bands.

---

## Project Structure

```

lung_ct_risk_estimation/
│
├── backend/
│   ├── app.py
│   ├── model/
│   │   └── cnn_model_v4.keras
│   ├── utils/
│   │   └── image_utils.py
│   ├── static/
│   │   ├── script.js
│   │   └── style.css
│   └── templates/
│       └── index.html
│
├── lung_classification(custom_cnn).ipynb
└── README.md

```

---

## Model Description

### Architecture

The model is a **custom-designed Convolutional Neural Network** optimized for grayscale lung CT slices with input shape `(224 × 224 × 1)`.

Key architectural components include:

- Stacked convolutional layers with increasing filter depth  
- Batch Normalization after convolution blocks  
- MaxPooling layers for spatial downsampling  
- Dropout layers for regularization  
- Fully connected layers for feature aggregation  
- Sigmoid output layer for probabilistic prediction  

The architecture was designed to balance **feature learning capacity**, **generalization**, and **computational efficiency**.

---

## Training Configuration

- **Task**: Binary classification (Cancer vs Normal)  
- **Input**: Single CT scan slices (grayscale)  
- **Optimizer**: Adam  
- **Loss Function**: Binary Cross-Entropy  
- **Metrics**:
  - AUC (primary evaluation metric)
  - Precision
  - Recall  
- **Class Imbalance Handling**: Class-weighted loss  
- **Early Stopping**: Enabled based on validation AUC  

Accuracy was intentionally deprioritized due to class imbalance and the screening-oriented nature of the task.

---

## Model Performance

Evaluation was performed on a held-out validation set.

| Metric     | Value (Approx.) |
|-----------|------------------|
| AUC       | ~0.92            |
| Precision | ~0.85            |
| Recall    | ~0.98            |

The probability output distribution demonstrated strong separation between normal and cancer slices while preserving uncertainty for ambiguous cases.

---

## Risk Interpretation Strategy

Instead of using a hard classification threshold, the model output is treated as a **continuous cancer probability**.

Risk levels are defined as:

- **Low Risk**: Cancer probability < 0.25  
- **Moderate Risk**: 0.25 ≤ Cancer probability < 0.60  
- **High Risk**: Cancer probability ≥ 0.60  

This approach reduces false negatives, avoids overconfident predictions, and aligns better with real-world screening scenarios.

---

## Backend (Flask)

The Flask backend provides a REST API for inference.

### Backend Responsibilities

- Image upload handling  
- Preprocessing consistent with training:
  - Grayscale conversion  
  - Intensity normalization  
  - Resizing to `224 × 224`  
- Model inference  
- Risk mapping and structured JSON response  

### API Endpoint

```

POST /predict

````

### Sample Response

```json
{
  "risk_level": "High risk",
  "cancer_probability": 0.91,
  "recommended_action": "Clinical evaluation recommended.",
  "note": "For research and educational purposes only."
}
````

---

## Frontend

The frontend provides a simple and intuitive interface to:

* Upload lung CT images
* Display predicted risk level
* Show cancer probability
* Present appropriate screening recommendations

Technologies used:

* HTML
* CSS
* JavaScript (Fetch API)

---

## Running the Project Locally

### 1. Create and activate a virtual environment

```bash
python3 -m venv venv
source venv/bin/activate
```

### 2. Install dependencies

```bash
pip install flask flask-cors tensorflow pillow numpy
```

### 3. Run the backend server

```bash
cd backend
python app.py
```

The application will be available at:

```
http://127.0.0.1:5000
```

---

## Ethical Considerations

* The system operates on **slice-level predictions**, not patient-level diagnosis
* Outputs are presented as **risk estimates**, not medical conclusions
* Clear disclaimers are included to prevent misuse

---

## Future Improvements

* Patient-level risk aggregation across multiple CT slices
* Probability calibration using external datasets
* Explainability using Grad-CAM
* Containerized deployment using Docker

---

## License

This project is released strictly for **educational and research purposes**.
No clinical or commercial use is permitted without appropriate validation and regulatory approval.

---

## Author

Developed by **Sid Apsingekar**
B.Tech Computer Science and engineering 
