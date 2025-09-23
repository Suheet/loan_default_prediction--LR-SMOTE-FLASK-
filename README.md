# Loan Default Prediction Model

An ML model trained on a loan default dataset, exposed via a simple Flask web page so you can try the model yourself.

---
# Features

- Live preview of predictions after submitting inputs using FLASK
- Fullscreen-friendly layout for desktop viewing  
- Cross-platform (runs on Windows / macOS / Linux)  
- Model pipeline includes: StandardScaler + SMOTE + Logistic Regression  
- Saved pipeline (`model.pkl`) for easy deployment

# Installation

> These instructions assume you have Python 3.8+ installed.

```bash
git clone https://github.com/your-username/loan-default-prediction.git
cd loan-default-prediction

# create & activate venv (Linux / macOS)
python3 -m venv venv
source venv/bin/activate

# on Windows (PowerShell)
python -m venv venv
.\venv\Scripts\Activate.ps1

# install dependencies
pip install -r requirements.txt
```
# Quick Start / Usage

Train the model (this will run your main.py and produce model.pkl):

    ```bash
    python main.py
    ```

Run the Flask web app:

    ```bash
    python app.py
    ```

# Optimizations

What I improved in the codebase:

Data preprocessing pipeline: StandardScaler applied before modeling to normalize feature ranges and avoid domination by large-scale features.

Class balancing: SMOTE applied only to training data to avoid leakage, improving recall/precision for minority class.

Pipeline & serialization: Used imblearn.Pipeline to chain scaler → SMOTE → model and saved the entire pipeline to model.pkl (preprocessing and model preserved).

Reproducibility: Fixed random seeds (random_state=69) in train/test split and SMOTE to make results reproducible.

Modular code: Training, averaging utilities, and Flask app separated into main.py, average.py, and app.py for clarity and easier testing.

Frontend: Lightweight HTML/CSS with light/dark mode toggle and accessible form controls (labels, placeholders).## 📸 Screenshots

### 1. Training the Model  
Running `main.py` trains the Logistic Regression model with SMOTE and saves `model.pkl`.

![Training Output](screenshots/training_output.png)

---

### 2. Flask Web App – Input Form  
User-friendly web interface built with Flask to input loan applicant details.

![Flask App Form](screenshots/flask_form.png)

---

### 3. Flask Web App – Prediction Result  
After submitting details, the app shows the **prediction** (Default / No Default).

![Prediction Result](screenshots/prediction_result.png)

---

### 4. Project Directory Structure  
Organized folder layout with code, requirements, and saved model.

![Project Directory](screenshots/project_structure.png)

---

### 5. Accuracy Report (Optional)  
Model evaluation metrics printed after training.

![Accuracy Report](screenshots/accuracy_output.png)
## Running Tests

To run tests, run the following command

```bash
# install pytest if not in requirements
pip install pytest

# run tests
pytest
```

