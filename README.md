# Heart Guard — AI-Driven Cardiovascular Risk Assistant

Final-year project: a Flask web application that estimates cardiovascular disease risk from 13 clinical features using machine-learning models trained on the UCI Cleveland Heart Disease dataset. A conversational chatbot collects the clinical answers one question at a time, and registered users can view their prediction history.

> **Disclaimer:** This is an educational final-year project, not a medical device. Its output is a statistical estimate from a public dataset and must not be used for diagnosis or treatment decisions. Always consult a qualified clinician.

## Features

- Conversational chatbot that asks the 13 clinical questions step by step
- Three trained models compared during development — Random Forest, Support Vector Machine (SVM) and a Multi-Layer Perceptron (MLP) neural network — with feature scaling via `StandardScaler`
- Probability-based risk result page
- User registration and login with hashed passwords (Werkzeug)
- Prediction history, profile and settings pages per user
- SQLite database via SQLAlchemy

## Clinical Features Used

Age, sex, chest pain type (`cp`), resting blood pressure (`trestbps`), serum cholesterol (`chol`), fasting blood sugar (`fbs`), resting ECG (`restecg`), maximum heart rate (`thalach`), exercise-induced angina (`exang`), ST depression (`oldpeak`), ST slope (`slope`), number of major vessels (`ca`) and thalassemia (`thal`).

## Tech Stack

- **Backend:** Python, Flask, Flask-SQLAlchemy, Werkzeug
- **Machine learning:** scikit-learn, pandas, NumPy, joblib
- **Database:** SQLite
- **Frontend:** HTML5, CSS3, JavaScript

## How to Run

> Note: this repository currently contains the trained model files (`.pkl`) alongside the application code. A clean `requirements.txt` and template folder layout are recommended before deployment — see *Known Limitations*.

1. Clone the repository:
   ```bash
   git clone https://github.com/TRS-Salman/FYP2026.git
   cd FYP2026
   ```
2. Create and activate a virtual environment:
   ```bash
   python -m venv venv
   # Windows: venv\Scripts\activate
   # macOS/Linux: source venv/bin/activate
   ```
3. Install dependencies:
   ```bash
   pip install flask flask-sqlalchemy scikit-learn pandas numpy joblib
   ```
4. (Optional) Retrain the models from the UCI dataset:
   ```bash
   python train_models.py
   ```
5. Run the app:
   ```bash
   python app.py
   ```
   Then open the local address printed in the terminal (by default `http://127.0.0.1:5000`).

## Project Structure

```text
FYP2026/
├── app.py               # Flask routes, auth, chatbot and prediction logic
├── train_models.py      # Trains RF / SVM / MLP models on the UCI Cleveland dataset
├── *.pkl                # Serialised trained models and scaler
├── *.html               # Page templates (login, register, predict, results, history…)
├── heart_disease.db     # SQLite database
└── README.md
```

## Known Limitations

- Educational prototype only; not clinically validated.
- The repository includes local virtual-environment files and a `.env` file from development. These should be removed from version control, secrets rotated if real, and covered by `.gitignore` before any public deployment.
- Flask secret key and configuration should move to environment variables for production.

## Author

Md Tayeafur Rahman Salman — [GitHub](https://github.com/TRS-Salman)
