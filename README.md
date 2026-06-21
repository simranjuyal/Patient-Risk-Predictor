# 🏥 AI Patient Risk Predictor

An AI-powered application that predicts whether a patient is at **Low**, **Medium**, or **High** health risk based on clinical and lifestyle parameters. Built with **Python**, **Scikit-learn**, and **Streamlit**.

![Python](https://img.shields.io/badge/Python-3.9+-3776AB?logo=python&logoColor=white)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-1.5-F7931E?logo=scikit-learn&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-1.37-FF4B4B?logo=streamlit&logoColor=white)

---

## 📁 Project Structure

```
patient-risk-predictor/
├── app.py                      # Streamlit UI application
├── requirements.txt            # Python dependencies
├── README.md                   # This file
├── data/
│   ├── generate_data.py        # Synthetic patient data generator
│   └── patient_data.csv        # Generated dataset (after running generator)
├── models/
│   ├── train_model.py          # Model training pipeline
│   ├── risk_model.pkl          # Trained ML model (after training)
│   ├── scaler.pkl              # Feature scaler
│   ├── label_encoder.pkl       # Label encoder
│   ├── feature_names.pkl       # Feature name list
│   └── model_metadata.pkl      # Model performance metadata
└── utils/
    ├── __init__.py
    └── preprocessing.py        # Data preprocessing & feature engineering
```

---

## 🚀 Quick Start

### 1. Install Dependencies

```bash
cd patient-risk-predictor
pip install -r requirements.txt
```

### 2. Generate Synthetic Data

```bash
python data/generate_data.py
```

This creates `data/patient_data.csv` with **5,000 synthetic patient records**.

### 3. Train the Model

```bash
python models/train_model.py
```

This trains both Random Forest and Gradient Boosting classifiers, picks the best one, and saves all artifacts to `models/`.

### 4. Launch the App

```bash
streamlit run app.py
```

Open your browser at **http://localhost:8501** 🎉

---

## 🧪 Features

| Feature              | Description                                      |
| -------------------- | ------------------------------------------------ |
| **Risk Prediction**  | Predicts Low / Medium / High risk from 14 inputs |
| **Probability View** | Shows confidence percentages for each risk level |
| **Radar Chart**      | Visual health profile of the patient             |
| **Recommendations**  | Actionable health advice based on risk factors   |
| **Data Explorer**    | Interactive charts and scatter plots              |
| **Model Insights**   | Feature importance and model performance metrics |

---

## 📊 Input Parameters

| Parameter           | Range       | Unit   |
| ------------------- | ----------- | ------ |
| Age                 | 18 – 90     | years  |
| Gender              | Male/Female | —      |
| Systolic BP         | 80 – 200    | mmHg   |
| Diastolic BP        | 50 – 130    | mmHg   |
| Heart Rate          | 50 – 120    | bpm    |
| Fasting Blood Sugar | 60 – 300    | mg/dL  |
| BMI                 | 15 – 50     | kg/m²  |
| Cholesterol         | 120 – 350   | mg/dL  |
| Smoking             | Yes / No    | —      |
| Alcohol Intake      | Yes / No    | —      |
| Physical Activity   | Low/Med/High| —      |
| Family History      | Yes / No    | —      |
| Sleep Hours         | 3 – 12      | hours  |
| Stress Level        | 1 – 10      | scale  |

---

## 🛠️ Tech Stack

- **Python 3.9+** — Core programming language
- **Pandas & NumPy** — Data manipulation and analysis
- **Scikit-learn** — Machine learning (Random Forest, Gradient Boosting)
- **Streamlit** — Interactive web dashboard
- **Plotly** — Beautiful interactive charts
- **Joblib** — Model serialization

---

## ⚠️ Disclaimer

This project is for **educational and demonstration purposes only**. It uses synthetic data and simplified heuristics. It should **NOT** be used for actual medical diagnosis. Always consult qualified healthcare professionals.

---

## 📝 License

MIT License — feel free to use, modify, and distribute.
