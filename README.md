# 🧠 AI3000R Legal Help Bot  
A Machine Learning Model for Classifying Legal Issue Descriptions

This repository contains all artifacts developed for the AI3000R (AI in Legal Help) course project.  
The project focuses on building a machine learning model capable of **classifying short-text legal problems** into predefined categories using NLP techniques.

---

## 📂 Project Structure

AI3000R_AI_BOT/
│
├── DOCS/
│ └── METHODS_AND_RESULTS.md # Full project report (methods, model design, results)
│
├── MODEL/
│ ├── text_model_pipeline.joblib # Trained ML pipeline (TF-IDF + classifier)
│ └── tfidf_vocabulary_idf.csv # Vocabulary with IDF weights
│
├── RESULTS/
│ ├── classification_report.txt # Precision, recall, F1-score per category
│ ├── confusion_matrix.png # Visualization of classifier performance
│ └── RESULTS_SUMMARY.json # Summary with accuracy and key metrics
│
└── SCR/
├── ai3000r_legal_model.py # Training script for the model
└── try_model.py # Script to test the model on new text samples


---

## 🔍 Project Goal

The goal was to explore how machine learning can support **automated legal help**,  
by predicting what category a legal problem belongs to (e.g., *housing*, *employment*, *family*, etc.).

The system uses:

- **Text Preprocessing**  
- **TF-IDF Vectorization**  
- **Logistic Regression Classifier**  
- **Evaluation with multiple performance metrics**

---

## 🧪 Model Training Workflow

1. **Dataset cleaning**  
   - Lowercasing  
   - Removing special characters  
   - Removing stopwords  
   - Normalizing text

2. **Feature engineering**
   - TF-IDF vectorization  
   - Vocabulary stored in `tfidf_vocabulary_idf.csv`

3. **Model training**
   - Logistic Regression classifier  
   - Stored as `text_model_pipeline.joblib`

4. **Evaluation**
   - Classification report  
   - Confusion matrix  
   - Accuracy summary in JSON format

Full technical explanation is available in:

📄 `DOCS/METHODS_AND_RESULTS.md`

---

## 🚀 How to Run the Model

### 1️⃣ Install Python environment
```bash
pip install scikit-learn pandas numpy matplotlib joblib

2️⃣ Test the model on sample text
python SCR/try_model.py
You can modify try_model.py to input your own legal issue descriptions.

📊 Results Snapshot

Some evaluation files produced during training:

Accuracy

Per-class precision/recall/F1

Confusion Matrix Image

JSON summary of performance

All results are stored in the RESULTS/ folder.

📘 Documentation

All methods, experiments, and results are documented in:

📄 DOCS/METHODS_AND_RESULTS.md

🔒 Dataset Notice

The dataset used in this project is not included in the repository due to course policy and privacy considerations.
Only processed model artifacts and result summaries are published.

📄 License

An MIT License is recommended.
(If you want, I can generate a LICENSE file as well.)

✨ Author

Alan Jan Urban
AI & IT Student – USN Ringerike