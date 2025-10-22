# Machine Learning Assignment — Iris, MNIST, and spaCy NLP

This repository contains Python implementations for a comprehensive AI/ML assignment consisting of three parts:

## 📘 Part 1 — Theoretical Understanding
Includes short-answer explanations and comparative analysis covering:
- TensorFlow vs. PyTorch
- Jupyter Notebook use cases in AI
- spaCy vs. basic Python string operations
- Scikit-learn vs. TensorFlow comparison

## 🧠 Part 2 — Practical Implementation
Three coding tasks demonstrating classical ML, deep learning, and NLP pipelines.

### Task 1 — Classical ML with Scikit-learn
- Dataset: **Iris Species Dataset**
- Algorithm: **DecisionTreeClassifier**
- Steps: Data preprocessing, missing value handling, label encoding, model training, and evaluation.

### Task 2 — Deep Learning with TensorFlow
- Dataset: **MNIST Handwritten Digits**
- Model: **CNN (Convolutional Neural Network)**
- Goal: Achieve >95% test accuracy and visualize predictions on 5 sample images.

### Task 3 — NLP with spaCy
- Dataset: **Sample Amazon Product Reviews**
- Tasks: Named Entity Recognition (NER) and rule-based sentiment analysis.

## ⚖️ Part 3 — Ethics & Optimization
- Discusses model biases and mitigation techniques.
- Demonstrates debugging and fixing common TensorFlow issues.

## 🧩 File Overview
- **ML_Assignment_Iris_MNIST_spaCy.py** — Complete code implementation for all practical tasks.
- **AI_Assignment_Report.pdf** — Professional formatted report including theory, practical summary, and ethical analysis.
- **README.md** — (This file) Instructions and summary.

## ▶️ How to Run
1. Ensure Python 3.9+ is installed with dependencies:
   ```bash
   pip install numpy pandas scikit-learn tensorflow matplotlib spacy
   python -m spacy download en_core_web_sm
   ```
2. Open the Python script in **VS Code** or **Jupyter Notebook**.
3. Run each section sequentially (cells separated by `# %%` markers).
4. Review printed results and generated plots.

## 📊 Outputs
- Iris Decision Tree metrics (accuracy, precision, recall)
- MNIST CNN accuracy (>95%) and prediction visualization
- spaCy NER entities and sentiment results per review
