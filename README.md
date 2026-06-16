# 🌸 Iris Classifier — KNN Dashboard

**DecodeLabs Internship | Project 2 | Batch 2026**

A supervised machine learning project that classifies Iris flowers into 3 species using the K-Nearest Neighbors (KNN) algorithm — with a fully interactive dark-themed web dashboard.

---

## 📸 Dashboard Preview

![Iris Classifier KNN Dashboard](dashboard.png)

---

## 📊 Model Results

| Metric | Score |
|--------|-------|
| Algorithm | K-Nearest Neighbors (KNN) |
| Best K | 1 |
| Accuracy | **96.67%** |
| F1 Score (weighted) | **0.9666** |
| Train Size | 120 samples |
| Test Size | 30 samples |

---

## 📁 Project Structure

```
Project2_iris-classifier/
├── iris_classifier.py     # Python ML model + matplotlib dashboard
├── iris_classifier.html   # Interactive web dashboard (open in browser)
├── iris_dashboard.png     # Saved output from Python script
├── dashboard.png          # Web dashboard screenshot
└── README.md
```

---

## 🧠 What It Does

- Loads the built-in Iris dataset (150 samples, 3 classes, 4 features)
- Splits data 80/20 for train/test with stratification
- Scales features using `StandardScaler`
- Finds the best K (1–20) using F1 elbow curve
- Trains final KNN model and evaluates it
- Renders a 6-panel dark-themed dashboard:

| Panel | Description |
|-------|-------------|
| Sepal Feature Space | Scatter plot of sepal length vs width |
| Elbow Curve | Best K selection via F1 score |
| Confusion Matrix | Color-coded prediction results |
| Feature Correlation | Heatmap of all 4 feature correlations |
| Class Distribution | Bar chart — 50 samples per class |
| Model Scorecard | Accuracy, F1, K, train/test sizes |

---

## 🗂️ Dataset

| Property | Value |
|----------|-------|
| Source | `sklearn.datasets.load_iris()` |
| Samples | 150 |
| Classes | Setosa, Versicolor, Virginica |
| Features | Sepal Length, Sepal Width, Petal Length, Petal Width |

---

## 📋 Classification Report

| Class | Precision | Recall | F1-Score | Support |
|-------|-----------|--------|----------|---------|
| Setosa | 1.00 | 1.00 | 1.00 | 10 |
| Versicolor | 0.91 | 1.00 | 0.95 | 10 |
| Virginica | 1.00 | 0.90 | 0.95 | 10 |
| **Weighted Avg** | **0.97** | **0.97** | **0.97** | **30** |

> 1 Virginica was misclassified as Versicolor — these two classes are naturally similar and even overlap in sepal measurements.

---

## 🛠️ Libraries Used

| Library | Purpose |
|---------|---------|
| `scikit-learn` | KNN model, StandardScaler, metrics |
| `pandas` | Data handling |
| `numpy` | Numerical operations |
| `matplotlib` | Python dashboard plots |
| `seaborn` | Heatmap visualizations |
| `Chart.js` | Web dashboard charts |

---

## ▶️ How to Run

### Option 1 — Python Script
```bash
pip install scikit-learn pandas numpy matplotlib seaborn
python iris_classifier.py
```

### Option 2 — Web Dashboard
Just open `iris_classifier.html` in any browser — no installation needed.

---

## 👤 Author

**[RAJAPRIYA A]**  
DecodeLabs Internship Batch 2026  
Project 2 — Data Classification with KNN

---

*Built with Python, scikit-learn, and Chart.js*