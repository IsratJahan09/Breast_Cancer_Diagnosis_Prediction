# 🩺 Breast Cancer Diagnosis Prediction  
### Using KNN & K-Means (Step-by-Step Explained)

This project predicts whether a tumor is Malignant (cancerous) or Benign (non-cancerous) using the *Wisconsin Breast Cancer Dataset*.
Two machine learning models are implemented

K-Nearest Neighbors (KNN) — Supervised Classification
K-Means Clustering — Unsupervised Learning

The analysis is performed on the **Breast Cancer Wisconsin Diagnostic Dataset**.

---

## 🔍 Objectives

- Encode diagnosis labels: **M → 1**, **B → 0**
- Drop unnecessary columns: `id` and `Unnamed: 32`
- Normalize feature values using **Min-Max Scaling**
- Split dataset: **80% training** and **20% testing**
- Explore **K-Means clustering (k=2)** to visualize natural tumor grouping
- Train **KNN classifier (k=5)** for tumor classification
- Evaluate model performance using:
  - Accuracy
  - Precision
  - Recall
  - F1-score

---

## Dataset

- Contains measurements extracted from digitized images of Fine Needle Aspirate (FNA) of breast masses.
- Features include radius, texture, perimeter, smoothness, symmetry, and more.
- Target variable: `diagnosis` (Malignant = M, Benign = B)

---

## Technologies Used

- Python  
- NumPy  
- Pandas  
- Scikit-learn  
- Google Colab  

---

## Project Workflow

### 1. Data Preprocessing

1. Loaded dataset `Dataset.csv`  
2. Dropped unnecessary columns (`id`, `Unnamed: 32`)  
3. Encoded diagnosis labels:

```python
data['diagnosis'] = data['diagnosis'].map({'M':1, 'B':0})
```

4. Applied **Min-Max Normalization**:

```python
from sklearn.preprocessing import MinMaxScaler
scaler = MinMaxScaler()
data_scaled = scaler.fit_transform(data.drop('diagnosis', axis=1))
```

---

### 2. K-Means Clustering (k = 2)

- Applied **unsupervised clustering**:

```python
from sklearn.cluster import KMeans
kmeans = KMeans(n_clusters=2, random_state=42)
clusters = kmeans.fit_predict(data_scaled)
```

- Compared clusters with actual diagnosis to visualize natural grouping

---

### 3. KNN Classification (k = 5)

- Split dataset into training and testing sets:

```python
from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(
    data_scaled, data['diagnosis'], test_size=0.2, random_state=42
)
```

- Trained KNN classifier:

```python
from sklearn.neighbors import KNeighborsClassifier
knn = KNeighborsClassifier(n_neighbors=5)
knn.fit(X_train, y_train)
```

- Predicted and evaluated the model:

```python
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
y_pred = knn.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred)
recall = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)
```

---

## Model Evaluation Results

```
Accuracy  : 0.9649
Precision : 0.9535
Recall    : 0.9535
F1-Score  : 0.9535
```

> The KNN classifier shows high accuracy with balanced precision and recall, making it reliable for breast cancer prediction.

---

## Repository Structure

```
├── Dataset.csv  
├── Breast_Cancer_KNN_KMeans.ipynb  
├── README.md  
```

---

## How to Run

1. Open the notebook in Google Colab  
2. Upload `Dataset.csv`  
3. Run each cell step-by-step  
4. Check clustering results and evaluation metrics  

---

## Conclusion

This project demonstrates:

- **K-Means** for exploring natural clusters in breast cancer data  
- **KNN Classifier** for accurate prediction of tumor type  

The workflow shows how preprocessing, normalization, and proper modeling can achieve high-performance results in medical diagnosis datasets.

