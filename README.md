# Iris Flower Species Classifier

A machine learning project that classifies iris flowers into three species — **Setosa**, **Versicolor**, and **Virginica** — using petal and sepal measurements.

## Results

| Model | Test Accuracy | CV Mean |
|---|---|---|
| SVM (RBF) | **96.67%** | 96.67% ± 3.12% |
| K-Nearest Neighbors | 93.33% | 96.67% ± 3.12% |
| Random Forest | 90.00% | 95.00% ± 1.67% |
| Decision Tree | 90.00% | 94.17% ± 2.04% |

> **Best model:** SVM with RBF kernel at 96.67% accuracy.

## Visualisations

### Model Evaluation
![Model results](iris_results.png)

### Feature Pairplot
![Feature pairplot](iris_pairplot.png)

## Dataset

The [Iris dataset](https://www.kaggle.com/datasets/uciml/iris) contains 150 samples (50 per species) with four features:

- Sepal Length (cm)
- Sepal Width (cm)
- Petal Length (cm)
- Petal Width (cm)

## Project Structure

```
iris-classifier/
├── Iris.csv                  # Dataset
├── iris_classification.py    # Main training & evaluation script
├── iris_results.png          # Accuracy + confusion matrices
├── iris_pairplot.png         # Feature pairplot
├── requirements.txt          # Python dependencies
└── README.md
```

## Setup & Run

```bash
# Clone the repo
git clone https://github.com/<your-username>/iris-classifier.git
cd iris-classifier

# Install dependencies
pip install -r requirements.txt

# Run the classifier
python iris_classification.py
```

## Key Findings

- **Setosa** is perfectly separable from the other two species — all models score 100% F1 on it.
- **Petal dimensions** drive classification: petal length (43%) and petal width (44%) account for nearly 87% of Random Forest feature importance.
- **Sepal width** contributes only ~1.5% and is nearly irrelevant for classification.
- Misclassifications occur almost exclusively between Versicolor and Virginica due to measurement overlap.

## Tech Stack

- **Python 3.x**
- **Scikit-learn** — model training, evaluation, cross-validation
- **Pandas / NumPy** — data handling
- **Matplotlib / Seaborn** — visualisation
