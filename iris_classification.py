import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

# ── 1. Load data ──────────────────────────────────────────────────────────────
df = pd.read_csv('Iris.csv')
df.drop('Id', axis=1, inplace=True)

print("Dataset shape:", df.shape)
print("\nClass distribution:\n", df['Species'].value_counts())
print("\nFirst 5 rows:\n", df.head())

# ── 2. Preprocessing ──────────────────────────────────────────────────────────
le = LabelEncoder()
df['Species_encoded'] = le.fit_transform(df['Species'])
classes = list(le.classes_)

X = df[['SepalLengthCm', 'SepalWidthCm', 'PetalLengthCm', 'PetalWidthCm']]
y = df['Species_encoded']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled  = scaler.transform(X_test)

# ── 3. Train models ───────────────────────────────────────────────────────────
models = {
    'Random Forest':     RandomForestClassifier(n_estimators=100, random_state=42),
    'Decision Tree':     DecisionTreeClassifier(random_state=42),
    'K-Nearest Neighbors': KNeighborsClassifier(n_neighbors=5),
    'SVM':               SVC(kernel='rbf', random_state=42),
}

results = {}
for name, model in models.items():
    model.fit(X_train_scaled, y_train)
    y_pred    = model.predict(X_test_scaled)
    acc       = accuracy_score(y_test, y_pred)
    cv_scores = cross_val_score(model, X_train_scaled, y_train, cv=5)
    results[name] = {
        'accuracy':  round(acc * 100, 2),
        'cv_mean':   round(cv_scores.mean() * 100, 2),
        'cv_std':    round(cv_scores.std() * 100, 2),
        'y_pred':    y_pred,
    }
    print(f"\n{'='*50}")
    print(f"Model: {name}")
    print(f"  Test Accuracy : {acc*100:.2f}%")
    print(f"  CV Mean       : {cv_scores.mean()*100:.2f}% ± {cv_scores.std()*100:.2f}%")
    print(f"\nClassification Report:\n")
    print(classification_report(y_test, y_pred, target_names=classes))

# ── 4. Visualisations ─────────────────────────────────────────────────────────
fig, axes = plt.subplots(2, 3, figsize=(18, 10))
fig.suptitle('Iris Flower Classification – Model Evaluation', fontsize=16, fontweight='bold')

# 4a. Accuracy comparison bar chart
ax = axes[0, 0]
names = list(results.keys())
accs  = [results[n]['accuracy'] for n in names]
bars  = ax.bar(names, accs, color=['#5DA5DA','#FAA43A','#60BD68','#F17CB0'])
ax.set_ylim(85, 100)
ax.set_ylabel('Accuracy (%)')
ax.set_title('Test Accuracy by Model')
ax.set_xticklabels([n.replace(' ','\n') for n in names], fontsize=9)
for bar, acc in zip(bars, accs):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.2,
            f'{acc}%', ha='center', va='bottom', fontsize=10, fontweight='bold')

# 4b–4e. Confusion matrices for each model
cm_axes = [axes[0,1], axes[0,2], axes[1,0], axes[1,1]]
for ax, name in zip(cm_axes, names):
    cm = confusion_matrix(y_test, results[name]['y_pred'])
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax,
                xticklabels=['Setosa','Versicolor','Virginica'],
                yticklabels=['Setosa','Versicolor','Virginica'])
    ax.set_title(f'Confusion Matrix – {name}', fontsize=10)
    ax.set_xlabel('Predicted', fontsize=9)
    ax.set_ylabel('Actual', fontsize=9)
    ax.tick_params(axis='x', rotation=30, labelsize=8)
    ax.tick_params(axis='y', rotation=0, labelsize=8)

# 4f. Feature importance (Random Forest)
ax = axes[1, 2]
rf = models['Random Forest']
feat_names  = ['Sepal\nLength', 'Sepal\nWidth', 'Petal\nLength', 'Petal\nWidth']
importances = rf.feature_importances_
ax.barh(feat_names, importances * 100, color=['#5DA5DA','#FAA43A','#60BD68','#F17CB0'])
ax.set_xlabel('Importance (%)')
ax.set_title('Feature Importance (Random Forest)')
for i, v in enumerate(importances):
    ax.text(v*100 + 0.5, i, f'{v*100:.1f}%', va='center', fontsize=9)

plt.tight_layout()
plt.savefig('iris_results.png', dpi=150, bbox_inches='tight')
plt.close()
print("\nChart saved to iris_results.png")

# ── 5. Pairplot ───────────────────────────────────────────────────────────────
pair_df = df[['SepalLengthCm','SepalWidthCm','PetalLengthCm','PetalWidthCm','Species']].copy()
pair_df.columns = ['Sepal Length','Sepal Width','Petal Length','Petal Width','Species']
pairplot = sns.pairplot(pair_df, hue='Species', diag_kind='kde',
                        palette={'Iris-setosa':'#5DA5DA',
                                 'Iris-versicolor':'#60BD68',
                                 'Iris-virginica':'#F17CB0'})
pairplot.fig.suptitle('Iris Feature Pairplot', y=1.02, fontsize=14, fontweight='bold')
pairplot.savefig('iris_pairplot.png', dpi=150, bbox_inches='tight')
plt.close()
print("Pairplot saved to iris_pairplot.png")
