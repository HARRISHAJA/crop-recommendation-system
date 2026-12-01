"""
compare_models.py
Compare several machine-learning algorithms on the Crop Recommendation dataset.

How to run (put this file in the same folder as Crop_recommendation.csv):
    pip install pandas scikit-learn matplotlib
    python compare_models.py

It prints a results table, saves model_comparison.csv and model_comparison.png.
"""

import pandas as pd
import matplotlib
matplotlib.use("Agg")                      # lets the chart be saved without opening a window
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC
from sklearn.naive_bayes import GaussianNB
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score

# ---------- Step 1: load the data ----------
df = pd.read_csv("Crop_recommendation.csv")
X = df.drop(columns=["label"])             # the 7 inputs
y = df["label"]                            # the crop name we want to predict
print("Rows, columns:", df.shape)

# ---------- Step 2: split into training (80%) and testing (20%) ----------
# Same settings as your original code, so results are comparable.
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# ---------- Step 3: list the models to compare ----------
# Some models need all numbers on the same scale, so we add StandardScaler to them.
models = {
    "Logistic Regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)),
    "KNN":                 make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=5)),
    "SVM":                 make_pipeline(StandardScaler(), SVC()),
    "Naive Bayes":         GaussianNB(),
    "Decision Tree":       DecisionTreeClassifier(random_state=42),
    "Random Forest":       RandomForestClassifier(n_estimators=300, random_state=42,
                                                  n_jobs=-1, class_weight="balanced_subsample"),
}

# ---------- Step 4: train, test and cross-validate each model ----------
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
rows = []
for name, model in models.items():
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    cv_scores = cross_val_score(model, X, y, cv=cv)      # 5 different train/test splits
    rows.append({
        "Model": name,
        "Test Accuracy": round(accuracy_score(y_test, pred), 4),
        "Macro F1": round(f1_score(y_test, pred, average="macro"), 4),
        "5-Fold CV Accuracy": round(cv_scores.mean(), 4),
        "CV Std": round(cv_scores.std(), 4),
    })
    print(f"Finished: {name}")

# ---------- Step 5: show and save the results ----------
results = pd.DataFrame(rows).sort_values("Test Accuracy", ascending=False).reset_index(drop=True)
print("\n=== MODEL COMPARISON ===")
print(results.to_string(index=False))
results.to_csv("model_comparison.csv", index=False)

best = results.iloc[0]
print(f"\nBest model on the test set: {best['Model']} ({best['Test Accuracy'] * 100:.2f}%)")

# ---------- Step 6: save a bar chart for your portfolio ----------
plt.figure(figsize=(8, 4.5))
plt.barh(results["Model"][::-1], results["Test Accuracy"][::-1] * 100)
plt.xlabel("Test accuracy (%)")
plt.title("Crop Recommendation: model comparison")
plt.xlim(80, 100)
plt.tight_layout()
plt.savefig("model_comparison.png", dpi=200)
print("Saved model_comparison.csv and model_comparison.png")
