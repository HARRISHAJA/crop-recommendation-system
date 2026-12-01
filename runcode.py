# 📌 Step 1: Import Libraries
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, classification_report
import joblib

# 📌 Step 2: Load Dataset
df = pd.read_csv(r"C:\Users\lenovo\Downloads\archive (3)\Crop_recommendation.csv")

print("✅ Dataset Loaded Successfully")
print("Shape of dataset:", df.shape)
print("\nColumns present:", df.columns.tolist())
df.info()
# 📌 Step 3: Check for Missing Values
print("\nChecking for missing values:")
print(df.isnull().sum())

# 📌 Step 4: Check for Duplicates
duplicates = df.duplicated().sum()
print(f"\nNumber of duplicate rows: {duplicates}")

# 📌 Step 5: Display few records
print("\nSample Data (first 5 rows):")
print(df.head())

# 📌 Step 6: Statistical Summary
print("\nStatistical Summary:")
print(df.describe())

# 📌 Step 7: Check target column distribution
print("\nCrop label distribution:")
print(df['label'].value_counts())

# 📌 Step 8: Split data into features (X) and target (y)
X = df.drop(columns=['label'])
y = df['label']
print("\n✅ Features and Target split successfully.")
print("Feature columns:", X.columns.tolist())
print("Target column: label")

# 📌 Step 9: Split data for training and testing
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print("\nTrain/Test Split Done")
print("Training shape:", X_train.shape)
print("Testing shape:", X_test.shape)

# 📌 Step 10: Train the Random Forest Classifier
rf = RandomForestClassifier(
    n_estimators=300,
    random_state=42,
    n_jobs=-1,
    class_weight="balanced_subsample"
)
rf.fit(X_train, y_train)
print("\n✅ Model training completed successfully!")

# 📌 Step 11: Evaluate the Model
y_pred = rf.predict(X_test)
print("\nModel Evaluation:")
print("Accuracy:", round(accuracy_score(y_test, y_pred), 4))
print("Macro F1 Score:", round(f1_score(y_test, y_pred, average='macro'), 4))
print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# 📌 Step 12: Feature Importance
importances = rf.feature_importances_
importance_df = pd.DataFrame({
    'Feature': X.columns,
    'Importance': importances
}).sort_values(by='Importance', ascending=False)
print("\nFeature Importance:")
print(importance_df)

# 📌 Step 13: Test with new sample input
sample = [[90, 40, 40, 22.0, 80.0, 6.5, 200.0]]
predicted_crop = rf.predict(sample)[0]
print("\n🌾 Suggested crop for given soil and weather values:", predicted_crop)

# 📌 Step 14: Save the model
joblib.dump({"model": rf, "feature_names": X.columns.tolist()}, "crop_model.joblib")
print("\n✅ Model saved as 'crop_model.joblib'")
