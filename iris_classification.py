# ============================================================
# PROJECT: IRIS FLOWER CLASSIFICATION
# INTERNSHIP: CODEALPHA DATA SCIENCE
# TASK: TASK 1
# ALGORITHM: RANDOM FOREST CLASSIFIER
# ============================================================

# 1. IMPORT REQUIRED LIBRARIES

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)

# 2. LOAD THE DATASET

df = pd.read_csv("archive/Iris.csv")

print("\n========== DATASET LOADED SUCCESSFULLY ==========")
print(df.head())

# 3. VALIDATE DATASET COLUMNS

required_columns = [
    "Id",
    "SepalLengthCm",
    "SepalWidthCm",
    "PetalLengthCm",
    "PetalWidthCm",
    "Species"
]

if not all(col in df.columns for col in required_columns):
    raise ValueError(
        "Dataset columns do not match the expected format."
    )

print("\nDataset column validation successful.")

# 4. UNDERSTAND THE DATASET

print("\n========== DATASET INFORMATION ==========")
print(df.info())

print("\n========== MISSING VALUES ==========")
print(df.isnull().sum())

print("\n========== DUPLICATE RECORDS ==========")

# Remove unnecessary Id column before duplicate checking
df.drop("Id", axis=1, inplace=True)

print("Number of duplicate records:", df.duplicated().sum())

print("\n========== SPECIES DISTRIBUTION ==========")
print(df["Species"].value_counts())

print("\n========== STATISTICAL SUMMARY ==========")
print(df.describe())

# 5. DATA CLEANING

if df.isnull().values.any():
    raise ValueError(
        "Dataset contains missing values. Please clean the dataset."
    )

print("\nData cleaning completed successfully.")

# 6. DATA VISUALIZATION

# Species distribution
plt.figure(figsize=(7, 5))

sns.countplot(
    data=df,
    x="Species",
    hue="Species",
    palette="Set2",
    legend=False
)

plt.title("Distribution of Iris Flower Species")
plt.xlabel("Species")
plt.ylabel("Count")
plt.tight_layout()
plt.show()

# Pairplot
sns.pairplot(df, hue="Species")

plt.suptitle(
    "Pairwise Relationship Between Iris Features",
    y=1.02
)

plt.show()

# Correlation heatmap
plt.figure(figsize=(8, 6))

correlation = df.drop("Species", axis=1).corr()

sns.heatmap(
    correlation,
    annot=True,
    cmap="coolwarm",
    fmt=".2f"
)

plt.title("Correlation Heatmap of Iris Features")
plt.tight_layout()
plt.show()

# 7. PREPARE DATA FOR MODEL TRAINING

X = df.drop("Species", axis=1)
y = df["Species"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("\n========== DATA SPLIT ==========")
print("Training data shape:", X_train.shape)
print("Testing data shape:", X_test.shape)

# 8. TRAIN THE RANDOM FOREST CLASSIFIER

model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

model.fit(X_train, y_train)

print("\nRandom Forest model trained successfully.")

# 9. PREDICT TEST DATA

y_pred = model.predict(X_test)

# 10. MODEL EVALUATION

accuracy = accuracy_score(y_test, y_pred)

print("\n========== MODEL EVALUATION ==========")

print("Model Accuracy:", round(accuracy * 100, 2), "%")

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

print("\nConfusion Matrix:")
cm = confusion_matrix(y_test, y_pred)
print(cm)

# 11. CONFUSION MATRIX VISUALIZATION

display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=model.classes_
)

display.plot(cmap="Blues")

plt.title("Random Forest Confusion Matrix")
plt.tight_layout()
plt.show()

# 12. FEATURE IMPORTANCE

feature_importance = pd.DataFrame({
    "Feature": X.columns,
    "Importance": model.feature_importances_
})

feature_importance = feature_importance.sort_values(
    by="Importance",
    ascending=False
)

print("\n========== FEATURE IMPORTANCE ==========")
print(feature_importance)

plt.figure(figsize=(8, 5))

sns.barplot(
    data=feature_importance,
    x="Importance",
    y="Feature",
    hue="Feature",
    palette="viridis",
    legend=False
)

plt.title("Feature Importance in Random Forest Model")
plt.xlabel("Importance")
plt.ylabel("Features")
plt.tight_layout()
plt.show()

# 13. MANUAL FLOWER SPECIES PREDICTION

def get_measurement(name):

    while True:
        try:
            value = float(input(f"Enter {name} in cm: "))

            if not np.isfinite(value):
                print("Please enter a valid finite number.")
                continue

            if value <= 0:
                print("Measurement must be greater than zero.")
                continue

            return value

        except ValueError:
            print("Invalid input! Please enter a numeric value.")


print("\n========== IRIS FLOWER PREDICTION ==========")

sepal_length = get_measurement("Sepal Length")
sepal_width = get_measurement("Sepal Width")
petal_length = get_measurement("Petal Length")
petal_width = get_measurement("Petal Width")

# Create input DataFrame using the same feature names
new_flower = pd.DataFrame(
    [[
        sepal_length,
        sepal_width,
        petal_length,
        petal_width
    ]],
    columns=X.columns
)

# Predict the species
predicted_species = model.predict(new_flower)

print("\n========== PREDICTION RESULT ==========")
print("Predicted Iris Species:", predicted_species[0])

# ============================================================
# END OF IRIS FLOWER CLASSIFICATION PROJECT
# ============================================================
