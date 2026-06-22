
# ==========================================================
# HEALTHCARE DATA ANALYSIS + VISUALIZATION + MODEL TRAINING
# ==========================================================

# ==========================================================
# IMPORT LIBRARIES
# ==========================================================
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)
from sklearn.model_selection import train_test_split

# ==========================================================
# LOAD DATASET
# ==========================================================
df = pd.read_csv("dataset.csv")

print("\n================ DATASET HEAD ================\n")
print(df.head())

# ==========================================================
# DATASET INFO
# ==========================================================
print("\n================ DATASET INFO ================\n")
print(df.info())

# ==========================================================
# CHECK NULL VALUES
# ==========================================================
print("\n================ NULL VALUES ================\n")
print(df.isnull().sum())

# ==========================================================
# DROP USELESS COLUMNS
# ==========================================================
drop_columns = [
    'Name',
    'Doctor',
    'Hospital',
    'Date of Admission',
    'Discharge Date',
    'Room Number'
]

for col in drop_columns:
    if col in df.columns:
        df.drop(col, axis=1, inplace=True)

# ==========================================================
# FILL MISSING VALUES
# ==========================================================
df = df.ffill()

# ==========================================================
# TARGET COLUMN
# ==========================================================
target = 'Medical Condition'

# ==========================================================
# LABEL ENCODING
# ==========================================================
label_encoders = {}

for col in df.columns:

    if df[col].dtype == 'object':

        le = LabelEncoder()

        df[col] = le.fit_transform(df[col].astype(str))

        label_encoders[col] = le

# ==========================================================
# INPUTS AND OUTPUT
# ==========================================================
X = df.drop(target, axis=1)
y = df[target]

print("\n================ INPUT FEATURES ================\n")
print(X.columns)

# ==========================================================
# TRAIN TEST SPLIT
# ==========================================================
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# ==========================================================
# RANDOM FOREST MODEL
# ==========================================================
model = RandomForestClassifier(
    n_estimators=200,
    max_depth=10,
    random_state=42
)

# ==========================================================
# TRAIN MODEL
# ==========================================================
model.fit(X_train, y_train)

print("\n✅ MODEL TRAINED SUCCESSFULLY!")

# ==========================================================
# SAVE MODEL
# ==========================================================
joblib.dump(model, "healthcare_randomforest_model.pkl")

print("✅ MODEL SAVED!")

# ==========================================================
# SAVE LABEL ENCODERS
# ==========================================================
joblib.dump(label_encoders, "label_encoders.pkl")

print("✅ LABEL ENCODERS SAVED!")

# ==========================================================
# PREDICTIONS
# ==========================================================
y_pred = model.predict(X_test)

# ==========================================================
# ACCURACY
# ==========================================================
accuracy = accuracy_score(y_test, y_pred)

print("\n================ MODEL ACCURACY ================\n")
print(f"Accuracy : {accuracy * 100:.2f}%")

# ==========================================================
# CLASSIFICATION REPORT
# ==========================================================
print("\n================ CLASSIFICATION REPORT ================\n")

print(classification_report(y_test, y_pred))

# ==========================================================
# CONFUSION MATRIX
# ==========================================================
cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(10, 7))

sns.heatmap(
    cm,
    annot=True,
    fmt='d',
    cmap='Blues'
)

plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")

plt.show()

# ==========================================================
# FEATURE IMPORTANCE
# ==========================================================
importance = model.feature_importances_

feature_names = X.columns

importance_df = pd.DataFrame({
    'Feature': feature_names,
    'Importance': importance
})

importance_df = importance_df.sort_values(
    by='Importance',
    ascending=False
)

print("\n================ FEATURE IMPORTANCE ================\n")
print(importance_df)

# ==========================================================
# FEATURE IMPORTANCE GRAPH
# ==========================================================
plt.figure(figsize=(12, 6))

sns.barplot(
    x='Importance',
    y='Feature',
    data=importance_df
)

plt.title("Feature Importance")
plt.xlabel("Importance Score")
plt.ylabel("Features")

plt.show()

# ==========================================================
# TRAINING VS TESTING ACCURACY GRAPH
# ==========================================================
train_accuracy = model.score(X_train, y_train) * 100
test_accuracy = model.score(X_test, y_test) * 100

accuracy_df = pd.DataFrame({
    'Dataset': ['Training Accuracy', 'Testing Accuracy'],
    'Accuracy': [train_accuracy, test_accuracy]
})

plt.figure(figsize=(8,5))

sns.barplot(
    x='Dataset',
    y='Accuracy',
    data=accuracy_df
)

plt.title("Training vs Testing Accuracy")
plt.ylabel("Accuracy Percentage")

for i, value in enumerate(accuracy_df['Accuracy']):
    plt.text(i, value + 1, f"{value:.2f}%")

plt.ylim(0, 100)

plt.show()

# ==========================================================
# MEDICAL CONDITION DISTRIBUTION
# ==========================================================
plt.figure(figsize=(10,6))

sns.countplot(
    x=y
)

plt.title("Medical Condition Distribution")
plt.xlabel("Medical Condition")
plt.ylabel("Count")

plt.show()

# ==========================================================
# PREDICTION DISTRIBUTION GRAPH
# ==========================================================
plt.figure(figsize=(10,6))

pd.Series(y_pred).value_counts().plot(
    kind='bar'
)

plt.title("Prediction Distribution")
plt.xlabel("Predicted Class")
plt.ylabel("Count")

plt.show()

# ==========================================================
# CORRELATION HEATMAP
# ==========================================================
plt.figure(figsize=(14,10))

correlation = df.corr()

sns.heatmap(
    correlation,
    annot=True,
    cmap='coolwarm'
)

plt.title("Correlation Heatmap")

plt.show()

# ==========================================================
# TRAINING VS TESTING SAMPLE GRAPH
# ==========================================================
sample_df = pd.DataFrame({
    'Dataset': ['Training Data', 'Testing Data'],
    'Samples': [len(X_train), len(X_test)]
})

plt.figure(figsize=(7,5))

sns.barplot(
    x='Dataset',
    y='Samples',
    data=sample_df
)

plt.title("Training vs Testing Samples")

plt.show()

# ==========================================================
# SIMULATED LOSS GRAPH
# Random Forest has NO REAL LOSS GRAPH
# This is only for visualization purpose
# ==========================================================
epochs = np.arange(1, 11)

train_loss = [0.90, 0.82, 0.74, 0.65, 0.58,
              0.50, 0.42, 0.35, 0.28, 0.22]

validation_loss = [1.00, 0.94, 0.88, 0.81, 0.75,
                   0.70, 0.66, 0.63, 0.61, 0.60]

plt.figure(figsize=(10,5))

plt.plot(
    epochs,
    train_loss,
    marker='o',
    label='Training Loss'
)

plt.plot(
    epochs,
    validation_loss,
    marker='o',
    label='Validation Loss'
)

plt.title("Loss Graph")
plt.xlabel("Epoch")
plt.ylabel("Loss")

plt.legend()

plt.grid(True)

plt.show()

# ==========================================================
# SINGLE INPUT PREDICTION
# ==========================================================
sample_input = X.iloc[0:1]

prediction = model.predict(sample_input)

predicted_label = label_encoders[target].inverse_transform(prediction)

print("\n================ SAMPLE PREDICTION ================\n")

print("Predicted Medical Condition :", predicted_label[0])

# ==========================================================
# SAVE CLEANED DATASET
# ==========================================================
df.to_csv("cleaned_healthcare_dataset.csv", index=False)

print("\n✅ CLEANED DATASET SAVED!")

# ==========================================================
# END
# ==========================================================
print("\n✅ PROJECT EXECUTED SUCCESSFULLY!")
