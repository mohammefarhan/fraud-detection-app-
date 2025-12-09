import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.ensemble import GradientBoostingClassifier


# ================= LOAD DATASET =================

df = pd.read_csv("Fraud_Analysis_Dataset.csv")


# ================= DROP USELESS COLUMNS =================

df = df.drop(["nameOrig", "nameDest", "step"], axis=1)


# ================= LABEL ENCODING =================

le = LabelEncoder()
df["type"] = le.fit_transform(df["type"])   # convert TRANSFER/CASH_OUT etc into numbers


# ================= SPLIT FEATURES & TARGET =================

X = df.drop("isFraud", axis=1)
y = df["isFraud"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42, stratify=y
)


# ================= TRAIN MODEL =================

model = GradientBoostingClassifier(
    n_estimators=250,
    learning_rate=0.05,
    max_depth=3,
    random_state=42
)

model.fit(X_train, y_train)


# ================= RESULTS =================

print("\n=== TRAIN PERFORMANCE ===")
print("Accuracy:", accuracy_score(y_train, model.predict(X_train)))
print(classification_report(y_train, model.predict(X_train)))

print("\n=== TEST PERFORMANCE ===")
print("Accuracy:", accuracy_score(y_test, model.predict(X_test)))
print(classification_report(y_test, model.predict(X_test)))


# ================= CONFUSION MATRIX =================

cm = confusion_matrix(y_test, model.predict(X_test))
plt.figure(figsize=(6,4))
sns.heatmap(cm, annot=True, fmt="d", cmap="Purples")
plt.title("Fraud Detection Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.show()


# ================= SAVE MODEL =================

joblib.dump(model, "fraud_model_reduced.pkl")
print("\n🔥 Model successfully saved as fraud_model_reduced.pkl")
