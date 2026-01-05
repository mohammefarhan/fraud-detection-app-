import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report
from sklearn.ensemble import GradientBoostingClassifier

from imblearn.over_sampling import SMOTE


# ================= LOAD DATA =================
df = pd.read_csv("Fraud_Analysis_Dataset.csv")

# ================= CLEAN =================
df = df.drop(["nameOrig", "nameDest", "step"], axis=1)

# ================= ENCODE =================
le = LabelEncoder()
df["type"] = le.fit_transform(df["type"])

# ================= SPLIT =================
X = df.drop("isFraud", axis=1)
y = df["isFraud"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42, stratify=y
)

# ================= SMOTE =================
smote = SMOTE(random_state=42)
X_train_smote, y_train_smote = smote.fit_resample(X_train, y_train)

# ================= MODEL =================
model = GradientBoostingClassifier(
    n_estimators=250,
    learning_rate=0.05,
    max_depth=3,
    random_state=42
)

model.fit(X_train_smote, y_train_smote)

# ================= EVALUATION =================
print(classification_report(y_test, model.predict(X_test)))

# ================= SAVE =================
joblib.dump(model, "fraud_model_smote.pkl")
joblib.dump(le, "type_encoder.pkl")

print("✅ Model & encoder saved")
