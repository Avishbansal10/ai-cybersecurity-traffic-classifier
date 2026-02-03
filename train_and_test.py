import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import accuracy_score, classification_report, recall_score
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC

# -----------------------------
# LOAD DATA
# -----------------------------
data = pd.read_csv("nsl_kdd.csv")

# Convert labels: normal = 0, attack = 1
data['label'] = data['label'].apply(lambda x: 0 if x == 'normal' else 1)

# Encode categorical features
encoder = LabelEncoder()
for col in data.select_dtypes(include=['object']).columns:
    data[col] = encoder.fit_transform(data[col])

# Split features and target
X = data.drop('label', axis=1)
y = data['label']

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Feature scaling
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# -----------------------------
# MODELS
# -----------------------------
lr = LogisticRegression(max_iter=1000)
rf = RandomForestClassifier(n_estimators=100, random_state=42)
svm = SVC(kernel='rbf', probability=True)

models = {
    "Logistic Regression": lr,
    "Random Forest": rf,
    "SVM": svm
}

# -----------------------------
# TRAIN & EVALUATE
# -----------------------------
print("\nMODEL COMPARISON RESULTS\n")

best_model = None
best_recall = 0

for name, model in models.items():
    model.fit(X_train, y_train)
    preds = model.predict(X_test)

    acc = accuracy_score(y_test, preds)
    rec = recall_score(y_test, preds)

    print(f"{name}")
    print(f"Accuracy: {acc:.4f}")
    print(f"Recall:   {rec:.4f}")
    print(classification_report(y_test, preds))

    if rec > best_recall:
        best_recall = rec
        best_model = model

print("\n✅ BEST MODEL SELECTED:", type(best_model).__name__)

# -----------------------------
# USER-FRIENDLY PREDICTION
# -----------------------------
def predict_with_risk(sample):
    prob = best_model.predict_proba(sample)[0][1]

    if prob > 0.8:
        return "🚨 MALICIOUS | Risk: HIGH"
    elif prob > 0.5:
        return "⚠️ SUSPICIOUS | Risk: MEDIUM"
    else:
        return "✅ BENIGN | Risk: LOW"

# Test on one sample
print("\nSample Prediction:")
print(predict_with_risk(X_test[:1]))
