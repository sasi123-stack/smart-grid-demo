
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score
from sklearn.model_selection import train_test_split
import joblib

FEATURES = [
    "voltage",
    "frequency",
    "power_flow",
    "breaker",
    "physics_residual"
]

class PhysicsInformedDetector:

    def __init__(self):
        self.model = RandomForestClassifier(
            n_estimators=120,
            random_state=42
        )

    def train(self, df):
        X = df[FEATURES]
        y = df["attack"]

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )

        self.model.fit(X_train, y_train)

        preds = self.model.predict(X_test)

        acc = accuracy_score(y_test, preds)
        report = classification_report(y_test, preds)

        return acc, report

    def predict(self, data):
        return self.model.predict(data[FEATURES])

    def predict_proba(self, data):
        return self.model.predict_proba(data[FEATURES])[:,1]

    def save(self, path="detector.pkl"):
        joblib.dump(self.model, path)

    def load(self, path="detector.pkl"):
        self.model = joblib.load(path)
