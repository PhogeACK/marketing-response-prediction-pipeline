import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier
import sys
import os

sys.path.append(os.path.dirname(__file__))

from src.feature_engineering import FeatureEngineer


from src.config import DATA_PATH, MODEL_PATH, FE_PATH

TARGET = "Response"


df = pd.read_csv(DATA_PATH)

y = df[TARGET]
X = df.drop(columns=[TARGET])

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

fe = FeatureEngineer()
fe.fit(X_train)

X_train = fe.transform(X_train)
X_test = fe.transform(X_test)

model = XGBClassifier(
    n_estimators=100,
    max_depth=4,
    learning_rate=0.1,
    random_state=42,
    use_label_encoder=False,
    eval_metric="logloss"
)

model.fit(X_train, y_train)

joblib.dump(model, MODEL_PATH)
joblib.dump(fe, FE_PATH)

print("Training complete")