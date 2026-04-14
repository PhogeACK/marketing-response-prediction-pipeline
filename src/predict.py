import pandas as pd
import joblib


from src.config import MODEL_PATH, FE_PATH


# load artifacts
model = joblib.load(MODEL_PATH)
fe = joblib.load(FE_PATH)


def predict(input_df):
    # apply same feature engineering
    X = fe.transform(input_df)

    # predict
    preds = model.predict(X)
    probs = model.predict_proba(X)[:, 1]

    return preds, probs


if __name__ == "__main__":
    # example: take 5 rows from dataset
    df = pd.read_csv(r"C:\Users\Almog\DS Projects\PROD projects\1st_project\data\marketing.csv").drop(columns=["Response"]).head(5)

    preds, probs = predict(df)

    print("Predictions:", preds)
    print("Probabilities:", probs)