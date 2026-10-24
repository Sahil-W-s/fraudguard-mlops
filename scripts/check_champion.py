import pandas as pd
import mlflow.sklearn

base = "/opt/airflow/project/data/raw/"
tx = pd.read_csv(base + "train_transaction.csv", nrows=2000)
idt = pd.read_csv(base + "train_identity.csv")
df = tx.merge(idt, on="TransactionID", how="left")

model = mlflow.sklearn.load_model("models:/FraudGuardFraudDetector@champion")
print(model.predict_proba(df)[:3])