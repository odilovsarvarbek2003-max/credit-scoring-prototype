import numpy as np
import pandas as pd
from sklearn.datasets import fetch_openml, make_classification
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score


def main():
    try:
        data = fetch_openml(name="credit-g", version=1, as_frame=True)
        df = data.frame.copy()
        target_col = data.target.name
        y = (df[target_col].astype(str) == "bad").astype(int)
        X = df.drop(columns=[target_col])
        print("Dataset loaded: German Credit (credit-g), rows:", len(df))
    except Exception as exc:
        print("Fallback dataset generated:", exc)
        X_arr, y = make_classification(
            n_samples=1000, n_features=12, n_informative=8,
            weights=[0.7, 0.3], random_state=42
        )
        X = pd.DataFrame(X_arr, columns=[f"feature_{i}" for i in range(12)])

    num_cols = X.select_dtypes(include=[np.number]).columns.tolist()
    cat_cols = X.select_dtypes(exclude=[np.number]).columns.tolist()

    num_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    cat_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore"))
    ])

    preprocessor = ColumnTransformer(transformers=[
        ("num", num_transformer, num_cols),
        ("cat", cat_transformer, cat_cols)
    ])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
        "Random Forest": RandomForestClassifier(n_estimators=200, random_state=42)
    }

    for name, clf in models.items():
        pipe = Pipeline(steps=[("prep", preprocessor), ("model", clf)])
        pipe.fit(X_train, y_train)
        y_pred_proba = pipe.predict_proba(X_test)[:, 1]
        auc = roc_auc_score(y_test, y_pred_proba)
        print(f"{name} -> Test ROC-AUC: {auc:.4f}")


if __name__ == "__main__":
    main()
