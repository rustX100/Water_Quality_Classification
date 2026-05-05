
import pandas as pd
import numpy as np
import pickle

from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, FunctionTransformer
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report


def apply_feature_engineering(df):

    if isinstance(df, np.ndarray):
        df = pd.DataFrame(
            df,
            columns=[
                'ph', 'Hardness', 'Solids', 'Chloramines', 'Sulfate',
                'Conductivity', 'Organic_carbon',
                'Trihalomethanes', 'Turbidity'
            ]
        )

    df = df.copy()

    df['is_ph_safe'] = df['ph'].between(6.5, 8.5).astype(int)
    df['is_turbidity_safe'] = (df['Turbidity'] < 5).astype(int)
    df['is_sulfate_safe'] = (df['Sulfate'] < 250).astype(int)

    df['solids_per_conductivity'] = (
        df['Solids'] / (df['Conductivity'] + 0.001)
    )

    bins = [-np.inf, 60, 120, 180, np.inf]
    labels = [1, 2, 3, 4]
    df['hardness_category'] = (
        pd.cut(df['Hardness'], bins=bins, labels=labels)
        .fillna(3)
        .astype(int)
    )

    df['total_organic_load'] = (
        df['Organic_carbon'] + df['Trihalomethanes']
    )

    return df


# ===============================
# 3. Load Dataset
df = pd.read_csv("water_potability.csv")

X = df.drop("Potability", axis=1)
y = df["Potability"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)


# ===============================
# 4. Pipeline (ONLY preprocessing)
# ===============================
preprocessor = Pipeline([
    ("imputer", SimpleImputer(strategy="mean")),
    ("feature_engineering", FunctionTransformer(apply_feature_engineering)),
    ("scaler", StandardScaler())
])

model = Pipeline([
    ("preprocessor", preprocessor),
    ("classifier", SVC(
        kernel="rbf",
        C=1.0,
        gamma="scale",
        probability=True,
        random_state=42
    ))
])


# ===============================
# 5. Train Model
# ===============================
model.fit(X_train, y_train)


# ===============================
# 6. Evaluate (Readable labels)
# ===============================
y_pred = model.predict(X_test)

label_map = {0: "Not Potable", 1: "Potable"}
y_pred_labels = [label_map[p] for p in y_pred]

print("Accuracy:", accuracy_score(y_test, y_pred))
print(classification_report(
    y_test,
    y_pred,
    target_names=["Not Potable", "Potable"]
))

print("\nSample Predictions:")
for i in range(5):
    print(f"{i+1}. {y_pred[i]} → {y_pred_labels[i]}")


# ===============================
# 7. Save Model
# ===============================
with open("svc_model.pkl", "wb") as f:
    pickle.dump(model, f)

print("\n✅ Model saved as svc_model.pkl")