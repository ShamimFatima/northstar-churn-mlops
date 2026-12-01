from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ID_COLUMN = "customer_id"
TARGET = "churn"
LEAKY_FEATURES = ["retention_call_made"]

NUMERIC_FEATURES = [
    "tenure_months", "monthly_charges", "total_charges", "support_calls",
    "senior_citizen", "num_products", "last_login_days",
]
CATEGORICAL_FEATURES = [
    "contract", "internet_service", "payment_method"
]
ALL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES


def build_preprocessor(numeric=None, categorical=None):
    numeric = list(numeric or NUMERIC_FEATURES)
    categorical = list(categorical or CATEGORICAL_FEATURES)

    numeric_pipe = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
    ])
    categorical_pipe = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    return ColumnTransformer([
        ("num", numeric_pipe, numeric),
        ("cat", categorical_pipe, categorical),
    ])
