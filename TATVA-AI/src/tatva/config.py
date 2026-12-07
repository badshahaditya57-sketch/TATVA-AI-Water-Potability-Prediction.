"""Single source of truth for features, seeds, pipelines and search grids.

Both the training notebook and (later) the web backend import from here so
that feature order, preprocessing and model definitions can never drift apart.
"""
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

SEED = 42
TEST_SIZE = 0.20
CV_FOLDS = 5
TARGET = "Potability"
CLASS_NAMES = {0: "Non-potable", 1: "Potable"}

# Column names exactly as they appear in water_potability.csv (note: lowercase "ph").
FEATURES = [
    "ph", "Hardness", "Solids", "Chloramines", "Sulfate",
    "Conductivity", "Organic_carbon", "Trihalomethanes", "Turbidity",
]

# Units follow the public documentation of this well-known dataset. The files supplied
# with the VOIS brief do not state units, so treat them as documented assumptions.
FEATURE_META = {
    "ph": {"label": "pH", "unit": "pH units (0-14)",
           "description": "Acidity or alkalinity of the water on a 0-14 scale."},
    "Hardness": {"label": "Hardness", "unit": "mg/L",
                 "description": "Dissolved calcium and magnesium salts; the water's capacity to precipitate soap."},
    "Solids": {"label": "Total Dissolved Solids", "unit": "ppm",
               "description": "Total dissolved minerals and salts in the water (TDS)."},
    "Chloramines": {"label": "Chloramines", "unit": "ppm",
                    "description": "Chlorine-ammonia disinfectant commonly used in public water treatment."},
    "Sulfate": {"label": "Sulfate", "unit": "mg/L",
                "description": "Naturally occurring dissolved sulfate; also introduced by industrial discharge."},
    "Conductivity": {"label": "Conductivity", "unit": "uS/cm",
                     "description": "Ability of the water to conduct electricity; rises with dissolved ions."},
    "Organic_carbon": {"label": "Organic Carbon", "unit": "ppm",
                       "description": "Total organic carbon from decaying matter and synthetic sources."},
    "Trihalomethanes": {"label": "Trihalomethanes", "unit": "ug/L",
                        "description": "Disinfection by-products formed when chlorine reacts with organic matter."},
    "Turbidity": {"label": "Turbidity", "unit": "NTU",
                  "description": "Cloudiness caused by suspended particles."},
}


def make_models(seed: int = SEED) -> dict:
    """Untrained pipelines. Imputation lives *inside* each pipeline so it is
    fitted on training data only (no test leakage, also inside CV folds).
    Scaling is applied only to Logistic Regression; tree models are scale-invariant."""
    imputer = lambda: SimpleImputer(strategy="median")
    return {
        "logistic_regression": Pipeline([
            ("imputer", imputer()),
            ("scaler", StandardScaler()),
            ("model", LogisticRegression(max_iter=5000, class_weight="balanced", random_state=seed)),
        ]),
        "decision_tree": Pipeline([
            ("imputer", imputer()),
            ("model", DecisionTreeClassifier(class_weight="balanced", random_state=seed)),
        ]),
        "random_forest": Pipeline([
            ("imputer", imputer()),
            ("model", RandomForestClassifier(n_estimators=300, class_weight="balanced",
                                             random_state=seed, n_jobs=1)),
        ]),
    }


DISPLAY_NAMES = {
    "logistic_regression": "Logistic Regression",
    "decision_tree": "Decision Tree",
    "random_forest": "Random Forest",
}

PARAM_GRIDS = {
    "logistic_regression": {"model__C": [0.001, 0.01, 0.1, 1, 10, 100]},
    "decision_tree": {
        "model__max_depth": [3, 4, 5, 6, 8, 10, None],
        "model__min_samples_leaf": [1, 5, 10, 20, 40],
        "model__criterion": ["gini", "entropy"],
    },
    "random_forest": {
        "model__max_depth": [8, 12, None],
        "model__min_samples_leaf": [1, 2, 5],
        "model__max_features": ["sqrt"],
    },
}
