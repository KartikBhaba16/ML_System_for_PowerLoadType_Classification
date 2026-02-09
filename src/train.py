#KartikBhaba_Task2
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import RandomizedSearchCV

def train_models(X_train, y_train):

    # Baseline Model
    baseline = RandomForestClassifier(
        n_estimators=200,
        random_state=42
    )
    baseline.fit(X_train, y_train)
    # Tuned Mode
    param_grid = {
        "n_estimators": [300, 500, 800],
        "max_depth": [None, 10, 20, 30],
        "min_samples_split": [2, 5, 10],
        "min_samples_leaf": [1, 2, 4],
        "max_features": ["sqrt", "log2"]
    }
    rf = RandomForestClassifier(
        random_state=42,
        class_weight="balanced"
    )
    search = RandomizedSearchCV(
        rf,
        param_grid,
        n_iter=20,
        cv=3,
        scoring="accuracy", 
        n_jobs=-1
    )
    search.fit(X_train, y_train)
    tuned = search.best_estimator_
    return baseline, tuned
