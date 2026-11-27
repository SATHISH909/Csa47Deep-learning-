
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV

X, y = load_breast_cancer(return_X_y=True)

params = {'n_estimators': [10, 50, 100],
          'max_depth': [3, 5, 10]}

model = RandomForestClassifier(random_state=42)

# Grid Search
grid = GridSearchCV(model, params, cv=3)
grid.fit(X, y)
print("Grid Search:", grid.best_params_)

# Random Search
random = RandomizedSearchCV(model, params, n_iter=5, cv=3,
                            random_state=42)
random.fit(X, y)
print("Random Search:", random.best_params_)
print("Best Accuracy:", random.best_score_)
