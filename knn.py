from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    log_loss,
    brier_score_loss,
)

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "Data"

# Dadis
tr = pd.read_csv(DATA_DIR / "training.csv")
ts = pd.read_csv(DATA_DIR / "testing.csv")
reduced = pd.read_csv(DATA_DIR / "reducedSet.csv")["x"].tolist()

Xtr = tr[reduced]
ytr = (tr["Class"] == "successful").astype(int)

Xts = ts[reduced]
yts = (ts["Class"] == "successful").astype(int)

# Infos
print("\nDADOS:")
print(f"Treinamento (n° obs, n° pred.): {Xtr.shape}")
print(f"Teste (n° obs, n° pred.): {Xts.shape}")

print("\nDistribuição das classes de treinamento:")
print(ytr.value_counts().sort_index())

print("\nDistribuição das classes de teste:")
print(yts.value_counts().sort_index())

# CV 5 folds
pipe = Pipeline([
    ("scaler", StandardScaler()),
    ("knn", KNeighborsClassifier()),
])

param_grid = {
    "knn__n_neighbors": list(range(1, 52, 2))
}

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42,
)

grid_search = GridSearchCV(
    estimator=pipe,
    param_grid=param_grid,
    scoring="accuracy",
    cv=cv,
    n_jobs=-1,
    refit=True,
)

print("\nTREINAMENTO:")
grid_search.fit(Xtr, ytr)

best_knn = grid_search.best_estimator_
best_k = grid_search.best_params_["knn__n_neighbors"]

print(f"Melhor k (CV): {best_k}")
print(f"Acurácia média (CV): {grid_search.best_score_:.4f}")

# Predições no conjunto de teste
y_pred = best_knn.predict(Xts)
y_prob = best_knn.predict_proba(Xts)
prob_success = y_prob[:, 1]

# Avaliação
print("\n RESULTADOS DO k-NN")
print(f"Acurácia: {accuracy_score(yts, y_pred):.4f} ({accuracy_score(yts, y_pred) * 100:.2f}%)")
print(f"Perda Log: {log_loss(yts, y_prob):.4f}")
print(f"Brier Score: {brier_score_loss(yts, prob_success):.4f}")

cm = confusion_matrix(yts, y_pred, labels=[0, 1])

print("\nMATRIZ DE CONFUSÃO:")
print("                 Predito")
print("              Unsuccessful Successful")
print(f"Unsuccessful     {cm[0, 0]:5d}      {cm[0, 1]:5d}")
print(f"Successful       {cm[1, 0]:5d}      {cm[1, 1]:5d}")

# Resultados individuais
resultados = pd.DataFrame({
    "Classe_Real": yts,
    "Classe_Predita": y_pred,
    "P_Unsuccessful": y_prob[:, 0],
    "P_Successful": prob_success,
})

print("\nPrimeiras predições:")
print(resultados.head(10))

# Gráfico da matriz de confusão
sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["Unsuccessful", "Successful"],
    yticklabels=["Unsuccessful", "Successful"],
)

plt.xlabel("Classe predita")
plt.ylabel("Classe real")
plt.title(f"Matriz de confusão - k-NN (k={best_k})")
plt.tight_layout()
plt.show()