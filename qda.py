import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from pathlib import Path

from sklearn.discriminant_analysis import QuadraticDiscriminantAnalysis
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.metrics import (
    confusion_matrix,
    accuracy_score,
    classification_report,
    brier_score_loss,
     log_loss
)


BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "PreProcData"

tr = pd.read_csv(DATA_DIR / "treino_padronizado.csv")
ts = pd.read_csv(DATA_DIR / "teste_padronizado.csv")

# Separação entre preditores e variável de classe

Xtr = tr.drop(columns=["Class"])
ytr = tr["Class"].astype(int)

Xts = ts.drop(columns=["Class"])
yts = ts["Class"].astype(int)


#informacoes dos dados

print("\nDADOS:")

print(f"Treinamento (n° obs, n° pred.): {Xtr.shape}")
print(f"Teste (n° obs, n° pred.): {Xts.shape}")

print("\nDistribuição das classes de treinamento:")
print(ytr.value_counts().sort_index())

print("\nDistribuição das classes de teste:")
print(yts.value_counts().sort_index())

#definifão dos parâmetros

param_grid = {
    "reg_param": [0.01, 0.05, 0.1, 0.2, 0.5, 0.8, 1.0]
}

#validação cruzada com 5 folds

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

print("\nTREINAMENTO:")

resultados = []

for reg in param_grid["reg_param"]:
    qda = QuadraticDiscriminantAnalysis(
        reg_param=reg,
        store_covariance=True
    )

    scores = cross_val_score(
        qda,
        Xtr,
        ytr,
        scoring="accuracy",
        cv=cv,
        n_jobs=-1
    )

    resultados.append(scores.mean())

best_reg = param_grid["reg_param"][np.argmax(resultados)]

qda = QuadraticDiscriminantAnalysis(
    reg_param=best_reg,
    store_covariance=True
)

qda.fit(Xtr, ytr)

best_qda = qda

print("\nPARAMETROS ESTIMADOS:")

#classes
print("\nClasses:")
print(best_qda.classes_)

#probabilidades a priori
print("\nProbabilidades a priori (pi_k):")
print(best_qda.priors_)

#vetores de medias
print("\nVetores de medias (mu_k):")

for k, classe in enumerate(best_qda.classes_):
    print(f"\nClasse {classe}:")
    print(best_qda.means_[k])

#matrizes de covariancia
print("\nDimensoes das matrizes de covariancia:")

for k, classe in enumerate(best_qda.classes_):
    print(f"Classe {classe}:")
    print(best_qda.covariance_[k].shape)


#probabilidades previstas para a classe Successful (1)
y_prob = best_qda.predict_proba(Xts)[:, 1]

#calculo do brier scre e log loss
brier = brier_score_loss(yts, y_prob)
loss = log_loss(yts, best_qda.predict_proba(Xts))

#predicoes no conjunto de TESTE!

y_pred = best_qda.predict(Xts)

cm = confusion_matrix(
    yts,
    y_pred,
    labels=[0, 1]
)

print("\nMATRIZ DE CONFUSÃO:")

print("                 Predito")
print("              Unsuccessful Successful")
print(f"Unsuccessful     {cm[0,0]:5d}      {cm[0,1]:5d}")
print(f"Successful       {cm[1,0]:5d}      {cm[1,1]:5d}")


accuracy = accuracy_score(yts, y_pred)

print("\nACURÁCIA FINAL:")

print(f"Overall Accuracy: {accuracy:.4f}")
print(f"Overall Accuracy (%): {accuracy * 100:.2f}%")

print(f"Brier Score: {brier:.4f}")
print(f"Log Loss: {loss:.4f}")

#heatmap da matriz de confusao

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["Unsuccessful", "Successful"],
    yticklabels=["Unsuccessful", "Successful"]
)

plt.xlabel("Classe predita")
plt.ylabel("Classe real")
plt.title("Matriz de confusão - QDA")
plt.tight_layout()
plt.show()
