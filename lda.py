import pandas as pd
import numpy as np 
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report,
    log_loss,
    brier_score_loss,
    roc_auc_score
)

# Carregamento dos dados pré-processados
tr = pd.read_csv("PreProcData/treino_padronizado.csv")
ts = pd.read_csv("PreProcData/teste_padronizado.csv")

Xtr = tr.drop(columns=["Class"])
ytr = tr["Class"]

Xts = ts.drop(columns=["Class"])
yts = ts["Class"]

# Treinamento do LDA
lda = LinearDiscriminantAnalysis(solver="svd")

lda.fit(Xtr, ytr)

# Predições
y_pred = lda.predict(Xts)
y_prob = lda.predict_proba(Xts)

# Probabilidade de pertencer à classe successful
prob_success = y_prob[:, 1]

# Avaliação
print("\n===== RESULTADOS DO LDA =====")

print("Acurácia:", accuracy_score(yts, y_pred))
print("Perda Log:", log_loss(yts, y_prob))
print("Brier Score:", brier_score_loss(yts, prob_success))


print("\nMatriz de confusão:")
print(confusion_matrix(yts, y_pred))

print("\nRelatório de classificação:")
print(classification_report(yts, y_pred))

print("\nProbabilidades a priori:")
print(lda.priors_)

# Resultados individuais
resultados = pd.DataFrame({
    "Classe_Real": yts,
    "Classe_Predita": y_pred,
    "P_Unsuccessful": y_prob[:, 0],
    "P_Successful": y_prob[:, 1]
})

print("\nPrimeiras predições:")
print(resultados.head(10))

resultados.to_csv("probabilidades_lda.csv", index=False) 
             #Matriz de confusão cm = confusion_matrix(yts, y_pred)
cm = confusion_matrix(yts, y_pred)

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
plt.title("Matriz de confusão - LDA")
plt.tight_layout()
plt.show()
