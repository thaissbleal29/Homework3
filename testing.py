import numpy as np
import pandas as pd
from knn import KNN

tr = pd.read_csv("PreProcData/treino_padronizado.csv")
ts = pd.read_csv("PreProcData/teste_padronizado.csv")

Xtr = tr.drop(columns=["Class"])
ytr = tr["Class"]

Xts = ts.drop(columns=["Class"])
yts = ts["Class"].to_numpy()

model = KNN(k=3)
model.fit(Xtr, ytr)
predictions = model.predict(Xts)

print(predictions)

acc = np.mean(predictions == yts)
print(acc)
