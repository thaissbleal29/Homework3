import pandas as pd
from sklearn.preprocessing import StandardScaler


tr = pd.read_csv("Data/training.csv")
ts = pd.read_csv("Data/testing.csv")
reduced = pd.read_csv("Data/reducedSet.csv")["x"].tolist()

Xtr = tr[reduced]
Xts = ts[reduced]
ytr = (tr["Class"] == "successful").astype(int)   # 1 = successful, 0 = unsuccessful
yts = (ts["Class"] == "successful").astype(int)

# Infos
print(f"treino {Xtr.shape}, teste {Xts.shape}")
print("NaN treino/teste:", Xtr.isna().sum().sum(), Xts.isna().sum().sum())
print("preditores binários:", (Xtr.nunique() == 2).sum())
print("proporção successful treino/teste:", ytr.mean().round(3), yts.mean().round(3))

# Processamento
scaler = StandardScaler().fit(Xtr)
Xtr = pd.DataFrame(scaler.transform(Xtr), columns=Xtr.columns)
Xts = pd.DataFrame(scaler.transform(Xts), columns=Xts.columns)

Xtr.assign(Class=ytr.values).to_csv("PreProcData/treino_padronizado.csv", index=False)
Xts.assign(Class=yts.values).to_csv("PreProcData/teste_padronizado.csv", index=False)