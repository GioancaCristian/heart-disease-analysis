import pandas as pd
import numpy as np

import Grafice as g
import utile as utl
import scipy.cluster.hierarchy as hclust


fileName = './dataIN/heart_disease.csv'

tabel = pd.read_csv(fileName)

print(tabel)

categorical_cols = ['ChestPainType', 'RestingECG', 'ExerciseAngina', 'ST_Slope']
tabel_encoded = pd.get_dummies(tabel, columns=categorical_cols, drop_first=False)
y = tabel_encoded["HeartDisease"].values
X_df = tabel_encoded.drop(columns=["HeartDisease"])

print("One-Hot Encoded DataFrame:\n", X_df.head(), "\n")

X = utl.replace_na(X_df.values.astype(float))
X_std = utl.standardise(X)

obs = tabel_encoded.index.values
# print(obs, type(obs), obs.shape)
n = len(obs)
print('Nr. observatii:', n)

vars = X_df.columns.values
print(vars, type(vars), vars.shape)
m = len(vars)
print('Nr. variabile:', m)

X_std_df = pd.DataFrame(data=X_std, index=obs, columns=vars)
X_std_df.to_csv(path_or_buf='./dataOUT/X_std.csv')

metode = list(hclust._LINKAGE_METHODS)
print(metode, type(metode))

h_1 = hclust.linkage(y=X_std, method='ward', metric='euclidean')
print(h_1, type(h_1))

threshold, j, k = utl.threshold(h_1)
print(threshold, j, k)

g.dendrogram(h=h_1, labels=obs,
    title="Dendrograma cluster ierarhic - method='ward', metric='euclidean'",
    threshold=threshold, colors=None, truncate_mode='lastp', p=30)

h_2 = hclust.linkage(y=X_std, method='average', metric='euclidean')
print(h_2, type(h_2))

threshold, j, k = utl.threshold(h_2)
print(threshold, j, k)

g.dendrogram(h=h_2, labels=obs,
    title="Dendrograma cluster ierarhic - method='average', metric='euclidean'",
    threshold=threshold, colors=None, truncate_mode='lastp', p=30)

h_3 = hclust.linkage(y=X_std.T, method='average', metric='correlation')
print(h_3, type(h_3))

threshold, j, k = utl.threshold(h_3)
print(threshold, j, k)

g.dendrogram(h=h_3, labels=vars,
    title="Dendrograma cluster ierarhic variabile - method='average', metric='correlation'",
    threshold=threshold, colors=None)

g.afisare()
