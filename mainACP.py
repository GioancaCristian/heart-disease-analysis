import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings("ignore", category=RuntimeWarning)

import utile as utl
import acp.ACP as acp
import Grafice as g


tabel = pd.read_csv('dataIN/heart_disease.csv')
print(tabel)

categorical_cols = ['ChestPainType', 'RestingECG', 'ExerciseAngina', 'ST_Slope']
tabel_encoded = pd.get_dummies(tabel, columns=categorical_cols, drop_first=False)
y = tabel_encoded["HeartDisease"].values
tabel_encoded = tabel_encoded.drop(columns=["HeartDisease"])
tabel_encoded = tabel_encoded.astype(float)
print("\nOne-Hot Encoded DataFrame:")
print(tabel_encoded)

obsNume = tabel_encoded.index.values
print(obsNume, type(obsNume), obsNume.shape)

varNume = tabel_encoded.columns.values
print(varNume, type(varNume), varNume.shape)

matrice_numerica = tabel_encoded.values.astype(float)
print(type(matrice_numerica), matrice_numerica.shape)

n = matrice_numerica.shape[0]
print('nr. observatii:', n)

m = len(varNume)
print('nr. de variabile', m)

X = utl.inlocuireNAN(matrice_numerica)

X_df = pd.DataFrame(data=X, index=obsNume, columns=varNume)
X_df.to_csv(path_or_buf='./dataOUT/X.csv')

scaler = StandardScaler()
X_std = scaler.fit_transform(X)

X_std_df = pd.DataFrame(data=X_std, index=obsNume, columns=varNume)
X_std_df.to_csv(path_or_buf='./dataOUT/X_std.csv')

modelACP = acp.ACP(matrice=X)

R = modelACP.getCorr()
R_df = pd.DataFrame(data=R, index=varNume, columns=varNume)
R_df.to_csv(path_or_buf='./dataOUT/R.csv')
g.corelograma(R2=R_df, titlu='Matricea de corelatie')

alpha = modelACP.getValProp()
alpha = np.clip(alpha, 0, None)
print(alpha)
alpha_df = pd.DataFrame(data={'Valori proprii': alpha,
                              'Varianta explicata': alpha/np.sum(alpha)*100})
alpha_df.to_csv(path_or_buf='./dataOUT/ValoriProprii.csv')
g.valori_proprii(valori=alpha)

Rxc = modelACP.getRxc()
Rxc_df = pd.DataFrame(data=Rxc, index=varNume,
                      columns=['C'+str(i+1) for i in range(Rxc.shape[1])])
Rxc_df.to_csv(path_or_buf='./dataOUT/Rxc.csv')
g.corelograma(R2=Rxc_df, titlu='Corelograma factorilor de corelatie')

g.cercul_corelatiilor(R2=Rxc_df, V1=0, V2=1)

scoruri = modelACP.getScoruri()
scoruri_df = pd.DataFrame(data=scoruri, index=obsNume,
                         columns=['C'+str(i+1) for i in range(scoruri.shape[1])])
scoruri_df.to_csv(path_or_buf='./dataOUT/Scoruri.csv')

cal_obs = modelACP.getCalObs()
cal_obs_df = pd.DataFrame(data=cal_obs, index=obsNume,
                         columns=['C'+str(i+1) for i in range(cal_obs.shape[1])])
cal_obs_df.to_csv(path_or_buf='./dataOUT/CalitateaReprezentariiObservatiilor.csv')

g.afisare()
