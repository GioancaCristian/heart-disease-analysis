import numpy as np

def inlocuireNAN(X):
    medii_pe_coloane = np.nanmean(a=X, axis=0)
    pozitie = np.where(np.isnan(X))
    X[pozitie] = medii_pe_coloane[pozitie[1]]
    return X


def standardise(x):
    means = np.mean(x, axis=0)
    stds = np.std(x, axis=0)
    Xstd = (x - means) / stds
    return Xstd


def replace_na(X):
    means = np.nanmean(X, axis=0)
    k_nan = np.where(np.isnan(X))
    X[k_nan] = means[k_nan[1]]
    return X


def threshold(h):
    m = np.shape(h)[0]
    dist_1 = h[1:, 2]
    dist_2 = h[:m-1, 2]
    dif = dist_1 - dist_2
    j = np.argmax(dif)
    threshold = (h[j, 2] + h[j+1, 2]) / 2
    return threshold, j, m
