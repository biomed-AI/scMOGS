"""Observed-count compact inputs; no cell graph diffusion or disease labels."""
import numpy as np
import scipy.sparse as sp
from sklearn.utils.extmath import randomized_svd


def pca_scores(x, n, seed):
    """Centered randomized PCA scores with deterministic U-based signs."""
    centered = x.copy()
    centered -= np.mean(centered, axis=0)
    u, s, _ = randomized_svd(centered, n_components=n, n_oversamples=10,
        n_iter='auto', power_iteration_normalizer='auto', transpose='auto',
        flip_sign=True, random_state=seed)
    return u * s


def lsi_scores(x, n, seed):
    # sklearn 1.1.2 TruncatedSVD(randomized, n_iter=5) computes X @ components.T.
    _, _, vt = randomized_svd(x, n_components=n, n_oversamples=10, n_iter=5,
        power_iteration_normalizer='auto', transpose='auto', flip_sign=True,
        random_state=seed)
    return np.asarray(x @ vt.T)

def standardize(x, clip):
    x = np.asarray(x, dtype=np.float32)
    mean = x.mean(0, dtype=np.float64)
    sd = x.std(0, dtype=np.float64)
    z = (x-mean[None,:])/np.maximum(sd[None,:], 1e-8)
    z[:,sd < 1e-8] = 0
    return np.clip(z, -clip, clip).astype(np.float32), sd

def normalized_counts(x):
    x = sp.csr_matrix(x, dtype=np.float64)
    return (sp.diags(1e4/np.maximum(np.asarray(x.sum(1)).ravel(), 1))@x).tocsr()

def log1p_sparse(x):
    y = x.copy()
    y.data = np.log1p(y.data)
    return y

def compact_latent(rna_log, atac, c):
    mean = np.asarray(rna_log.mean(0)).ravel()
    variance = np.asarray(rna_log.power(2).mean(0)).ravel()-mean*mean
    chosen = np.argsort(-variance, kind='mergesort')[:c['context_rna_features']]
    r, _ = standardize(rna_log[:,chosen].toarray(), c['feature_z_clip'])
    n = min(c['context_components_per_modality'], r.shape[0]-1, r.shape[1]-1, atac.shape[1]-2)
    if n < 1:
        raise ValueError('At least three cells, genes and peaks are required')
    r = pca_scores(r, n, c['context_seeds'][0])
    binary = atac.copy().astype(np.float64)
    binary.data[:] = 1
    idf = np.log1p(atac.shape[0]/np.maximum(np.asarray(binary.sum(0)).ravel(), 1))
    tfidf = normalized_counts(binary)@sp.diags(idf)
    a = lsi_scores(tfidf, n+1, c['context_seeds'][1])[:,1:]
    def unit(x):
        return x/np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)
    return (np.column_stack([unit(r),unit(a)])/np.sqrt(2)).astype(np.float32), chosen
