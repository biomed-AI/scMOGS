"""Matched within-bin LD; GWAS sampler retained from the source simulation."""
from pathlib import Path
import numpy as np
import pandas as pd
import scipy.sparse as sp
import anndata as ad
from .io import dump, log


def nearest_gene(bp, tss, indices, window=50000):
    if not len(tss): return np.full(len(bp), -1, dtype=int)
    order = np.argsort(tss, kind='stable')
    tss, indices = np.asarray(tss)[order], np.asarray(indices)[order]
    p = np.searchsorted(tss, np.asarray(bp)-1)
    left, right = np.maximum(p-1, 0), np.minimum(p, len(tss)-1)
    choose = np.where(abs(tss[left]-(np.asarray(bp)-1)) <= abs(tss[right]-(np.asarray(bp)-1)), left, right)
    return np.where(abs(tss[choose]-(np.asarray(bp)-1)) <= window, indices[choose], -1)


def prepare_local_ld(c):
    shared = Path(c['output_dir'])/'shared'
    dest = shared/'local_ld'
    if (dest/'COMPLETE.json').exists():
        # A provided resource must use exactly the same gene universe/order.
        ann = ad.read_h5ad(dest/'snp_gene_weights.h5ad', backed='r')
        names = pd.Index((shared/'Gene_names.tsv').read_text().splitlines())
        matches = names.equals(ann.var_names)
        ann.file.close()
        if not matches: raise ValueError('Matched LD genes do not match the input features')
        return dest
    dest.mkdir(exist_ok=True)
    genes = pd.read_parquet(shared/'genes_GRCh37.parquet')
    names = pd.Index((shared/'Gene_names.tsv').read_text().splitlines())
    weights, baselines, metadata = [], [], []
    nblocks = 0
    for ch in c['chromosomes']:
        variants = pd.read_parquet(shared/('reference_variants_chr%d.parquet' % ch))
        cg = genes[genes.chr == ch]
        variants['ld_block'] = ch*1000000+(variants.BP.to_numpy()-1)//1000000
        variants['mapped_gene_index'] = nearest_gene(variants.BP.to_numpy(), cg.tss, cg.source_gene_index)
        variants['mapped_gene_id'] = [names[i] if i >= 0 else None for i in variants.mapped_gene_index]
        xx = np.load(shared/('reference_X_chr%d.npy' % ch), mmap_mode='r')
        for _, v in variants.groupby('ld_block', sort=True):
            nblocks += 1
            output = np.flatnonzero(v.is_output.to_numpy())
            if not len(output): continue
            x = np.asarray(xx[:, v.cache_column.to_numpy()], dtype=np.float64)
            r2 = (x[:, output].T @ x/(len(x)-1))**2
            g = v.mapped_gene_index.to_numpy()
            linked, unique = g >= 0, np.unique(g[g >= 0])
            if len(unique):
                annotation = sp.csr_matrix((np.ones(linked.sum()),
                    (np.flatnonzero(linked), np.searchsorted(unique, g[linked]))), shape=(len(v), len(unique)))
                w = np.asarray(r2 @ annotation)
                ri, ci = np.nonzero(w)
                block = sp.csr_matrix((w[ri, ci], (ri, unique[ci])), shape=(len(output), len(names)))
            else:
                block = sp.csr_matrix((len(output), len(names)), dtype=float)
            out = v.iloc[output].copy()
            metadata.append(out)
            baselines.append(pd.DataFrame(dict(SNP=out.SNP.to_numpy(), all_gene=np.asarray(block.sum(1)).ravel(), base=r2.sum(1))))
            weights.append(block)
        log('Prepared matched local LD chromosome %d' % ch)
    if not weights: raise ValueError('No regression variants in the selected chromosomes')
    meta, base = pd.concat(metadata, ignore_index=True), pd.concat(baselines, ignore_index=True)
    matrix = sp.vstack(weights, format='csr')
    ann = ad.AnnData(matrix, obs=pd.DataFrame(index=pd.Index(meta.SNP, name='SNP')),
                     var=pd.DataFrame(index=pd.Index(names, name='gene_id')), dtype=np.float64)
    ann.write_h5ad(dest/'snp_gene_weights.h5ad', compression='gzip')
    base.to_parquet(dest/'baseline.parquet', index=False)
    meta.to_parquet(dest/'regression_snps.parquet', index=False)
    dump(dest/'COMPLETE.json', dict(success=True, n_regression_snps=len(meta), n_genes=len(names),
        n_bins=nblocks, ld='Independent 1Mb bins; empirical within-bin r squared',
        mapping='Nearest measured gene TSS within 50kb; independent of causal truth', truth_loaded=False))
    return dest


def local_gwas_z(xout,output_blocks,xcausal,causal_blocks,beta,n,rng):
    z=np.zeros(xout.shape[1]);mean=np.zeros_like(z);noise=np.zeros_like(z)
    for block in np.unique(output_blocks):
        oi=np.flatnonzero(output_blocks==block);ci=np.flatnonzero(causal_blocks==block);xx=xout[:,oi]
        # Fresh independent Gaussian per bin enforces the declared block covariance.
        noise[oi]=xx.T@rng.normal(size=xout.shape[0])/np.sqrt(xout.shape[0]-1)
        if len(ci):mean[oi]=np.sqrt(n)*(xx.T@(xcausal[:,ci]@beta[ci]))/(xout.shape[0]-1)
    return mean+noise,mean,noise
