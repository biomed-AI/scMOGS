"""PLINK A1 dosage, shared structural effects, and exact implicit LD."""
from __future__ import annotations
import numpy as np

# PLINK SNP-major bits: 00=A1/A1, 01=missing, 10=heterozygous, 11=A2/A2.
DOSAGE = np.array([2.,np.nan,1.,0.],dtype=np.float32)

def read_bed(path, n_samples, rows):
    with open(path,'rb') as f:
        if f.read(3)!=b'\x6c\x1b\x01': raise ValueError('Not SNP-major PLINK BED')
    width=(n_samples+3)//4
    raw=np.memmap(path,mode='r',dtype=np.uint8,offset=3).reshape(-1,width)
    b=np.asarray(raw[np.asarray(rows,dtype=int)])
    bits=((b[:,:,None] >> (2*np.arange(4,dtype=np.uint8))) & 3).reshape(len(rows),-1)[:,:n_samples]
    return DOSAGE[bits].T

def standardize(g):
    missing=np.mean(~np.isfinite(g),axis=0)
    mean=np.nanmean(g,axis=0)
    g=np.where(np.isfinite(g),g,mean)
    sd=g.std(axis=0,ddof=1)
    maf=np.minimum(mean/2,1-mean/2)
    x=(g-mean)/np.where(sd>0,sd,1)
    return x.astype(np.float32),maf,missing,sd

def coefficients(scenario,n,rng,rna_scale,atac_scale):
    sign=lambda:rng.choice([-1.,1.],n)
    a=np.zeros(n); eta=np.zeros(n); xi=np.zeros(n); theta=np.zeros(n); phi=np.zeros(n)
    if scenario=='rna_only': xi=rna_scale*sign(); theta=sign()
    elif scenario=='atac_only': a=atac_scale*sign(); phi=sign()
    elif scenario=='joint': a=atac_scale*sign(); eta=(rna_scale/atac_scale)*sign(); theta=sign()
    elif scenario=='asymmetric_rna':
        a=.25*atac_scale*sign(); eta=np.ones(n)*.25; xi=rna_scale*sign(); theta=sign(); phi=sign()
    elif scenario=='asymmetric_atac':
        a=atac_scale*sign(); eta=np.ones(n)*.25; theta=sign(); phi=sign()
    elif scenario not in ('null_genetic','null_non_genetic_perturbation'):
        raise NotImplementedError(scenario)
    return dict(alpha=a,eta=eta,xi=xi,theta=theta,phi=phi)

def beta_from_structure(p,qbar):
    return qbar*(p['theta']*p['xi']+p['alpha']*p['phi']+p['alpha']*p['eta']*p['theta'])

def genetic_variance(x,beta,chrom):
    return sum(float(np.sum((x[:,chrom==ch]@beta[chrom==ch])**2)/(x.shape[0]-1)) for ch in np.unique(chrom))

def calibrate(p,qbar,x,chrom,h2):
    beta=beta_from_structure(p,qbar)
    vg=genetic_variance(x,beta,chrom)
    if h2>0 and vg<=0: raise ValueError('Non-null architecture has zero genetic variance')
    scale=np.sqrt(h2/vg) if h2>0 else 0.
    p['theta']*=scale; p['phi']*=scale
    beta=beta_from_structure(p,qbar)
    return beta,genetic_variance(x,beta,chrom),scale

def expectation(p,genotypes,q):
    da=q[:,None]*genotypes*p['alpha']
    dr=q[:,None]*genotypes*p['xi']+da*p['eta']
    return dr,da

def gwas_z(xout,xcausal,beta,n,rng):
    latent=xcausal@beta
    mean=np.sqrt(n)*(xout.T@latent)/(xout.shape[0]-1)
    noise=xout.T@rng.normal(size=xout.shape[0])/np.sqrt(xout.shape[0]-1)
    return mean+noise,mean,noise
