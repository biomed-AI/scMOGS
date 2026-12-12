#!/usr/bin/env Rscript
# scDesign3 1.4.0 APIs; joint blocks contain both RNA and ATAC count features.
suppressPackageStartupMessages({library(scDesign3);library(SingleCellExperiment);library(Matrix);library(jsonlite)})
args <- commandArgs(trailingOnly=TRUE)
root <- args[1]; block <- as.integer(args[2]); cores <- as.integer(args[3]); cache <- args[4]
if (as.character(packageVersion('scDesign3')) != '1.4.0') stop('This simulator requires scDesign3 1.4.0')
spec <- fromJSON(file.path(root,'shared','execution_spec.json'))
project_seed <- as.integer(spec$seed); fit_seed <- as.integer(spec$fit_seed)
input <- file.path(root,'shared','scdesign3_input')
dest <- file.path(root,'shared','scdesign3_fit',sprintf('block_%03d',block))
dir.create(dest,recursive=TRUE,showWarnings=FALSE)
covfiles <- sort(list.files(input,pattern='^new_covariates_rep[0-9]+.tsv$',full.names=TRUE))
if(length(covfiles)>0 && all(vapply(seq_along(covfiles)-1L,function(r)file.exists(file.path(dest,sprintf('rep%02d',r),'COMPLETE.json')),logical(1)))) quit(status=0)
meta <- read.delim(file.path(input,'cells.tsv'),stringsAsFactors=FALSE)
meta$cell_type <- factor(meta$cell_type)
rownames(meta) <- meta$cell_id
bd <- file.path(input,sprintf('block_%03d',block))
features <- scan(file.path(bd,'feature_indices.tsv'),quiet=TRUE)
counts <- as.matrix(readMM(file.path(bd,'counts.mtx')))
rownames(counts) <- paste0('F',features);colnames(counts) <- meta$cell_id
sce <- SingleCellExperiment(assays=list(counts=counts),colData=meta)
set.seed(fit_seed+7000+block)
model_dir <- file.path(cache,sprintf('block_%03d',block))
dir.create(model_dir,recursive=TRUE,showWarnings=FALSE)
model_file <- file.path(model_dir,'fit.rds')
if(file.exists(model_file)) {
  fit <- readRDS(model_file); dat <- fit$data; marg <- fit$marginal; cop <- fit$copula
} else {
  cat(format(Sys.time()),'fitting block',block,'features',nrow(sce),'\n')
  dat <- construct_data(sce,assay_use='counts',celltype='cell_type',
    pseudotime=NULL,spatial=NULL,other_covariates=c('log_rna_depth','log_atac_depth'),corr_by='cell_type')
  marg <- fit_marginal(dat,mu_formula='cell_type',
    sigma_formula='1',family_use='nb',n_cores=cores,usebam=FALSE,trace=FALSE)
  failed <- vapply(marg,function(x) !is.list(x) || (length(x$fit)==1 && is.na(x$fit)),logical(1))
  unexpected <- setdiff(names(marg)[failed],dat$filtered_gene)
  if(length(unexpected)) stop('Marginal fits failed: ',paste(unexpected,collapse=','))
  if(all(failed)) {
    cop <- list(copula_list=NULL)
  } else {
    cop <- fit_copula(sce,assay_use='counts',input_data=dat$dat,marginal_list=marg,
      family_use='nb',copula='gaussian',DT=TRUE,pseudo_obs=FALSE,
      important_feature='all',if_sparse=FALSE,n_cores=cores)
  }
  temporary <- paste0(model_file,'.tmp')
  saveRDS(list(data=dat,marginal=marg,copula=cop,version=as.character(packageVersion('scDesign3'))),temporary,compress=FALSE)
  if (!file.rename(temporary,model_file)) stop('Could not save fitted model')
  write_json(list(block=block,features=length(features),filtered_features=dat$filtered_gene,
    package='scDesign3',version=as.character(packageVersion('scDesign3'))),file.path(model_dir,'fit_metadata.json'),auto_unbox=TRUE,pretty=TRUE)
}
covfiles <- sort(list.files(input,pattern='^new_covariates_rep[0-9]+.tsv$',full.names=TRUE))
write_matrix <- function(x,path) {con<-file(path,'wb');writeBin(as.double(t(x)),con,size=8,endian='little');close(con)}
for(cf in covfiles) {
  rep <- as.integer(sub('.*rep([0-9]+).tsv$','\\1',cf))
  out <- file.path(dest,sprintf('rep%02d',rep));dir.create(out,showWarnings=FALSE)
  if(file.exists(file.path(out,'COMPLETE.json'))) next
  new <- read.delim(cf,stringsAsFactors=FALSE)
  rownames(new) <- new$cell_id;new$cell_type<-factor(new$cell_type,levels=levels(meta$cell_type))
  new <- new[,c('cell_type','log_rna_depth','log_atac_depth')]
  new$corr_group <- new$cell_type
  if(all(vapply(marg,function(x) length(x$fit)==1 && is.na(x$fit),logical(1)))) {
    para<-list(mean_mat=matrix(0,nrow(new),length(features)),sigma_mat=matrix(1,nrow(new),length(features)))
    u<-matrix(.5,nrow(new),length(features));sim<-matrix(0,length(features),nrow(new))
  } else {
    para <- extract_para(sce,marginal_list=marg,n_cores=cores,family_use='nb',
      new_covariate=new,data=dat$dat)
    # Sample the actual scDesign3 Gaussian copula while retaining U for exact
    # quantile-coupled interventions; no empirical count vectors are resampled.
    set.seed(project_seed+rep*10000+8000+block)
    u <- matrix(.5,nrow(new),length(features),dimnames=list(rownames(new),rownames(sce)))
    for(g in names(cop$copula_list)) {
      ii <- which(as.character(new$corr_group)==g)
      cm <- as.matrix(cop$copula_list[[g]])
      # The fitted correlation may be singular; an eigensystem is valid for PSD matrices.
      ev <- eigen((cm+t(cm))/2,symmetric=TRUE)
      if(min(ev$values)< -1e-6) stop('Fitted copula is not positive semidefinite')
      z <- matrix(rnorm(length(ii)*nrow(cm)),length(ii),nrow(cm)) %*%
           (diag(sqrt(pmax(ev$values,0)),nrow(cm)) %*% t(ev$vectors))
      u[ii,colnames(cm)] <- pnorm(z)
    }
    u[] <- pmin(1-1e-12,pmax(1e-12,u))
    sim <- simu_new(sce,mean_mat=para$mean_mat,sigma_mat=para$sigma_mat,zero_mat=para$zero_mat,
      quantile_mat=u,copula_list=NULL,n_cores=cores,family_use='nb',
      nonnegative=TRUE,nonzerovar=FALSE,input_data=dat$dat,new_covariate=new,
      important_feature='all',filtered_gene=dat$filtered_gene)
  }
  mu<-as.matrix(para$mean_mat);sigma<-as.matrix(para$sigma_mat)
  sigma[mu==0]<-1
  if(any(!is.finite(mu)) || any(mu<0) || any(!is.finite(sigma)) || any(sigma<=0)) stop('Invalid predicted NB parameters')
  # Type-only marginals must not extrapolate sparse observations into huge means.
  if(any(apply(mu,2,max)>pmax(10,10*apply(counts,1,max)))) stop('Unbounded fitted means')
  write_matrix(mu,file.path(out,'mean.bin'))
  write_matrix(sigma,file.path(out,'dispersion.bin'))
  write_matrix(u,file.path(out,'uniform.bin'))
  writeMM(as(sim,'sparseMatrix'),file.path(out,'counts.mtx'))
  write_json(list(success=TRUE,n_cells=nrow(new),n_features=length(features),
    replicate=rep,block=block),file.path(out,'COMPLETE.json'),auto_unbox=TRUE)
  cat(format(Sys.time()),'generated block',block,'rep',rep,'\n')
}
