#!/usr/bin/env Rscript
# The source experiment used scDesign3 1.4.0 from Bioconductor 3.20, R 4.4.
if (getRversion() < '4.4.0' || getRversion() >= '4.5.0') stop('Use an R 4.4 environment for Bioconductor 3.20')
if (!requireNamespace('BiocManager', quietly=TRUE)) install.packages('BiocManager', repos='https://cloud.r-project.org')
BiocManager::install(version='3.20', update=FALSE, ask=FALSE)
BiocManager::install(c('scDesign3', 'SingleCellExperiment', 'BiocParallel'), update=FALSE, ask=FALSE)
install.packages(c('Matrix', 'jsonlite'), repos='https://cloud.r-project.org')
stopifnot(as.character(packageVersion('scDesign3')) == '1.4.0')
