# Create an ordered gene–peak prior using MAESTRO's Enhanced model.
# Usage: Rscript scMOGS/Gene_Peak_Calculation.R <input_directory> <GRCh38|GRCh37|GRCm38>
suppressPackageStartupMessages(library(Matrix))
suppressPackageStartupMessages(library(MAESTRO))

args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 2L) {
  stop("Usage: Rscript scMOGS/Gene_Peak_Calculation.R <input_directory> <genome>")
}
directory <- normalizePath(args[1], mustWork = TRUE)
organism <- args[2]
read_names <- function(name) {
  x <- readLines(file.path(directory, paste0(name, "_names.tsv")))
  if (!length(x) || any(!nzchar(x)) || anyDuplicated(x)) {
    stop(paste("Empty or duplicate", name, "identifiers"))
  }
  x
}
genes <- read_names("Gene")
peaks <- read_names("Peak")
cells <- read_names("Cell")
rna <- Matrix::readMM(file.path(directory, "Gene_Cell.mtx"))
atac <- Matrix::readMM(file.path(directory, "Peak_Cell.mtx"))
stopifnot(identical(dim(rna), c(length(genes), length(cells))),
          identical(dim(atac), c(length(peaks), length(cells))))

all_i <- list()
all_j <- list()
all_x <- list()
starts <- seq.int(1L, length(peaks), by = 10000L)
for (b in seq_along(starts)) {
  selected <- seq.int(starts[b], min(starts[b] + 9999L, length(peaks)))
  n <- length(selected)
  identity <- sparseMatrix(i = seq_len(n), j = seq_len(n), x = 1,
                           dims = c(n, n), dimnames = list(peaks[selected], as.character(seq_len(n))))
  gp <- ATACCalculateGenescore(identity, organism = organism, decaydistance = 10000,
                               model = "Enhanced")
  triplets <- summary(as(gp, "dgCMatrix"))
  gene_rows <- match(rownames(gp)[triplets$i], genes)
  peak_columns <- match(colnames(gp)[triplets$j], colnames(identity))
  keep <- !is.na(gene_rows) & !is.na(peak_columns)
  all_i[[b]] <- gene_rows[keep]
  all_j[[b]] <- selected[peak_columns[keep]]
  all_x[[b]] <- triplets$x[keep]
  message("Processed ", max(selected), "/", length(peaks), " peaks")
}
prior <- sparseMatrix(i = unlist(all_i), j = unlist(all_j), x = unlist(all_x),
                       dims = c(length(genes), length(peaks)), dimnames = list(genes, peaks))
if (!length(prior@x) || any(!is.finite(prior@x)) || any(prior@x < 0)) {
  stop("MAESTRO did not return a valid nonnegative gene–peak prior; check genome and peak identifiers")
}
Matrix::writeMM(prior, file.path(directory, "Gene_Peak.mtx"))
message("Saved Gene_Peak.mtx in input gene and peak order")
