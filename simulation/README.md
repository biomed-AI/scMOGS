# Simulating paired single-cell multi-omics data and GWAS

This module implements the causal simulation design used in the scMOGS
benchmark: fit a blockwise scDesign3 model to real paired RNA/ATAC counts,
sample new cells, add an activated molecular program and signed genetic
effects, and simulate GWAS using matched local LD. All input data are read-only;
generated data and fitting artifacts go to the requested output directory.

See the executable [Tutorial 1 notebook](../Tutorial/Tutorial%201/Tutorial_1.ipynb) for the complete workflow,
including scMOGS training, S-LDSC and evaluation.

## Software

Install the Python environment described in the main [README](https://github.com/biomed-AI/scMOGS/blob/main/README.md).
The simulator additionally needs **R 4.4 and scDesign3 1.4.0**, with
SingleCellExperiment, Matrix and jsonlite. In a separate R 4.4 environment, run:

```bash
Rscript simulation/install_scdesign3.R
```

Pass the executable with `--rscript /path/to/Rscript` if R is in a different
environment. The simulator checks the scDesign3 version before fitting.
`--workers` controls simultaneous feature blocks and `--cores_per_worker`
controls cores per block. The default is four workers and one core per worker.

## Genomic and LD reference

`--reference_dir` is a prepared simulation scaffold, with:

```text
Gene_names.tsv                     # reference RNA feature order
Peak_names.tsv                     # reference ATAC feature order (GRCh38 IDs)
gene_peak_prior.npz                 # generic simulator prior, genes × peaks
genes_GRCh37.parquet                # gene_id, chr, tss, source_gene_index
peaks_GRCh37.parquet                # original lifted peak mappings
causal_candidate_pool.parquet      # eligible positional SNP–gene–peak triples
reference_fam.tsv                   # reference individuals
reference_X_chr1.npy ... chr22.npy  # standardized A1 genotypes, individuals × SNPs
reference_variants_chr1.parquet ... reference_variants_chr22.parquet
local_ld/                          # optional reusable matched regression reference
  snp_gene_weights.h5ad
  baseline.parquet
  regression_snps.parquet
  COMPLETE.json
```

Each variant table contains `SNP, CHR, BP, A1, A2, MAF, cache_column,
is_output`; `BP` is 1-based GRCh37 and `cache_column` indexes the matching
genotype matrix. Genotypes must be centered and divided by their sample SD.
The original scaffold uses 489 European reference individuals. It uses
empirical LD within fixed 1-Mb bins and assumes independence across bins;
GWAS and regression weights use the same reference.

## Run a simulation

All commands below are run from the repository root:

```bash
python simulation/run_simulation.py \
  --rna_h5ad "Data_example/Tutorial 1/scDesign3_reference/rna.h5ad" \
  --atac_h5ad "Data_example/Tutorial 1/scDesign3_reference/atac.h5ad" \
  --cell_type_key cell_type \
  --reference_dir "Data_example/Tutorial 1/simulation_reference" \
  --output_dir outputs/simulation_PG200_LF1 \
  --n_cells 2000 --n_pseudo_donors 40 --replicates 1 \
  --n_program_genes 200 --n_causal_genes 50 \
  --log_fold 1.0 --h2 0.05 --n_gwas 200000 \
  --rscript /path/to/Rscript --workers 4 --cores_per_worker 1
```

`--stage all` is the default. Stages may also be run separately:

```bash
python simulation/run_simulation.py --config simulation/example_config.json \
  --reference_dir "Data_example/Tutorial 1/simulation_reference" --stage prepare
python simulation/run_simulation.py \
  --config outputs/simulation_PG200_LF1/simulation_config.json --stage fit
python simulation/run_simulation.py \
  --config outputs/simulation_PG200_LF1/simulation_config.json --stage generate
```

Paths in an input JSON are resolved from the working directory. Saved
configurations contain absolute paths. CLI parameters override JSON values.
An output directory is locked to its saved configuration. Repeat the same
command to resume completed blocks/cases, or choose another output directory
when changing parameters. The `fit` stage supports `--block 0` to check one
block before fitting all blocks; this does not assemble a complete background.

## Parameters and interpretation

| Parameter | Default | Meaning |
| --- | ---: | --- |
| `n_program_genes` | 200 | Genes receiving the observable state program (PG) |
| `n_causal_genes` | 50 | Distinct structural causal genes; one causal SNP and peak per gene |
| `n_causal_snps` | 50 | Alias for `n_causal_genes`; these counts are equal in this design |
| `log_fold` | 1.0 | Nominal natural-log state mean increase; distinct from QTL effect size |
| `rna_multiplier`, `atac_multiplier` | 1.0, 1.0 | Modality-specific multipliers of `log_fold` |
| `n_cells` | 2,000 | Total synthetic cells, equally distributed across selected types |
| `n_pseudo_donors` | 40 | Synthetic genotype-sharing groups, not original real donors |
| `replicates` | 1 | Independently sampled backgrounds/architectures/GWAS |
| `n_activated_types` | 3 | Number of distinct randomly selected activated types |
| `activation_fractions` | 0.7, 0.8, 0.9 | One fraction per selected type, in draw order |
| `positive_fractions` | None | Optional explicitly named type→fraction mapping overriding random selection |
| `h2` | 0.05 | Target genetic variance with unit total trait variance |
| `n_gwas` | 200,000 | GWAS sample size |
| `min_detection` | 0.01 | Minimum RNA and ATAC detection for a causal triple |
| `min_separation_bp` | 1,000,000 | Minimum same-chromosome causal-SNP spacing |
| `molecular_log_effect` | ln(2)/2 | Absolute signed SNP→peak log-mean coefficient |
| `loading_min`, `loading_max` | 0.8, 1.2 | Program-gene loading range; associated peaks share their gene loading |
| `activity_log_sd` | 0.25 | Heterogeneity of activated-cell program amplitude |
| `activity_min`, `activity_max` | 0.5, 1.6 | Clipping limits for program amplitudes |
| `block_size` | 256 | Maximum joint RNA/ATAC features per scDesign3 block |
| `n_fit_per_type_max` | 600 | Maximum real fitting cells per type |
| `seed`, `fit_seed` | 20261030 | Generation and fitting seeds, respectively |
| `fit_cache` | output_dir/fit_cache | Reusable fitted models, protected by input/block fingerprints |
| `chromosomes` | 1–22 | Genomic subset; use all autosomes for the full benchmark |

## PG and LF scans

```bash
python simulation/run_simulation.py \
  --reference_dir "Data_example/Tutorial 1/simulation_reference" \
  --output_dir outputs/simulation_scans \
  --n_program_genes 200 --n_causal_genes 50 --log_fold 1.0 \
  --program_gene_scan 30 50 100 150 200 \
  --log_fold_scan 0.6 0.7 0.8 0.9 1.0 \
  --replicates 20 --rscript /path/to/Rscript
```

The shared baseline is generated once: nine unique settings × 20 replicates.
Within a replicate, all scan settings share the selected activated types,
background NB parameters, copula quantiles, activation mask, program order/loadings, causal architecture,
pseudo-donor genotypes and GWAS. Parameter settings are paired observations,
not independent replicates. If only one setting is requested, cases are under
`outputs/joint_repXX`; scans use
`conditions/PGxxx_LFvalue/outputs/joint_repXX` and `condition_registry.json`.
