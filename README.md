![](Figures/Pipeline.png)

# scMOGS: a cross-modality attention heterogeneous graph neural network integrating single-cell multi-omics data for elucidating cell-disease association 
scMOGS is a model that integrates single-cell multi-omics data with GWAS summary statistics for evaluating variant impact on cells and disease-cell associations.

## Installation

To reproduce **scMOGS**, we suggest first creating a conda environment by:

~~~shell
conda create -n scMOGS python=3.9
conda activate scMOGS
~~~

and then run the following code to install the required package:

~~~shell
git clone https://github.com/biomed-AI/scMOGS.git
cd scMOGS
pip install torch==2.4.1 --index-url https://download.pytorch.org/whl/cu121
pip install torch_scatter==2.1.2 torch_sparse==0.6.18 -f https://data.pyg.org/whl/torch-2.4.0+cu121.html
pip install -r requirements.txt
~~~

The commands above use CUDA 12.1 wheels. For CPU-only execution, replace `cu121` with `cpu` in both wheel URLs and use `--device cpu` for training.

Disease association uses the official **gsMap 1.73.5 quick-mode** implementation. Install it in a separate Python 3.10+ environment; it is not installed into the Python 3.9 training environment by `requirements.txt`:

~~~shell
conda create -n gsMap python=3.11
conda run -n gsMap python -m pip install gsMap==1.73.5
~~~

Pass that environment's Python executable through `--gsmap_python`, or set `GSMAP_PYTHON` before launching a tutorial notebook. For example, `export GSMAP_PYTHON=/path/to/gsMap/bin/python`. If gsMap is installed in the current compatible Python environment, this option can be omitted. Association regression uses CPU workers; training can use a GPU.

### Requirements
- `numpy==1.22.3`
- `pandas==1.5.3`
- `anndata==0.8.0`
- `matplotlib==3.5.1`
- `scipy==1.9.1`
- `seaborn==0.11.2`
- `scikit-learn==1.1.2`
- `torch==2.4.1`
- `torch-geometric==2.1.0.post1`
- `torchmetrics==0.9.3`
- `tqdm==4.64.0`
- `scanpy==1.9.1`
- `torch_sparse==0.6.18`
- `torch_scatter==2.1.2`
- `leidenalg==0.10.2`
- `pyarrow==17.0.0`
- `threadpoolctl==3.5.0`
- `h5py==3.11.0`

## Tutorials

The complete Tutorial 1–3 data bundles are hosted on [Zenodo](https://zenodo.org/records/25096155), separately from this GitHub repository. Download Data_example.zip and extract it in the repository root with unzip Data_example.zip. See the [data index](Data_example/README.md) for bundle contents.

[Tutorial 1](Tutorial/Tutorial%201/Tutorial_1.ipynb) fits scDesign3 to paired PBMC data, generates simulated multi-omics data and GWAS summary statistics, and evaluates cell prioritization after scMOGS training, cell–gene scoring and S-LDSC. The notebook includes saved analysis outputs.

[Tutorial 2](Tutorial/Tutorial%202/Tutorial_2.ipynb) analyzes [GSE207334 human brain data](Data_example/Tutorial%202/brain_GSE207334) with AD GWAS GCST90027158. Set `SCMOGS_TUTORIAL2_OUTPUT` to choose the output directory.

[Tutorial 3](Tutorial/Tutorial%203/Tutorial_3.ipynb) uses [preprocessed GSE201402 mouse retina data](Data_example/Tutorial%203/mouse_retina_GSE201402). It maps mouse cell–gene scores to human homologs, runs conditional S-LDSC with the GCST90475689 diabetic retinopathy GWAS, and plots associations on a UMAP. It uses the LD resources from Tutorial 2. Set `SCMOGS_TUTORIAL3_OUTPUT` to choose the output directory.

## HGNN training
The train_model.py script train a Heterogeneous Graph Neural Network (HGNN) to integrate single-cell multi-omics data and output embedding for cell, gene and peak.
~~~shell
python train_model.py \
  --lr 0.0005 \
  --labsm 0.1 \
  --wd 0.1 \
  --nlayers 3 \
  --n_hid 104 \
  --nheads 8 \
  --neighbor 20 \
  --cell_size 50 \
  --edge_retention 0.75 \
  --epochs_p1 100 \
  --epochs_p2 50 \
  --device 0 \
  --input_file <path_to_your_input_directory> \
  --output_file <path_to_output_directory_of_embedding>
~~~
* `--lr`: Learning rate.
* `--labsm`: The rate of LabelSmoothing.
* `--wd`: Weight decay.
* `--nlayers`: The number of graph convolution layers.
* `--n_hid`: The dimensionality of embeddings.
* `--nheads`: The number of parallel attention heads within the multi-head attention module.
* `--neighbor`: The number of neighboring nodes to be selected for each cell in the subgraph.
* `--cell_size`: The number of cells per subgraph (batch).
* `--edge_retention`: Fraction of nonzero cell–gene and cell–peak connections retained per cell, ranked by observed count (default: `0.75`; allowed range: `0 < value <= 1`). For example, use `0.90` for 90% or `1.0` for all connections.
* `--epochs_p1`: The epoch number of MultimodalFeatureEncoder.
* `--epochs_p2`: The epoch number of IntegratedOmicTrainer.
* `--device`: GPU device ID to use (for example `0`), or `cpu`.
* `--input_file`: Path to the input dataset directory.
* `--output_file`: Path to the directory where the embeddings will be saved.

## CGS calculating
The compute_score.py script calculates the cell-gene interaction score using the embedding of cells, genes and peaks.
~~~shell
python compute_score.py \
  --input_file <path_to_your_input_directory> \
  --embedding_file <path_to_output_directory_of_embedding> \
  --output_file <path_to_output_directory_of_score_matrix> \
  --species human \
  --sample_name <sample_name>
~~~
* `--input_file`: Path to the input dataset directory.
* `--embedding_file`: Path to the directory where the embeddings is saved.
* `--output_file`: Path to the directory where the score matrix will be saved.
* `--species`: human or mouse.
* `--sample_name`: Sample name to reuse in the gsMap commands below; defaults to the embedding directory name.
* `--homologs_path`: Path to the a homologous transformation file for converting the gene names. Default: ./scMOGS/mouse_human_homologs.txt

CGS combines equally weighted RNA and prior-linked ATAC embedding scores, each standardized across cells. Only sampled genes are exported. The output is written to `<output_file>/<sample_name>/latent_to_gene/<sample_name>_gene_marker_score.feather`, with `HUMAN_GENE_SYM` followed by the ordered cell identifiers. For mouse input, use `--species mouse` and, if needed, `--homologs_path <mapping.tsv>`; unmapped genes are omitted and ambiguous duplicate human symbols require an unambiguous mapping. Optional `--gene_chunk` and `--threads` arguments control scoring memory and CPU usage.

## Disease enrichment
To evaluate the association between cells and diseases, we employ conditional S-LDSC using the LD resources provided by gsMap.

Training and CGS calculation do not use GWAS summary statistics or externally annotated cell types. The S-LDSC step below is a separate downstream analysis.

Please ensure you have installed gsMap and downloaded the required genome references (e.g., 1000 Genomes reference panel) and your GWAS summary statistics. For detailed installation and preparation instructions, please refer to the [gsMap Official Documentation](https://yanglab.westlake.edu.cn/gsmap/document/software).

Use the same `<sample_name>` and work directory as in `compute_score.py`. Align the GWAS and LD resources to the same genome assembly.

### Generate ldscore
The command below invokes official gsMap with `ldscore_save_format="quick_mode"`. It multiplies the precomputed SNP–gene LD weights by the cell–gene scores in cell chunks. Download the resources containing `quick_mode/snp_gene_weight_matrix.h5ad`, `quick_mode/baseline/`, `quick_mode/SNP_gene_pair/` and `LDSC_resource/weights_hm3_no_hla/`. The wrapper creates links to the quick-mode reference under `<workdir>/<sample_name>/generate_ldscore/`; no separate `gsmap run_generate_ldscore` command or saved per-cell LD-score matrix is needed. The resources and GWAS must use the same genome assembly.

### S-LDSC
~~~shell
python spatial_ldsc.py \
    --workdir <path_to_output_directory_of_score_matrix> \
    --sample_name <sample_name> \
    --trait_name <disease_name> \
    --sumstats_file <path_to_GWAS_sumstats.gz> \
    --resource_dir <path_to_gsMap_resource> \
    --gsmap_python <path_to_gsMap_environment_python> \
    --threads 2 --cell_chunk 32
~~~
The GWAS file must contain whitespace-separated `SNP`, `Z` and `N` columns. 

Official raw results are saved to `<workdir>/<sample_name>/spatial_ldsc/<sample_name>_<trait_name>.csv.gz`. The corresponding `_fdr.csv.gz` retains columns `spot`, `beta`, `se`, `z`, `p`, `fdr_adjusted_p` and `significant`. The `_gsMap_quick_validation.json` report checks cell IDs, complete cell coverage, finite statistics, signed Z = beta/SE and one-sided P-values, and records hashes of the gsMap regression source files. `_summary.json` records the backend and analysis parameters. 
