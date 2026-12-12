# scMOGS example data

This repository contains six basic model-input files directly under this
directory. The complete Tutorial 1–3 datasets, including the paired RNA/ATAC
reference data, GWAS summary statistics, simulation references and gsMap LD
resources, are distributed separately on Zenodo.

Download the tutorial data archive from:

https://zenodo.org/records/25096155

From the repository root, extract the archive:

```bash
unzip Data_example.zip
```

The archive adds the Tutorial 1, Tutorial 2 and Tutorial 3 data directories
under Data_example. Tutorial 3 uses the shared gsMap LD reference from
Tutorial 2.

Each tutorial bundle contains a SHA256SUMS file. To verify an extracted
bundle, change into its directory and run:

```bash
sha256sum -c SHA256SUMS
```
