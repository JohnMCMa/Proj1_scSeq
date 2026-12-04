# Data acquisition guide

## Overview

Large raw files are **not committed to Git**. Instead, `data/manifests/datasets.lock.yaml` records each dataset's source, accession, URL, SHA-256 checksum, and labels. This manifest is the reproducibility source of truth: the pipeline verifies checksums before processing, so "the same inputs" is an auditable claim.

## Datasets required

### 1. Hao et al. 2021 multimodal PBMC reference (headline metrics)

- **Source:** CITE-seq PBMC reference from the totalVI paper (Hao et al. 2021).
- **Modality:** RNA + ADT (up to 228 antibodies).
- **Labels:** l1/l2 cell types; protein-gated labels (CD4/CD8, naive/memory, NK, B).
- **Acquisition:**
  - Check GEO for the deposited matrix (search "Hao 2021 PBMC CITE-seq" or the paper's data availability statement).
  - Alternatively, 10x Genomics may host the processed data.
  - Download the `.h5ad` or matrix files, then lock the checksum:
    ```bash
    python scripts/lock_dataset.py --dataset hao2021_pbmc_multimodal --path data/raw/hao2021_pbmc_multimodal.h5ad
    ```

### 2. CELLxGENE RNA datasets (cross-study transfer)

- **Source:** CELLxGENE Census (1–2 RNA-annotated datasets).
- **Modality:** RNA only.
- **Labels:** cell_type.
- **Acquisition:**
  - Use the CELLxGENE Census API or download pre-filtered matrices.
  - Choose datasets with similar tissue (PBMC or blood) for meaningful transfer.
  - Lock checksums after download.

### 3. GSE151511 CAR-T infusion products (clinical stretch task)

- **Source:** GEO GSE151511 (Nature Medicine 2020).
- **Modality:** RNA (hg19-based).
- **Labels:** response (stretch: relate embedding cell states to clinical outcome).
- **Acquisition:**
  - Download from GEO: https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE151511
  - The matrices are hg19-based; harmonization maps them to Ensembl IDs via the shared gene mapping table (no realignment needed).
  - Lock checksums after download.

## Gene mapping table

The harmonization step requires a single symbol → Ensembl ID mapping table at `data/reference/gene_mapping.tsv` (two columns: `symbol`, `ensembl`). Build it from an authoritative source:

- **Option A:** export from Ensembl BioMart (https://www.ensembl.org/biomart) — filter to human genes, export "Gene symbol" + "Ensembl gene ID".
- **Option B:** use `mygene` or `biomart` Python packages to query and save.
- **Option C:** extract from a GTF file (e.g., GRCh38 annotation) — parse gene_id + gene_name.

The table must cover all gene symbols appearing in any dataset. Unmapped genes are dropped and reported.

## Directory layout after acquisition

```
data/
  raw/                    # ignored by Git; actual data stays here
    hao2021_pbmc_multimodal.h5ad
    cellxgene_rna_1.h5ad
    cellxgene_rna_2.h5ad
    car_t_gse151511.h5ad
  reference/
    gene_mapping.tsv       # committed; one authoritative mapping table
  manifests/
    datasets.lock.yaml      # committed; source of truth for provenance
```

## Verifying integrity

After downloading, verify each dataset against the manifest:

```python
from scseqfm.data import DatasetManifest
m = DatasetManifest.load("data/manifests/datasets.lock.yaml")
print(m.verify_all())
# {'hao2021_pbmc_multimodal': True, 'cellxgene_rna_1': True, ...}
```

The Nextflow ingest stage also verifies checksums before processing.