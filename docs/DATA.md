# Data acquisition guide

## Overview

Large raw files are **not committed to Git**. Instead, `data/manifests/datasets.lock.yaml` records each dataset's source, accession, URL, SHA-256 checksum, license, and labels. This manifest is the reproducibility source of truth: the pipeline verifies checksums before processing, so "the same inputs" is an auditable claim.

## Licensing summary

All six locked entries now have confirmed license terms (written into the lock; see `data/manifests/datasets.lock.yaml` for the authoritative record):

- **GSE151511 (CAR-T, our MTX ingest path):** open access via GEO, no access-restriction fields. Raw FASTQ additionally sits under EGA `EGAR00002301477` (controlled) — we do not use that path.
- **Eryilmaz 2026 vaccine PBMC:** paper is CC BY 4.0 (PMC12956017). Raw DOGMA-Seq/RNA-Seq reads are dbGaP `phs004038` (controlled access); the processed h5ad is openly deposited via CELLxGENE — we ingest the open h5ad.
- **Fachrul et al. Indonesia PBMC:** bioRxiv 2026 preprint, license cc_by_nc (doi:10.64898/2026.02.15.704933). The CELLxGENE curation API exposes no per-dataset license field (verified — dataset-level license lookups are a dead end; the collection endpoint carries no license field either), so terms were resolved from the preprint. Terms may change at peer review; re-check before redistribution.
- **Hao 2021 manifest entries:** `hao2021_adt_geo` and `hao2021_antibody_info_geo` are citation-only (Satija lab); processed counts are open. `hao2021_rna_cellxgene` is citation-only for the processed counts; the underlying raw data carries dbGaP `phs002315` use restrictions (not our ingest path — we ingest the open CELLxGENE processed counts).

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
- **Structure (confirmed):** the download is a **tarball of tarballs**:
  - Outer: `GSE151511_RAW.tar`
  - Inside: 24 gzipped tarballs named `GSM45798xx_acNN_bc_matrix.tar.gz` — one per patient/sample.
  - Inside each: the 10x mtx files (`matrix.mtx`, `barcodes.tsv`, `features.tsv`/`genes.tsv`) for that sample.
  - Read each sample with `scanpy.read_10x_mtx(dir, prefix="acNN_")` — the prefix is the sample code **with a trailing underscore**.
- **Acquisition:**
  - Download: `https://ftp.ncbi.nlm.nih.gov/geo/series/GSE151nnn/GSE151511/suppl/GSE151511%5FRAW%2Etar`
  - Lock the outer tarball checksum:
    ```bash
    python scripts/lock_dataset.py --dataset car_t_gse151511 --path data/raw/GSE151511_RAW.tar
    ```
  - The Nextflow ingest stage (`ingest_format: 10x_mtx_tar`) handles the nested extraction and per-sample `read_10x_mtx` automatically.
  - The matrices are hg19-based; harmonization maps them to Ensembl IDs via the shared gene mapping table (no realignment needed).
  - **Sample→donor mapping and response labels are NOT in the matrix files** — pull them from GEO sample characteristics and record in `data/curated/car_t_samples.csv`. Until then, donor-level splitting on this dataset is sample-level only.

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

## Fetching datasets (download -> verify -> lock)

`scripts/fetch_dataset.py` reads the dataset URL from the manifest, downloads it
to `data/raw/`, verifies against the locked SHA-256 (hard error on mismatch),
and with `--lock` writes the checksum back on first fetch. Run from anywhere —
paths resolve relative to the repo root.

```bash
# Hao et al. 2021 (three physical sources; fetch each separately)
./.venv/bin/python scripts/fetch_dataset.py --dataset hao2021_rna_cellxgene --lock   # RNA, ~2.6 GB
./.venv/bin/python scripts/fetch_dataset.py --dataset hao2021_adt_geo --lock          # ADT tar, 1.4 GB
./.venv/bin/python scripts/fetch_dataset.py --dataset hao2021_antibody_info_geo --lock # panel XLSX, 31 KB

# Transfer datasets
./.venv/bin/python scripts/fetch_dataset.py --dataset cellxgene_eryilmaz_vaccine_pbmc --lock  # 1.34 GB
./.venv/bin/python scripts/fetch_dataset.py --dataset cellxgene_indonesia_pbmc --lock          # 3.86 GB

# CAR-T
./.venv/bin/python scripts/fetch_dataset.py --dataset car_t_gse151511 --lock                  # 1.16 GB

# Verify an already-downloaded file against its lock
./.venv/bin/python scripts/fetch_dataset.py --dataset <name> --verify-only
```

**The `merges:` section is a pipeline declaration, not a fetch target.** The Hao
dataset is split into three physical manifest entries (RNA / ADT / panel) because
each has its own URL + checksum; `merges: hao2021_pbmc_multimodal` tells the
ingest pipeline how to combine them (join RNA+ADT on barcode). Fetch the three
sources separately; the merge happens at ingest.

**Note on `hao2021_adt_geo`:** its URL is `GSE164378_RAW.tar` (1.4 GB), which
contains ALL modalities (RNA, ADT, HTO, 5', TCR/BCR). Fetching it downloads
everything; the ingest extracts only the ADT triplet (GSM5008738). The extra
~1.3 GB is harmless on disk and keeps one locked archive = the canonical GEO
deposition. (Per-user decision: fetch the whole tar.)

**Metadata CSV cross-check:** `GSE164378_sc.meta.data_3P.csv.gz` is intentionally
NOT a manifest entry (cross-check only). Fetch it manually once during ingest to
verify donor/celltype agreement with the CELLxGENE obs:
```bash
curl -o data/raw/GSE164378_sc.meta.data_3P.csv.gz \
  "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE164nnn/GSE164378/suppl/GSE164378_sc.meta.data_3P.csv.gz"
```

## Verifying integrity

After downloading, verify each dataset against the manifest:

```python
from scseqfm.data import DatasetManifest
m = DatasetManifest.load("data/manifests/datasets.lock.yaml")
print(m.verify_all())
# {'hao2021_rna_cellxgene': True, 'hao2021_adt_geo': True, ...}
```

The Nextflow ingest stage also verifies checksums before processing.