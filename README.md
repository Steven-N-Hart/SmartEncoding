# Random tiles suffice for most tissue-wide but not focal tasks in breast cancer pathology

Code for the paper: tile grids, tile selection, model training, analysis, and the scripts that draw the figures and tables. The repository holds no slides, labels, embeddings or model weights.

## Contents

| Path | Holds |
|---|---|
| `src/aim1/` | The Python package, one subpackage for each stage (see "Pipeline") |
| `figures/` | One script for each figure and table |
| `configs/aim1.yaml` | Every constant of the study: paths, grids, budgets, seeds, hyperparameter grid, analysis settings |
| `configs/` | `env.sh`, the pinned environments of EAGLE and STAMP, and the pinned R packages |
| `inputs/` | The fixed inputs of the study: fold maps, timing set and slide exclusions |
| `scripts/` | Download helpers for the cohorts and encoder weights, and the R package installer |

## Requirements

- Linux, Python 3.11, [uv](https://docs.astral.sh/uv/), git.
- NVIDIA GPUs with CUDA 12.8 drivers. The study used two RTX 6000 Ada GPUs. Timings depend on the hardware.
- R with `lme4` for the H1b model (`scripts/install_r_packages.R` installs the pinned versions).
- Access to the encoder weights (Hugging Face, some gated) and to the cohorts (below).

## Setup

Everything large is written below one data root, `$D`. Pick a directory with enough space for the slides, the feature caches and the outputs.

```bash
export D=/path/to/data
git clone https://github.com/mahmoodlab/TRIDENT $D/repos/TRIDENT
git -C $D/repos/TRIDENT checkout f3eb7f301ce34f875306b545e6cfefc5d3335a5c
git clone https://github.com/KatherLab/EAGLE $D/repos/EAGLE            # commit: configs/aim1.yaml, eagle.commit
git clone https://github.com/zdipath/CARE $D/repos/CARE               # commit: care.commit
git clone https://github.com/fmhoward/PreservedSiteCV $D/repos/PreservedSiteCV   # commit: preserved_site_cv.commit
# check out the commits that configs/aim1.yaml pins in the last three; the code stops when a clone is at another commit

uv sync
uv pip install --no-deps -e $D/repos/TRIDENT   # editable: Trident reads weight paths from files in its source tree
source configs/env.sh                          # sets W=$D/aim1, PYTHONPATH, the caches and R_LIBS
Rscript scripts/install_r_packages.R
```

Run every command from the root of the clone, after `source configs/env.sh`, with `uv run`. `env.sh` sets `UV_NO_SYNC=1`, so `uv run` never replaces the editable Trident install.

The EAGLE and STAMP environments are separate. `configs/eagle_env.lock.txt` lists the packages of `$D/envs/eagle`, and `configs/stamp/` is the project of `$D/envs/stamp`. `aim1.eagle.prepare` and `aim1.eagle.launch` use them.

Encoder weights go to the Hugging Face cache at `$HF_HOME` (default `$D/cache/huggingface`, which `configs/aim1.yaml` expects):

```bash
uv run python scripts/data/hf_models.py       # HF_TOKEN needs access to the gated repositories
```

The CHIEF CTransPath weights (`CHIEF_CTransPath.pth`) go to `$D/weights/CHIEF/`; `configs/aim1.yaml` (`chief`) pins their SHA-256.

## Data

No cohort data is included. Download each cohort to the path that `configs/aim1.yaml` (`cohorts`) names.

| Cohort | Source |
|---|---|
| TCGA-BRCA slides and clinical data | Genomic Data Commons (`scripts/data/gdc_download.py`) |
| TCGA label files | PanCanAtlas publication page; histologic type and PAM50 from Data S1 of Thennavan et al., 2021 |
| CPTAC-BRCA slides | The Cancer Imaging Archive, doi:10.7937/TCIA.CAEM-YS80 (`scripts/data/tcia_cptac_brca.sh`) |
| CPTAC-BRCA labels | cBioPortal, study `brca_cptac_2020` (`scripts/data/cbioportal_cptac.py`) |
| CAMELYON16 and CAMELYON17 | GigaScience database, doi:10.5524/100439 (`scripts/data/s3_sync.py`) |
| BCNB | https://bupt-ai-cz.github.io/BCNB/ (after registration) |
| HEROHE | https://ecdp2020.grand-challenge.org/ (after registration; `scripts/data/gdrive_mirror.py`) |
| BCSS and TIGER annotations | https://github.com/PathologyDataScience/BCSS and https://tiger.grand-challenge.org/ |

The download helpers need `boto3`, `gdown` and `requests`, which are not dependencies of the package.

## Fixed inputs

`inputs/` holds the tables that the results depend on and that cannot be rebuilt exactly from the code and the public data:

- `tcga_folds.tsv`, `camelyon_folds.tsv`: the fold maps (the CPLEX solver of `PreservedSiteCV` can return another, equally balanced map, so use these).
- `timing_set.tsv`: the slides of the timing campaign.
- `excluded_slides_v2.csv`, `excluded_slides_v6.csv`, `excluded_slides_v7.csv`: the slide exclusions, with the focus scores and the visual-review decisions. `v2` is read by the development cohorts and the tumor detector, `v6` by the CPTAC-BRCA and BCNB feature batch and `v7` by the HEROHE batch.

Copy them to where the stages read them:

```bash
mkdir -p $W/splits/v1 $W/timing/v1 $W/qc/v3
cp inputs/tcga_folds.tsv inputs/camelyon_folds.tsv $W/splits/v1/
cp inputs/timing_set.tsv $W/timing/v1/
cp inputs/excluded_slides_v*.csv $W/qc/v3/
```

## Pipeline

Each module has a docstring with its inputs, outputs and usage; `uv run python -m aim1.<module> --help` lists its arguments (`aim1.qc.estimate_mpp` takes none). A stage reads the outputs of the earlier stages from `$W`; the directories are `paths.outputs` in `configs/aim1.yaml`.

| Stage | Modules | Result |
|---|---|---|
| Manifests and labels | `data.build_manifest`, `labels.build_labels` | A slide manifest and a label table for each cohort |
| Slide checks | `qc.estimate_mpp`, `qc.focus`, `qc.seams`, `qc.exclusions` | Pixel sizes, focus scores, the exclusion tables |
| Tiling | `tiling.run_trident`, `tiling.tile_stats`, `tiling.grid_map` | Tissue masks and coordinates of the four grids (G112, G128, G256h, G256l), tile counts, parent-tile maps |
| Features | `tiling.run_trident --features`, `features.run_batch4a`, `features.cache_audit`, `features.cache_check`, `features.pack_cache` | One embedding cache for each encoder and cohort, its audit, and a packed copy for training |
| Selectors | `chief.attention` (A5), `care.region_weights` (A7), `annotations.*` with `detector.train` and `detector.score` (A4), `select.a3_k` (A3), `eagle.prepare`, `eagle.launch`, `eagle.extract` (EAGLE) | Attention, region weights, tumor-detector scores and the EAGLE tiles |
| Bags | `select.make_bags`, `select.make_bags_external`, `select.side_data` | The tiles that each arm selects for every bag, budget and draw |
| Training | `train.runs`, `train.runner`, `train.estar_runs`, `train.final_models`, `train.external_scores`, `train.eagle_heads`, `train.eagle_final`, `train.a6_oracle` | One prediction file and one record for each run |
| Analysis | `analysis.*` | Tables of the estimates, contrasts and power |
| Timing | `timing.select_timing_set`, `timing.run_timing`, `timing.pipelines` | Stage times of the eight timed pipelines |
| Figures and tables | `figures/*.py` | PDF, PNG and SVG files in `figures/`; LaTeX table rows in `generated/` |

`features.run_batch4a` extracts, audits and packs one encoder–cohort pair at a time, in the order of `batch4a` in `configs/aim1.yaml` (CPTAC-BRCA and BCNB); `--batch batch4b` runs HEROHE.

Run the training stages through the runner: `train.runs` writes a run list, and `train.runner --runs <list> --worker i --workers n --gpu g` does the runs of one worker. A run that is complete is skipped.

Arms: A0 exhaustive encoding; A1 uniform random tiles; A2 one random tile per spatial cell; A3 random tiles in k-means clusters of low-magnification embeddings; A4 random tiles among those that the tumor detector flags; A5 the tiles with the highest CHIEF attention; A6 attention oracle; A7 the tiles of the CARE regions with the highest weight; EAGLE as released. The tasks are T1 to T11 (classification), F1 and F2 (lesion detection) and R1 and R2 (retrieval).

## Results and the code that makes them

| Result | Computed by | Drawn by |
|---|---|---|
| Fig. 1, design | | `figures/fig_design.py` |
| Fig. 2, sampling floor | `floor.py` | `figures/fig_floor.py` |
| Table 2, primary endpoint | `analysis.primary`, `analysis.retrieval_delta`, `analysis.external_primary` | `figures/tab_primary.py` |
| Fig. 3, Δ against tiles encoded | `analysis.cells`, `analysis.retrieval_cells`, `analysis.tertiles` | `figures/fig_curves.py` |
| Fig. 4, lesion size | `analysis.lesion_hits`, `analysis.detection`, `analysis.false_positives`, `analysis.r_stats` | `figures/fig_lesion.py`, `figures/tab_lesion.py` |
| Fig. 5, selection versus finding tumor | `analysis.cells`, `analysis.contrasts`, `analysis.eagle_pooled` | `figures/fig_tumor.py`, `figures/tab_tumor.py` |
| Fig. 6, cost | `analysis.timing_fit`, `timing.*` | `figures/timing_displays.py`, `figures/fig_cost.py` |
| Minimum non-inferior budget | `analysis.cells`, `analysis.bstar` | `figures/tab_bstar.py` |
| Flip rate | `analysis.flip_summary`, `analysis.flip_split` | `figures/tab_flip.py`, `figures/sfig_flip.py` |
| Distillation | `analysis.distil` | `figures/tab_distil.py` |
| Power | `analysis.power`, `analysis.power_r`, `analysis.external_power` | `figures/sfig_power.py` |
| Transfer across sites and to biopsies | `analysis.fold_delta`, `analysis.external_curves` | `figures/sfig_transfer.py` |
| Arms, encoders and selected tiles | `analysis.cells`, `select.make_bags` | `figures/sfig_arms.py`, `figures/sfig_encoders.py`, `figures/sfig_selection.py` |
| Tissue area of the count budgets | | `figures/tab_budget_area.py` |

Each figure script docstring lists its input tables and the command to run it.

## Seeds, versions and provenance

Every random draw takes its seed from a key string, `purpose|cohort|bag|grid|arm|budget|draw|epoch|seed_index`, hashed with SHA-256 (`aim1.seeds`), so a draw does not depend on the order of the steps or the number of workers. `aim1.provenance` writes a JSON file beside each output with the commit of this repository and whether the working tree was modified, the hash of the configuration, the hash of each input, the date and the command. The trainer stops when the working tree has uncommitted changes.

## License

GNU General Public License v3.0 (`LICENSE`).
