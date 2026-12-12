# Medical Image Experiments

Four Python experiments for DICOM visualization, bright-region segmentation, radiomics extraction, and cross-validated prediction. The coursework code was developed around a TCGA-BRCA style DICOM manifest; source code and configuration are included, while patient data, scans, workbooks, and generated outputs are excluded.

```mermaid
flowchart LR
    M[Local DICOM manifest and series] --> V[Visualize and convert]
    M --> S[Segment a bright ROI]
    S --> R[Extract radiomics]
    R --> P[Cross-validated prediction]
    L[User-supplied labels] --> P
```

## Environment and local data

Create the environment with the included dependency file:

```bash
conda env create -f environment.yml
conda activate cmdac-medimg
```

Set `MEDIMG_DATA_ROOT` to a local data directory that contains `metadata.csv` and the DICOM series folders referenced by its `File Location` values. Set `MEDIMG_OUTPUT_ROOT` to a local output directory. It defaults to `outputs/`, which is ignored by Git. For the course dataset, see the [TCIA TCGA-BRCA collection and data access information](https://www.cancerimagingarchive.net/collection/tcga-brca/).

```bash
export MEDIMG_DATA_ROOT=/path/to/manifest-root
export MEDIMG_OUTPUT_ROOT=/path/to/local-results
```

No DICOM studies, patient identifiers, labels, or result files are included. Keep any data-derived outputs private and follow the data provider's terms.

## Experiments

1. **DICOM visualization and conversion**

   ```bash
   python scripts/experiment1_visualization.py
   ```

   Selects a matching MR series from the manifest and writes local slice views and converted volumes. Optionally pass `--subject-id <CASE_ID>` to select a specific local record.

2. **Bright-region segmentation**

   ```bash
   python scripts/experiment2_segmentation.py
   ```

   Builds a threshold-based ROI mask for a subtraction series. `--subject-id <CASE_ID>` is optional.

3. **Radiomics extraction**

   ```bash
   python scripts/experiment3_radiomics.py
   ```

   Reads the local volume and mask from Experiment 2. Use `--cohort-size N` for the cohort workflow; keep its outputs local because the feature table is record-level.

4. **Radiomics prediction**

   ```bash
   python scripts/experiment4_prediction.py \
     --dataset-xlsx /path/to/labels-and-features.xlsx \
     --sheet-name Sheet1
   ```

   Uses the `Mammaprint_type` and `GHI_RS_Score` target columns. If supplying labels separately, provide `--labels` with `Subject ID,Mammaprint_type,GHI_RS_Score`. The optional `--allow-proxy-labels` mode creates heuristic labels for pipeline exploration; those labels are not clinical ground truth.

## Results and limitations

No patient data or benchmark results are included, so this repository makes no performance claim. Segmentation uses a simple intensity threshold and prediction results depend on the user-supplied cohort, labels, and split strategy.

## Code map

- `src/medimg_exp/dicom_utils.py`: manifest and DICOM helpers
- `src/medimg_exp/segmentation.py`: ROI segmentation and mask export
- `src/medimg_exp/radiomics_utils.py`: feature extraction
- `src/medimg_exp/visualization.py`: local plots and slice views
- `scripts/experiment*.py`: the four experiment entry points
