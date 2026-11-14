# GPP Dataset Preparations

GPP Dataset Preparations converts fixed-cell GPP z-stacks into ground-truth (GT)
image crops and coordinate labels for FineLocNet training and evaluation.

## Start and inputs

Use Python 3.11 and install the dependencies described in [README](../README.md).
From the repository root, run:

```bash
python gpp_dataset_preparations.py
```

Place at least two single-channel, grayscale TIFF z-stacks in one input folder.
Use the same number of z planes across fields and images at least 704 x 704 pixels.
Download examples from **Training Example** in the
[Google Drive dataset](https://drive.google.com/drive/folders/1h3xguqWiLyuUIEXYEbY8M80CWWL6-i5-?usp=sharing).

## Prepare a dataset

1. Click **Choose folder...** and select the TIFF folder.
2. Create a data workspace or reopen an associated workspace.
3. Enter the axial step in nm/frame and lateral pixel size in nm/pixel from
   acquisition records.
4. Click **Run full pipeline**. On completion, **8 · Dataset output** shows the
   exported GT folder. Review the labels and refine them as needed.

The eight stages follow the preparation workflow:

| Stage | Main task |
|---|---|
| 1 · Detect ROIs | Locate candidate objects in each field. |
| 2 · Lobes & focus | Link lobe pairs and estimate the initial middle frame. |
| 3 · Initial filter | Review candidates before reference construction. |
| 4 · Empirical PSF | Construct and validate an empirical point-spread function (PSF). |
| 5 · Z correction | Fit each ROI to the reference and correct its axial origin. |
| 6 · Final filter | Review final labels and adjust middle frames. |
| 7 · Spatial review | Inspect the all-field overlay and save quick decisions. |
| 8 · Dataset output | Assign TIFFs to Train/Test and export the dataset. |

Use **Preview parameters** to inspect temporary results and **Run & Next** to save
a stage. **Run following steps** updates downstream results.

## Empirical PSF and label review

Stage 4 uses the same complete, aligned ROI group at every reference depth.
Adjust the depth interval, correlation thresholds and minimum compatible group size.
The default interval is **±40 frames**, with a minimum per-depth correlation of **0.75**.
Inspect **Inliers / Outliers / Excluded** and the validation results.

Choose **Mean**, **Median** or **Typical**:

- **Mean**, the default, averages corresponding pixels across aligned ROIs.
- **Median** takes the pixel-wise median across the same group.
- **Typical** selects one representative measured ROI stack.

Stage 5 shows the all-field before/after z-fit overview. Select a TIFF for its
per-ROI image report.

In stages 3 and 6, inspect the frame strip, adjust the middle frame, choose
**Accept** or **Reject**, then **Save** or **Save + next**.
Stage 7 opens with all fields overlaid. Use quick **Accept / Reject** decisions or
**Edit selected DNA in stage 6** for detailed middle-frame adjustment.

After changing initial reviews or PSF settings, rerun stage 4 and following stages.
After changing final decisions, export again in stage 8.

## Export and training

In stage 8, assign different TIFFs to **Train** and **Test**.
Each group needs at least one accepted object.
The default test allocation is **10% of TIFFs with accepted labels**.
Click **Export all train/test** and copy the **FineLocNet GT folder** path.

The exported dataset is saved at:

```text
workspace/stages/08_dataset_<timestamp>/gt_dataset/
  data_train/
    clean/
    noise/
    label.txt
    label_metadata.csv
  data_test/
    clean/
    noise/
    label.txt
    label_metadata.csv
```

Each image is a 176 x 176-pixel MAT crop. The same normalized measured crop is
stored under `clean` with key `I0` and `noise` with key `g`.
Label rows contain `file_id x_pixels y_pixels z_pixels flux_proxy`.
Source identities, crop metadata and review history accompany the dataset.

Open [FineLocNet Workbench](../main_workbench/README.md), select **Training** and
choose this `gt_dataset` folder as **GT folder**.

Reopen saved work through **Open workspace...**. Stage versions and reviews remain
inside the workspace; a new acquisition calibration requires a new workspace.
