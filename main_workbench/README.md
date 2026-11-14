# FineLocNet Workbench

FineLocNet Workbench integrates model training, GPP localization, object tracking,
cell registration and mean-squared displacement (MSD) analysis.

## Start

Use Python 3.11 and install the dependencies described in [README](../README.md).
Localization and training require an NVIDIA GPU with a compatible driver.
From the repository root, run:

```bash
python finelocnet_workbench.py
```

## Input videos

Use single- or two-channel TIFF time series with axes `TYX`, `TCYX` or `CTYX`.
The [example videos](https://drive.google.com/drive/folders/1h3xguqWiLyuUIEXYEbY8M80CWWL6-i5-?usp=sharing)
include **lac_live_03 (non-IR)** for inference.
Keep target videos together in one folder.

## Inference and review

1. Click **Choose new data folder...**, select your videos and use the included
   **Pretrained GPP model**. To use a trained model, select it from the model list.
2. In **1. Video settings**, assign the **Object channel** and optional
   **Cell reference**. Enter the XY pixel size in nm and frame interval in seconds
   from acquisition records, then click **Confirm and save**.
3. In **2. Object ROIs**, click **Detect ROIs** and inspect the 176 x 176-pixel
   boxes. Use **Move / Add / Remove** to adjust them.
4. Review **FineLocNet postprocessing...** and **DBSCAN tracking...**, then click
   **Run inference + analysis**.
5. Inspect trajectories, X/Y/Z curves and absolute or cell-relative MSD.
   **Show** controls object visibility; **Ensemble** selects objects for combined
   statistics and reports. **Track data** provides point editing and recalculation.
6. Export an HTML report for the current video or open **Ensemble report** for
   the selected videos.

For two-channel videos, assign separate object and cell channels. Single-channel
videos can use their sole channel as the reference, with tracked DNA spots masked
using surrounding background. Choose **None** for absolute analysis alone.
Registration corrects XY while preserving inferred Z. Review its scores and overlays.

Use **Re-track this video** to apply updated tracking settings and **Re-register**
to apply updated registration settings. Confirm revised channel roles and rerun
inference for that setup; rebuild tracks after changing calibration.

## Train a new model

Prepare a labelled dataset with [GPP Dataset Preparations](../gpp_dataset_preparations/README.md),
then select its exported `gt_dataset` folder as **GT folder** in **Training**.

1. Choose **GT directly** or **GT + adaptive Gaussian noise**.
2. For adaptive training, select target videos and review their settings and ROIs
   in **Inference**. Click **1. Preview six GT examples**, adjust the noise level
   and click **Update preview** after changes.
3. Set the GPU, batch size, learning rate, maximum epochs and early-stop patience.
   Start **2. Train a new network** for direct GT, or
   **2. Prepare full data + train** for adaptive noise.
4. Training starts from random weights. The best-validation-loss model is evaluated
   on the held-out test set and selected automatically in **Inference** after
   successful evaluation.

## Outputs

- Video settings and results are saved in `_finelocnet_results/` inside the
  target-video folder. Results include ROIs, XYZ coordinates in nm, tracks,
  registration and MSD tables.
- Training runs are saved beside the GT folder, with model weights, configuration,
  logs and held-out test metrics. Keep each checkpoint with its JSON configuration.
- HTML reports contain images, plots and numerical tables for offline viewing.

Processing messages appear in **Log**. To check the runtime, GPU and bundled model:

```bash
python finelocnet_workbench.py --diagnose
```
