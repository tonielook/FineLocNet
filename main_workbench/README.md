# FineLocNet Workbench

## Start

Use Python 3.11 and install the dependencies in the [installation guide](../README.md#1-install).
Use an NVIDIA GPU with a compatible driver for inference and training.
From the folder containing `finelocnet_workbench.py`, run:

```bash
python finelocnet_workbench.py
```

## Inference and review

1. Download **Inference Example** from [Google Drive](https://drive.google.com/drive/folders/1h3xguqWiLyuUIEXYEbY8M80CWWL6-i5-?usp=sharing),
   or put your single- or two-channel TIFF videos (`TYX`, `TCYX` or `CTYX`) in one folder.
   Click **Choose new data folder...**, select the videos, and keep **Pretrained GPP model** selected.
2. In **1. Video settings**, choose the **Object channel** and **Cell reference**.
   For single-channel registration, choose the same channel for both.
   For absolute MSD only, set **Cell reference** to **None - absolute analysis only**.
   Enter **XY pixel size (nm)** and **Frame interval (s)**, then click **Confirm and save**.
3. In **2. Object ROIs**, click **Detect ROIs**. Raise **Gamma** to see dim spots.
   Lower **Local cutoff** to detect dimmer spots; releasing it replaces the current
   video's boxes. Use **Move**, **Add**, or **Remove** to adjust the boxes.
   Click the active tool again to exit editing. Use **Reset** beside either slider
   to restore its default.
4. Click **Run inference + analysis**. Use **3. FineLocNet postprocessing...**
   or **4. DBSCAN tracking...** to adjust settings before running.
5. Open **3D trajectory**, **X/Y/Z vs frame**, **Absolute MSD**, or **Relative MSD**.
   Remove unwanted points in **Track data**. Adjust the MSD lag-frame boxes or
   click **First 25%** to reset the fit window.
6. Tick **Ensemble** for the objects to include in reports. For one video, use
   **Track data > Export video HTML report...**. For several videos, open
   **Ensemble report**, select the videos, and click **Export HTML report...**.

Use **Re-track this video** after changing tracking settings or calibration.
Use **Re-register + relative MSD** after changing registration settings or to update
older cell-relative results. After changing channel assignments, confirm and rerun inference.

## Train a new model

1. Export a `gt_dataset` folder with [GPP Dataset Preparations](../gpp_dataset_preparations/README.md).
   Open **Training** and select it as **GT folder**.
2. Choose **GT directly (no added noise)** or **GT + adaptive Gaussian noise**.
   For adaptive noise, first select target videos and review their ROIs in **Inference**.
3. Click **1. Preview six GT examples**. For adaptive noise, click **Update preview**
   after adjusting the noise level.
4. Set the GPU and training parameters. Click **2. Train a new network** for
   direct GT or **2. Prepare full data + train** for adaptive noise.

## Outputs

- Find video results in `_finelocnet_results/` inside the video folder.
- Find training runs beside the GT folder. Keep each checkpoint with its JSON configuration.

Open **Log** for processing messages. To check your setup, run:

```bash
python finelocnet_workbench.py --diagnose
```
