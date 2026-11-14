# GPP and FineLocNet

Two associated softwares: **FineLocNet Workbench** for inference/training and
**GPP Dataset Preparations** for labelled dataset preparation.

## 1. Install

Use **Python 3.11**. Inference and training require an **NVIDIA GPU** with a
compatible driver. From this folder:

```bash
python -m pip install -r requirements.txt
```

## 2. Run

**[Download the three example TIFFs from Google Drive](https://drive.google.com/drive/folders/1h3xguqWiLyuUIEXYEbY8M80CWWL6-i5-?usp=sharing):**
**lac_live_03 (non-IR)** for inference; fixed-cell **F04 and F25** for dataset
preparation. Keep live-cell videos and fixed-cell z-stacks in separate local
folders. Additional inputs should follow the corresponding example's format.

### 2.1 Infer with the included GPP model

```bash
python finelocnet_workbench.py
```

Choose the folder containing **lac_live_03 (non-IR)** or your target videos.
Keep **Pretrained GPP model** selected, confirm channels and acquisition
calibration, **Detect ROIs**, then **Run inference + analysis**.
Results are saved in `<video-folder>/_finelocnet_results/`.
Single-channel videos can use **Cell reference: None** for absolute analysis,
or their sole channel for registration with tracked DNA spots masked.

### 2.2 Prepare a training/test dataset

```bash
python gpp_dataset_preparations.py
```

**Input:** fixed-cell, single-channel z-stack TIFFs, such as **F04 and F25**,
together in one folder. Create a workspace, set axial step and pixel size,
then **Run full pipeline**. Review labels as needed; assign whole FOVs to
Train/Test in **8 · Dataset output**.

**Output:** `workspace/stages/08_dataset_<timestamp>/gt_dataset/`, containing
`data_train/`, `data_test/`, MAT images, labels and provenance. Stage 8 shows the
**FineLocNet GT dataset folder** with **Copy path**. Both splits require
accepted labels from different FOVs. Live-cell time-lapse TIFFs are not inputs
to this preparation workflow.

### 2.3 Train a new model

Launch `python finelocnet_workbench.py`, open **Training**, and select the GT
folder from 2.2. Choose **GT directly (no added noise)**, preview the examples,
then **Train a new network**. For optional **GT + adaptive Gaussian noise**,
first select target videos and review their ROIs in Inference.

Both methods train from random weights and save results beside the GT folder.
After successful held-out evaluation, the new model is selected for inference.

For detailed guidance: [Workbench guide](./main_workbench/README.md) |
[Dataset preparation guide](./gpp_dataset_preparations/README.md).

The [tests/](./tests/) folder contains unit tests for readers modifying or maintaining the code.
