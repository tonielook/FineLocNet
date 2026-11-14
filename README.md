# GPP and FineLocNet

Two associated softwares: **FineLocNet Workbench** for training, inference and
analysis, and **GPP Dataset Preparations** for preparing labelled datasets.

## 1. Install

Use **Python 3.11**. Inference and training require an **NVIDIA GPU** with a
compatible driver. From this folder:

```bash
python -m pip install -r requirements.txt
```

## 2. Run

Download the example TIFFs from [Google Drive](https://drive.google.com/drive/folders/1h3xguqWiLyuUIEXYEbY8M80CWWL6-i5-?usp=sharing).
The folders are organized as:

```text
FineLocNet Dataset Example/
  Inference Example/
  Training Example/
```

Use these examples to prepare additional videos in the same format.

### 2.1 Infer with the included GPP model

```bash
python finelocnet_workbench.py
```

Open **Inference Example** or a folder containing your target videos.
Keep **Pretrained GPP model** selected. In **Video settings**, select the
**Object channel** and **Cell reference**, enter the pixel size and frame interval,
then click **Confirm and save**.
Click **Detect ROIs**, then **Run inference + analysis**.
Cell registration supports both single- and dual-channel videos.
Results are saved in `<video-folder>/_finelocnet_results/`.

![FineLocNet Workbench inference and motion analysis](./docs/images/finelocnet_workbench_inference.png)

### 2.2 Prepare a training/test dataset

```bash
python gpp_dataset_preparations.py
```

**Input:** at least two fixed-cell, single-channel z-stack TIFFs in one folder.
Use **Training Example** as a starting point.
Create a workspace, set the axial step and pixel size from acquisition records,
then click **Run full pipeline**. Review labels as needed.
In **8 · Dataset output**, choose different TIFFs for **Train** and **Test**.
Each group needs at least one accepted object.

**Output:** a ground-truth (GT) dataset at
`workspace/stages/08_dataset_<timestamp>/gt_dataset/`, containing
`data_train/`, `data_test/`, MAT images, labels and source metadata.
Click **Copy path** in stage 8 to copy the dataset folder location.

![GPP Dataset Preparations final label review](./docs/images/gpp_dataset_preparations.png)

### 2.3 Train a new model

Open **FineLocNet Workbench**, select **Training** and choose the exported
dataset from 2.2 as **GT folder**.
Choose **GT directly**, preview the examples, then click **Train a new network**.
For **GT + adaptive Gaussian noise**, first select target videos and review their
ROIs in **Inference**.

Both methods start from random weights and save results beside the GT folder.
After successful evaluation on the test dataset, the trained model is selected for inference.

![FineLocNet Workbench adaptive-noise training preview](./docs/images/finelocnet_workbench_training.png)

For detailed guidance: [Workbench guide](./main_workbench/README.md) |
[Dataset preparation guide](./gpp_dataset_preparations/README.md).

The [tests/](./tests/) folder contains unit tests for readers modifying or maintaining the code.
