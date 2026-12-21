# MTL Quantization

<div align="center">

<picture>
  <source media="(prefers-reduced-motion: reduce)" srcset="assets/mtl-3d-banner.svg">
  <img src="assets/mtl-3d-banner.svg" width="100%" alt="Animated 3D-style visualization of a shared ResNet-18 feature backbone feeding semantic segmentation, surface-normal, and depth task heads">
</picture>

[![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Jupyter](https://img.shields.io/badge/Jupyter-F37626?style=for-the-badge&logo=jupyter&logoColor=white)](https://jupyter.org/)
[![License: Research](https://img.shields.io/badge/License-Not%20Specified-6B7280?style=for-the-badge)](#license)

</div>

> **One shared vision backbone. Three dense-prediction tasks. Quantization and sparsity experiments.**

This repository explores model compression for **multi-task dense prediction**. A pretrained **ResNet-18** backbone extracts shared features, while **ASPP task heads** predict semantic segmentation, surface normals, and depth from one input image.

<div align="center">

| `SHARED FEATURE BACKBONE` | `TASK-SPECIFIC LEARNING` | `MODEL COMPRESSION` |
|:---:|:---:|:---:|
| ResNet-18 | Segmentation · Normals · Depth | DGMS sparsity · Quantization |

</div>

---

## Three-dimensional system view

The animated SVG above visualizes the project architecture as a 3D-style data flow:

```mermaid
flowchart LR
    I["🖼️ NYU-v2 RGB Input"] --> B["ResNet-18<br/>Shared Backbone"]
    B --> S["Semantic<br/>Segmentation"]
    B --> N["Surface<br/>Normals"]
    B --> D["Depth<br/>Estimation"]
    B -.-> C["Compression<br/>DGMS + Quantization"]

    style I fill:#0F172A,stroke:#60A5FA,color:#F8FAFC
    style B fill:#172554,stroke:#67E8F9,color:#F8FAFC
    style S fill:#164E63,stroke:#22D3EE,color:#F8FAFC
    style N fill:#312E81,stroke:#A78BFA,color:#F8FAFC
    style D fill:#1E3A8A,stroke:#60A5FA,color:#F8FAFC
    style C fill:#3B0764,stroke:#C084FC,color:#F8FAFC
```

| Task | Output | Project configuration |
|---|---:|---|
| Semantic segmentation | 40 classes | `segment_semantic` |
| Surface-normal estimation | 3 channels | `normal` |
| Depth estimation | 1 channel | `depth_zbuffer` |

---

## Live motion, not live training

The banner is a repository-hosted animated SVG: it floats, pulses, and sends moving signal particles through the architecture. It does **not** connect to a running job or update from live experiment data.

Run the scripts and open TensorBoard or generated plots for real training and evaluation information.

---

## Results and experiment visuals

<div align="center">

<table>
  <tr>
    <td align="center" width="50%">
      <strong>Compression rates</strong><br/>
      <img src="graphs/compression_rates.png" width="100%" alt="Compression rates graph">
    </td>
    <td align="center" width="50%">
      <strong>Segmentation accuracy</strong><br/>
      <img src="graphs/task_seg_acc.png" width="100%" alt="Semantic segmentation accuracy graph">
    </td>
  </tr>
  <tr>
    <td align="center" width="50%">
      <strong>Model load timing</strong><br/>
      <img src="graphs/model_load_timings.png" width="100%" alt="Model load timing graph">
    </td>
    <td align="center" width="50%">
      <strong>Evaluation timing</strong><br/>
      <img src="graphs/evaluation_time.png" width="100%" alt="Evaluation timing graph">
    </td>
  </tr>
</table>

</div>

Saved plots and text logs are experiment artifacts. They are tied to the original dataset, hardware, checkpoint, and software environment.

---

## Technology stack

| Core | Data and visualization | Compression |
|---|---|---|
| PyTorch · Torchvision · Python | NumPy · pandas · scikit-learn · Jupyter | DGMS custom convolution |
| ResNet-18 · ASPP task heads | Matplotlib · Seaborn · TensorBoard | PyTorch eager quantization |

The project combines two research workflows:

1. **DGMS sparsity workflow** — converts convolution layers to `DGMSConv` and analyzes sparse structure.
2. **PyTorch quantization workflow** — evaluates quantized modules, model size, loading, and inference behavior.

These are research experiments, not a packaged production service.

---

## Repository map

```text
MTL_QUANTIZATION/
├── MTL_test1.ipynb              # Notebook experiments
├── MTL_test2.py                 # Multi-task model training and validation
├── TreeMTL/                     # Dataset, model-head, loss, and metric utilities
├── testing_pytorch_quantiation/ # PyTorch quantization experiments
├── experiment_results/          # Experiment artifacts
├── graphs/                      # Plots and visualizations
├── check_sparsity.py            # Model sparsity analysis
├── print_size_of_model.py       # Quantized model size and inference evaluation
├── error_bar.py                 # Error-bar and experiment plots
├── requirements.txt             # Python dependencies
└── *.txt                        # Experiment logs, metrics, and notes
```

Some scripts import `DGMSParent` modules. Make sure that package is available in your environment and on `PYTHONPATH`; it may need to be obtained or configured separately if it is not present in your checkout.

## Setup

### 1. Clone the repository

```bash
git clone https://github.com/saravanavel07/MTL_QUANTIZATION.git
cd MTL_QUANTIZATION
```

### 2. Create an environment and install dependencies

```bash
python -m venv .venv
source .venv/bin/activate        # Linux/macOS
# .venv\Scripts\activate         # Windows
python -m pip install --upgrade pip
pip install -r requirements.txt
```

The dependency file includes NumPy, pandas, scikit-learn, Matplotlib, Seaborn, Jupyter, PyTorch, Torchvision, and tqdm. Install a PyTorch build compatible with your operating system and CUDA setup, and check the requirements file for the project's listed packages.

## Data and configuration

The training and evaluation scripts expect the **NYU-v2** dataset and currently contain machine-specific dataset and checkpoint paths. Before running them:

1. Obtain and prepare NYU-v2 in the format expected by `TreeMTL.data.nyuv2_dataloader_adashare.NYU_v2`.
2. Change the `dataroot` and checkpoint/output paths in the script you intend to run to match your local setup.
3. Ensure `TreeMTL` and the required `DGMSParent` modules can be imported.

The checked-in scripts include absolute paths from the original experiment environment, so they will not work unchanged on most machines. `MTL_test2.py` also calls `.cuda()` directly; as written, it expects a CUDA-capable setup.

## Running experiments

The primary training script is:

```bash
python MTL_test2.py
```

In the current script, `perform_quantization` is set to `False` by default. Review the configuration near the top of the file before running and enable the appropriate workflow only after verifying the data, model, and device settings.

Other entry points include:

- `jupyter notebook MTL_test1.ipynb` — inspect and run notebook experiments.
- `python check_sparsity.py` — analyze sparsity of a configured/saved model; update its dataset and checkpoint paths first.
- `python print_size_of_model.py` — compare model sizes and evaluate inference behavior using the quantization utilities; update its imports and paths first.

## What the experiments measure

The repository includes code and result files for examining:

- Per-task training and validation losses and metrics
- Weight sparsity and compression-related measurements
- Model checkpoint size before and after quantization
- Inference timing and potential speedup
- Experiment trends visualized with plots and error bars

Results depend on the dataset preparation, model/checkpoint, quantization configuration, device, and software versions. Treat saved text files and plots as experiment artifacts rather than guaranteed results for a fresh run.

## Reproducibility notes

- Dependency versions are not pinned in `requirements.txt`; record your Python, PyTorch, Torchvision, CUDA, and TensorBoard versions when reproducing an experiment.
- Set and document random seeds and experiment parameters when comparing runs.
- Confirm that the NYU-v2 data paths and custom `TreeMTL`/`DGMSParent` modules match the code's expectations.
- Check the script configuration carefully: several files are research scripts tied to a specific environment, rather than a fully configurable command-line application.

## License

No license file is currently provided. Unless a license is added, reuse and redistribution are not explicitly granted.
