# MTL Quantization for Multi-Task Learning

<p align="center">
  <a href="#project-at-a-glance">Overview</a> ·
  <a href="#live-3d-system-flow">3D visuals</a> ·
  <a href="#training-and-evaluation-motion">Motion</a> ·
  <a href="#setup">Setup</a> ·
  <a href="#running-experiments">Run experiments</a>
</p>

<p align="center">
  <img src="./assets/mtl-3d-hero.svg" alt="Animated 3D MTL Quantization neural-network hero" />
</p>

<p align="center">
  <img src="./assets/mtl-typing.svg" alt="Animated MTL Quantization project tagline" />
</p>

A research project exploring model compression in **multi-task dense prediction** with PyTorch. The experiments combine a shared ResNet-18 feature extractor with task-specific prediction heads and investigate DGMS sparsity and PyTorch quantization workflows.

> The animated banner and typing text are lightweight, repository-hosted SVG visuals. They are decorative and do not represent live training, model inference, or experiment results.

## Project at a glance

The model is configured to predict three tasks from the same input:

- **Semantic segmentation** (`segment_semantic`, 40 classes)
- **Surface-normal estimation** (`normal`, 3 channels)
- **Depth estimation** (`depth_zbuffer`, 1 channel)

The shared representation is produced by a pretrained ResNet-18 backbone. Each task has its own ASPP-based output head. Training and validation use task-specific losses and metrics.

## Tech stack

<p align="center">
  <a href="https://www.python.org/"><img src="https://cdn.jsdelivr.net/gh/devicons/devicon@latest/icons/python/python-original.svg" alt="Python" width="64" height="64" /></a>&nbsp;&nbsp;&nbsp;
  <a href="https://pytorch.org/"><img src="https://cdn.jsdelivr.net/gh/devicons/devicon@latest/icons/pytorch/pytorch-original.svg" alt="PyTorch" width="64" height="64" /></a>&nbsp;&nbsp;&nbsp;
  <a href="https://jupyter.org/"><img src="https://cdn.jsdelivr.net/gh/devicons/devicon@latest/icons/jupyter/jupyter-original.svg" alt="Jupyter" width="64" height="64" /></a>&nbsp;&nbsp;&nbsp;
  <a href="https://numpy.org/"><img src="https://cdn.jsdelivr.net/gh/devicons/devicon@latest/icons/numpy/numpy-original.svg" alt="NumPy" width="64" height="64" /></a>&nbsp;&nbsp;&nbsp;
  <a href="https://pandas.pydata.org/"><img src="https://cdn.jsdelivr.net/gh/devicons/devicon@latest/icons/pandas/pandas-original.svg" alt="pandas" width="64" height="64" /></a>&nbsp;&nbsp;&nbsp;
  <a href="https://scikit-learn.org/"><img src="https://cdn.jsdelivr.net/gh/devicons/devicon@latest/icons/scikitlearn/scikitlearn-original.svg" alt="scikit-learn" width="64" height="64" /></a>&nbsp;&nbsp;&nbsp;
  <a href="https://matplotlib.org/"><img src="https://cdn.jsdelivr.net/gh/devicons/devicon@latest/icons/matplotlib/matplotlib-original.svg" alt="Matplotlib" width="64" height="64" /></a>&nbsp;&nbsp;&nbsp;
  <a href="https://seaborn.pydata.org/"><img src="https://cdn.jsdelivr.net/gh/devicons/devicon@latest/icons/seaborn/seaborn-original.svg" alt="Seaborn" width="64" height="64" /></a>
</p>

<p align="center"><strong>Python · PyTorch · Jupyter · NumPy · pandas · scikit-learn · Matplotlib · Seaborn</strong></p>

The icons link to each technology's official website. They use the original Devicon logos at a medium 64 px size; the animated header above is a visual effect, not a live experiment dashboard.

| Component | Purpose in this project |
|---|---|
| Python and Jupyter Notebook | Experiment scripts and interactive exploration (`MTL_test2.py`, `MTL_test1.ipynb`) |
| PyTorch | Neural-network modules, training, optimization, checkpointing, and tensor operations |
| Torchvision | ResNet-18 backbone and image utilities |
| NYU-v2 dataset utilities (`TreeMTL`) | Dataset loading, task losses, task metrics, and ASPP task heads |
| DGMS components (`DGMSParent`) | Custom convolution modules and sparsity-related utilities used in the DGMS experiments |
| PyTorch quantization | Eager-mode quantization utilities in `print_size_of_model.py`, including quant/dequant stubs and model size comparisons |
| NumPy and tqdm | Numeric processing and progress reporting |
| Matplotlib and Seaborn | Plotting and experiment visualization |
| TensorBoard | Training summaries and histogram logging via PyTorch's TensorBoard integration |

The project explores two related compression workflows: custom `DGMSConv` layer conversion and sparsity analysis, and PyTorch's built-in quantization flow in the model-size evaluation script. These are research experiments, not a packaged production service.

## Live 3D system flow

<p align="center">
  <img src="./assets/mtl-3d-pipeline.svg" alt="Animated 3D architecture showing a shared backbone and three task heads" />
</p>

<p align="center">
  <img src="./assets/mtl-3d-quantization.svg" alt="Animated 3D quantization pipeline from floating-point weights to sparse and integer formats" />
</p>

The scenes are lightweight, repository-hosted SVG animations: shared-feature extraction, task-specific ASPP heads, sparsity, and FP32-to-INT8 quantization. The visuals are decorative and do not represent live training or inference results.

## Training and evaluation motion

<p align="center">
  <img src="./assets/mtl-training-loop.svg" alt="Animated training loop for data, forward pass, losses, gradients, and checkpoints" />
</p>

<p align="center">
  <img src="./assets/mtl-evaluation-flow.svg" alt="Animated evaluation flow for segmentation, normals, depth, metrics, and comparison plots" />
</p>

These compact scenes visualize the experiment workflow without requiring a JavaScript or app framework. GitHub renders them directly as SVG animations.

## Repository structure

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
