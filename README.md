# MLP and CNN Classification on STL-10

Three experiments on STL-10 compare a PyTorch multilayer perceptron, a PyTorch convolutional network, and a convolutional network implemented with the MyTorch library.

## What it does

- Builds comparable multilayer perceptron and convolutional baselines in PyTorch for the ten STL-10 image classes.
- Runs an independent MyTorch CNN using the supplied convolution, activation, pooling, and training primitives.
- Separate notebooks expose data loading, model layout, training loops, and recorded metrics for each experiment.

## Repository contents

- `task1.ipynb` — PyTorch MLP baseline.
- `task2.ipynb` — PyTorch CNN.
- `task3.ipynb` — MyTorch CNN and experiment code.
- `mytorch/` — Library components and experiment extensions for convolution, optimization, and data utilities.

## Run or reproduce

Install JupyterLab, NumPy, matplotlib, PyTorch, and torchvision in a Python environment. Start Jupyter from the repository root and run each task notebook. The dataset loader needs internet access on its first download.

## Notes

Run the notebooks as independent experiments. Dataset preparation and training may take time on a CPU.
