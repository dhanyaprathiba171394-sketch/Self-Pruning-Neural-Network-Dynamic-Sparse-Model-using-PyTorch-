# Self-Pruning Neural Network

This project implements a neural network that learns to prune itself during training using learnable gates.

## Features
- Custom PrunableLinear layer
- L1-based sparsity loss
- CIFAR-10 training
- Sparsity vs accuracy tradeoff

## Run

pip install -r requirements.txt
python src/train.py

## Output
- Accuracy
- Sparsity %
- Gate distribution plot
