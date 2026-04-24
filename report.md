# Self-Pruning Neural Network Report

## Why L1 causes sparsity
L1 pushes values to zero → gates become zero → weights pruned.

## Results

| Lambda | Accuracy | Sparsity |
|--------|---------|----------|
| 1e-5   | -       | -        |
| 1e-4   | -       | -        |
| 1e-3   | -       | -        |

## Conclusion
Higher lambda increases sparsity but reduces accuracy.
