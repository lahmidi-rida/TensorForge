# How much survives an 8 × 8 input?

The digit experiment asks how well a small network can classify handwriting with just 64 input values. It also checks whether a C++ checkpoint produces consistent predictions in a separate JavaScript implementation.

## Data and protocol

The [MNIST archive](https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz) contains grayscale images originally distributed by Yann LeCun, Corinna Cortes and Christopher J. C. Burges. The archive is downloaded on demand and checked against the SHA-256 digest in train_digits.py. The repository includes selected reduced examples for error analysis.

| Partition | Images | Use |
|---|---:|---|
| Official training indices 0–54,999 | 55,000 | Gradient updates |
| Official training indices 55,000–59,999 | 5,000 | Checkpoint selection |
| Official test partition | 10,000 | Final metrics and error inspection |

Each output pixel averages a 3.5 × 3.5 region of the 28 × 28 source with fractional edge weights. Pixel values are rounded to 17 levels between 0 and 1. The browser centers freehand strokes by ink mass and fits the longer dimension into 20/28 of the image side. It then averages into 64 cells. Real users may draw with different thickness, orientation and centering. The reported test accuracy does not measure freehand input.

## Architecture

```mermaid
flowchart TD
  A[8 × 8 grayscale] --> B[36 patches of 9 pixels]
  B --> C[16 shared 3 × 3 kernels and ReLU]
  C --> D[2 × 2 max pool]
  D --> E[144 features]
  E --> F[48 hidden units and ReLU]
  F --> G[10 logits]
  G --> H[Cross entropy for training]
  G --> I[Softmax for display]
```

The convolution reuses TensorForge matrix multiplication. Each patch is a row and each column of the shared weight matrix is a filter. Backpropagation sums contributions to that filter over all positions. Input patch extraction is fixed, so the engine supports learning the filters but does not propagate gradients into raw pixels. Pooling records each winning index and routes the gradient there, selecting the first maximum in a tie.

The learnable parameter count is (9 + 1) × 16 + (144 + 1) × 48 + (48 + 1) × 10 = **7,610**. For class y and logits z, the loss is log(sum(exp(z))) − z[y]. Subtracting the largest logit before exponentiation prevents overflow. The gradient for each logit is its softmax score minus the class indicator, divided by the batch size.

## Training

The CPU implementation uses double precision, Adam with learning rate 0.003, batch size 64, shuffle seed 42 and ten epochs. The chart reports sample-weighted training loss during updates and validation loss after each epoch. Only validation loss chooses the checkpoint. The saved model contains six whitespace-delimited parameter arrays in input-major order. It supports inference reload. Restarting training resets Adam state.

Recorded run on Windows with Python 3.13 and GCC. Compiler libraries can implement shuffling and random initialization differently. The bundled weights are the reference for exact numerical comparisons.

## Reproduce

Run from this directory with Python 3.11+, NumPy, Node 20+ and g++ on PATH. Run training in a working copy because the generated outputs are replaced.

```sh
python -m pip install numpy
python train_digits.py
python build_digits.py
python figure.py
node test_digits.js
python verify_digits.py
```

The first training command downloads MNIST if necessary and builds the CPU executable. To supply a local archive, append its path to train_digits.py and verify_digits.py. To rebuild just the offline demo from existing results, run python build_digits.py. No ML dependencies are needed for that step.

For the optional PyTorch comparison, install PyTorch in a compatible environment and run the following after training.

```sh
python compare.py
python build_digits.py
```

The independent model uses the same reduced images, architecture, optimizer settings and validation rule. PyTorch uses its default initialization, float32 and a separate shuffling implementation. This single run does not isolate the effect of framework choice. A second comparison loads the exact TensorForge weights into a double-precision PyTorch network and checks the maximum absolute logit difference.

## Interpretation and checks

The recorded C++ model classified 9,646 test digits correctly and missed 354. The most frequent confusion was 9 → 4, with 30 cases. Examine the samples before proposing a cause. A useful follow-up is a controlled 8 × 8 versus 28 × 28 comparison across several seeds. Neither this ablation nor a human drawing study has been run.

- The C++ executable checks pooling values, all 36 toy input gradients and one finite-difference derivative per parameter tensor before working with data.
- The JavaScript test checks every populated confusion cell using one saved example and tests interface state changes with DOM stubs.
- The full verification script recomputes the test matrix from MNIST using JavaScript and compares it with the C++ result.
- GitHub Actions is configured for offline model tests, the gesture experiment and the original circular classification demo. It does not retrain MNIST.
- The original temporal gesture study uses generated motions. Its scores do not describe real sign-language accuracy.
