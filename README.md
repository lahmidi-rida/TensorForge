# TensorForge

TensorForge is a C++17 reverse-mode autodiff engine. Its digit classifier learns convolution filters using the same matrix operations as the original dense network. The trained model runs offline in a browser.

![MNIST error matrix and three handwritten examples](mnist.svg)

## Try the digit classifier

Download or clone this repository and open **DigitLab.html** in your browser. On Windows, you can also double-click **Digit-Lab.cmd**. Draw a number or choose a test sample. In **Error analysis**, select an orange cell to inspect an actual mistake and compare all ten scores.

| Official MNIST test split | Recorded C++ result |
|---|---:|
| Correct predictions | 9,646 / 10,000 |
| Accuracy | 96.46% |
| Macro precision | 96.47% |
| Macro recall | 96.44% |
| Macro F1 | 96.43% |

The model uses **8 × 8 inputs** downsampled from 28 × 28. An independent JavaScript implementation reproduced the full test confusion matrix using the saved checkpoint. Freehand accuracy has not been measured.

[Reproduction steps and architecture](EXPERIMENT.md) · [Training code](digits.cpp) · [Metrics and sample predictions](evaluation.json) · [Browser implementation](inference.js)

The [independent PyTorch run](comparison.json) scored 96.48%, two more correct predictions. With the same TensorForge weights, PyTorch reproduced all 100,000 output logits to within 2.14e-14 absolute error. This is a numerical consistency check. The two training runs are insufficient to rank the frameworks.

## Other experiments

**New experiment** · [Can the classifier tell a motion from its reverse?](STUDY.md) · [Recorded results](study.json)

A small C++17 neural network framework with reverse-mode automatic differentiation. Open **index.html** for an offline replay of the bundled CPU run. Drag the epoch slider and inspect the final decision surface.

## Run the circular boundary experiment

From this directory with GCC, run

```sh
g++ -std=c++17 -O2 -Wall main.cpp -o forge
./forge
python report.py
```

Windows users with MinGW and Python on PATH can run **Train.cmd**. Training regenerates curve.csv and surface.csv. The report generator uses only Python's standard library. The browser displays recorded data and does not compile C++.

## How it works

Each tensor owns row-major double precision values, gradients, its parent tensors and a pullback function. A traversal deduplicates shared nodes, resets gradients and applies pullbacks from the scalar loss toward the leaves. For Y = AB, gradients are dY times transpose(B) and transpose(A) times dY. Bias broadcasting sums over batch rows. Complete backward before changing parameters.

```cpp
#include "forge.hpp"
using namespace forge;
int main(){
    std::mt19937 seed(47);
    Dense layer(2,1,seed);
    Adam optimizer({layer.w,layer.b});
    auto x=tensor(2,2,{0,1,1,0});
    auto y=tensor(2,1,{1,-1});
    auto loss=mse(activate(layer(x)),y);
    backward(loss);
    optimizer.step(.01);
}
```

## Experiment

Seed 47 generates uniform points in a square. The target is +1 inside x²+y² < 0.52 and −1 elsewhere. A 2→16→1 tanh network with 65 parameters trains on 512 points for 400 full-batch Adam updates at learning rate 0.025. A separate 256-point set is monitored every ten epochs. The included CPU run went from 136 to 249 correct and from 1.0480 to 0.0823 held-out MSE. This is a single synthetic illustration. The monitored split is unsuitable for independent evaluation after tuning.

Before training, central differences check 19 entries across two matrices, a broadcast bias and a target tensor. The test reuses an intermediate twice and runs backward twice. It also tests ReLU and shape rejection. The maximum absolute discrepancy in the bundled CPU run was 1.08e-10 against a 1e-6 tolerance. Standard library random distributions can vary by compiler.

## Optional NVIDIA backend

With a CUDA toolkit, a supported host compiler and an NVIDIA GPU, run

```sh
nvcc -std=c++17 -O2 -DFORGE_CUDA main.cpp gpu.cu -o forge_gpu
./forge_gpu
```

The CUDA kernel handles forward and backward matrix products. Buffers are copied per operation. Activations, loss, graph traversal and Adam remain on the CPU. The GPU path has not been compiled or benchmarked here. Small matrices may be slower on a GPU. This framework assumes small valid matrix dimensions and supports first-order gradients only.
