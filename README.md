# Deep Learning Hyperparameter Tuning

## Lab 27: Hyperparameter Tuning in Deep Learning

### Overview
This project explores hyperparameter tuning using TensorFlow 2.17.0,
Keras 3 and the MNIST handwritten digit dataset.

### Objectives
- Understand deep learning hyperparameters.
- Define a parameter grid.
- Train models with different configurations.
- Compare test loss and accuracy.
- Identify the best configuration.

### Technologies
- Python 3.12
- TensorFlow 2.17.0
- Keras 3
- MNIST
- Ubuntu 24.04

### Model Architecture
- Input: 28 x 28 grayscale images
- Flatten layer
- Dense layer: 128 neurons, ReLU
- Output layer: 10 neurons, Softmax
- Optimizer: Adam
- Loss: Sparse categorical crossentropy
- Epochs: 2

### Hyperparameter Grid
- Learning rates: 0.001, 0.01, 0.1
- Batch sizes: 16, 32, 64
- Total configurations: 9

### Experimental Results

| Learning Rate | Batch Size | Test Loss | Accuracy |
|---|---:|---:|---:|
| 0.01 | 64 | 0.2093 | 93.87% |
| 0.001 | 16 | 0.2476 | 92.89% |
| 0.01 | 32 | 0.2637 | 92.60% |
| 0.001 | 32 | 0.2563 | 92.50% |
| 0.01 | 16 | 0.2902 | 92.24% |
| 0.001 | 64 | 0.2793 | 92.06% |
| 0.1 | 64 | 0.6376 | 83.35% |
| 0.1 | 32 | 1.2799 | 68.24% |
| 0.1 | 16 | 1.5454 | 40.65% |

### Best Configuration
- Learning rate: 0.01
- Batch size: 64
- Test loss: 0.2093
- Test accuracy: 93.87%

### Findings
The learning rate of 0.01 with batch size 64 achieved
the highest test accuracy.

A learning rate of 0.1 produced significantly lower
accuracy, demonstrating the importance of selecting
appropriate hyperparameters.

### Conclusion
This experiment demonstrated how learning rates and
batch sizes influence deep learning performance.
Grid search provides a systematic approach to finding
effective hyperparameter combinations.

### How to Run

    python3 -m venv lab-venv
    source lab-venv/bin/activate
    pip install -r requirements.txt
    python3 hp_tuning.py
