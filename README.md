# CIFAR-10 Image Classification Using PyTorch CNN

## 📖 Overview

This project implements a Convolutional Neural Network (CNN) using PyTorch for image classification on the CIFAR-10 dataset. The implementation incorporates convolutional layers, max pooling, ReLU activation functions, fully connected layers, forward propagation, model training, and performance evaluation across 10 distinct image classes.

The project explores the effectiveness of convolutional architectures for image classification by comparing CNN performance against a baseline fully connected neural network. By leveraging spatial feature extraction through convolutional and pooling layers, the CNN achieves improved classification accuracy.

## ✨ Features

- Automatic CIFAR-10 dataset download and preprocessing
- Two convolutional layers for spatial feature extraction
- Max pooling and ReLU activation functions
- Three fully connected layers for classification
- Model training using stochastic gradient descent (SGD) and backpropagation
- Model checkpoint saving and loading
- Accuracy evaluation on 10,000 test images
- Visualization of sample test images using Matplotlib

## 📊 Dataset

The [CIFAR-10 dataset](https://www.cs.toronto.edu/~kriz/cifar.html) contains 60,000 RGB images, each measuring 32 × 32 pixels, distributed across 10 classes.

- Training set: 50,000 images
- Testing set: 10,000 images
- Classes: airplane, automobile, bird, cat, deer, dog, frog, horse, ship, and truck

Images are converted to tensors and normalized using a mean and standard deviation of 0.5 for each RGB channel.

## 🏗️ Model Architecture

The CNN extracts spatial features through two convolutional blocks before passing the flattened feature maps through three fully connected layers.

| Layer | Configuration | Output shape (per image) |
| --- | --- | --- |
| Input | RGB image | 3 × 32 × 32 |
| Convolution 1 + ReLU | 6 filters, 5 × 5 kernel | 6 × 28 × 28 |
| Max pooling 1 | 2 × 2 kernel, stride 2 | 6 × 14 × 14 |
| Convolution 2 + ReLU | 16 filters, 5 × 5 kernel | 16 × 10 × 10 |
| Max pooling 2 | 2 × 2 kernel, stride 2 | 16 × 5 × 5 |
| Flatten | 400 features | 400 |
| Fully connected 1 + ReLU | 400 → 120 | 120 |
| Fully connected 2 + ReLU | 120 → 84 | 84 |
| Fully connected 3 | 84 → 10 | 10 |

The final layer produces 10 raw classification scores (logits), one for each CIFAR-10 class.

## ⚙️ Training Configuration

| Parameter | Value |
| --- | --- |
| Framework | PyTorch |
| Epochs | 2 |
| Batch size | 4 |
| Loss function | Cross-entropy loss |
| Optimizer | Stochastic gradient descent (SGD) |
| Learning rate | 0.001 |
| Momentum | 0.9 |
| Device | CPU |

During training, the model performs forward propagation, calculates the classification loss, computes gradients through backpropagation, and updates its parameters. The trained model is saved as `cifar_net.pth` and reloaded for evaluation.

## 📈 Results

The convolutional neural network improved upon the original fully connected baseline in all three observed training runs.

| Model | Test accuracy |
| --- | ---: |
| Fully connected baseline | 49% |
| CNN — Run 1 | 54% |
| CNN — Run 2 | 56% |
| CNN — Run 3 | 52% |

The best observed test accuracy was **56%**, representing an improvement of **7 percentage points** over the baseline. Results vary between runs due to random weight initialization and shuffled training data. The script reports accuracy as a whole-number percentage.

### 🖼️ Sample Test Images

The following visualization displays the first four images from the CIFAR-10 testing dataset, representing the ground-truth classes of cat, ship, ship, and airplane. These are sample inputs, not model-generated images or predicted labels.

![Sample CIFAR-10 test images](results/cifar10_output.png)

## 🛠️ Technologies Used

- Python
- PyTorch
- torchvision
- NumPy
- Matplotlib

## ▶️ Installation and Usage

Install Python 3.10 or later (this project was run using Python 3.13.2) and the required dependencies:

```bash
python -m pip install torch torchvision numpy matplotlib
```

For platform-specific PyTorch installation instructions, visit the [official PyTorch installation page](https://pytorch.org/get-started/locally/).

From the repository root, run:

```bash
python cifar10_cnn.py
```

The program automatically downloads CIFAR-10 if necessary, trains the network for two epochs, saves the trained weights, evaluates test accuracy, and displays sample test images. Close the image window to finish execution.

Example output from one run (abridged):

```text
Finished Training
Accuracy of the network on the 10000 test images: 52 %
GroundTruth:    cat  ship  ship plane
```

## 📁 Repository Structure

```text
cifar10-cnn-pytorch/
├── cifar10_cnn.py
├── README.md
├── LICENSE
└── results/
    ├── cifar10_accuracy.png
    └── cifar10_output.png
```

The `data/` directory and `cifar_net.pth` checkpoint are generated locally when the script runs.

## 💡 Future Improvements

- Experiment with deeper CNN architectures and additional training epochs
- Introduce data augmentation and regularization techniques
- Evaluate per-class accuracy and confusion matrices
- Set random seeds to improve experimental reproducibility
- Introduce a validation set for hyperparameter tuning
- Implement GPU-accelerated training

---

## 📜 License

This project is licensed under the MIT License. See the LICENSE file for details.

---

## 👩‍💻 Author

Hannah G. Simon
