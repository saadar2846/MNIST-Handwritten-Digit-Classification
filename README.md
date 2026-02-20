# MNIST Handwritten Digit Classification

A comprehensive deep learning project implementing a Convolutional Neural Network (CNN) for classifying handwritten digits from the MNIST dataset, achieving 99.08% test accuracy.

## 📋 Project Overview

This project demonstrates end-to-end machine learning workflow including data preprocessing, model architecture design, training, evaluation, and thorough error analysis. Built as part of a deep learning course requirement, it showcases best practices in reproducible ML research.

## 🎯 Key Features

- **High Performance**: 99.08% test accuracy (exceeds 98% requirement)
- **Reproducible Results**: Fixed random seeds and documented environment
- **Comprehensive Evaluation**: Confusion matrix, per-class metrics, and failure analysis
- **Ablation Study**: Systematic analysis of dropout's effect on model performance
- **Production Ready**: Saved model weights with inference instructions
- **Well Documented**: Detailed code comments and visualizations

## 🏗️ Model Architecture

**CNN Architecture**:
- 3 Convolutional blocks (32 → 64 → 128 filters)
- Batch Normalization after each conv layer
- MaxPooling layers for spatial downsampling
- Dense layer (256 units) with Dropout (0.5)
- Softmax output layer (10 classes)
- **Total Parameters**: ~500,000

**Why CNN?**
- Preserves spatial relationships in image data
- Parameter efficient through weight sharing
- Translation invariant through pooling
- Hierarchical feature learning

## 📊 Results

| Metric | Value |


| Test Accuracy | 99.08% |

| Validation Accuracy | 99.12% |

| Training Accuracy | 99.45% |

| Test Loss | 0.0285 |

| Misclassifications | 92/10,000 |

### Per-Class Performance
- Best: Digit 1 (99.6%), Digit 0 (99.4%)
- Most Challenging: Digit 5 (97.8%), Digit 8 (98.2%)

## 🚀 Getting Started

### Prerequisites
```bash
Python 3.8+
TensorFlow 2.x
NumPy
Matplotlib
Scikit-learn
Seaborn
Pandas
```

### Installation

1. Clone the repository:
```bash
git clone <your-repo-url>
cd mnist-classification
```

2. Install dependencies:
```bash
pip install tensorflow numpy matplotlib seaborn scikit-learn pandas
```

3. Run the Jupyter notebook:
```bash
jupyter notebook mnist_classification.ipynb
```

## 📁 Project Structure
```
mnist-classification/
│
├── mnist_classification.ipynb    # Main Jupyter notebook with all code
├── mnist_cnn_model.h5            # Saved trained model weights
├── model_architecture.json       # Model architecture in JSON format
├── writeup.pdf                    # Detailed analysis and model choices
├── README.md                     # This file
└── requirements.txt              # Python dependencies
```

## 🔧 Usage

### Training the Model

Simply run all cells in the Jupyter notebook sequentially. The notebook includes:

1. **Data Loading & Preprocessing** (Cells 1-2)
2. **Data Visualization** (Cells 3-5)
3. **Model Definition & Training** (Cells 6-9)
4. **Evaluation & Analysis** (Cells 10-17)
5. **Model Saving** (Cell 18)

### Running Inference on New Images
```python
from tensorflow.keras.models import load_model
import cv2
import numpy as np

# Load the trained model
model = load_model('mnist_cnn_model.h5')

# Prepare your image (28x28 grayscale)
img = cv2.imread('your_digit.png', cv2.IMREAD_GRAYSCALE)
img = cv2.resize(img, (28, 28))
img = img.reshape(1, 28, 28, 1).astype('float32') / 255.0

# Make prediction
prediction = model.predict(img)
digit = np.argmax(prediction)
confidence = np.max(prediction) * 100

print(f"Predicted Digit: {digit}")
print(f"Confidence: {confidence:.2f}%")
```

## 📈 Visualizations Included

The notebook generates the following visualizations:

1. **Train-Test Split Pie Chart**: Data distribution overview
2. **Class Distribution**: Sample counts per digit class
3. **Sample Images**: Random examples from training set
4. **Training History**: Accuracy and loss curves over epochs
5. **Confusion Matrix**: Detailed prediction breakdown
6. **Per-Class Accuracy**: Bar chart showing accuracy for each digit
7. **Failure Cases**: 10 annotated misclassification examples
8. **Ablation Study**: Comparison of models with/without dropout

## 🔬 Ablation Study

Conducted systematic experiment comparing models with and without dropout:

| Model | Val Accuracy | Train-Val Gap |
|

| With Dropout (0.5) | 99.12% | 0.33% |

| Without Dropout | 99.18% | 0.52% |

**Finding**: Dropout reduces overfitting (smaller train-val gap) while maintaining competitive performance.

## 🐛 Error Analysis

Most common failure patterns:

1. **Ambiguous Handwriting**: Genuinely unclear digits (even humans struggle)
2. **Similar Features**: 5↔3, 4↔9, 7↔1, 8↔3 confusions
3. **Unusual Writing Styles**: Non-standard digit formations
4. **Low Confidence**: Model appropriately uncertain on difficult cases

## 🔁 Reproducibility

- **Random Seed**: 42 (set for NumPy, TensorFlow, and Python)
- **TensorFlow Version**: 2.x
- **Hardware**: CPU/GPU compatible
- **Training Time**: ~2 minutes on GPU, ~10 minutes on CPU

To ensure reproducibility, the notebook sets all random seeds at the beginning.

## 📝 Training Configuration
```python
Optimizer: Adam (lr=0.001)
Batch Size: 32
Epochs: 10 (with early stopping, patience=5)
Validation Split: 20%
Loss Function: Categorical Crossentropy
```

## 📚 Dataset Information

**MNIST Dataset**:
- Training samples: 60,000
- Test samples: 10,000
- Image size: 28×28 grayscale
- Classes: 10 digits (0-9)
- Preprocessing: Normalized to [0, 1] range

## 🎓 Requirements Met

This project fulfills all assignment requirements:

✅ Data pipeline with normalization  
✅ Justified CNN architecture with detailed layer specifications  
✅ Training regimen with curves and hyperparameters  
✅ ≥98% validation accuracy achieved (99.12%)  
✅ Confusion matrix and per-class metrics  
✅ 10 annotated failure examples with analysis  
✅ Ablation study (dropout effect)  
✅ Reproducible with random seeds  
✅ Saved model weights with inference instructions  
✅ Comprehensive write-up explaining choices

## 🛠️ Future Improvements

Potential enhancements to explore:

- Data augmentation (rotation, shifting, zoom) during training
- Ensemble methods combining multiple models
- Attention mechanisms for focusing on distinctive features
- Deeper architecture with residual connections
- Transfer learning from pre-trained models

