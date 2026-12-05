
<!-- HEADER -->

<p align="center">
  <img src="./assets/time_series_header.png" width="100%" alt="Time Series Classification Header" />
</p>

<h1 align="center">Time Series Classification</h1>

<p align="center">
  <i>Artificial Neural Networks and Deep Learning · Politecnico di Milano</i>
</p>

<!-- TECHNOLOGIES -->

<p align="center">
  <img src="https://img.shields.io/badge/Python-1F3A5F?style=for-the-badge&logo=python&logoColor=white" alt="Python" />
  <img src="https://img.shields.io/badge/TensorFlow-1F3A5F?style=for-the-badge&logo=tensorflow&logoColor=white" alt="TensorFlow" />
  <img src="https://img.shields.io/badge/Keras-1F3A5F?style=for-the-badge&logo=keras&logoColor=white" alt="Keras" />
  <img src="https://img.shields.io/badge/Scikit--Learn-1F3A5F?style=for-the-badge&logo=scikitlearn&logoColor=white" alt="Scikit-learn" />
  <img src="https://img.shields.io/badge/Jupyter-1F3A5F?style=for-the-badge&logo=jupyter&logoColor=white" alt="Jupyter" />
  <img src="https://img.shields.io/badge/tsaug-1F3A5F?style=for-the-badge" alt="tsaug" />
</p>

<!-- KEY METRICS -->

<table align="center">
  <tr>
    <td align="center"><h2>2,429</h2>Time Series</td>
    <td align="center"><h2>12</h2>Classes</td>
    <td align="center"><h2>80.00%</h2>Local Test Accuracy</td>
  </tr>
</table>

---

## 📝 Abstract

This project explores **deep learning techniques for multivariate time series classification**, evaluating multiple neural network architectures and training strategies to improve classification performance and generalization.

Four main approaches were investigated:

- **1D Convolutional Neural Networks (1D-CNNs)** — custom architecture developed as a baseline for temporal feature extraction.
- **Recurrent Neural Networks (RNNs)** — LSTM and Bidirectional LSTM architectures for modeling temporal dependencies.
- **Residual Networks (ResNet)** — deep convolutional architecture with skip connections.
- **Ensemble Learning** — a combination of BiLSTM and ResNet models using prediction averaging.

The best-performing ensemble achieved a local test accuracy of **80.00%**, outperforming the best individual model (BiLSTM) by **9.81 percentage points**.

---

## 📈 Dataset & Preprocessing

The dataset consists of **2,429 multivariate time series**, distributed across 12 different classes with a highly imbalanced class distribution. Each time series contains **36 time steps and 6 features**.

<table width="100%">
  <tr>
    <td width="35%">
      <table>
        <tr><th>Property</th><th>Value</th></tr>
        <tr><td>Number of time series</td><td>2,429</td></tr>
        <tr><td>Number of classes</td><td>12</td></tr>
        <tr><td>Time steps</td><td>36</td></tr>
        <tr><td>Features</td><td>6</td></tr>
        <tr><td>Input shape</td><td>(36, 6)</td></tr>
        <tr><td>Train / Validation split</td><td>80% / 20%</td></tr>
      </table>
    </td>
    <td align="center" width="65%">
      <img src="./assets/dataset_sample.png" width="600" alt="Multivariate time series sample" />
      <br />
      <em>Example of a multivariate time series</em>
    </td>
  </tr>
</table>

### Class Imbalance Handling

To address the highly imbalanced class distribution, two alternative strategies were investigated:

- **Oversampling** — duplication of minority-class samples to reach a minimum number of samples per class.
- **Class Weighting** — adjustment of class-specific loss weights to increase the importance of underrepresented classes.

Experimental results showed that **oversampling was more effective than class weighting** for this dataset.

<p align="center">
  <img src="./assets/class_distribution.png" width="650" alt="Class distribution" />
  <br />
  <em>Class distribution before balancing</em>
</p>

### Feature Scaling

Feature scaling was performed using **RobustScaler**, which relies on the median and interquartile range (IQR), making it less sensitive to outliers.

$$
x_{\text{scaled}} = \frac{x-\text{median}(x)}{Q_3-Q_1}
$$

Where $Q_1$ and $Q_3$ represent the first and third quartiles, respectively.

Robust scaling was preferred over normalization due to its better empirical performance on the dataset.

### Data Augmentation

To improve model generalization and reduce overfitting, random transformations were applied using the **tsaug** Python library:

- **Additive Noise** — addition of random noise to the original time series.
- **Random Dropout** — dropping values at randomly selected time steps.

<p align="center">
  <img src="./assets/data_augmentation.png" width="650" alt="Time series augmentation examples" />
  <br />
  <em>Illustrative examples of time series augmentation techniques</em>
</p>

---

## 🧠 Methodology

Four different approaches were investigated to progressively improve time series classification performance.

### 1. Baseline 1D-CNN

A custom **7-layer Convolutional Neural Network (1D-CNN)** was developed as a baseline model, combining:

- 1D convolutional layers with ReLU activation
- 1D MaxPooling layers
- Dropout regularization
- Fully connected layers
- Softmax output layer

### 2. Recurrent Neural Networks

**LSTM and Bidirectional LSTM (BiLSTM)** architectures were explored to capture temporal dependencies within the input sequences.

The networks combine recurrent layers for temporal feature extraction, dropout regularization and fully connected layers for classification.

BiLSTM achieved better classification performance than the standard LSTM architecture.

### 3. Residual Networks (ResNet)

A residual convolutional architecture was developed using **three residual blocks**, each containing:

- 1D convolutional layers
- Batch normalization
- ReLU activation
- Skip connections

The residual blocks are followed by a Global Average Pooling layer and a Softmax classification layer.

Skip connections facilitate information flow and gradient propagation through deeper layers.

### 4. Ensemble Learning

To further improve classification performance, a **BiLSTM–ResNet ensemble** was developed by combining the predictions of recurrent and convolutional architectures through prediction averaging.

<p align="center">
  <img src="./assets/ensemble_architecture.png" width="600" alt="BiLSTM-ResNet ensemble architecture" />
  <br />
  <em>BiLSTM–ResNet ensemble architecture</em>
</p>

This approach combines temporal dependencies learned by recurrent networks with features extracted by convolutional networks.

---

## ⚙️ Training Setup

All models were trained using **Google Colab**, monitoring validation accuracy and loss to identify potential overfitting.

Different training configurations were evaluated to improve classification performance and model generalization.

| Parameter | Configuration |
| :--- | :--- |
| Training environment | Google Colab |
| Loss functions | Cross-Entropy, Sparse Cross-Entropy, Focal Loss |
| Epochs | 200–500 |
| Batch size | 64 or 128 |
| Optimizer | Adam in selected experiments |
| Early stopping patience | 20 |
| Learning rate | Default Adam LR or ReduceLROnPlateau |

### Training Strategies

- **Early Stopping** — monitoring validation performance to mitigate overfitting.
- **Adaptive Learning Rate** — reducing the learning rate when the monitored metric stops improving.
- **Focal Loss** — focusing learning on difficult-to-classify samples.

Experimental results showed that Focal Loss did not provide further improvements in classification performance.

---

## 📊 Experimental Results

The performance of the different architectures was evaluated in terms of **classification accuracy on local test data**.

<table align="center">
  <tr>
    <td align="center"><h2>70.19%</h2>Best Single Model</td>
    <td align="center"><h2>80.00%</h2>Best Ensemble</td>
    <td align="center"><h2>+9.81 pp</h2>Accuracy Improvement</td>
  </tr>
</table>

<p align="center">
  <img src="./assets/model_comparison.png" width="750" alt="Model performance comparison" />
</p>

The **BiLSTM–ResNet ensemble** achieved the highest local test accuracy of **80.00%**, outperforming the best individual model (BiLSTM) by **9.81 percentage points**.

The results highlight the effectiveness of combining recurrent and convolutional architectures for multivariate time series classification.

---

## 📁 Repository Structure

- 📂 [assets/](./assets/) — Figures and visual resources.
- 📓 [TimeSeriesClassificationBase.ipynb](./TimeSeriesClassificationBase.ipynb) — Baseline classification experiments.
- 📓 [Final_notebook.ipynb](./Final_notebook.ipynb) — Model training and experimentation.
- 📓 [Ensemble.ipynb](./Ensemble.ipynb) — Ensemble learning experiments.
- 📄 [Second_Challenge.pdf](./Second_Challenge.pdf) — Technical project report.
- 📝 [README.md](./README.md) — Project documentation.

---

## 📄 Project Report

For a detailed description of the methodology, model architectures, training strategies and experimental results, refer to the full project report.

<p align="center">
  <a href="./Second_Challenge.pdf"><img src="https://img.shields.io/badge/Read%20Full%20Project%20Report-1F3A5F?style=for-the-badge&logo=adobeacrobatreader&logoColor=white" alt="Project Report" /></a>
</p>

---

## 👥 Contributors

- [Giulia Forasassi](https://github.com/GiuliaForasassi)
- Manuel Montecalvo
- Diego Martin




