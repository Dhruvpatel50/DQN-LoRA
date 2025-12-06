# LoRA-DQN: Parameter-Efficient Reinforcement Learning for Log Anomaly Detection

This repository contains the full implementation of the **LoRA-enhanced Deep Q-Network (LoRA-DQN)** framework used for log anomaly detection on the **BGL** and **HDFS** datasets.  
The model integrates **Low-Rank Adaptation (LoRA)**, **Deep Q-Learning**, and **Focal Loss** to achieve high accuracy with significantly reduced training time and memory usage.

---

## 🚀 Key Features
- **LoRA-based Parameter Efficient DQN**  
  Reduces trainable parameters by 60–90%, enabling faster training on limited hardware.

- **Supports Two Benchmarks**
  - **BGL (BlueGene/L)**
  - **HDFS (Hadoop Distributed File System)**

- **Replay Buffer + Target Network Stabilization**

- **Focal Loss Integration** to handle strong class imbalance.

- **Adaptive Multi-Attempt Training for HDFS**

- **Performance Visualization**  
  Includes bar charts and threshold curves (Precision, Recall, F1).

---

## 📁 Repository Structure

```
.
├── DQN_LoRA_model.py                     # Main training & evaluation script
├── models/                     # Saved PyTorch models
├── data_BGL/                   # BGL dataset (pickle format)
├── data_HDFS/                  # HDFS dataset (text format)
├── requirements.txt            # Dependencies
├── README.md                   # Project documentation
```

---

## 🧩 Installation

### 1. Clone this repository:
```bash
git clone https://github.com/<your-username>/<your-repo>.git
cd <your-repo>
```

### 2. Install dependencies:
```bash
pip install -r requirements.txt
```

---

## 📊 Dataset Format

### **BGL Dataset (Pickle Format)**
```
data_BGL/
    wcl/
        session_train410.pkl
        session_test_normal410.pkl
        session_test_abnormal410.pkl
```

### **HDFS Dataset (Text Format)**
```
data_HDFS/
    hdfs_train
    hdfs_test_normal
    hdfs_test_abnormal
```

Each line contains a sequence of template IDs representing a log session.

---

## ▶️ Running the Framework

Simply execute:

```bash
python main.py
```

This will:

1. Train LoRA-DQN on **BGL**  
2. Predict anomalies on BGL  
3. Train LoRA-DQN on **HDFS** using adaptive multi-attempt learning  
4. Evaluate BGL & HDFS results  
5. Generate:
   - `metrics_comparison.png`
   - `threshold_curves.png`

Checkpointed models are saved inside `models/`.

---

## 📈 Generated Visualizations

- **Performance Metrics Comparison**
  - Precision, Recall, F1 for BGL & HDFS

- **Threshold Curves**
  - Shows how Precision, Recall, and F1 change across anomaly thresholds  
  - Automatically computes the best threshold using F1 maximization

---

## 🧠 Model Architecture

### LoRA-Augmented Linear Layer
LoRA modifies each linear transformation:

\[
y = Wx + A(Bx)
\]

Where:
- `W` = frozen base layer  
- `A` and `B` = trainable low-rank matrices  
- `rank` controls parameter efficiency (e.g., 8, 32)

Used in DQN hidden layers for both BGL and HDFS.

---

## 🧪 Evaluation Metrics

The framework computes:
- **Precision (%):** ratio of correct anomaly detections  
- **Recall (%):** ability to detect actual anomalies  
- **F1-Score (%):** harmonic mean of Precision & Recall

Optimal thresholds are selected using F1 maximization.

---

## 📂 Requirements

```
torch>=2.0.0
numpy>=1.21.0
matplotlib>=3.5.0
tqdm>=4.60.0
typing_extensions>=4.0.0
```

Install via:

```bash
pip install -r requirements.txt
```

---

## 🤝 Contributing

Pull requests, feature additions, and evaluation on other datasets are welcome.
