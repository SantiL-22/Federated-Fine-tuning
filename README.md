# Federated Fine-tuning of ResNet-18 on OrganAMNIST

Federated Learning project using **Flower 1.26** and **FedAvg** to fine-tune a
**ResNet-18** (pretrained on ImageNet) on the **OrganAMNIST** medical imaging dataset
(11 abdominal organ classes from CT scans).

---

## Project Structure

```
medmnist_federated_project/
├── pyproject.toml                  ← Flower app config & dependencies
├── config.toml                     ← Federation definitions (copy to ~/.flwr/)
├── README.md                       ← This file
└── medmnist_federated/             ← Python package (must be a subfolder)
    ├── __init__.py
    ├── task.py                     ← Model, dataset, train/test functions
    ├── client_app.py               ← Flower ClientApp
    └── server_app.py               ← Flower ServerApp
```

---

## Setup

```bash
# 1. Install dependencies
pip install "flwr[simulation]>=1.26.0" flwr-datasets[vision] \
    torch torchvision datasets numpy Pillow

# 2. Install the project as a package (required by Flower)
pip install -e .

# 3. Set up Flower federation config
mkdir -p ~/.flwr
cp config.toml ~/.flwr/config.toml

# 4. Create logs folder
mkdir -p logs

# 5. Verify everything is set up
flwr config list
```

---

## Running Experiments

### IID Baseline — 10 nodes
```bash
flwr run . 2>&1 | tee logs/exp_10nodes_iid.txt
```

### Vary number of nodes (IID)
```bash
flwr run . local-5nodes  2>&1 | tee logs/exp_5nodes_iid.txt
flwr run . local-20nodes 2>&1 | tee logs/exp_20nodes_iid.txt
```

### Vary fraction_train (IID, 10 nodes)
```bash
flwr run . local-10nodes --run-config "fraction-train=0.5" \
  2>&1 | tee logs/exp_frac05.txt
```

### Non-IID: Dirichlet (mild)
```bash
flwr run . local-dirichlet-high \
  --run-config "partitioner='dirichlet' alpha=1.0" \
  2>&1 | tee logs/exp_dirichlet_alpha1.txt
```

### Non-IID: Dirichlet (severe)
```bash
flwr run . local-dirichlet-low \
  --run-config "partitioner='dirichlet' alpha=0.1 learning-rate=0.0001 num-server-rounds=15" \
  2>&1 | tee logs/exp_dirichlet_alpha01.txt
```

### Non-IID: Pathological (3 classes per node)
```bash
flwr run . local-pathological \
  --run-config "partitioner='pathological' num-classes-per-partition=3 learning-rate=0.0001" \
  2>&1 | tee logs/exp_pathological.txt
```

### Head-only fine-tuning (frozen backbone)
```bash
flwr run . local-head-only \
  --run-config "finetune-mode='head_only' learning-rate=0.001" \
  2>&1 | tee logs/exp_head_only.txt
```

---

## Key Design Choices

| Parameter | Value | Reason |
|-----------|-------|--------|
| Model | ResNet-18 (ImageNet pretrained) | Strong features, ~11M params, GPU-ready |
| Dataset | OrganAMNIST | Medical FL scenario, 11 classes |
| Optimizer | AdamW (lr=3e-4, wd=1e-4) | Better than SGD for pretrained model finetuning |
| LR scheduler | CosineAnnealingLR | Smooth decay per local training step |
| Gradient clipping | max_norm=1.0 | Stabilises non-IID client drift |
| Image resize | 28→224 px | Required by ResNet-18 architecture |
| Grayscale→RGB | channel repeat ×3 | ResNet expects 3-channel input |
| Fine-tune modes | full / head_only | Ablation: full FT vs feature extraction |
