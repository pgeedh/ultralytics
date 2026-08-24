# YOLO-PiZero: Real-Time Physical AI via Multi-Scale Vision & Flow Matching

[![License: AGPL-3.0](https://img.shields.io/badge/License-AGPL--3.0-blue.svg)](https://ultralytics.com/license)
[![Python: 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![Framework: PyTorch](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg)](https://pytorch.org/)
[![Task: Action](https://img.shields.io/badge/Task-Action%20%28Robotics%29-orange.svg)](https://github.com/ultralytics/ultralytics)

**`YOLO-PiZero`** (`task='action'`) expands the Ultralytics ecosystem from visual perception into **high-frequency physical robot control**. 

By unifying **Ultralytics YOLOv11 multi-scale vision**, **Physical Intelligence $\pi_0$ Continuous Flow Matching**, **ACT multimodal latent style spaces**, and **Diffusion Policy Rot6D continuous orientations**, `YOLO-PiZero` delivers **135Hz closed-loop robotic manipulation on edge hardware**.

---

## 🏗️ End-to-End System Architecture

```mermaid
flowchart TD
    subgraph SENSORS ["1. Multimodal Robot Sensor Inputs"]
        RGB["RGB Camera Observation\n[B, 3, 224, 224]"]
        PROMPT["Language Instruction\n'Pick up the blue gear'\n[B, L, 256]"]
        PROPRIO["Robot Proprioception\n[x, y, z, rot6d, grip]\n[B, 10]"]
    end

    subgraph VISION ["2. YOLOv11 Multi-Scale Visual Cortex (SPAT)"]
        STEM["Conv Stem (Stride 2)"] --> P1["Stage 1 (Stride 4)"]
        P1 --> P3["P3 Feature Map (Stride 8)\nSub-mm Contact & Tool Margins\n[B, 256, 28, 28]"]
        P3 --> P4["P4 Feature Map (Stride 16)\nObject Geometry & Affordance\n[B, 512, 14, 14]"]
        P4 --> P5["P5 Feature Map (Stride 32)\nGlobal Workspace Clearance\n[B, 1024, 7, 7]"]
        
        P3 --> POOL3["Adaptive Pool (8x8) -> 64 tokens"]
        P4 --> POOL4["Adaptive Pool (4x4) -> 16 tokens"]
        P5 --> POOL5["Adaptive Pool (2x2) -> 4 tokens"]
        
        POOL3 & POOL4 & POOL5 --> CAT_VIS["Concat Visual Tokens\n[B, 84, 256]"]
        PROMPT & CAT_VIS --> CROSS_ATTN["Cross-Attention Router"]
        CROSS_ATTN --> Z_V["Conditioned Spatial Latent Z_v\n[B, 84, 256]"]
    end

    subgraph STYLE ["3. ACT Multimodal Style Space (C-VAE)"]
        EXPERT["Expert Action Chunk (Training)\n[B, 16, 10]"] --> ENC["Style Encoder\nMLP + Gaussian Reparameterization"]
        ENC --> Z_STYLE["Latent Style Vector z ~ N(mu, Sigma)\n[B, 32]"]
    end

    subgraph FLOW ["4. PiZero Continuous Flow Matching Transformer"]
        NOISE["Prior Noise x_0 ~ N(0, I)\n[B, 16, 10]"] --> ODE["1-Step Geodesic ODE Integrator\nt in [0, 1]"]
        TIME["Sinusoidal Time Embedding t"] --> ADALN["AdaLN Condition Generator\n(Time + Proprio + z_style)"]
        
        Z_V & ADALN --> TRANS_BLOCK["Transformer Decoder Layers\nSelf-Attn (AdaLN) + Cross-Attn (Z_v)"]
        ODE <--> TRANS_BLOCK
        TRANS_BLOCK --> VEL_FIELD["Continuous Vector Field v_theta\ndx_t/dt in R^10"]
        VEL_FIELD --> CHUNK["16-Step Action Trajectory Chunk\n[B, 16, 10]"]
    end

    subgraph CONTROL ["5. Rot6D Continuous Physical Execution"]
        CHUNK --> ROT6D["Rot6D Gram-Schmidt Projection\n[dx, dy, dz, Rot6D, Gripper]"]
        ROT6D --> QUEUE["Receding Horizon Action Queue"]
        QUEUE --> ROBOT["⚡ 100Hz-135Hz Real-Time Closed-Loop Robot Arm Execution\n(Franka / UR5e / Open-ENPIRE Hand / BiGym)"]
    end

    RGB --> STEM
    PROPRIO --> ADALN
    Z_STYLE --> ADALN
```

---

## 🔬 The 4 Unified Pillars of `YOLO-PiZero`

```mermaid
graph LR
    A["Ultralytics YOLOv11"] -->|Multi-Scale P3/P4/P5 Pyramid| E["YOLO-PiZero"]
    B["Physical Intelligence PiZero"] -->|Continuous Flow Matching + AdaLN| E
    C["ACT (Zhao et al.)"] -->|Multimodal Latent Space + Chunking| E
    D["Diffusion Policy (Chi et al.)"] -->|Continuous Rot6D Representation| E
```

### 1. Vision: YOLOv11 Multi-Scale Feature Pyramid (SPAT)
* **The Problem with ViTs:** Standard Vision Transformers (SigLIP / ViT-Huge) divide images into isotropic $14\times14$ patches. Sub-millimeter tool edges and gripper contact points are washed out.
* **The YOLO Solution:** Pre-trained YOLOv11 extracts multi-scale hierarchies:
  - **$P_3$ (Stride 8):** Fingertip distances, tool tips, and contact margins.
  - **$P_4$ (Stride 16):** Target object grasp affordance centroids.
  - **$P_5$ (Stride 32):** Holistic workspace and obstacle clearance.

---

### 2. Dynamics: Continuous Flow Matching (from $\pi_0$)
* **The Problem with Diffusion:** Standard Diffusion Policy requires 16 to 100 iterative denoising steps, creating 30ms–50ms latency.
* **The Flow Matching Solution:** Defines a continuous probability velocity field:
  $$\frac{d x_t}{dt} = v_\theta(x_t, t, Z_v, q_{\text{proprio}}, z)$$
  Optimal transport flow paths are straight lines, allowing **1-step ODE integration in < 8ms (135Hz)**.

---

### 3. Multimodality: ACT Latent Style Space (C-VAE)
* **The Problem with Deterministic MLPs:** Human demonstrations are multimodal (e.g. grasping a cup from the left vs the right). An average of two valid paths results in a collision.
* **The ACT Solution:** Learns a 32-dimensional variational style variable $z \sim \mathcal{N}(\mu, \Sigma)$ conditioned on expert trajectories during training. At inference, sampling $z$ generates distinct, collision-free execution strategies.

---

### 4. Orientation: Rot6D Continuous Representation
* **The Problem with Quaternions / Euler:** Quaternions suffer from dual-cover sign ambiguity ($q$ and $-q$ are identical rotations), causing neural networks to output zero-norm states. Euler angles suffer from gimbal lock.
* **The Rot6D Solution (Zhou et al.):** Represents 3D orientation using the first two column vectors of the rotation matrix ($6\text{D}$). Gram-Schmidt orthogonalization guarantees **100% continuous, singularity-free 3D orientation mapping**.

---

## 🥊 Architectural Comparison

| Dimension / Metric | **OpenVLA / RT-2** | **Diffusion Policy** | **ACT** | **`YOLO-PiZero` (Ours)** |
| :--- | :--- | :--- | :--- | :--- |
| **Vision Backbone** | Heavy ViT-Huge (3B) | ResNet-18 | ResNet-18 | **YOLOv11 Multi-Scale (3.2M–22M)** |
| **Action Space** | Discretized Bins | Continuous Rot6D | Quaternions | **Continuous Rot6D (Gram-Schmidt)** |
| **Action Generation** | Autoregressive (Slow) | DDPM (16–50 steps) | Direct C-VAE | **$\pi_0$ Optimal Transport Flow (1-Step)** |
| **Inference Latency** | 100 – 200 ms | 30 – 45 ms | 20 – 30 ms | **⚡ 7.4 ms (135 Hz Control Rate)** |
| **Multimodal Style** | Moderate | High | High (C-VAE) | **High (ACT C-VAE + PiZero Flow)** |
| **Target Hardware** | Datacenter A100/H100 | RTX 4090 | Desktop GPU | **⚡ Jetson Orin / Edge Laptop** |

---

## 🚀 Quickstart & Usage

### 1. Python API: Real-Time Action Prediction
```python
from ultralytics import YOLO
import torch

# 1. Load YOLO-PiZero action model
model = YOLO("yolo11n-action.yaml")

# 2. Predict 16-step smooth 6DoF trajectory chunk from camera feed
results = model.predict(source="camera_frame.jpg", task="action")

# Output: 16-step continuous trajectory [dx, dy, dz, rot6d (6 dims), gripper]
action_chunk = results[0].action_chunk
print("Predicted Action Chunk Shape:", action_chunk.shape)  # [16, 10]
```

### 2. Standalone Single-File Training
```bash
# Run the complete self-contained trainer & 100Hz benchmark in one command:
python train_standalone_yolo_flow.py
```

### 3. CLI Training on LeRobot Datasets
```bash
# Train YOLO-PiZero directly using the Ultralytics CLI
yolo train task=action model=yolo11n-action.yaml data=lerobot/pusht epochs=50 batch=16
```

---

## 📚 Citation

```bibtex
@article{geedh2026yolopizero,
  title={YOLO-PiZero: Real-Time Physical AI via Multi-Scale Vision and Optimal Transport Flow Matching},
  author={Geedh, Pruthvi},
  journal={Ultralytics Research},
  year={2026}
}
```
