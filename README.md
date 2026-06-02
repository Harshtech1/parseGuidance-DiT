# Sparse Guidance for Token-Sparse Diffusion Models 🚀

An unofficial, production-grade PyTorch implementation of the CVPR 2025 paper: **Guiding Token-Sparse Diffusion Models**.

This repository provides the core architectural skeleton to train Diffusion Transformers (DiTs) with train-time token routing, and evaluate them using **Sparse Guidance (SG)**—a technique that replaces Classifier-Free Guidance (CFG) to achieve higher quality image generation at significantly lower FLOPs (up to 58% compute reduction).

## 📁 Repository Architecture

* `core/`: Contains the math for token dropping (`sparse_utils.py`) and the extrapolation logic (`guidance_wrapper.py`).
* `models/`: The custom `RoutedDiT` backbone featuring highly optimized routing-attention blocks.
* `data/`: Automated Hugging Face streaming datasets for rapid MVP testing.
* `scripts/`: Mathematical validation tools (FID and HPSv3).

## 🛠️ Installation

```bash
git clone [https://github.com/Harshtech1/SparseGuidance-DiT.git](https://github.com/Harshtech1/SparseGuidance-DiT.git)
cd SparseGuidance-DiT
pip install -r requirements.txt