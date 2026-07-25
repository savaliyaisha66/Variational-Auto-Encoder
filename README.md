# DDPM Image Generation from Scratch using PyTorch

A complete implementation of a **Denoising Diffusion Probabilistic Model (DDPM)** for image generation built entirely in **Python** using **PyTorch**. This project demonstrates the core principles behind diffusion models by implementing the forward diffusion process, reverse denoising process, and a custom U-Net architecture with attention mechanisms from scratch.

Unlike production Stable Diffusion models, this implementation focuses on understanding the underlying mathematics and architecture of diffusion models without relying on pretrained diffusion libraries.

---

## Project Overview

Diffusion models generate images by gradually adding Gaussian noise to training images and learning how to reverse this process.

This project implements the complete DDPM pipeline, including:

- Forward diffusion (noise addition)
- Reverse diffusion (image reconstruction)
- Custom U-Net denoising network
- Sinusoidal timestep embeddings
- Residual learning
- Self-Attention and Linear Attention
- Linear and Cosine noise schedules
- Training pipeline
- Image sampling
- Model checkpointing

The model is trained on the **Smithsonian Butterflies Dataset** and learns to generate realistic butterfly images by progressively removing noise.

---

## Features

- Built completely in **Python**
- Custom implementation using **PyTorch**
- DDPM forward diffusion process
- Reverse diffusion sampling
- U-Net architecture from scratch
- Residual Blocks
- Self Attention
- Linear Attention
- Group Normalization
- Weight Standardized Convolutions
- Sinusoidal Position Embeddings
- Configurable Linear and Cosine Noise Schedules
- Automatic Checkpoint Saving & Loading
- Batch Training
- Image Sampling during Training

---

## Tech Stack

| Category | Technologies |
|-----------|--------------|
| Language | Python |
| Deep Learning | PyTorch |
| Dataset | Hugging Face Datasets |
| Image Processing | torchvision, PIL |
| Mathematics | NumPy, SciPy |
| Visualization | Matplotlib |
| Training | Adam Optimizer |

---

## Model Architecture

```
Input Image
      │
      ▼
Forward Diffusion
(Add Gaussian Noise)
      │
      ▼
Noisy Image (xₜ)
      │
      ▼
Time Embedding
      │
      ▼
U-Net
 ├── Residual Blocks
 ├── Group Normalization
 ├── Linear Attention
 ├── Self Attention
 └── Skip Connections
      │
      ▼
Predicted Noise
      │
      ▼
Reverse Diffusion
(Remove Noise)
      │
      ▼
Generated Image
```

---

## Dataset

Training Dataset:

**Smithsonian Butterflies Dataset**

Loaded using:

- Hugging Face Datasets

Image preprocessing includes:

- Resize (64×64)
- Random Horizontal Flip
- Tensor Conversion
- Image Normalization

---

## Training Pipeline

The training process consists of:

1. Load butterfly images
2. Randomly sample a diffusion timestep
3. Add Gaussian noise using the forward diffusion equation
4. Predict the added noise using the U-Net
5. Compute L1 loss
6. Update model weights using Adam optimizer
7. Save checkpoints after every epoch
8. Generate sample images periodically

---

## Image Generation Pipeline

```
Random Gaussian Noise
          │
          ▼
Reverse Diffusion
1000 Timesteps
          │
          ▼
Predicted Noise
          │
          ▼
Iterative Denoising
          │
          ▼
Generated Butterfly Image
```

---

## Mathematical Components

Implemented diffusion equations include:

### Forward Diffusion

```
xₜ = √(ᾱₜ)x₀ + √(1-ᾱₜ)ε
```

where

- ε ~ N(0,I)
- x₀ = original image
- xₜ = noisy image

---

### Reverse Diffusion

The U-Net predicts the noise added to the image, allowing the reverse diffusion process to iteratively reconstruct a clean image from Gaussian noise.

---

## Project Structure

```
.
├── stable_diffusion.py
├── saved_model.pth
├── results/
│   ├── sample_*.png
│   └── grid_final.png
└── README.md
```

---

## How to Run

### Clone Repository

```bash
git clone https://github.com/yourusername/DDPM-Image-Generation.git

cd DDPM-Image-Generation
```

### Install Dependencies

```bash
pip install torch torchvision datasets matplotlib scipy pillow tqdm numpy
```

### Run

```bash
python stable_diffusion.py
```

---

## Results

The model successfully learns the reverse diffusion process and generates synthetic butterfly images from pure Gaussian noise.

Generated outputs are automatically saved inside:

```
results/
```

including:

- Sample images during training
- Final generated image grid

---

## Learning Outcomes

This project demonstrates practical implementation of:

- Diffusion Models (DDPM)
- Deep Learning with PyTorch
- U-Net Architecture
- Attention Mechanisms
- Residual Learning
- Time Embeddings
- Image Generation
- Neural Network Training
- Reverse Diffusion Sampling
- Computer Vision

---

## Future Improvements

Possible extensions include:

- Stable Diffusion (Latent Diffusion)
- CLIP Text Conditioning
- Class Conditional Generation
- DDIM Sampling
- Mixed Precision Training
- Multi-GPU Training
- EMA Weight Averaging
- Higher Resolution Image Generation
- Custom Dataset Support

---

## Acknowledgements

This project was developed as part of coursework on **Neural Networks** and was inspired by the original DDPM research paper and educational resources on diffusion models.

---

## License

This project is intended for educational and research purposes.
