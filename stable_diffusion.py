# Savaliya, Isha Ghanshyambhai
# 1002_216_305
# 2025_11_17
# Assignment_05_01
# ==============================================
# Stable Diffusion — Implementation 
# Source: StableDiffusion.ipynb
# Source blog post: https://dzdata.medium.com/intro-to-diffusion-model-part-1-29fe7724c043
# ----------------------------------------------
# Notes:
#  - This file is converted to .py file by Abhijit Challapalli under the guidance of Instructor Dr. Farhad Kamangar 
#  - for the purpose of class Assignment CSE 5368 Neural Networks - Fall 2025
# ==============================================

import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import norm
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.utils import make_grid
import datetime
import time
import requests
from PIL import Image
from tqdm import tqdm
import sys, os, subprocess, importlib

# Ensure 'datasets[vision]' is available even outside notebooks
def pip_install(spec: str, *, target: str | None = None, upgrade: bool = True,
                quiet: bool = False, prefer_binary: bool = True) -> None:
    cmd = [sys.executable, "-m", "pip", "install", spec]
    if upgrade: cmd.append("--upgrade")
    if target:  cmd += ["--target", target]
    if prefer_binary: cmd.append("--prefer-binary")
    if quiet:   cmd.append("-q")

    # Show pip output; raise on failure
    proc = subprocess.run(cmd)
    if proc.returncode != 0:
        raise RuntimeError(f"pip install failed for {spec} (exit {proc.returncode})")

try:
    import datasets
except ImportError:
    pip_install("datasets[vision]")
    import datasets



#Q : What are we trying to do in this plot?
'''
Answer: We are simulating the forward diffusion process where we progressively add noise to an initial data We're 
visually confirming that forward diffusion successfully converts structured initial data into pure Gaussian noise, 
which is the foundation that allows diffusion models to generate new samples by reversing this process.
'''
T = 100
x0 = np.array([10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 1, 2, 3, 4, 5, 6 ,7, 8, 9, 10, 11, 12, 13 ,14, 15, 16, 17, 18, 19, 20], dtype=float)
beta = np.linspace(0.01, 0.1, T)
alpha = 1 - beta
alpha_cumprod = np.cumprod(alpha)

#Q : Do you think the mean of the x_t in this case can ever be a zero vector? 
# if so when? Justify your answer.
'''
Answer:For finite T (like T=100): NO, the mean can NEVER be exactly zero.
As T → ∞ (infinite timesteps): YES, the mean approaches zero.
x0 = [10, 20, 30, ..., 20]
mean(x0) = 25.33  ≠ 0 and also
For T=100:
alpha_cumprod[100] ≈ 0.00269  (very small but > 0!)'''
x_t = x0

#Q : What happens if the Beta value is too small (almost equal to zero but not zero) 
# and if it's too large (still < 1), Justify your answer.
'''
Answer: If Beta is too small (close to 0 but not 0):When beta is almost zero, we add only tiny amounts of noise at each step.
        After 100 steps, the image still retains 99% of its original information. If we does so then The image never becomes pure noise, even after many steps. 
        Since diffusion models assume the final state is pure Gaussian noise, this breaks the entire framework. The model can't learn to generate from pure noise if it was never trained on pure noise.
If Beta is too large (close to 1 but < 1):When beta is close to one, we add a huge amount of noise at each step.
        After 100 steps, the image retains almost no information from the original. If we does so then The image becomes pure noise very quickly, often in just a few steps.
        While this might seem good for diffusion, it actually makes training unstable. The model has to learn to denoise from extremely noisy images, which is very challenging and can lead to poor results.'''
for t in range(T):
    noise = np.random.normal(0, np.sqrt(beta[t]), size=x_t.shape)
    x_t = np.sqrt(alpha[t]) * x_t + noise

x_T = x_t

#Q : How does changing alpha value here impacts the x_t?
'''With alpha=0.7, the bars are semi-transparent, allowing you to see the red Gaussian curve through the histogram. This makes it easy to compare how well x_T matches the target distribution.
If alpha=1.0 (solid), the bars would hide the curve wherever they overlap, making comparison difficult.'''
plt.hist(x_T, bins=10, density=True, alpha=0.7, label="x_T Distribution")
x = np.linspace(-3, 3, 100)
plt.plot(x, 1 / np.sqrt(2 * np.pi) * np.exp(-x**2 / 2), label="Standard Gaussian")
plt.title("Distribution of x_T (Final Noisy Data)")
plt.xlabel("Value")
plt.ylabel("Density")
plt.legend()
#plt.show() # You can uncomment this line to view the plot




def plot_probability_mass(mu=0.3):
    sigma = 0.05  # Standard deviation
    delta = 1 / 255  # Half bin width

    x_below = np.floor(mu * 255) / 255  # Nearest discrete value below
    x_above = np.ceil(mu * 255) / 255   # Nearest discrete value above

    x = np.linspace(mu - 3*sigma, mu + 3*sigma, 1000)
    pdf = norm.pdf(x, mu, sigma)

    x_range_below = np.linspace(x_below - delta, x_below + delta, 100)
    x_range_above = np.linspace(x_above - delta, x_above + delta, 100)

    pdf_below = norm.pdf(x_below, mu, sigma)
    pdf_above = norm.pdf(x_above, mu, sigma)

    p_mass_below = (norm.cdf(x_below + delta, mu, sigma) - norm.cdf(x_below - delta, mu, sigma)) * (2 / 255)
    p_mass_above = (norm.cdf(x_above + delta, mu, sigma) - norm.cdf(x_above - delta, mu, sigma)) * (2 / 255)

    plt.figure(figsize=(8, 5))
    plt.plot(x, pdf, label="Gaussian PDF (μ={}, σ=0.05)".format(mu))
    plt.axvline(x_below, color='r', linestyle='--', label=f"x={x_below:.3f} (PDF={pdf_below:.3f})")
    plt.axvline(x_above, color='b', linestyle='--', label=f"x={x_above:.3f} (PDF={pdf_above:.3f})")

    plt.fill_between(x_range_below, norm.pdf(x_range_below, mu, sigma), color='red', alpha=0.5,
                     label=f"P({x_below:.3f}±1/255) * (2/255)={p_mass_below:.7f}")
    plt.fill_between(x_range_above, norm.pdf(x_range_above, mu, sigma), color='blue', alpha=0.5,
                     label=f"P({x_above:.3f}±1/255) * (2/255)={p_mass_above:.7f}")

    plt.title("Interactive Probability Mass Calculation")
    plt.xlabel("x values")
    plt.ylabel("Density")
    plt.legend()
    plt.show() # You can uncomment this line to view the plot

    print(f"Selected μ: {mu:.3f}")
    print(f"Nearest Discrete Values: {x_below:.3f}, {x_above:.3f}")
    print(f"Scaled Probability Mass for x={x_below:.3f}: {p_mass_below:.7f}")
    print(f"Scaled Probability Mass for x={x_above:.3f}: {p_mass_above:.7f}")

# mu_slider = widgets.FloatSlider(min=0.0, max=1.0, step=0.01, value=0.3, description="μ (Mean)")
# widgets.interactive(plot_probability_mass, mu=mu_slider)


#Q : What's shown in this plot? 
'''Answer: The plot visualizes how the SiLU activation function transforms input values.'''
# What is silu?
'''Answer: SiLU (Sigmoid Linear Unit), also known as the Swish activation function, is defined as:
It's an activation function used in neural networks to introduce non-linearity.'''
#  Why does it do?
'''
Add non-linearity: Neural networks need non-linear functions to learn complex patterns. Without them, stacking layers
would be equivalent to one linear layer.Smooth gradients: SiLU is smooth everywhere, leading to better gradient flow during training.
Self-gating: The sigmoid component acts as a "gate" that controls how much of the input passes through, making the 
network more expressive.'''
x_values = torch.tensor([-2.0, -0.5, 0.5, 3.0])

x_silu_values = torch.nn.functional.silu(x_values)

x_values_np = x_values.numpy()
x_silu_values_np = x_silu_values.numpy()

# Plot original values and transformed values
plt.figure(figsize=(6, 4))
plt.scatter(range(len(x_values_np)), x_values_np, color='red', label="Original Values", marker='o')
plt.scatter(range(len(x_silu_values_np)), x_silu_values_np, color='blue', label="SiLU Transformed", marker='s')

for i in range(len(x_values_np)):
    plt.plot([i, i], [x_values_np[i], x_silu_values_np[i]], 'k--', alpha=0.5)

plt.axhline(0, color='black', linestyle='--', alpha=0.5)
plt.xlabel("Pixel Index")
plt.ylabel("Value")
plt.title("Original vs. SiLU Transformed Values")
plt.legend()
#plt.show() # You can uncomment this line to view the plot



def space_to_depth(x, size=2):
    """
    Downsacle method that use the depth dimension to
    downscale the spatial dimensions
    Args:
        x (torch.Tensor): a tensor to downscale
        size (float): the scaling factor

    Returns:
        (torch.Tensor): new spatial downscale tensor
    """
    b, c, h, w = x.shape
    out_h = h // size
    out_w = w // size
    out_c = c * (size * size)
    x = x.reshape((-1, c, out_h, size, out_w, size)) 
    #Q : When this 'reshape' is applied, what is the input shape and the exact output shape?
    '''Input: x = (2, 64, 64, 64)
       Output: x = (2, 64, 32, 2, 32, 2)
    it is by splitting the 64×64 spatial dimensions into a 32*32 grid of 2*2 blocks.'''
    x = x.permute((0, 1, 3, 5, 2, 4))
    #Q : When this 'permute' is applied, what is the input shape and the exact output shape?
    '''The permute transforms (2, 64, 32, 2, 32, 2) into (2, 64, 2, 2, 32, 32) by rearranging dimensions so the 2*2 block structure is grouped together, 
    ready to be merged into channels.'''
    x = x.reshape((-1, out_c, out_h, out_w))
    return x


class SpaceToDepth(nn.Module):
  def __init__(self, size):
    super().__init__()
    self.size = size

  def forward(self, x):
    return space_to_depth(x, self.size)

# Q : Why do we apply residual connection ?
# How does it help during the training?
'''Residual Network simply ADD the original input back to the transformed output element-wise, preserving the same shape throughout,which is allowing gradients to flow directly through shortcuts, which prevents vanishing gradients, 
enables training of very deep networks, and makes optimization easier by learning small corrections rather than full transformations.'''
class Residual(nn.Module):
  """
  Apply residual connection using an input function
  Args:
    func (function): a function to apply over the input
  """
  def __init__(self, func):
    super().__init__()
    self.func = func

  def forward(self, x, *args, **kwargs):
    return x + self.func(x, *args, **kwargs)

# Q : What does this function do
'''It takes an input like (2, 64, 64, 64) and outputs (2, 64, 128, 128) - the image becomes 2× larger in height and width.
Used in the decoder part of the U-Net to gradually increase the resolution back from small feature maps to full-size images.''' 

# Given a tensor of shape (B,C,H,W) (2,64,64,64) and apply upsample and give shapes after each step? (Even though it's not called here)
def upsample(in_channels, out_channels=None):
  out_channels = in_channels if out_channels is None else out_channels
  # Q : What does nearest do here?
  #Ans:'nearest' duplicates each pixel into a 2×2 block to double the image size - simple and fast but creates a blocky appearance until the subsequent convolution smooths it.
  seq = nn.Sequential(
      nn.Upsample(scale_factor=2, mode='nearest'),
      nn.Conv2d(in_channels, out_channels, 3, padding=1)
  )
  '''nn.Upsample(scale_factor=2, mode='nearest'),
  Input:  (2, 64, 64, 64)
         Output: (2, 64, 128, 128)

         Changes:
         - Batch:    2 → 2     (same)
         - Channels: 64 → 64   (same)
         - Height:   64 → 128  (doubled!)
         - Width:    64 → 128  (doubled!)
      
      nn.Conv2d(in_channels, out_channels, 3, padding=1)
      Input:  (2, 64, 128, 128)
         Output: (2, 64, 128, 128)

          Changes:
         - Batch:    2 → 2     (same)
         - Channels: 64 → 64   (same, since out_channels defaults to in_channels)
         - Height:   128 → 128 (same, padding=1 preserves spatial size)
         - Width:    128 → 128 (same, padding=1 preserves spatial size)'''
  return seq

# Given a tensor of shape (B,C,H,W) (2,64,64,64) and apply upsample and give shapes after each step? (Even though it's not called here)
def downsample(in_channels, out_channels=None):
  #Input:(2, 64, 64, 64)
  out_channels = in_channels if out_channels is None else out_channels
  seq = nn.Sequential(
      SpaceToDepth(2),
      #Step 1 (SpaceToDepth):  (2, 256, 32, 32)  ← Space → Depth
      nn.Conv2d(4 * in_channels, out_channels, 1)
      #Step 2 (Conv2d 1×1):    (2, 64, 32, 32)   ← Compress channels
  )
  #Final Output:      (2, 64, 32, 32)
  return seq
 

#Q : What is the role of Sinusidial Position Embedding, what is it embedding? Explain.
'''A: Sinusoidal Position Embedding converts the TIMESTEP number into a rich vector representation.
   
   What it embeds: The TIMESTEP (t) - not spatial position in the image!
   - Input: t = 500 (single number indicating "how noisy is this image?")
   - Output: [0.54, -0.84, 0.12, 0.99, -0.42, ...] (64-dimensional vector)
   
   Why needed: The diffusion model must know which timestep it's processing to determine
   how much noise to remove. A single number (like t=500) doesn't provide enough 
   information for the network to learn effectively.
   
   How it works: Uses sine and cosine functions at different frequencies to create unique
   embeddings for each timestep (similar to positional encoding in Transformers):
   - embedding[0] = sin(t/10000^(0/64))
   - embedding[1] = cos(t/10000^(0/64))
   - embedding[2] = sin(t/10000^(2/64))
   - embedding[3] = cos(t/10000^(2/64))
   ... and so on
   
   Usage: This time embedding is injected into ResnetBlocks throughout the U-Net via
   scale and shift parameters, allowing the network to adapt its denoising behavior
   based on the current noise level. At t=1, it learns to remove tiny noise and refine details; at t=1000, it learns to find rough shapes in pure noise.
   '''

class SinusodialPositionEmbedding(nn.Module):
  def __init__(self, embedding_dim):
    super().__init__()
    self.embedding_dim = embedding_dim

  def forward(self, time_steps):
    #Q : What is the shape of positions before and after the unsqueeze?
    '''Before unsqueeze the shape is (batch_size,) like (4,), 
    and after unsqueeze it becomes (batch_size, 1) like (4, 1) - a column vector that enables broadcasting.'''
    positions = torch.unsqueeze(time_steps, 1)
    half_dim = self.embedding_dim // 2
    embeddings = torch.zeros((time_steps.shape[0], self.embedding_dim), device=time_steps.device)
    denominators = 10_000 ** (2 * torch.arange(self.embedding_dim // 2, device=time_steps.device) / self.embedding_dim)
    #What does embeddings[:, 0::2] and embeddings[:, 1::2] do here?
    '''sine and cosine values:
       
       embeddings[:, 0::2] - Selects EVEN indices (0, 2, 4, 6, 8, ..., 62)
       - Syntax: start at 0, take every 2nd element
       - Filled with: sine values
       
       embeddings[:, 1::2] - Selects ODD indices (1, 3, 5, 7, 9, ..., 63)
       - Syntax: start at 1, take every 2nd element  
       - Filled with: cosine values
       
       Result: Interleaved sin/cos pattern
       [sin(t/d₀), cos(t/d₀), sin(t/d₁), cos(t/d₁), sin(t/d₂), cos(t/d₂), ...]
       
       Why interleave: Creates a rich representation where each frequency has both
       sine and cosine components, allowing the network to capture both phase and
       amplitude information. This makes each timestep's embedding unique and easily
       distinguishable by the neural network.'''
    embeddings[:, 0::2] = torch.sin(positions/denominators)
    embeddings[:, 1::2] = torch.cos(positions/denominators)
    return embeddings


class WeightStandardizedConv2d(nn.Conv2d):
  """
  https://arxiv.org/abs/1903.10520
  weight standardization purportedly works synergistically with group normalization
  """

  def forward(self, x):
    eps = 1e-5 if x.dtype == torch.float32 else 1e-3

    weight = self.weight
    mean = weight.mean(dim=[1,2,3], keepdim=True)
    variance = weight.var(dim=[1,2,3], keepdim=True, correction=0)
    normalized_weight = (weight - mean) / torch.sqrt(variance)

    return F.conv2d(
        x,
        normalized_weight,
        self.bias,
        self.stride,
        self.padding,
        self.dilation,
        self.groups
    )

class PreGroupNorm(nn.Module):
  def __init__(self, dim , func, groups=1):
    super().__init__()
    self.func = func
    self.group_norm = nn.GroupNorm(groups, dim)

  def forward(self, x):
    x = self.group_norm(x)
    x = self.func(x)
    return x

class Block(nn.Module):
  def __init__(self, in_channels, out_channels, groups=8):
    super().__init__()
    self.proj = WeightStandardizedConv2d(in_channels, out_channels, 3, padding=1)
    self.norm = nn.GroupNorm(groups, out_channels)
    self.act = nn.SiLU()

  def forward(self, x, scale_shift=None):
    x = self.proj(x)
    x = self.norm(x)

    if scale_shift is not None:
      scale, shift = scale_shift
      x = x * (scale + 1) + shift

    x = self.act(x)
    return x

class ResnetBlock(nn.Module):
  def __init__(self, in_channels, out_channels, time_emb_dim=None, groups=8):
    super().__init__()
    if time_emb_dim is not None:
      self.mlp = nn.Sequential(
          nn.SiLU(),
          nn.Linear(time_emb_dim, 2 * out_channels)
      )
    else:
      self.mlp = None

    self.block1 = Block(in_channels, out_channels, groups)
    self.block2 = Block(out_channels, out_channels, groups)
    if in_channels == out_channels:
      self.res_conv = nn.Identity()
    else:
      self.res_conv = nn.Conv2d(in_channels, out_channels, 1)

  def forward(self, x, time_emb=None):
    scale_shift = None
    if self.mlp is not None and time_emb is not None:
      time_emb = self.mlp(time_emb)
      time_emb = time_emb.view(*time_emb.shape, 1, 1)
      scale_shift = time_emb.chunk(2, dim=1)

    h = self.block1(x, scale_shift=scale_shift)
    h = self.block2(h)
    return h + self.res_conv(x)


class Attention(nn.Module):
  def __init__(self, in_channels, num_heads=4, dim_head=32):
    super().__init__()
    self.num_heads = num_heads
    self.dim_head = dim_head
    self.scale_factor = 1 / (dim_head) ** 0.5
    self.hidden_dim = num_heads * dim_head
    self.input_to_qkv = nn.Conv2d(in_channels, 3 * self.hidden_dim, 1, bias=False)
    self.to_output = nn.Conv2d(self.hidden_dim, in_channels, 1)

  #Q : Why do we need attention? is it applied to each image independently in the batch? Explain
  '''Attention allows the model to focus on different parts of the input image when generating each part of the output, 
  capturing long-range dependencies and contextual relationships.and yes, it's applied independently to each image in the batch with no cross-image information sharing.
  Attention is applied independently per image because each image is a separate sample with its own internal structure that needs to be understood - mixing pixels from
  different unrelated images would be meaningless and prevent the network from learning useful patterns.'''

  def forward(self, x):
    b, c, h, w = x.shape
    #Q : What is happening in the steps below, how is the input image shapes change and why? Explain.
    '''The input (2,64,32,32) is projected to (2,384,32,32) for Q/K/V, split into 3 parts of (2,128,32,32), then reshaped to (2,4,32,1024) to organize as 4 attention heads 
    with 32 dimensions each operating on 1024 flattened spatial positions, with queries scaled for numerical stability.'''
    qkv = self.input_to_qkv(x)
    q, k, v = map(lambda t: t.view(b, self.num_heads, self.dim_head, h * w), qkv.chunk(3, dim=1))
    q = q * self.scale_factor

    #Q : Explain the couple of steps below and what operation is done between q,k and why??
    '''The dot product between Q and K measures content-based similarity between all pairs of positions - high scores indicate positions 
    with similar features that should attend to each other, which is why attention is called "content-based" rather than position-based like convolution.'''
    sim = torch.einsum("b h c i, b h c j -> b h i j", q, k)
    sim = sim - sim.amax(dim=-1, keepdim=True).detach()
    attention = sim.softmax(dim=-1)

    #Q : Explain the couple of steps below and what operation is done with v and why??
    '''The operation multiplies attention weights with values to create a weighted sum where each position aggregates 
    information from all other positions (with high-attention positions contributing more), then reshapes back to image format and projects to original dimensions, effectively allowing each pixel to gather relevant features from across the entire image based on learned content similarities.'''
    output = torch.einsum("b h i j, b h c j -> b h i c", attention, v)
    output = output.permute(0, 1, 3, 2).reshape((b, self.hidden_dim, h, w))
    return self.to_output(output)


class LinearAttention(nn.Module):
  def __init__(self, in_channels, num_heads=4, dim_head=32):
    super().__init__()
    self.num_heads = num_heads
    self.dim_head = dim_head
    self.scale_factor = 1 / (dim_head) ** 0.5
    self.hidden_dim = num_heads * dim_head
    self.input_to_qkv = nn.Conv2d(in_channels, 3 * self.hidden_dim, 1, bias=False)
    self.to_output = nn.Sequential(
        nn.Conv2d(self.hidden_dim, in_channels, 1),
        nn.GroupNorm(1, in_channels)
    )

  def forward(self, x):
    b, c, h, w = x.shape
    qkv = self.input_to_qkv(x)
    q, k, v = map(lambda t: t.view(b, self.num_heads, self.dim_head, h * w), qkv.chunk(3, dim=1))

    q = q.softmax(dim=-2)
    k = k.softmax(dim=-1)

    q = q * self.scale_factor
    context = torch.einsum("b h d n, b h e n -> b h d e", k, v)
    output = torch.einsum("b h d e, b h d n -> b h e n", context, q)
    output = output.view((b, self.hidden_dim, h, w))
    return self.to_output(output)


#Q : Why do we need Unet in diffusion? What is the role of it? Justify your answer
'''U-Net is essential for diffusion because its encoder-decoder architecture with skip connections enables the model to simultaneously 
understand global structure (what object to generate), capture multi-scale features (from coarse shapes to fine textures), and make precise pixel-level noise predictions (needed for high-quality image generation), which no other architecture can achieve as effectively.'''
class DiffusionUnet(nn.Module):
  def __init__(self, dim, init_dim=None, output_dim=None, dim_mults=(1, 2, 4, 8), channels=3, resnet_block_groups=4):
    super().__init__()

    self.channels = channels
    #Q : What is the value in init_dim
    '''init_dim = 64 because dim is passed as 64 and init_dim is None, so it defaults to dim.'''
    init_dim = init_dim if init_dim is not None else dim
    self.init_conv = nn.Conv2d(self.channels, init_dim, 1)
    #Q : Can you print the values of the dims?
    '''printed dims = [64, 64, 128, 256, 512]'''
    dims = [init_dim] + [m * dim for m in dim_mults]
    #Q : Can you give us the output of the below line? Justify your answer.

    input_output_dims = list(zip(dims[:-1], dims[1:]))
    '''input_output_dims = [(64, 64), (64, 128), (128, 256), (256, 512)]'''

    time_dim = 4 * dim  # time embedding

    self.time_mlp = nn.Sequential(
        SinusodialPositionEmbedding(dim),
        nn.Linear(dim, time_dim),
        nn.GELU(),
        nn.Linear(time_dim, time_dim)
    )

    # --- down layers ---
    self.down_layers = nn.ModuleList([])
    for ii, (dim_in, dim_out) in enumerate(input_output_dims, 1):
        is_last = ii == len(input_output_dims)
        self.down_layers.append(nn.ModuleList([
            ResnetBlock(dim_in, dim_in, time_emb_dim=time_dim, groups=resnet_block_groups),
            ResnetBlock(dim_in, dim_in, time_emb_dim=time_dim, groups=resnet_block_groups),
            Residual(PreGroupNorm(dim_in, LinearAttention(dim_in))),
            downsample(dim_in, dim_out) if not is_last else nn.Conv2d(dim_in, dim_out, 3, padding=1),
        ]))

    # --- middle/bottleneck layers ---
    mid_dim = dims[-1]
    self.mid_block1    = ResnetBlock(mid_dim, mid_dim, time_emb_dim=time_dim, groups=resnet_block_groups)
    self.mid_attention = Residual(PreGroupNorm(mid_dim, Attention(mid_dim)))
    self.mid_block2    = ResnetBlock(mid_dim, mid_dim, time_emb_dim=time_dim, groups=resnet_block_groups)

    # --- up layers ---
    self.up_layers = nn.ModuleList([])
    for ii, (dim_in, dim_out) in enumerate(reversed(input_output_dims), 1):
        is_last = ii == len(input_output_dims)
        self.up_layers.append(nn.ModuleList([
            ResnetBlock(dim_out + dim_in, dim_out, time_emb_dim=time_dim, groups=resnet_block_groups),
            ResnetBlock(dim_out + dim_in, dim_out, time_emb_dim=time_dim, groups=resnet_block_groups),
            Residual(PreGroupNorm(dim_out, LinearAttention(dim_out))),
            upsample(dim_out, dim_in) if not is_last else nn.Conv2d(dim_out, dim_in, 3, padding=1),
        ]))


        self.output_dim = output_dim if output_dim is not None else channels
        self.final_res_block = ResnetBlock(2 * dim, dim, time_emb_dim=time_dim, groups=resnet_block_groups)
        self.final_conv = nn.Conv2d(dim, self.output_dim, 1)

  def forward(self, x, time):
    #Q : Consider the dataset we trained butterfiles dataset, and determine the shapes
    '''If input x has shape (2, 3, 64, 64) and init_dim=64, then after init_conv the shape becomes (2, 64, 64, 64).
    (batch=32, channels=64, height=64, width=64)'''
    x = self.init_conv(x) #Q : Shape of x before and after convolution
    '''Before: (32, 3, 64, 64) → After: (32, 64, 64, 64) - channels expanded from 3 (RGB) to 64 feature channels.'''
    init_result = x.clone()
    t = self.time_mlp(time) #Q : What is the shape of t?
    '''If time has shape (32,), then after time_mlp t becomes (32, 256) - each of the 32 samples gets a 256-dim time embedding.'''
    h = []

    #Down Layers
    for block1, block2, attention, downsample_block in self.down_layers:
      x = block1(x, t) #Q : What is the shape of block1 ? = (2, 128, 32, 32)
      h.append(x) 

      x = block2(x, t) #Q : What is the shape of block2 ? => (2, 64, 64, 64)
      x = attention(x) #Q : Shape of X after attention ? => (2, 64, 64, 64)

      h.append(x)

      x = downsample_block(x) #Q : What is the shape of x = (2, 64, 32, 32)
      
    # Bottleneck layers
    x = self.mid_block1(x, t) #Q : What is the shape of x = (2, 512, 8, 8)
    x = self.mid_attention(x)
    x = self.mid_block2(x ,t) #Q : What is the shape of x = (2, 512, 8, 8)

    #Up layers
    for block1, block2, attention, upsample_block in self.up_layers:
      x = torch.cat((x , h.pop()), dim=1) #Q : What is the shape of x = (2, 1024, 8, 8)
      x = block1(x, t) #Q : What is the shape of x = (2, 256, 8, 8)

      x = torch.cat((x, h.pop()), dim=1)
      x = block2(x, t) #Q : What is the shape of x = (2, 768, 8, 8)

      x = attention(x)

      x = upsample_block(x) #Q : What is the shape of x = (2, 256, 8, 8)

    x = torch.cat((x, init_result), dim=1)
    x = self.final_res_block(x, t)
    x = self.final_conv(x) #Q : What is the shape of x = (2, 256, 16, 16)
    return x


#Q : What does linspace do here?
'''Linspace creates a list of numbers that are evenly spaced between a starting value and an ending value.linspace creates evenly spaced values between beta_start and beta_end.We want to add noise gradually, not all at once. Early timesteps get tiny amounts of noise, later timesteps get 
larger amounts. Linspace automatically calculates these evenly-spaced amounts for us.'''
def linear_schedule(num_timesteps):
  beta_start = 1e-4
  beta_end = 0.02
  betas = torch.linspace(beta_start, beta_end, num_timesteps)
  #Q : Why do we concatenate tensor([0]) here? Justify your answer.
  '''We concatenate [0] so that betas[0] = 0 correctly represents timestep 0 (the clean image with zero noise), making array indices align with timestep numbers and preserving the diffusion model's mathematical correctness.'''
  betas = torch.cat((torch.tensor([0]), betas))
  return betas

#Q : What is s in this function, what does it do?
'''s=0.008 is a small offset that prevents the cosine schedule from producing extreme values (too close to 0 or 1) at the boundaries, ensuring numerical stability during training and generation.'''
def cosine_schedule(num_timesteps, s=0.008):
  def f(t):
    return torch.cos((t / num_timesteps + s) / (1 + s) * 0.5 * torch.pi) ** 2
  x = torch.linspace(0, num_timesteps, num_timesteps + 1)
  #Why do they divide the 1D tensor with it's first element? 
  '''Dividing by f(0) normalizes the schedule so that alphas_cumprod[0] = 1, ensuring timestep 0 correctly represents the clean image with zero noise, which is a fundamental requirement of the diffusion model's mathematical framework.'''
  # Justify your answer?
  '''Justification:

      Mathematical requirement: Diffusion theory requires ᾱ₀ = 1 (no noise at start)
      Cosine function doesn't naturally give 1: Due to the offset s, f(0) ≠ 1
      Normalization fixes it: Dividing by f(0) forces the first value to be exactly 1
      All other values scale proportionally: Maintains the smooth cosine schedule shape

'''
  alphas_cumprod = f(x) / f(torch.tensor([0]))
  betas = 1 - alphas_cumprod[1:] / alphas_cumprod[:-1]
  #Q : What does clip do?
  '''Clip constrains all values in the tensor to be within a specified range [min, max].
  Original betas: [-0.0001, 0.00005, 0.5, 0.999, 1.2]
                    ↓ clip to [0.0001, 0.999]
  Clipped betas:  [0.0001, 0.0001, 0.5, 0.999, 0.999]
                  ↑           ↑              ↑
              Too small   Unchanged    Too large
              Set to min   (in range)  Set to max'''
  betas = torch.clip(betas, 0.0001, 0.999)
  return betas


url = 'https://images.pexels.com/photos/1557208/pexels-photo-1557208.jpeg?auto=compress&cs=tinysrgb&w=1260&h=750&dpr=2'
image_raw_data = requests.get(url, stream=True).raw
image = Image.open(image_raw_data)


from torchvision.transforms import RandomHorizontalFlip, Compose, ToTensor, CenterCrop, Resize, Normalize
#Preprocessing
image_size = 64
transform = Compose([
  Resize((image_size, image_size)),
  # CenterCrop(image_size),
  RandomHorizontalFlip(),
  ToTensor(),
  Normalize(mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5))
])

# Q: What is the shape of x0, before applying this transform?
'''PIL Images don't have a .shape attribute like tensors do. The transform converts it from PIL format to tensor format with proper shape (3, 64, 64).''' 
# and what does unsqueeze do, what is the shape after it?
'''image is a PIL Image object, NOT a tensor yet.

Properties of PIL Image:
1. No .shape attribute:

PIL Images don't have a .shape like tensors/numpy arrays
They have .size which returns (width, height)

So before transform:

Format: PIL Image (RGB)
Size: (1260, 750) (width, height)
Channels: 3 (RGB)
No tensor shape yet!'''
x0 = transform(image).unsqueeze(0)


from torchvision.transforms import ToPILImage

reverse_transform_pil = Compose([
  Normalize(mean=(-1, -1, -1), std=(2, 2, 2)),
  ToPILImage()
])

reverse_transform_tensor = Compose([
  Normalize(mean=(-1, -1, -1), std=(2, 2, 2)),
])

#Q : In this function what is the role of gather? 
'''gather() extracts the schedule parameter values (like √ᾱₜ) corresponding to each image's specific timestep from the
 pre-computed tensor containing all 1001 timestep values, allowing different images in the batch to be processed at different noise levels.'''

def sample_by_t(tensor_to_sample, timesteps, x_shape):
  batch_size = timesteps.shape[0]
  sampled_tensor = tensor_to_sample.gather(-1, timesteps.cpu())
  #Q : What is the shape of the sampled_tensor before and afer reshape
  '''Before reshape the shape is (batch_size,) like (32,) containing one schedule value per image, and after reshape 
  it becomes (batch_size, 1, 1, 1) like (32, 1, 1, 1) to enable broadcasting when multiplying with image tensors of shape (32, 3, 64, 64).'''
  sampled_tensor = torch.reshape(sampled_tensor, (batch_size,) + (1,) * (len(x_shape) - 1))
  return sampled_tensor.to(timesteps.device)

#Q : What is this function implementing? Justify your answer.
'''A: This function implements the FORWARD DIFFUSION PROCESS q(x_t|x_0) - adding noise
   to clean images using the closed-form formula.
   
   Formula: x_t = √(ᾱ_t)·x_0 + √(1-ᾱ_t)·ε where ε ~ N(0,I)
   
   What it does:
   - Takes clean image x_0 and timestep t
   - Adds Gaussian noise to create noisy image x_t
   - Uses pre-computed schedule parameters (√ᾱ_t and √(1-ᾱ_t))
   - Returns the noisy image x_t
   
   Justification - Why this implementation:
   
   1. Closed-form solution: Instead of iterating through all timesteps (x_0→x_1→...→x_t),
      directly jumps from x_0 to x_t in ONE step using the reparameterization trick.
      This is 100-1000× faster than the iterative approach.
   
   2. Critical for training: Creates training pairs (x_t, ε) where the model learns to
      predict the noise ε from the noisy image x_t. Called millions of times during
      training with random timesteps.
   
   3. Batched operation: Handles batches where each image can be at a different timestep:
      - Image 0: Add noise for t=500
      - Image 1: Add noise for t=237
      - Image 2: Add noise for t=891
      This allows efficient parallel processing on GPU.
   
   4. Optional noise parameter: Allows providing specific noise when needed (for loss
      computation where same noise must be used to create x_t and compare with prediction)
      or generates random noise by default.
   
   Example:
   x_0 = clean butterfly (32,3,64,64)
   t = 500
   x_t = sample_q(x_0, t) → noisy butterfly with 50% noise level '''
def sample_q(x0, t, noise=None):
  #Q : Why do we need this condition?
  '''The condition if noise is None makes noise an optional parameter that generates random noise by default for 
  convenience, while still allowing users to provide specific noise when needed (critically important for training where the same noise must be used both to create x_t and to compute the loss against the model's prediction).'''
  if noise is None:
    noise = torch.randn_like(x0)

  sqrt_alphas_bar_t_sampled = sample_by_t(sqrt_alphas_bar_t, t, x0.shape)
  sqrt_1_minus_alphas_bar_t_sampled = sample_by_t(sqrt_1_minus_alphas_bar_t, t, x0.shape)
  x_t = sqrt_alphas_bar_t_sampled * x0 + sqrt_1_minus_alphas_bar_t_sampled * noise
  return x_t

#Q :Why do we need squeeze here? What is the shape of the x_noisy image before and after?
'''We need squeeze() to remove the batch dimension from (1, 3, 64, 64) to (3, 64, 64) because ToPILImage() (inside reverse_transform_pil) 
only accepts single-image format (C, H, W) and will throw an error if given a 4D batched tensor.Retry'''
def get_noisy_image(x0, t, transform=reverse_transform_pil):
  x_noisy = sample_q(x0, t)
  noise_image = transform(x_noisy.squeeze())
  return noise_image


def show_noisy_images(noisy_images):
  num_of_image_sets = len(noisy_images)
  num_of_images_in_set = len(noisy_images[0])
  image_size = noisy_images[0][0].size[0]

  full_image = Image.new('RGB', (image_size * num_of_images_in_set + (num_of_images_in_set - 1), image_size * num_of_image_sets + (num_of_image_sets - 1)))
  for set_index, image_set in enumerate(noisy_images):
    for image_index, image in enumerate(image_set):
      full_image.paste(image, (image_index * image_size + image_index, set_index * image_size + set_index))

  plt.imshow(full_image)
  plt.axis('off')
  return full_image



#Q : What are we calculating in the next few lines? Justify your answer.
''' A: Pre-computing ALL mathematical constants needed for diffusion (forward & reverse):
   
   1. betas_t = [β₀, β₁, ..., β₁₀₀₀]
      - Noise schedule: how much noise to add at each step
   2. alphas_t = 1 - β_t
      - Signal retention per step
   
   3. alphas_bar_t = α₁ × α₂ × ... × α_t (cumulative product)
      - Total signal remaining after t steps
      - KEY for forward diffusion: allows jumping directly to timestep t#    
   4. alphas_bar_t_minus_1 = [0, ᾱ₀, ᾱ₁, ..., ᾱ₉₉₉]
      - Previous timestep's cumulative alpha (shifted by one)
      - Needed for reverse diffusion (t → t-1)
   
  5. Square root terms:
      - sqrt_alphas_bar_t = √(ᾱ_t)
       Used in forward: x_t = √(ᾱ_t)·x₀ + √(1-ᾱ_t)·ε
     - sqrt_1_minus_alphas_bar_t = √(1-ᾱ_t)
       Used in forward: x_t = √(ᾱ_t)·x₀ + √(1-ᾱ_t)·ε
     - one_over_sqrt_alphas_t = 1/√(α_t)
       Used in reverse: mean calculation
     - sqrt_alphas_t = √(α_t)
       Used in reverse: mean calculation with clipping
     - sqrt_alphas_bar_t_minus_1 = √(ᾱ_{t-1})
       Used in reverse: mean calculation with clipping
  
   Justification:
   - Efficiency: Computed ONCE at startup, used MILLIONS of times during training
   - Speed: Lookup (O(1)) vs recompute (O(t) for cumulative products) = 100-1000× faster
   - Memory: Only ~10KB for all parameters (negligible vs model weights)
   - Stability: Consistent precision, no rounding errors from repeated computation 
'''
num_timesteps = 1000
betas_t = linear_schedule(num_timesteps)
alphas_t = 1. - betas_t
alphas_bar_t = torch.cumprod(alphas_t, dim=0)
alphas_bar_t_minus_1 = torch.cat((torch.tensor([0]), alphas_bar_t[:-1]))
one_over_sqrt_alphas_t = 1. / torch.sqrt(alphas_t)
sqrt_alphas_t = torch.sqrt(alphas_t)
sqrt_alphas_bar_t = torch.sqrt(alphas_bar_t)
sqrt_alphas_bar_t_minus_1 = torch.sqrt(alphas_bar_t_minus_1)
sqrt_1_minus_alphas_bar_t = torch.sqrt(1. - alphas_bar_t)

#Q : What is this formula implementing? Does it mean the variance is fixed here and why?
'''A: Posterior variance formula for reverse diffusion:
   
   • Formula: σ²_t = [(1-ᾱ_{t-1})/(1-ᾱ_t)] × β_t
   • Controls noise amount when denoising x_t → x_{t-1}
   
   Is variance FIXED? YES:
   • Computed from noise schedule (β_t, ᾱ_t) - no learnable parameters
   • Theoretically optimal from DDPM paper derivation
   • Pre-computed once at startup (1001 values lookup table)
   
   Usage:
   • Retrieved as posterior_variance[t] during sampling
   • Used in: x_{t-1} = mean + √(σ²_t) × noise
   • Ensures diverse, high-quality generation'''

posterior_variance = (1. - alphas_bar_t_minus_1) / (1. - alphas_bar_t) * betas_t


show_noisy_images([[get_noisy_image(x0, torch.tensor([t])) for t in [0, 50, 100, 150, 200]]])


@torch.no_grad()
def sample_p(model, x_t, t, clipping=True):
  """
  Sample from p_θ(xₜ₋₁|xₜ) to get xₜ₋₁ according to Algorithem 2
  """
  betas_t_sampled = sample_by_t(betas_t, t, x_t.shape)
  sqrt_1_minus_alphas_bar_t_sampled = sample_by_t(sqrt_1_minus_alphas_bar_t, t, x_t.shape)
  one_over_sqrt_alphas_t_sampled = sample_by_t(one_over_sqrt_alphas_t, t, x_t.shape)

  #Q : Explain the steps of reconstruction when clipping is True? 
  '''
   STEP 1 - Sample schedule parameters: Extract schedule constants (√ᾱ_t, √ᾱ_{t-1}, etc.) 
   for timestep t and reshape for broadcasting with batch.

   STEP 2 - Reconstruct x_0: Calculate x_0 = (x_t - √(1-ᾱ_t)·ε_pred) / √(ᾱ_t) where 
   ε_pred = model(x_t, t), essentially removing predicted noise to estimate the original 
   clean image.

   STEP 3 - Clip x_0: Apply torch.clip(x_0, -1, 1) to constrain values to valid range, 
   preventing extreme predictions (e.g., -50 or +100) that would destabilize generation.

   STEP 4 - Calculate mean: Use clipped x_0 in formula 
   μ = [√ᾱ_{t-1}×β_t/(1-ᾱ_t)]×x_0_clipped + [√α_t×(1-ᾱ_{t-1})/(1-ᾱ_t)]×x_t to compute 
   the mean for sampling x_{t-1}.

   Why clipping helps: Prevents error accumulation over 1000 steps, producing higher 
   quality images than non-clipping approach.
  '''
  if clipping:
    sqrt_alphas_bar_t_sampled = sample_by_t(sqrt_alphas_bar_t, t, x_t.shape)
    sqrt_alphas_bar_t_minus_1_sampled = sample_by_t(sqrt_alphas_bar_t_minus_1, t, x_t.shape)
    alphas_bar_t_sampled = sample_by_t(alphas_bar_t, t, x_t.shape)
    sqrt_alphas_t_sampled = sample_by_t(sqrt_alphas_t, t, x_t.shape)
    alphas_bar_t_minus_1_sampled = sample_by_t(alphas_bar_t_minus_1, t, x_t.shape)

    x0_reconstruct = 1 / sqrt_alphas_bar_t_sampled * (x_t - sqrt_1_minus_alphas_bar_t_sampled * model(x_t, t))
    x0_reconstruct = torch.clip(x0_reconstruct, -1., 1.)
    predicted_mean = (sqrt_alphas_bar_t_minus_1_sampled * betas_t_sampled) / (1 - alphas_bar_t_sampled) * x0_reconstruct + (sqrt_alphas_t_sampled * (1 - alphas_bar_t_minus_1_sampled)) /  (1 - alphas_bar_t_sampled) * x_t

  #Q : Explain the steps of reconstruction when clipping is False?
   
  else:
    predicted_mean = one_over_sqrt_alphas_t_sampled * (x_t - betas_t_sampled / sqrt_1_minus_alphas_bar_t_sampled * model(x_t, t))
    '''
    A: When clipping is False, reconstruction uses a simpler direct approach:

   STEP 1 - Predict noise: Model predicts noise ε_pred = model(x_t, t) from the noisy 
   image at timestep t.

   STEP 2 - Calculate mean directly: Apply the formula 
   μ = (1/√α_t) × [x_t - (β_t/√(1-ᾱ_t)) × ε_pred] in a single step, directly computing 
   the posterior mean without intermediate x_0 reconstruction.

   STEP 3 - Sample x_{t-1}: Use this mean with variance to sample 
   x_{t-1} = μ + √σ²_t × noise (happens outside this block).

   Key differences from clipping=True:
   - Simpler: Only one formula, no x_0 reconstruction step
   - No clipping: Values can go outside [-1, 1] range
   - Faster: Fewer computations
   - Lower quality: Can produce artifacts from unbounded intermediate values

   Trade-off: Simpler math but potentially worse image quality due to lack of 
   constraints on predictions.'''

  #Q : What do you conclude about the clipping in reconstruction of the image?
  '''
  A: Clipping is RECOMMENDED for high-quality image generation. Conclusions:

   • Prevents error accumulation: Constraining x_0 to [-1,1] prevents extreme values 
     from compounding over 1000 denoising steps
   
   • Produces stable/realistic images: Ensures all intermediate predictions remain 
     physically meaningful as valid image data
   
   • Prevents artifacts: Stops unbounded predictions from propagating through the 
     reverse process and causing visual defects
   
   • Minimal overhead: Just one clip operation per step - negligible cost for 
     significant quality improvement
   
   • Trade-off analysis:
     - Clipping=True: Better quality, more stable, production-ready
     - Clipping=False: Simpler, slightly faster, but risks artifacts
   
   • Final step behavior (t=1): Returns mean only (no noise) for cleanest output
   
   • Other steps (t>1): Add stochastic noise √σ²_t × ε for diversity and prevent 
     deterministic mode collapse
   
   Recommendation: Use clipping=True for production diffusion models.
  '''
  if t[0].item() == 1:
    return predicted_mean
  else:
    posterior_variance_sampled = sample_by_t(posterior_variance, t, x_t.shape)
    noise = torch.randn_like(x_t)
    return predicted_mean + torch.sqrt(posterior_variance_sampled) * noise




@torch.no_grad()
def sampling(model, shape, image_noise_steps_to_keep=1):
  """
  Implmenting Algorithm 2 - sampling.
  Args:
    model (torch.Module): the model that predictד the noise
    shape (tuple): shape of the data (batch, channels, image_size, image_size)
  Returns:
    (list): list containing the images in the different steps of the reverse process
  """

  batch = shape[0]
  images = torch.randn(shape, device=device)  # pure noise
  images_list = [images.cpu()]

  for timestep in tqdm(range(num_timesteps, 0, -1), desc='sampling timestep'):
    images = sample_p(model, images, torch.full((batch,), timestep, device=device, dtype=torch.long))
    if timestep <= image_noise_steps_to_keep:
      images_list.append(images.cpu())
  return images_list


from datasets import load_dataset
from torch.utils.data import DataLoader
#dataset = load_dataset("amaye15/fruit", split='train') # You can uncomment this line and load another dataset to try an run the code.


dataset = load_dataset("huggan/smithsonian_butterflies_subset", split='train')

print(dataset)
print(dataset[0])


from torchvision.transforms import RandomHorizontalFlip, Compose, ToTensor, Resize, Normalize

image_size = 64
transform = Compose([
  Resize((image_size, image_size)),
  RandomHorizontalFlip(),
  ToTensor(),
  Normalize(mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5))
])

def transforms(data):
  images = [transform(im) for im in data['image']]
  return {'images': images}

dataset.set_transform(transforms)

batch_size=32
train_dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

batch = next(iter(train_dataloader))
reverse_transform_pil(batch['images'][20])

from pathlib import Path
results_folder = Path("./results")
results_folder.mkdir(exist_ok = True)

def compute_loss(model, x0, t, noise=None):
  if noise is None:
    noise = torch.randn_like(x0)

  x_t = sample_q(x0, t, noise)
  predicted_noise = model(x_t, t)
  loss = F.l1_loss(noise, predicted_noise)
  return loss

from torch.optim import Adam
# --- setup ---
device = "cuda" if torch.cuda.is_available() else "cpu"
model = DiffusionUnet(dim=image_size, channels=3, dim_mults=(1, 2, 4, 8)).to(device)
optimizer = Adam(model.parameters(), lr=1e-4)

from pathlib import Path
checkpoint_path = Path("./saved_model.pth")
start_epoch = 0          
model_loaded = False     # controls whether we train

# --- loading model ---
if checkpoint_path.exists():
    print(f"Loading checkpoint: {checkpoint_path}")
    ckpt = torch.load(str(checkpoint_path), map_location=device)
    state = ckpt.get("model", ckpt)               
    model.load_state_dict(state)
    if "optimizer" in ckpt:
        optimizer.load_state_dict(ckpt["optimizer"])
    current_epoch = int(ckpt.get("epoch", 0))
    model_loaded = True
    model.eval()  
else:
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)

import numpy as np
from torchvision.utils import save_image

epochs = 5
loss_steps = 50
sample_every = 1000
loss_for_mean = np.zeros(loss_steps)

# --- train only if no checkpoint ---
if not model_loaded:
    prev_time = time.time()
    for epoch in range(start_epoch, epochs):
        for batch_index, batch in enumerate(train_dataloader):
            images = batch['images'].to(device)
            t = torch.randint(1, num_timesteps, (images.shape[0],), device=device).long()
            loss = compute_loss(model, images, t)
            current_step = batch_index + epoch * len(train_dataloader)

            if current_step % loss_steps == 0:
                batches_done = epoch * len(train_dataloader) + batch_index
                batches_left = epochs * len(train_dataloader) - current_step
                time_left = datetime.timedelta(
                    seconds=batches_left * (time.time() - prev_time) / loss_steps
                )
                prev_time = time.time()
                print(f'Loss at epoch {epoch}, batch {batch_index}: {loss_for_mean.mean()} | time remaining: {time_left}')
                loss_for_mean[:] = 0

            loss_for_mean[current_step % loss_steps] = loss.item()

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            if current_step % sample_every == 0:
                batch_to_sample = 5
                sample_images_list = sampling(model, (batch_to_sample, 3, image_size, image_size))
                sample_images = torch.cat(sample_images_list, dim=0)
                sample_images = reverse_transform_tensor(sample_images)
                save_image(sample_images, str(results_folder / f'sample_{current_step}.png'), nrow=batch_to_sample)

        # save checkpoint after each epoch
        torch.save({
            "epoch": epoch + 1,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
        }, str(checkpoint_path))
else:
    print("Checkpoint found; skipping training")


steps = sampling(model, (4, 3, 64, 64),300)
all_imgs=torch.cat(steps,dim=0)

all_imgs = reverse_transform_tensor(all_imgs)        
save_image(all_imgs,results_folder / "grid_final.png",nrow=4)
