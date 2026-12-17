# Convolutional Variational Autoencoder (VAE) – MNIST

A PyTorch implementation of a Convolutional Variational Autoencoder (VAE) that learns compact latent representations of handwritten digits from the MNIST dataset and generates reconstructed images.

The project also explores latent-space mixing by combining the latent representations of two input images to generate a new image.

## Project Overview

A Variational Autoencoder (VAE) is a generative deep learning model that learns the underlying probability distribution of input data. Instead of directly encoding an image into a fixed representation, it learns a distribution in a lower-dimensional latent space and samples from it to reconstruct or generate images.

This project implements a CNN-based VAE using PyTorch and demonstrates image reconstruction and latent-space mixing on MNIST handwritten digits.

## Features

- Convolutional Neural Network (CNN) based encoder.
- Latent representation using mean and log-variance.
- Reparameterization trick for differentiable latent sampling.
- Convolutional transpose layers for image reconstruction.
- Combined reconstruction and KL divergence loss.
- Training using the Adam optimizer.
- Latent-space mixing of two handwritten digit images.

## Tech Stack

| Technology | Purpose |
|---|---|
| Python | Programming language |
| PyTorch | Deep learning framework |
| Torchvision | MNIST dataset and transformations |
| Matplotlib | Image visualization |
| Google Colab | Notebook execution environment |

## Dataset

**MNIST Handwritten Digits Dataset**

- 60,000 training images.
- 28 × 28 grayscale images.
- 10 digit classes (0–9).
- Pixel values converted to tensors using `transforms.ToTensor()`.

The notebook downloads the training dataset automatically using Torchvision.

## Model Architecture

The model consists of three main components:

### 1. Encoder

The encoder uses convolutional layers to extract image features and reduce spatial dimensions.

- Input: 1 × 28 × 28 grayscale image.
- First convolution: 1 → 32 channels, reducing dimensions to 14 × 14.
- Second convolution: 32 → 64 channels, reducing dimensions to 7 × 7.
- Fully connected layers generate:
  - Mean (μ)
  - Log variance (log σ²)

### 2. Latent Space

The latent dimension is set to **32**.

The reparameterization trick is used to sample a latent vector:

`z = μ + σ × ε`

where ε is sampled from a standard normal distribution.

### 3. Decoder

The decoder reconstructs the image from the sampled latent vector.

- Fully connected layer maps the latent vector to 64 × 7 × 7.
- Transposed convolution layers progressively increase spatial dimensions.
- Sigmoid activation produces the reconstructed image.

Output: 1 × 28 × 28 grayscale image.

## Loss Function

The VAE uses a combination of two loss components:

**1. Reconstruction Loss**

Mean Squared Error (MSE) measures the difference between the original image and its reconstruction.

**2. KL Divergence**

KL divergence regularizes the learned latent distribution towards a standard normal distribution.

The total loss is:

`Total Loss = Reconstruction Loss + 0.001 × KL Divergence`

## Training Configuration

| Parameter | Value |
|---|---|
| Optimizer | Adam |
| Learning rate | 0.001 |
| Batch size | 64 |
| Latent dimension | 32 |
| Initial training run | 50 epochs |
| Second training run | 200 epochs |
| Reconstruction loss | MSE |
| KL divergence weight | 0.001 |

The notebook performs an initial 50-epoch training run, then initializes a fresh model and trains it for another 200 epochs.

## Results and Visualization

### Latent Space Mixing

An experiment demonstrates how latent representations can be combined to generate a new image.

1. Select two MNIST images.
2. Encode both images into their latent representations.
3. Sample latent vectors using the reparameterization trick.
4. Calculate the average of the two latent vectors.
5. Pass the mixed latent vector through the decoder.

**Example: Mixing two handwritten digits**
<img width="691" height="253" alt="Screenshot 2026-12-17 221152" src="https://github.com/user-attachments/assets/2c6b9e14-eab5-4b83-94ee-414d843e612c" />


![Latent Space Mixing](images/latent-space-mixing.png)

The visualization shows the two original input images and the generated output obtained by averaging their latent vectors. The generated image demonstrates how the decoder can produce a new output from a combination of latent representations.

### Training Observations

- The model was trained using two runs: 50 epochs and 200 epochs.
- The final training run reported a last-batch loss of approximately 0.0053 at epoch 200.
- The notebook demonstrates image reconstruction and latent-space mixing.

Note: The reported loss is a training loss value, not a separately measured test-set metric.

## How to Run

### Google Colab

1. Open the notebook in Google Colab.
2. Run the installation and import cells.
3. Download the MNIST dataset when prompted by Torchvision.
4. Execute the model definition and training cells.
5. Run the latent-space mixing experiment to visualize the generated output.

### Run Locally

Install the required dependencies:

```bash
pip install torch torchvision matplotlib
```

Open the notebook using Jupyter Notebook or JupyterLab and execute the cells sequentially.

## Future Improvements

- Evaluate reconstruction quality on the MNIST test dataset.
- Visualize the learned latent space.
- Experiment with different latent dimensions.
- Compare reconstruction quality using BCE and MSE losses.
- Save and reload trained model checkpoints.
- Explore interpolation between latent vectors.

## Acknowledgements

- MNIST dataset provided through Torchvision.
- PyTorch and Torchvision documentation.
- Original project contributor: [Add your friend's name or GitHub username].

## Project Notebook

[Open the notebook in Google Colab](https://colab.research.google.com/drive/1mY2wbVI2DTW2fVADhy2GIOrIoHy0jbi6)

---

**Project:** Convolutional Variational Autoencoder  
**Framework:** PyTorch  
**Dataset:** MNIST
