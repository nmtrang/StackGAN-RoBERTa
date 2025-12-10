# StackGAN-RoBERTa Documentation

## Purpose
This repository implements a **Stacked Generative Adversarial Network (StackGAN)** for generating photo-realistic images from text descriptions. The primary goal is to synthesize high-quality images (up to 256x256 resolution) that correspond to natural language input.

Key features of this implementation include:
- **Two-Stage Generation:** Generates images in coarse-to-fine stages (Stage 1 for low-resolution shapes, Stage 2 for high-resolution details).
- **RoBERTa Embeddings:** Utilizes the RoBERTa language model to encode text descriptions into embeddings, providing rich semantic conditioning for the GAN (improving upon the original paper's use of CNN-RNN or BERT).
- **Conditioning Augmentation:** employs a conditioning augmentation technique to smooth the text embedding space and improve training stability.

## Methodology

The project follows the StackGAN architecture with a modification to the text embedding mechanism:

1.  **Text Embedding (RoBERTa):**
    -   Input text descriptions are tokenized and processed by a pre-trained **RoBERTa** model (`roberta-base`).
    -   The system extracts sentence-level embeddings to represent the semantic meaning of the description.
    -   *Legacy support:* The codebase also supports pre-computed CNN-RNN embeddings.

2.  **Stage 1 GAN (Sketching):**
    -   **Generator:** Takes the text embedding (augmented with Gaussian noise via Conditioning Augmentation) and a random noise vector ($z$). It generates a low-resolution image (64x64) focusing on primitive shapes and colors.
    -   **Discriminator:** distinguish between real 64x64 images and generated ones, conditioned on the text embedding.

3.  **Stage 2 GAN (Refining):**
    -   **Generator:** Takes the text embedding (again via Conditioning Augmentation) and the feature maps or image result from the Stage 1 generator. It corrects defects and adds photo-realistic details to produce a high-resolution image (256x256).
    -   **Discriminator:** Distinguishes between real 256x256 images and generated ones, conditioned on the text embedding.

4.  **Training Process:**
    -   The model is trained on the **CUB-200-2011** (Birds) dataset.
    -   Loss functions include standard GAN loss (BCELoss) and a KL-divergence regularization term for the Conditioning Augmentation.
    -   Training is split into two phases defined by configuration files (`cfg/s1.yml` and `cfg/s2.yml`).

## Input

### Training Input
The training pipeline requires the following data structure (typically under `input/`):
-   **Images:** The CUB-200-2011 dataset containing bird images.
-   **Text Descriptions:** Annotations describing the birds (e.g., "this bird has a red head and black wings").
-   **Embeddings (Optional):** Pre-computed embeddings if not generating them on-the-fly.
-   **Bounding Boxes:** Bounding box information for cropping images to the relevant subject.

### Inference Input (App)
The user-facing application (`src/app.py`) accepts:
-   **Text Description:** A natural language string input by the user (e.g., "A small yellow bird with a black beak").

## Output

### Training Output
-   **Model Checkpoints:** Saved PyTorch models (`netG.pth`, `netD.pth`) for both Stage 1 and Stage 2.
-   **Logs:** Training metrics (Generator loss, Discriminator loss, KL loss, FID, Inception Score) logged to WandB.
-   **Sample Images:** Generated images saved during training to visualize progress.

### Inference Output (App)
The Streamlit application provides visual output:
1.  **Stage 1 Result:** A 64x64 generated image showing the rough shape and color.
2.  **Stage 2 Result:** A 256x256 generated image with refined details and textures.
