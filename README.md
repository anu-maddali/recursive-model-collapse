# Recursive Training in Generative Models 
Anu Maddali | Tufts University | May 2026

## Background
AI-generated content is becoming increasingly prevalent online, raising concerns about the degradation of information quality and the spread of misinformation. As more synthetic content circulates online, future generative models may increasingly be trained on data produced by earlier models. The goal of this project is to understand how this feedback loop affects the diversity of generated outputs over time and whether retaining the original training data can mitigate potential model collapse.

## Experiment 
To examine the effects of recursive training, I constructed a balanced dataset of 60,000 grayscale images consisting of 30,000 A's and 30,000 X's. Each image is 28 × 28 pixels, with no variation within either class. The dataset was intentionally simplified to examine how diversity changes across generations. I implemented a variational autoencoder (VAE) in PyTorch with a 20-dimensional latent space and tested two recursive training conditions:
- **Anchored:** Each generation is trained on the original dataset and the accumulated synthetic outputs of all previous generations.
- **Unanchored:** After Generation 0, each generation is trained exclusively on the synthetic outputs of the preceding generation.

To measure changes in data diversity, I tracked four metrics across generations:

- **Pixel variance:** Measures visual variation across generated images.
- **Class distribution entropy:** Measures the balance between generated A's and X's.
- **Latent space volume:** Tracks changes in the learned latent representation.
- **Edge density:** Measures changes in image sharpness.

## Results

| Metric | Anchored | Unanchored |
|---|---:|---:|
| Final generation | 9 | 8 |
| Initial class entropy | 0.6931 | 0.6931 |
| Final class entropy | 0.6930 | 0.2973 |
| Initial pixel variance | 0.002282 | 0.002276 |
| Final pixel variance | 0.001559 | 0.000001 |

### Anchored Training

Class distribution entropy remained relatively stable across generations. However, pixel variance decreased by approximately 32%, suggesting that visual homogenization can occur even when categorical diversity is preserved.

### Unanchored Training

Without retaining the original training data, pixel variance approached zero and class distribution entropy decreased by approximately 57%. By Generation 8, entropy fell below the predefined collapse threshold of 0.30. These results suggest that retaining original training data can help preserve categorical diversity but may not entirely prevent the degradation of visual diversity.

## Limitations and Future Work

The simplified dataset and model architecture limit the extent to which these findings can be generalized to larger generative models. Additionally, the anchored training dataset grows with each generation, making it difficult to isolate the effect of retaining original data from the effect of increasing dataset size. Future work could extend this experiment to more complex datasets, control for training dataset size, and investigate whether similar patterns emerge in other generative model architectures.

## Running the Notebook

Install the required dependencies:

```bash
pip install -r requirements.txt
```

Open `recursive_vae_experiment.ipynb` in Jupyter Notebook or Google Colab and execute the cells sequentially. GPU acceleration is recommended due to the computational requirements of recursive training (used T4 GPU). The notebook was originally developed in Google Colab and has since been updated to support local execution. The revised implementation has been tested through Generation 0 in both experimental conditions.

## Research Paper

The full experimental results, figures, and discussion are available in the research paper in the repo. 

