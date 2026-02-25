import torch
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import gaussian_kde

def plot_pdf(generator):
    with torch.no_grad():
        noise = torch.randn(5000, 1)
        z_fake = generator(noise).numpy().flatten()

    kde = gaussian_kde(z_fake)
    z_vals = np.linspace(z_fake.min(), z_fake.max(), 1000)
    pdf = kde(z_vals)

    plt.figure(figsize=(8, 5))
    plt.plot(z_vals, pdf, label="Estimated PDF (GAN)")
    plt.xlabel("z")
    plt.ylabel("p(z)")
    plt.legend()
    plt.title("PDF learned using GAN")
    plt.show()