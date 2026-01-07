import os
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt

class Encoder(nn.Module):
    def __init__(self, input_dim=784, hidden_dims=[400,], latent_dim=20):
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dims = hidden_dims
        self.latent_dim = latent_dim

        layers=[]
        prev_dim = input_dim
        for h in self.hidden_dims:
            layers.append(nn.Linear(prev_dim, h))
            layers.append(nn.ReLU())
            prev_dim = h

        self.net = nn.Sequential(*layers)
        self.fc_mu = nn.Linear(prev_dim, latent_dim)
        self.fc_logvar = nn.Linear(prev_dim, latent_dim)

    def forward(self, x):
        h = self.net(x)
        mu = self.fc_mu(h)
        logvar = self.fc_logvar(h)
        return mu, logvar


class Decoder(nn.Module):
    def __init__(self, latent_dim=20, hidden_dims=[400,], output_dim=784):
        super().__init__()
        self.latent_dim = latent_dim
        self.hidden_dims = hidden_dims
        self.output_dim = output_dim

        layers=[]
        prev_dim = latent_dim
        for h in self.hidden_dims:
            layers.append(nn.Linear(prev_dim, h))
            layers.append(nn.ReLU())
            prev_dim = h

        layers.append(nn.Linear(prev_dim, output_dim)) # logits
        self.net = nn.Sequential(*layers)

    def forward(self, z):
        return self.net(z)
    

class VAE(nn.Module):
    def __init__(self, input_dim=784, enc_dims=[400,], dec_dims=[400,], latent_dim=20):
        super().__init__()
        self.input_dim = input_dim
        self.latent_dim = latent_dim

        self.encoder = Encoder(input_dim, enc_dims, latent_dim)
        self.decoder = Decoder(latent_dim, dec_dims, input_dim)

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def forward(self, x):
        mu, logvar = self.encoder(x)
        z = self.reparameterize(mu, logvar)
        logits = self.decoder(z)
        return logits, mu, logvar
    
    @staticmethod
    def kl_divergence(mu, logvar):
        return 0.5 * torch.sum(torch.exp(logvar) + mu**2 - 1.0 - logvar, dim=1)
    
    @torch.no_grad()
    def sample(self, num_samples, visualize=False, grid=(10, 10), save_path="./results/vae_samples.png"):
        self.eval()
        device = next(self.parameters()).device

        z = torch.randn(num_samples, self.latent_dim, device=device)
        logits = self.decoder(z)                   # (N, 784)
        probs = torch.sigmoid(logits)        
        samples = torch.bernoulli(probs)

        if visualize:
            rows, cols = grid
            n_show = min(num_samples, rows * cols)

            imgs = samples[:n_show].detach().cpu().view(n_show, 28, 28)

            fig, axes = plt.subplots(rows, cols, figsize=(cols, rows))
            # make axes always 2D
            if rows == 1 and cols == 1:
                axes = [[axes]]
            elif rows == 1:
                axes = [axes]
            elif cols == 1:
                axes = [[ax] for ax in axes]

            k = 0
            for r in range(rows):
                for c in range(cols):
                    ax = axes[r][c]
                    if k < n_show:
                        ax.imshow(imgs[k], cmap="gray", vmin=0, vmax=1)
                    ax.axis("off")
                    k += 1

            plt.tight_layout(pad=0.1)

            if save_path is not None:
                os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
                plt.savefig(save_path, bbox_inches="tight", pad_inches=0.02)

            plt.show()
        return samples