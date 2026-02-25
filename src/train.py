import torch
import torch.nn as nn
from gan import Generator, Discriminator

def train_gan(z_data, epochs=3000, batch_size=64):
    z_tensor = torch.tensor(z_data, dtype=torch.float32).view(-1, 1)

    G = Generator()
    D = Discriminator()

    criterion = nn.BCELoss()
    opt_G = torch.optim.Adam(G.parameters(), lr=0.001)
    opt_D = torch.optim.Adam(D.parameters(), lr=0.001)

    for epoch in range(epochs):
        idx = torch.randint(0, len(z_tensor), (batch_size,))
        real = z_tensor[idx]

        real_labels = torch.ones(batch_size, 1)
        fake_labels = torch.zeros(batch_size, 1)

        noise = torch.randn(batch_size, 1)
        fake = G(noise)

        loss_D = criterion(D(real), real_labels) + \
                 criterion(D(fake.detach()), fake_labels)

        opt_D.zero_grad()
        loss_D.backward()
        opt_D.step()

        noise = torch.randn(batch_size, 1)
        fake = G(noise)
        loss_G = criterion(D(fake), real_labels)

        opt_G.zero_grad()
        loss_G.backward()
        opt_G.step()

        if epoch % 500 == 0:
            print(f"Epoch {epoch} | D Loss: {loss_D.item():.4f} | G Loss: {loss_G.item():.4f}")

    return G