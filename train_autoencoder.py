import torch
import torch.nn as nn
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

transform = transforms.Compose([
    transforms.Resize((128,128)),
    transforms.ToTensor()
])

train_dataset = datasets.ImageFolder("dataset/train", transform)

print(len(train_dataset))
print(train_dataset.classes)
print(train_dataset.class_to_idx)

train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True)

batch = iter(train_loader)
images, labels = next(batch)

print(images.shape)
print(labels.shape)
print(images.min())
print(images.max())

class Autoencoder(nn.Module):
    def __init__(self):
        super().__init__()

        self.encoder = nn.Sequential(
            nn.Conv2d(
                in_channels=3,
                out_channels=16,
                kernel_size=3,
                stride=2,
                padding=1
            ),
            nn.ReLU(),
            nn.Conv2d(
                in_channels=16,
                out_channels=32,
                kernel_size=3,
                stride=2,
                padding=1
            ),
            nn.ReLU()
        )

    def forward(self, x):
        x = self.encoder(x)
        return x