#!/usr/bin/env python
# coding: utf-8

# In[1]:


import os
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from torchvision.models import resnet18
from PIL import Image
import numpy as np

class FractureDataset(Dataset):
    def __init__(self, image_dir, normal_dir, deformed_dir, transform=None):
        self.image_dir = image_dir
        self.normal_dir = normal_dir
        self.deformed_dir = deformed_dir
        self.transform = transform

        self.image_files = sorted([f for f in os.listdir(image_dir) if f.endswith(('.png', '.jpg'))])
        self.normal_files = sorted([f for f in os.listdir(normal_dir) if f.endswith('.npy')])
        self.deformed_files = sorted([f for f in os.listdir(deformed_dir) if f.endswith('.npy')])

    def __len__(self):
        return len(self.image_files)

    def __getitem__(self, idx):
        img = Image.open(os.path.join(self.image_dir, self.image_files[idx])).convert("RGB")
        if self.transform:
            img = self.transform(img)

        normal = np.load(os.path.join(self.normal_dir, self.normal_files[idx])).astype(np.float32)
        deformed = np.load(os.path.join(self.deformed_dir, self.deformed_files[idx])).astype(np.float32)

        return img, torch.tensor(normal), torch.tensor(deformed)


# In[2]:


class ImageEncoder(nn.Module):
    def __init__(self, output_dim=128):
        super().__init__()
        resnet = resnet18(pretrained=True)
        self.backbone = nn.Sequential(*list(resnet.children())[:-1])
        self.fc = nn.Linear(512, output_dim)

    def forward(self, x):
        x = self.backbone(x)
        x = x.view(x.size(0), -1)
        return self.fc(x)

class PointNetEncoder(nn.Module):
    def __init__(self, input_dim=3, output_dim=128):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Conv1d(input_dim, 64, 1),
            nn.ReLU(),
            nn.Conv1d(64, 128, 1),
            nn.ReLU(),
            nn.Conv1d(128, output_dim, 1)
        )

    def forward(self, x):
        x = x.transpose(2, 1)
        x = self.mlp(x)
        x = torch.max(x, dim=2)[0]
        return x

class FractureGenerator(nn.Module):
    def __init__(self, latent_dim=256, num_points=2048):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(latent_dim, 512),
            nn.ReLU(),
            nn.Linear(512, 1024),
            nn.ReLU(),
            nn.Linear(1024, num_points * 3)
        )
        self.num_points = num_points

    def forward(self, x):
        x = self.mlp(x)
        return x.view(-1, self.num_points, 3)

class FracturePredictionModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.image_encoder = ImageEncoder(128)
        self.pc_encoder = PointNetEncoder(3, 128)
        self.generator = FractureGenerator(256)

    def forward(self, image, healthy_pc):
        img_feat = self.image_encoder(image)
        pc_feat = self.pc_encoder(healthy_pc)
        fused = torch.cat([img_feat, pc_feat], dim=1)
        return self.generator(fused)


# In[3]:


def chamfer_loss(pred, gt):
    dist = torch.cdist(pred, gt)
    forward = dist.min(dim=2)[0].mean(dim=1)
    backward = dist.min(dim=1)[0].mean(dim=1)
    return (forward + backward).mean()


# In[4]:


def train_pipeline(data_root, epochs=10, batch_size=4):
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor()
    ])

    dataset = FractureDataset(
        image_dir=os.path.join(data_root, "images"),
        normal_dir=os.path.join(data_root, "normal_normalized"),
        deformed_dir=os.path.join(data_root, "deformed_normalized"),
        transform=transform
    )

    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=0)

    model = FracturePredictionModel()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)

    for epoch in range(epochs):
        model.train()
        total_loss = 0

        for img, healthy_pc, deformed_pc in loader:
            img = img.to(device)
            healthy_pc = healthy_pc.to(device)
            deformed_pc = deformed_pc.to(device)

            pred = model(img, healthy_pc)
            loss = chamfer_loss(pred, deformed_pc)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        print(f"[Epoch {epoch+1}] Loss: {total_loss / len(loader):.4f}")

    torch.save(model.state_dict(), "fracture_model.pth")
    print("✅ Model saved as fracture_model.pth")


# In[5]:


# Change the path if needed
train_pipeline("data", epochs=10, batch_size=4)


# In[ ]:

if __name__ == "__main__":
    # Example usage (customize as needed)
    DATA_ROOT = "data"
    EPOCHS = 300
    BATCH_SIZE = 20

    # Call your training pipeline
    train_pipeline(DATA_ROOT, epochs=EPOCHS, batch_size=BATCH_SIZE)