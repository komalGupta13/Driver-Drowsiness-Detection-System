import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import os

# IMPORT FROM SCRIPTS FOLDER
from scripts.eye_cnn import EyeCNN
from scripts.mouth_cnn import MouthCNN

def train_model(model_class, data_path, save_path):
    print(f"--- Training {save_path} ---")
    
    if not os.path.exists(data_path):
        print(f"Error: {data_path} not found. Run 1_collect_data.py first!")
        return

    transform = transforms.Compose([
        transforms.Grayscale(),
        transforms.Resize((24, 24)),
        transforms.ToTensor()
    ])
    
    dataset = datasets.ImageFolder(data_path, transform=transform)
    loader = DataLoader(dataset, batch_size=16, shuffle=True)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model_class().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    
    for epoch in range(10):
        total_loss = 0
        for imgs, labels in loader:
            imgs, labels = imgs.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(imgs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        print(f"Epoch {epoch+1}: Loss {total_loss:.4f}")

    os.makedirs("models", exist_ok=True)
    torch.save(model.state_dict(), save_path)
    print(f"Saved model to {save_path}\n")

if __name__ == "__main__":
    # Train Eye Model
    train_model(EyeCNN, "data/eyes", "models/eye_cnn.pth")
    # Train Mouth Model
    train_model(MouthCNN, "data/mouth", "models/mouth_cnn.pth")