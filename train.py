import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from tqdm import tqdm
from model import PrunableNN

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def get_data():
    transform = transforms.Compose([transforms.ToTensor()])
    train = datasets.CIFAR10(root="./data", train=True, download=True, transform=transform)
    test = datasets.CIFAR10(root="./data", train=False, download=True, transform=transform)
    train_loader = torch.utils.data.DataLoader(train, batch_size=64, shuffle=True)
    test_loader = torch.utils.data.DataLoader(test, batch_size=64)
    return train_loader, test_loader

def evaluate(model, loader):
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            outputs = model(x)
            _, pred = torch.max(outputs, 1)
            total += y.size(0)
            correct += (pred == y).sum().item()
    return 100 * correct / total

def train(lambda_val):
    train_loader, test_loader = get_data()
    model = PrunableNN().to(device)
    optimizer = optim.Adam(model.parameters(), lr=1e-3)
    criterion = nn.CrossEntropyLoss()
    epochs = 3

    for epoch in range(epochs):
        model.train()
        loop = tqdm(train_loader)
        for x, y in loop:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            outputs = model(x)
            cls_loss = criterion(outputs, y)
            sparsity_loss = model.get_sparsity_loss()
            loss = cls_loss + lambda_val * sparsity_loss
            loss.backward()
            optimizer.step()
            loop.set_description(f"Epoch {epoch}")
            loop.set_postfix(loss=loss.item())

    acc = evaluate(model, test_loader)
    sparsity = model.calculate_sparsity()
    return acc, sparsity

if __name__ == "__main__":
    lambdas = [1e-5, 1e-4, 1e-3]
    for lam in lambdas:
        acc, sparsity = train(lam)
        print(f"Lambda: {lam} | Accuracy: {acc:.2f}% | Sparsity: {sparsity:.2f}%")
