import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
import pickle

# ── 1. Load data ──────────────────────────────────────────
df = pd.read_csv("landmarks.csv")

X = df.drop("label", axis=1).values.astype(np.float32)
y = df["label"].values

le = LabelEncoder()
y_encoded = le.fit_transform(y)

# Save encoder — needed later for live inference
with open("label_encoder.pkl", "wb") as f:
    pickle.dump(le, f)

print(f"Classes: {list(le.classes_)}")
print(f"Input shape: {X.shape}")

# ── 2. Train/test split ───────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X, y_encoded, test_size=0.2, random_state=42, stratify=y_encoded
)

# ── 3. Dataset & DataLoader ───────────────────────────────
class ASLDataset(Dataset):
    def __init__(self, X, y):
        self.X = torch.tensor(X)
        self.y = torch.tensor(y, dtype=torch.long)
    def __len__(self):
        return len(self.X)
    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]

train_loader = DataLoader(ASLDataset(X_train, y_train), batch_size=64, shuffle=True)
test_loader  = DataLoader(ASLDataset(X_test,  y_test),  batch_size=64)

# ── 4. Model ──────────────────────────────────────────────
class ASLClassifier(nn.Module):
    def __init__(self, input_dim=63, num_classes=28):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(0.3),

            nn.Linear(128, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(0.2),

            nn.Linear(64, num_classes)
        )
    def forward(self, x):
        return self.net(x)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"\nTraining on: {device}")

model     = ASLClassifier(num_classes=len(le.classes_)).to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
criterion = nn.CrossEntropyLoss()
scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.5)

# ── 5. Training loop ──────────────────────────────────────
EPOCHS = 30
best_acc = 0.0

for epoch in range(EPOCHS):
    model.train()
    total_loss = 0
    for X_batch, y_batch in train_loader:
        X_batch, y_batch = X_batch.to(device), y_batch.to(device)
        optimizer.zero_grad()
        loss = criterion(model(X_batch), y_batch)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()

    # Evaluate
    model.eval()
    correct = total = 0
    with torch.no_grad():
        for X_batch, y_batch in test_loader:
            X_batch, y_batch = X_batch.to(device), y_batch.to(device)
            preds = model(X_batch).argmax(dim=1)
            correct += (preds == y_batch).sum().item()
            total   += y_batch.size(0)

    acc = correct / total * 100
    scheduler.step()

    if acc > best_acc:
        best_acc = acc
        torch.save(model.state_dict(), "asl_model_best.pth")

    print(f"Epoch {epoch+1:02d}/{EPOCHS} | Loss: {total_loss/len(train_loader):.4f} | Acc: {acc:.2f}% | Best: {best_acc:.2f}%")

print(f"\nTraining complete! Best accuracy: {best_acc:.2f}%")
print("Model saved to asl_model_best.pth")