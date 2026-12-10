import torch
import torch.nn as nn
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader
from sklearn.metrics import accuracy_score, f1_score, classification_report
import numpy as np

DATA_DIR = r"D:\hcl\weld_defect_detection\dataset\RIAWELC_dataset.part01\RIAWELC_final"
EPOCHS = 10
BATCH = 32
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

train_tf = transforms.Compose([
    transforms.Grayscale(num_output_channels=3),
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(10),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])
eval_tf = transforms.Compose([
    transforms.Grayscale(num_output_channels=3),
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

train_ds = datasets.ImageFolder(DATA_DIR + r"\training", train_tf)
val_ds = datasets.ImageFolder(DATA_DIR + r"\validation", eval_tf)
test_ds = datasets.ImageFolder(DATA_DIR + r"\testing", eval_tf)
print("Classes:", train_ds.classes)

train_dl = DataLoader(train_ds, batch_size=BATCH, shuffle=True, num_workers=0)
val_dl = DataLoader(val_ds, batch_size=BATCH, num_workers=0)
test_dl = DataLoader(test_ds, batch_size=BATCH, num_workers=0)

print("Training classes:", train_ds.classes)
print("Validation classes:", val_ds.classes)
print("Testing classes:", test_ds.classes)

assert train_ds.classes == val_ds.classes == test_ds.classes, \
    "ERROR: Class folders do not match!"

# weighted loss for class imbalance
counts = np.bincount(train_ds.targets)
weights = torch.tensor(counts.sum() / (len(counts) * counts), dtype=torch.float).to(DEVICE)
criterion = nn.CrossEntropyLoss(weight=weights)

model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
model.fc = nn.Linear(model.fc.in_features, len(train_ds.classes))
model = model.to(DEVICE)
optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)

def evaluate(dl):
    model.eval()
    preds, labels = [], []
    with torch.no_grad():
        for x, y in dl:
            out = model(x.to(DEVICE))
            preds += out.argmax(1).cpu().tolist()
            labels += y.tolist()
    return labels, preds

best_f1 = -1
for epoch in range(EPOCHS):
    model.train()
    for x, y in train_dl:
        x, y = x.to(DEVICE), y.to(DEVICE)
        optimizer.zero_grad()
        loss = criterion(model(x), y)
        loss.backward()
        optimizer.step()
    labels, preds = evaluate(val_dl)
    acc = accuracy_score(labels, preds)
    f1 = f1_score(labels, preds, average="macro")
    print(f"Epoch {epoch+1}: val acc {acc:.4f}, val F1 {f1:.4f}")
    if f1 > best_f1:
        best_f1 = f1
        torch.save(model.state_dict(),r"D:\hcl\weld_defect_detection\resnet18_clean.pth")

model.load_state_dict(
    torch.load(
        r"D:\hcl\weld_defect_detection\resnet18_clean.pth",
        map_location=DEVICE
    )
)
labels, preds = evaluate(test_dl)
print("TEST accuracy:", accuracy_score(labels, preds))
print(classification_report(labels, preds, target_names=train_ds.classes))