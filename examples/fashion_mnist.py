"""A real Fashion-MNIST training job. Preview by default. Add --kaggle to submit."""

import argparse
from pathlib import Path

from remotegpu import gpu


@gpu(datasets=["zalando-research/fashionmnist"])
def train(epochs=2, data_dir="/kaggle/input"):
    from pathlib import Path

    import pandas as pd
    import torch
    from torch import nn
    from torch.utils.data import DataLoader, TensorDataset

    torch.manual_seed(42)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    def load(split):
        name = f"fashion-mnist_{split}.csv"
        path = next(Path(data_dir).rglob(name), None)
        if path is None:
            raise FileNotFoundError(f"Attach the Fashion-MNIST CSV dataset containing {name}.")
        frame = pd.read_csv(path, dtype="uint8")
        labels = torch.tensor(frame.pop("label").to_numpy(), dtype=torch.long)
        images = torch.tensor(frame.to_numpy(), dtype=torch.float32) / 255
        return DataLoader(TensorDataset(images, labels), batch_size=256, shuffle=split == "train")

    train_loader, test_loader = load("train"), load("test")
    model = nn.Sequential(nn.Linear(784, 128), nn.ReLU(), nn.Linear(128, 10)).to(device)
    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            loss = loss_fn(model(x), y)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(x)
        print(f"Epoch {epoch} | loss {total_loss / len(train_loader.dataset):.4f}", flush=True)
    model.eval()
    correct = 0
    with torch.no_grad():
        for x, y in test_loader:
            correct += (model(x.to(device)).argmax(1) == y.to(device)).sum().item()
    torch.save(model.state_dict(), "fashion-mnist.pt")
    return {"device": device, "test_accuracy": correct / len(test_loader.dataset), "epochs": epochs}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=2)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--kaggle", action="store_true")
    mode.add_argument(
        "--local-data", type=Path, help="Run offline on a directory containing the two CSV files"
    )
    options = parser.parse_args()
    if options.epochs < 1:
        parser.error("Choose at least one epoch.")
    if options.local_data:
        print(train.local(options.epochs, str(options.local_data.resolve())))
    elif options.kaggle:
        job = train.submit(options.epochs)
        print(job.ref, flush=True)
        print(job.result(timeout=7200))
        print(job.directory)
    else:
        print(train.preview(options.epochs))
