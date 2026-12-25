"""Small, repeatable training run with a checkpoint after every epoch."""

import argparse
import json
import os
from pathlib import Path

import torch
from model import make_model


def train(epochs, lr):
    torch.manual_seed(42)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    x = torch.randn(320, 2, device=device)
    y = (x.sum(dim=1) > 0).long()
    model = make_model().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = torch.nn.CrossEntropyLoss()
    start = 0
    previous = os.environ.get("REMOTEGPU_CHECKPOINT")
    if previous:
        state = torch.load(previous, map_location=device, weights_only=True)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        start = state["epoch"]
        print(f"Restored epoch {start}", flush=True)
    if epochs <= start:
        raise ValueError("Choose a target epoch greater than the saved epoch.")
    for epoch in range(start + 1, epochs + 1):
        optimizer.zero_grad()
        loss = loss_fn(model(x[:256]), y[:256])
        loss.backward()
        optimizer.step()
        print(f"Epoch {epoch}/{epochs} | loss {loss.item():.4f}", flush=True)
        temp = Path("checkpoint.tmp")
        torch.save(
            {"epoch": epoch, "model": model.state_dict(), "optimizer": optimizer.state_dict()}, temp
        )
        temp.replace("checkpoint.pt")
    with torch.no_grad():
        accuracy = (model(x[256:]).argmax(dim=1) == y[256:]).float().mean().item()
    torch.save(model.state_dict(), "model.pt")
    return {
        "device": device,
        "resumed_from": start,
        "epochs": epochs,
        "validation_accuracy": accuracy,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--epochs", type=int, default=10, help="Total target epoch, including previous training"
    )
    parser.add_argument("--lr", type=float, default=0.04)
    args = parser.parse_args()
    result = train(args.epochs, args.lr)
    Path(os.environ.get("REMOTEGPU_RESULT", "remotegpu-result.json")).write_text(
        json.dumps(result), encoding="utf-8"
    )
    print(result)
