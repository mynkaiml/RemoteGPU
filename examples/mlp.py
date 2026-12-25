"""Train a tiny neural network on generated data. Default is an offline run."""

import argparse

from remotegpu import gpu


@gpu(files=["model.py"])
def train(epochs=10):
    import torch
    from model import make_model

    torch.manual_seed(42)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # Label a point 1 when its two coordinates add up to a positive number.
    x = torch.randn(256, 2, device=device)
    y = (x.sum(dim=1) > 0).long()
    model = make_model().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.04)
    criterion = torch.nn.CrossEntropyLoss()

    for epoch in range(epochs):
        optimizer.zero_grad()
        loss = criterion(model(x), y)
        loss.backward()
        optimizer.step()
        print(f"Epoch {epoch + 1} | loss {loss.item():.4f}", flush=True)

    with torch.no_grad():
        accuracy = (model(x).argmax(1) == y).float().mean().item()
    torch.save(model.state_dict(), "model.pt")
    return {"device": device, "epochs": epochs, "training_accuracy": accuracy}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=10)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--preview", action="store_true", help="Show the upload without sending it.")
    mode.add_argument("--kaggle", action="store_true", help="Start a private job using your quota.")
    options = parser.parse_args()
    if options.epochs < 1:
        parser.error("Choose at least one epoch.")
    if options.preview:
        print(train.preview(options.epochs))
    elif options.kaggle:
        job = train.submit(options.epochs)
        print("Save this run ID:", job.ref, flush=True)
        print(job.result())
        print("Files:", job.directory)
    else:
        print(train.local(options.epochs))
