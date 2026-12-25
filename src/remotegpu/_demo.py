"""A tiny linear regression job included in the wheel."""


def fit():
    import json
    import os
    from pathlib import Path

    # Select a tiny, known solution so the offline path needs no ML framework.
    values = [-2.0, -1.0, 0.0, 1.0, 2.0]
    targets = [3.0 * x + 2.0 for x in values]
    if os.environ["REMOTEGPU_PROVIDER"] == "kaggle":
        import torch

        x = torch.tensor(values, device="cuda")
        y = torch.tensor(targets, device="cuda")
        w = torch.zeros((), device="cuda", requires_grad=True)
        b = torch.zeros((), device="cuda", requires_grad=True)
        optim = torch.optim.SGD([w, b], lr=0.1)
        for _ in range(60):
            optim.zero_grad()
            ((w * x + b - y) ** 2).mean().backward()
            optim.step()
        weight, bias = w.item(), b.item()
        device = torch.cuda.get_device_name(0)
    else:
        weight, bias = 0.0, 0.0
        device = "cpu"
        for _ in range(60):
            err = [weight * x + bias - y for x, y in zip(values, targets, strict=True)]
            weight -= 0.2 * sum(e * x for e, x in zip(err, values, strict=True)) / len(values)
            bias -= 0.2 * sum(err) / len(values)
    if abs(weight - 3) > 0.001 or abs(bias - 2) > 0.001:
        raise RuntimeError("Regression fit failed its expected-value check.")
    params = {"weight": round(weight, 4), "bias": round(bias, 4)}
    Path("model.json").write_text(json.dumps(params), encoding="utf-8")
    print(f"Trained on {device} in 60 steps", flush=True)
    return {**params, "device": device}
