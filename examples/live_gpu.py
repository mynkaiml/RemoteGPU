"""Run from a LOCAL terminal after starting a fresh GPU notebook on Kaggle."""

from remotegpu import connect


def main():
    with connect("kaggle") as session:
        print("CUDA verified on", ", ".join(session.gpu_names))
        session.run("""
import torch
rg_x = torch.linspace(-1, 1, 64, device="cuda").reshape(-1, 1)
rg_model = torch.nn.Linear(1, 1).to("cuda")
rg_optim = torch.optim.SGD(rg_model.parameters(), lr=0.1)
""")
        # The second call uses the very same model, optimizer and tensor.
        session.run("""
for rg_step in range(100):
    rg_optim.zero_grad()
    rg_loss = (rg_model(rg_x) - (3 * rg_x + 2)).square().mean()
    rg_loss.backward()
    rg_optim.step()
    if (rg_step + 1) % 20 == 0:
        print(rg_step + 1, rg_loss.item(), flush=True)
""")
        result = session.evaluate(
            "dict(device=str(rg_model.weight.device), weight=rg_model.weight.item(), "
            "bias=rg_model.bias.item(), loss=rg_loss.item())"
        )
        print("Metrics returned to this computer", result)
        if not result["device"].startswith("cuda") or result["loss"] > 0.001:
            raise RuntimeError("Unexpected device or loss. Check the active kernel.")
    print("Detached. Check rg_model in the notebook, then end the session on Kaggle.")


if __name__ == "__main__":
    main()
