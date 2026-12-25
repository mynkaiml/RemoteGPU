"""Offline exercise. No third-party dependencies or account required."""

from remotegpu import gpu


@gpu
def summarize(losses):
    return {"first": losses[0], "last": losses[-1], "epochs": len(losses)}


if __name__ == "__main__":
    print(summarize.local([1.2, 0.8, 0.4]))
