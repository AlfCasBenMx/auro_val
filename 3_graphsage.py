import os
import traceback

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F
from torch_geometric.datasets import Planetoid
from torch_geometric.nn import SAGEConv


TOTAL_CHECKPOINTS = 7


def mark(results, name, ok, detail=""):
    results[name] = {"ok": ok, "detail": detail}
    state = "PASS" if ok else "FAIL"
    print(f"CHECKPOINT|{name}|{state}|{detail}")


class GraphSAGE(torch.nn.Module):
    def __init__(self, in_channels, hidden_channels, out_channels):
        super().__init__()
        self.sage1 = SAGEConv(in_channels, hidden_channels)
        self.sage2 = SAGEConv(hidden_channels, out_channels)

    def forward(self, x, edge_index):
        h = self.sage1(x, edge_index).relu()
        z = self.sage2(h, edge_index)
        return h, z


def main():
    results = {}
    device = torch.device("cpu")
    data = None
    model = None

    mark(results, "Imports", True, "All imports loaded")

    try:
        if torch.cuda.is_available():
            device = torch.device("cuda")
            mark(results, "GPU", True, f"Using CUDA device: {torch.cuda.get_device_name(0)}")
        else:
            mark(results, "GPU", False, "CUDA not available; using CPU fallback")
    except Exception as exc:
        mark(results, "GPU", False, str(exc))

    try:
        dataset = Planetoid(root="data/Planetoid", name="PubMed")
        data = dataset[0].to(device)
        mark(results, "Dataset", True, f"PubMed loaded: nodes={data.num_nodes}, features={dataset.num_features}, classes={dataset.num_classes}")
    except Exception as exc:
        mark(results, "Dataset", False, str(exc))

    try:
        if data is None:
            raise RuntimeError("Dataset checkpoint failed; data is None")
        model = GraphSAGE(dataset.num_features, 32, dataset.num_classes).to(device)
        mark(results, "Model", True, f"GraphSAGE created on {device}; params={sum(p.numel() for p in model.parameters())}")
    except Exception as exc:
        mark(results, "Model", False, str(exc))

    try:
        if model is None or data is None:
            raise RuntimeError("Model or data unavailable")

        optimizer = torch.optim.Adam(model.parameters(), lr=0.01, weight_decay=5e-4)
        criterion = torch.nn.CrossEntropyLoss()

        model.train()
        losses = []
        for epoch in range(51):
            optimizer.zero_grad()
            _, logits = model(data.x, data.edge_index)
            loss = criterion(logits[data.train_mask], data.y[data.train_mask])
            loss.backward()
            optimizer.step()
            losses.append(float(loss.item()))
            if epoch % 10 == 0:
                train_acc = (logits[data.train_mask].argmax(dim=1) == data.y[data.train_mask]).float().mean().item()
                print(f"Epoch {epoch:>3} | Loss={loss.item():.4f} | TrainAcc={train_acc * 100:.2f}%")

        mark(results, "Training", True, f"Completed 51 epochs; final_loss={losses[-1]:.4f}")
    except Exception as exc:
        mark(results, "Training", False, str(exc))

    try:
        if model is None or data is None:
            raise RuntimeError("Model or data unavailable")
        model.eval()
        with torch.no_grad():
            _, logits = model(data.x, data.edge_index)
            pred = logits.argmax(dim=1)
            test_acc = (pred[data.test_mask] == data.y[data.test_mask]).float().mean().item()
        mark(results, "Evaluation", True, f"Test accuracy={test_acc * 100:.2f}%")
    except Exception as exc:
        mark(results, "Evaluation", False, str(exc))

    try:
        if 'losses' not in locals() or not losses:
            raise RuntimeError("Loss history unavailable")

        plt.figure(figsize=(8, 5))
        plt.plot(losses)
        plt.title("GraphSAGE training loss (PubMed)")
        plt.xlabel("Epoch")
        plt.ylabel("Loss")
        plt.grid(True, alpha=0.3)
        out_png = "3_graphsage_loss.png"
        plt.savefig(out_png, dpi=150, bbox_inches="tight")
        plt.close()

        if not os.path.exists(out_png):
            raise RuntimeError(f"Plot file not found after save: {out_png}")
        mark(results, "Visualization", True, f"Saved {out_png}")
    except Exception as exc:
        mark(results, "Visualization", False, str(exc))

    passed = sum(1 for v in results.values() if v["ok"])
    print(f"RESULT|{passed}|{TOTAL_CHECKPOINTS}")

    print("\n=== VALIDATION REPORT: 3_graphsage.py ===")
    for name in ["Imports", "GPU", "Dataset", "Model", "Training", "Evaluation", "Visualization"]:
        info = results.get(name, {"ok": False, "detail": "Not executed"})
        icon = "[OK]" if info["ok"] else "[FAIL]"
        print(f"{icon} {name} - {info['detail']}")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"FATAL|{exc}")
        print(traceback.format_exc())
        print("RESULT|0|7")
