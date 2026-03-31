import os
import traceback

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import torch
import torch.nn.functional as F
from torch.nn import Linear
from torch_geometric.datasets import KarateClub
from torch_geometric.nn import GCNConv
from torch_geometric.utils import to_networkx


TOTAL_CHECKPOINTS = 7


def mark(results, name, ok, detail=""):
    results[name] = {"ok": ok, "detail": detail}
    state = "PASS" if ok else "FAIL"
    print(f"CHECKPOINT|{name}|{state}|{detail}")


class GCN(torch.nn.Module):
    def __init__(self, in_channels, hidden_channels, out_channels):
        super().__init__()
        self.gcn = GCNConv(in_channels, hidden_channels)
        self.out = Linear(hidden_channels, out_channels)

    def forward(self, x, edge_index):
        h = self.gcn(x, edge_index).relu()
        z = self.out(h)
        return h, z


def main():
    results = {}
    device = torch.device("cpu")
    model = None
    data = None
    pred = None

    try:
        mark(results, "Imports", True, "All imports loaded")
    except Exception as exc:
        mark(results, "Imports", False, str(exc))

    try:
        if torch.cuda.is_available():
            device = torch.device("cuda")
            gpu_name = torch.cuda.get_device_name(0)
            mark(results, "GPU", True, f"Using CUDA device: {gpu_name}")
        else:
            mark(results, "GPU", False, "CUDA not available; using CPU fallback")
    except Exception as exc:
        mark(results, "GPU", False, str(exc))

    try:
        dataset = KarateClub()
        data = dataset[0].to(device)
        mark(
            results,
            "Dataset",
            True,
            f"KarateClub loaded: nodes={data.num_nodes}, features={dataset.num_features}, classes={dataset.num_classes}",
        )
    except Exception as exc:
        mark(results, "Dataset", False, f"{exc}")

    try:
        if data is None:
            raise RuntimeError("Dataset checkpoint failed; data is None")
        model = GCN(dataset.num_features, 16, dataset.num_classes).to(device)
        n_params = sum(p.numel() for p in model.parameters())
        mark(results, "Model", True, f"GCN created on {device}; params={n_params}")
    except Exception as exc:
        mark(results, "Model", False, str(exc))

    try:
        if model is None or data is None:
            raise RuntimeError("Model or data unavailable")

        optimizer = torch.optim.Adam(model.parameters(), lr=0.02)
        criterion = torch.nn.CrossEntropyLoss()

        model.train()
        final_loss = None
        for epoch in range(101):
            optimizer.zero_grad()
            _, logits = model(data.x, data.edge_index)
            loss = criterion(logits[data.train_mask], data.y[data.train_mask])
            loss.backward()
            optimizer.step()
            final_loss = float(loss.item())
            if epoch % 20 == 0:
                train_acc = (logits[data.train_mask].argmax(dim=1) == data.y[data.train_mask]).float().mean().item()
                print(f"Epoch {epoch:>3} | Loss={final_loss:.4f} | TrainAcc={train_acc * 100:.2f}%")

        mark(results, "Training", True, f"Completed 101 epochs; final_loss={final_loss:.4f}")
    except Exception as exc:
        mark(results, "Training", False, str(exc))

    try:
        if model is None or data is None:
            raise RuntimeError("Model or data unavailable")
        model.eval()
        with torch.no_grad():
            _, logits = model(data.x, data.edge_index)
            pred = logits.argmax(dim=1)
            acc = (pred == data.y).float().mean().item()
        mark(results, "Evaluation", True, f"Node accuracy={acc * 100:.2f}%")
    except Exception as exc:
        mark(results, "Evaluation", False, str(exc))

    try:
        if data is None:
            raise RuntimeError("Data unavailable for plotting")

        G = to_networkx(data.cpu(), to_undirected=True)
        node_color = pred.cpu().numpy() if pred is not None else data.y.cpu().numpy()

        plt.figure(figsize=(9, 9))
        plt.axis("off")
        nx.draw_networkx(
            G,
            pos=nx.spring_layout(G, seed=0),
            with_labels=True,
            node_size=700,
            node_color=node_color,
            cmap="hsv",
            width=0.8,
            edge_color="grey",
            font_size=10,
        )
        out_png = "1_gcn_karate.png"
        plt.savefig(out_png, dpi=150, bbox_inches="tight")
        plt.close()

        if not os.path.exists(out_png):
            raise RuntimeError(f"Plot file not found after save: {out_png}")

        mark(results, "Visualization", True, f"Saved {out_png}")
    except Exception as exc:
        mark(results, "Visualization", False, str(exc))

    passed = sum(1 for v in results.values() if v["ok"])
    print(f"RESULT|{passed}|{TOTAL_CHECKPOINTS}")

    print("\n=== VALIDATION REPORT: 1_graph_convolutional_networks.py ===")
    order = ["Imports", "GPU", "Dataset", "Model", "Training", "Evaluation", "Visualization"]
    for name in order:
        info = results.get(name, {"ok": False, "detail": "Not executed"})
        icon = "[OK]" if info["ok"] else "[FAIL]"
        print(f"{icon} {name} - {info['detail']}")

    if passed != TOTAL_CHECKPOINTS:
        print("\nERROR_SUMMARY|Some checkpoints failed")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"FATAL|{exc}")
        print(traceback.format_exc())
        print("RESULT|0|7")
