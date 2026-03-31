import os
import traceback

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F
from sklearn.manifold import TSNE
from torch_geometric.datasets import Planetoid
from torch_geometric.nn import GATv2Conv


TOTAL_CHECKPOINTS = 7


def mark(results, name, ok, detail=""):
    results[name] = {"ok": ok, "detail": detail}
    state = "PASS" if ok else "FAIL"
    print(f"CHECKPOINT|{name}|{state}|{detail}")


class GAT(torch.nn.Module):
    def __init__(self, in_channels, hidden_channels, out_channels, heads=8):
        super().__init__()
        self.gat1 = GATv2Conv(in_channels, hidden_channels, heads=heads)
        self.gat2 = GATv2Conv(hidden_channels * heads, out_channels, heads=1)

    def forward(self, x, edge_index):
        h = self.gat1(x, edge_index)
        h = F.elu(h)
        z = self.gat2(h, edge_index)
        return h, z


def main():
    results = {}
    device = torch.device("cpu")
    data = None
    model = None
    embeddings = None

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
        dataset = Planetoid(root="data/Planetoid", name="CiteSeer")
        data = dataset[0].to(device)
        mark(results, "Dataset", True, f"CiteSeer loaded: nodes={data.num_nodes}, features={dataset.num_features}, classes={dataset.num_classes}")
    except Exception as exc:
        mark(results, "Dataset", False, str(exc))

    try:
        if data is None:
            raise RuntimeError("Dataset checkpoint failed; data is None")
        model = GAT(dataset.num_features, 8, dataset.num_classes).to(device)
        mark(results, "Model", True, f"GAT created on {device}; params={sum(p.numel() for p in model.parameters())}")
    except Exception as exc:
        mark(results, "Model", False, str(exc))

    try:
        if model is None or data is None:
            raise RuntimeError("Model or data unavailable")

        optimizer = torch.optim.Adam(model.parameters(), lr=0.01, weight_decay=5e-4)
        criterion = torch.nn.CrossEntropyLoss()

        model.train()
        final_loss = None
        for epoch in range(61):
            optimizer.zero_grad()
            h, logits = model(data.x, data.edge_index)
            loss = criterion(logits[data.train_mask], data.y[data.train_mask])
            loss.backward()
            optimizer.step()
            final_loss = float(loss.item())
            embeddings = h.detach()
            if epoch % 20 == 0:
                train_acc = (logits[data.train_mask].argmax(dim=1) == data.y[data.train_mask]).float().mean().item()
                print(f"Epoch {epoch:>3} | Loss={final_loss:.4f} | TrainAcc={train_acc * 100:.2f}%")

        mark(results, "Training", True, f"Completed 61 epochs; final_loss={final_loss:.4f}")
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
        if embeddings is None:
            raise RuntimeError("No embeddings available from training")

        z = embeddings.detach().cpu().numpy()
        y = data.y.detach().cpu().numpy()
        z2 = TSNE(n_components=2, learning_rate="auto", init="random", random_state=0).fit_transform(z)

        plt.figure(figsize=(9, 7))
        plt.scatter(z2[:, 0], z2[:, 1], s=8, c=y, cmap="tab10")
        plt.title("CiteSeer node embeddings (GAT)")
        plt.xlabel("t-SNE 1")
        plt.ylabel("t-SNE 2")
        out_png = "2_gat_tsne.png"
        plt.savefig(out_png, dpi=150, bbox_inches="tight")
        plt.close()

        if not os.path.exists(out_png):
            raise RuntimeError(f"Plot file not found after save: {out_png}")
        mark(results, "Visualization", True, f"Saved {out_png}")
    except Exception as exc:
        mark(results, "Visualization", False, str(exc))

    passed = sum(1 for v in results.values() if v["ok"])
    print(f"RESULT|{passed}|{TOTAL_CHECKPOINTS}")

    print("\n=== VALIDATION REPORT: 2_graph_attention_network.py ===")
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
