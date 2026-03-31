import os
import traceback

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import torch
import torch.nn.functional as F
from torch.nn import BatchNorm1d, Linear, ReLU, Sequential
from torch_geometric.datasets import TUDataset
from torch_geometric.loader import DataLoader
from torch_geometric.nn import GINConv, global_add_pool
from torch_geometric.utils import to_networkx


TOTAL_CHECKPOINTS = 7


def mark(results, name, ok, detail=""):
    results[name] = {"ok": ok, "detail": detail}
    state = "PASS" if ok else "FAIL"
    print(f"CHECKPOINT|{name}|{state}|{detail}")


class GIN(torch.nn.Module):
    def __init__(self, in_channels, hidden_channels, out_channels):
        super().__init__()
        nn1 = Sequential(Linear(in_channels, hidden_channels), ReLU(), Linear(hidden_channels, hidden_channels))
        nn2 = Sequential(Linear(hidden_channels, hidden_channels), ReLU(), Linear(hidden_channels, hidden_channels))
        nn3 = Sequential(Linear(hidden_channels, hidden_channels), ReLU(), Linear(hidden_channels, hidden_channels))

        self.conv1 = GINConv(nn1)
        self.bn1 = BatchNorm1d(hidden_channels)
        self.conv2 = GINConv(nn2)
        self.bn2 = BatchNorm1d(hidden_channels)
        self.conv3 = GINConv(nn3)
        self.bn3 = BatchNorm1d(hidden_channels)

        self.classifier = Linear(hidden_channels * 3, out_channels)

    def forward(self, x, edge_index, batch):
        h1 = self.bn1(self.conv1(x, edge_index).relu())
        h2 = self.bn2(self.conv2(h1, edge_index).relu())
        h3 = self.bn3(self.conv3(h2, edge_index).relu())

        p1 = global_add_pool(h1, batch)
        p2 = global_add_pool(h2, batch)
        p3 = global_add_pool(h3, batch)

        graph_emb = torch.cat([p1, p2, p3], dim=1)
        out = self.classifier(graph_emb)
        return out


def main():
    results = {}
    device = torch.device("cpu")
    model = None
    train_loader = None
    test_loader = None
    example_graph = None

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
        dataset = TUDataset(root="data/TUDataset", name="PROTEINS").shuffle()
        n = len(dataset)
        train_end = int(0.8 * n)
        test_start = int(0.9 * n)
        train_dataset = dataset[:train_end]
        test_dataset = dataset[test_start:]
        train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)
        test_loader = DataLoader(test_dataset, batch_size=64)
        example_graph = dataset[0]
        mark(results, "Dataset", True, f"PROTEINS loaded: graphs={n}, features={dataset.num_features}, classes={dataset.num_classes}")
    except Exception as exc:
        mark(results, "Dataset", False, str(exc))

    try:
        if train_loader is None:
            raise RuntimeError("Dataset checkpoint failed; loaders unavailable")
        model = GIN(dataset.num_features, 64, dataset.num_classes).to(device)
        mark(results, "Model", True, f"GIN created on {device}; params={sum(p.numel() for p in model.parameters())}")
    except Exception as exc:
        mark(results, "Model", False, str(exc))

    try:
        if model is None or train_loader is None:
            raise RuntimeError("Model or train_loader unavailable")

        optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
        criterion = torch.nn.CrossEntropyLoss()

        model.train()
        final_loss = None
        for epoch in range(31):
            total_loss = 0.0
            total_graphs = 0
            for batch in train_loader:
                batch = batch.to(device)
                optimizer.zero_grad()
                logits = model(batch.x.float(), batch.edge_index, batch.batch)
                loss = criterion(logits, batch.y)
                loss.backward()
                optimizer.step()
                total_loss += float(loss.item()) * batch.num_graphs
                total_graphs += batch.num_graphs

            final_loss = total_loss / max(total_graphs, 1)
            if epoch % 10 == 0:
                print(f"Epoch {epoch:>3} | Loss={final_loss:.4f}")

        mark(results, "Training", True, f"Completed 31 epochs; final_loss={final_loss:.4f}")
    except Exception as exc:
        mark(results, "Training", False, str(exc))

    try:
        if model is None or test_loader is None:
            raise RuntimeError("Model or test_loader unavailable")

        model.eval()
        correct = 0
        total = 0
        with torch.no_grad():
            for batch in test_loader:
                batch = batch.to(device)
                logits = model(batch.x.float(), batch.edge_index, batch.batch)
                pred = logits.argmax(dim=1)
                correct += int((pred == batch.y).sum().item())
                total += batch.num_graphs

        test_acc = correct / max(total, 1)
        mark(results, "Evaluation", True, f"Graph test accuracy={test_acc * 100:.2f}%")
    except Exception as exc:
        mark(results, "Evaluation", False, str(exc))

    try:
        if example_graph is None:
            raise RuntimeError("No example graph for visualization")

        G = to_networkx(example_graph, to_undirected=True)
        plt.figure(figsize=(7, 7))
        plt.axis("off")
        nx.draw_networkx(
            G,
            pos=nx.spring_layout(G, seed=0),
            node_size=90,
            with_labels=False,
            width=0.5,
            edge_color="gray",
        )
        out_png = "4_gin_proteins_graph.png"
        plt.savefig(out_png, dpi=150, bbox_inches="tight")
        plt.close()

        if not os.path.exists(out_png):
            raise RuntimeError(f"Plot file not found after save: {out_png}")
        mark(results, "Visualization", True, f"Saved {out_png}")
    except Exception as exc:
        mark(results, "Visualization", False, str(exc))

    passed = sum(1 for v in results.values() if v["ok"])
    print(f"RESULT|{passed}|{TOTAL_CHECKPOINTS}")

    print("\n=== VALIDATION REPORT: 4_graph_isomorphism_network.py ===")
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
