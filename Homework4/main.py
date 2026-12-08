import numpy as np
import matplotlib.pyplot as plt
import networkx as nx
import scipy.linalg as linalg
from sklearn.cluster import KMeans


def load_graph(file_path, has_weights=False):
    if has_weights:  # example2.dat
        graph = nx.read_weighted_edgelist(file_path, delimiter=",")
    else:  # example1.dat
        graph = nx.read_edgelist(file_path, delimiter=",")

    return graph


def build_affinity_matrix(graph):
    nodes = sorted(graph.nodes(), key=int)
    A = nx.to_numpy_array(graph, nodelist=nodes, weight="weight")
    np.fill_diagonal(A, 0.0)
    return A, nodes


def spectral_clustering(graph, k=None, max_k=10):
    #Affinity matrix A
    A, nodes = build_affinity_matrix(graph)

    #degree matrix D and normalized matrix L = D^(-1/2) A D^(-1/2)
    degrees = A.sum(axis=1)
    d_inv_sqrt = np.where(degrees > 0, 1.0 / np.sqrt(degrees), 0.0)
    D_inv_sqrt = np.diag(d_inv_sqrt)
    L = D_inv_sqrt @ A @ D_inv_sqrt

    # Eigenvalues and eigenvectors of L (sorted descending)
    eigenvalues, eigenvectors = linalg.eigh(L)
    eigenvalues = eigenvalues[::-1]
    eigenvectors = eigenvectors[:, ::-1]

    # Estimate k via the eigengap
    if k is None:
        gaps = eigenvalues[:max_k] - eigenvalues[1 : max_k + 1]
        k = int(np.argmax(gaps)) + 1

    X = eigenvectors[:, :k]

    #row-normalize X to form Y
    row_norms = np.linalg.norm(X, axis=1, keepdims=True)
    Y = np.where(row_norms > 0, X / row_norms, 0.0)

    #cluster rows of Y using K-means
    kmeans = KMeans(n_clusters=k, n_init=10, random_state=42)
    labels = kmeans.fit_predict(Y)

    return labels, k, eigenvalues, eigenvectors, A, nodes


def plot_results(name, graph, labels, k, eigenvectors, A, nodes):
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    fig.suptitle(f"{name} — Spectral Clustering (k = {k})", fontsize=14)

    # Fiedler vector
    fiedler = np.sort(eigenvectors[:, 1])
    axes[0].plot(fiedler, "o-", markersize=3)
    axes[0].axhline(0, color="gray", linestyle="--", alpha=0.6)
    axes[0].set_title("Sorted Fiedler Vector")
    axes[0].set_xlabel("Sorted Node")
    axes[0].set_ylabel("Eigenvector")
    axes[0].grid(True, alpha=0.3)

    # clustered graph
    pos = nx.spring_layout(graph, seed=42)
    cmap = plt.colormaps["tab10"]
    node_colors = [cmap(lbl) for lbl in labels]
    nx.draw(
        graph,
        pos=pos,
        nodelist=nodes,
        node_color=node_colors,
        node_size=30,
        edge_color="gray",
        alpha=0.8,
        ax=axes[1],
    )
    counts = np.bincount(labels, minlength=k)
    handles = [
        plt.Line2D(
            [0], [0], marker="o", color="w",
            markerfacecolor=cmap(c), markersize=8,
            label=f"Cluster {c} (n={counts[c]})"
        )
        for c in range(k)
    ]
    axes[1].legend(handles=handles, loc="best", frameon=True)
    axes[1].set_title("Clustered Graph")

    # affinity matrix reordered by cluster
    order = np.argsort(labels)
    A_reordered = A[np.ix_(order, order)]
    axes[2].imshow(A_reordered, cmap="Blues", interpolation="nearest")
    axes[2].set_title("Affinity Matrix")

    plt.tight_layout()
    plt.savefig(f"spectral_clustering_{name.replace('.dat', '')}.png", bbox_inches="tight")
    plt.show()


def main():
    datasets = [
        ("example1.dat", False),
        ("example2.dat", True),
    ]

    for path, has_weights in datasets:
        graph = load_graph(path, has_weights=has_weights)
        labels, k, eigenvalues, eigenvectors, A, nodes = spectral_clustering(graph)

        counts = np.bincount(labels)
        gaps = eigenvalues[:10] - eigenvalues[1:11]
        best_idx = int(np.argmax(gaps))

        print(f"=== {path} ===")
        print(f"Nodes: {len(nodes)}, Edges: {graph.number_of_edges()}")
        print(f"Estimated: k = {k}")
        print(f"Cluster sizes: {counts.tolist()}")
        print("Eigenvalues:", np.round(eigenvalues[:10], 4))
        print("Eigengaps (lambda_i - lambda_{i+1}):")
        for i, gap in enumerate(gaps):
            if i == best_idx:
                marker = "  <-- highest"
            else:
                marker = ""
            print(f"  lambda_{i + 1} - lambda_{i + 2} = {gap:.4f}{marker}")
        print()

        plot_results(path, graph, labels, k, eigenvectors, A, nodes)


if __name__ == "__main__":
    main()
