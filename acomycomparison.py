import networkx as nx
import matplotlib.pyplot as plt
import random
import time
import numpy as np

# Random graph generation
def generate_random_graph(n_nodes=6, n_edges=10, seed=42):
    random.seed(seed)
    G = nx.Graph()
    nodes = [chr(65 + i) for i in range(n_nodes)]
    G.add_nodes_from(nodes)

    while G.number_of_edges() < n_edges:
        u, v = random.sample(nodes, 2)
        if u != v and not G.has_edge(u, v):
            weight = random.randint(1, 10)
            G.add_edge(u, v, weight=weight)
    return G

# Custom ACO Algorithm with Congestion & Feedback
def custom_aco_with_congestion_feedback(graph, start, end, congestion, feedback,
                                        n_ants=10, n_iterations=50, alpha=1, beta=2,
                                        evaporation_rate=0.5, Q=100):

    nodes = list(graph.nodes)
    node_idx = {node: i for i, node in enumerate(nodes)}
    idx_node = {i: node for node, i in node_idx.items()}
    n = len(nodes)

    dist = np.full((n, n), np.inf)
    for u, v, d in graph.edges(data=True):
        dist[node_idx[u], node_idx[v]] = d['weight']
        dist[node_idx[v], node_idx[u]] = d['weight']

    pheromone = np.ones((n, n))
    for i in range(n):
        for j in range(n):
            if dist[i][j] != np.inf:
                pheromone[i][j] = 1 / (1 + congestion[idx_node[i]] + congestion[idx_node[j]])

    best_paths = []
    best_length = np.inf

    for _ in range(n_iterations):
        all_paths = []
        all_lengths = []

        for _ in range(n_ants):
            path = []
            visited = set()
            current = node_idx[start]
            visited.add(current)
            path.append(current)

            while idx_node[current] != end:
                neighbors = [node_idx[v] for v in graph.neighbors(idx_node[current]) if node_idx[v] not in visited]
                if not neighbors:
                    break

                probs = []
                for j in neighbors:
                    tau = pheromone[current][j] ** alpha
                    eta = (1 / dist[current][j]) ** beta if dist[current][j] > 0 else 0
                    probs.append(tau * eta)

                probs = np.array(probs)
                probs /= np.sum(probs)
                next_node = np.random.choice(neighbors, p=probs)

                path.append(next_node)
                visited.add(next_node)
                current = next_node

            if idx_node[current] == end:
                length = sum(dist[path[i]][path[i+1]] for i in range(len(path)-1))
                all_paths.append(path)
                all_lengths.append(length)
                if length <= best_length:
                    best_paths.append((path, length))
                    best_length = length

        pheromone *= (1 - evaporation_rate)
        for path, length in zip(all_paths, all_lengths):
            for i in range(len(path) - 1):
                pheromone[path[i]][path[i+1]] += Q / length

    final_candidates = [p for p, l in best_paths if l == best_length]
    def feedback_score(p):
        return sum(feedback[idx_node[n]] for n in p)

    best_final_path = max(final_candidates, key=feedback_score)
    return [idx_node[i] for i in best_final_path], best_length

# Visualization
def visualize_graph(G, path=None, title="Graph"):
    plt.figure(figsize=(12, 9))  # Bigger canvas
    pos = nx.kamada_kawai_layout(G)  # Better spreading layout (try spring_layout with high k too)

    edge_labels = nx.get_edge_attributes(G, 'weight')
    path_edges = set((path[i], path[i+1]) for i in range(len(path)-1)) if path else set()

    edge_colors = ['red' if (u, v) in path_edges or (v, u) in path_edges else 'gray' for u, v in G.edges()]
    edge_widths = [2.5 if (u, v) in path_edges or (v, u) in path_edges else 1 for u, v in G.edges()]

    nx.draw_networkx_nodes(G, pos, node_color='skyblue', node_size=1200)
    nx.draw_networkx_edges(G, pos, edge_color=edge_colors, width=edge_widths)
    nx.draw_networkx_labels(G, pos, font_size=14, font_weight='bold')

    nx.draw_networkx_edge_labels(G, pos, edge_labels=edge_labels, font_size=12)
    plt.title(title, fontsize=16)
    plt.axis('off')
    plt.tight_layout()
    plt.show()

# Standard ACO
def standard_aco(graph, start, end):
    return custom_aco_with_congestion_feedback(graph, start, end,
                                               congestion={n: 0 for n in graph.nodes},
                                               feedback={n: 1 for n in graph.nodes})

# Comparison
def compare_algorithms():
    G = generate_random_graph(n_nodes=200, n_edges=250)
    nodes = list(G.nodes)
    start = input(f"Enter START node {nodes}: ").strip().upper()
    end = input(f"Enter END node {nodes}: ").strip().upper()
    if start not in nodes or end not in nodes:
        print("Invalid input nodes.")
        return

    congestion = {node: random.randint(0, 5) for node in G.nodes}
    feedback = {node: random.randint(1, 5) for node in G.nodes}

    print("\n--- Graph Weights ---")
    for u, v, d in G.edges(data=True):
        print(f"{u}-{v}: {d['weight']}")

    print("\n--- Congestion ---")
    print(congestion)

    print("\n--- Feedback ---")
    print(feedback)

    try:
        t1 = time.time()
        d_path = nx.dijkstra_path(G, start, end, weight='weight')
        d_len = nx.dijkstra_path_length(G, start, end, weight='weight')
        d_time = time.time() - t1
        total_feedback = sum(feedback[node] for node in d_path)
        print(f"\n🔵 Dijkstra Path: {d_path} | Cost: {d_len} | Time: {d_time:.4f}s | FeedBack: {total_feedback}")
    except:
        d_path = None

    try:
        t1 = time.time()
        b_path = nx.bellman_ford_path(G, start, end, weight='weight')
        b_len = nx.bellman_ford_path_length(G, start, end, weight='weight')
        b_time = time.time() - t1
        total_feedback = sum(feedback[node] for node in b_path)
        print(f"🟣 Bellman-Ford Path: {b_path} | Cost: {b_len} | Time: {b_time:.4f}s | FeedBack: {total_feedback}")
    except:
        b_path = None

    t1 = time.time()
    aco_path, aco_cost = standard_aco(G, start, end)
    aco_time = time.time() - t1
    total_feedback = sum(feedback[node] for node in aco_path)
    print(f"🐜 ACO Path: {aco_path} | Cost: {aco_cost:.2f} | Time: {aco_time:.4f}s | FeedBack: {total_feedback}")
    total_feedback = sum(feedback[node] for node in aco_path)

    t1 = time.time()
    custom_path, custom_cost = custom_aco_with_congestion_feedback(G, start, end, congestion, feedback)
    custom_time = time.time() - t1
    total_feedback = sum(feedback[node] for node in custom_path)
    print(f"🌟 Custom ACO Path: {custom_path} | Cost: {custom_cost:.2f} | Time: {custom_time:.4f}s | FeedBack: {total_feedback}")

    
    

    visualize_graph(G, d_path, "🔵 Dijkstra Path")
    visualize_graph(G, b_path, "🟣 Bellman-Ford Path")
    visualize_graph(G, aco_path, "🐜 ACO Path")
    visualize_graph(G, custom_path, "🌟 Custom ACO with Congestion & Feedback")

# Run the analysis
if __name__ == "__main__":
    compare_algorithms()


