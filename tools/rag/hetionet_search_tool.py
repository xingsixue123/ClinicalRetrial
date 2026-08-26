"""
hetionet_search_tool.py

Wrapper class for fast querying of Hetionet knowledge graph stored as a NetworkX pickle.

Behavior:
Loads the graph from a predefined absolute path as a class variable (GRAPH_PATH).
get_direct_relations(node1_name, node2_name=None, cutoff=1) returns direct neighbor relations or short paths between two nodes.
search_single(node1_name, topk, cutoff) retrieves top-k neighbors of a single node with count of total found relations.
search_pair(node1_name, node2_name, topk, cutoff) retrieves top-k paths between two nodes with count of total paths.
Normalizes and matches node names using hetionet_utils functions to handle synonyms and consistent naming.
"""

import os
import sys
import pickle
import networkx as nx

project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.realpath(__file__))))
sys.path.insert(0, project_root)

from utils.hetionet_utils import match_node_name, normalize_name


class HetionetSearcher:
    """
    Wrapper for fast relation queries on Hetionet knowledge graph.
    Loads and stores the NetworkX graph, supports direct and short-path relation retrieval.
    """
    # Class variable: absolute path to graph pickle
    HETIONET_PATH = os.path.join(project_root, "data/hetionet")
    OUT_DIR = os.path.join(HETIONET_PATH, "data_hetionet_processed")
    GRAPH_PATH = os.path.join(OUT_DIR, "hetionet_graph.pkl")

    def __init__(self):
        """Initialize and load Hetionet graph from the predefined GRAPH_PATH."""
        graph_path = self.GRAPH_PATH
        if not os.path.exists(graph_path):
            raise FileNotFoundError(
                f"Graph pickle not found at {graph_path}. Please run hetionet_init.py first."
            )

        print(f"Loading Hetionet graph from {graph_path} ...")
        with open(graph_path, "rb") as f:
            self.G = pickle.load(f)
        print(f"Graph loaded successfully. Total nodes: {len(self.G)}, edges: {self.G.size()}")

    def get_direct_relations(self, node1_name, node2_name=None, cutoff=1):
        """
        Retrieve direct relations or short paths in the Hetionet graph.
        - If node2_name is None: return all neighbor relations for node1 up to cutoff hops.
        - If node2_name is provided: return all relation paths from node1 -> node2 within cutoff.
        """
        G = self.G
        node1_name = normalize_name(node1_name)
        node1_name = match_node_name(node1_name, G)

        if node1_name is None:
            return []

        results = []

        if node2_name:
            node2_name = normalize_name(node2_name)
            node2_name = match_node_name(node2_name, G)
            if node2_name is None:
                return []

            # Search all short paths
            for path in nx.all_simple_paths(G, source=node1_name, target=node2_name, cutoff=cutoff):
                edges = []
                for i in range(len(path) - 1):
                    start, end = path[i], path[i + 1]
                    edge_data = G.get_edge_data(start, end)
                    for key, attr in edge_data.items():
                        edges.append({
                            "from": start,
                            "to": end,
                            "edge_kind": attr.get("kind"),
                            "source_kind": G.nodes[start].get("kind"),
                            "target_kind": G.nodes[end].get("kind"),
                        })
                results.append(edges)
        else:
            # Direct neighbor relations
            for neighbor in nx.single_source_shortest_path_length(G, node1_name, cutoff=cutoff):
                if neighbor == node1_name:
                    continue
                edge_data = G.get_edge_data(node1_name, neighbor)
                for key, attr in edge_data.items():
                    results.append({
                        "from": node1_name,
                        "to": neighbor,
                        "edge_kind": attr.get("kind"),
                        "source_kind": G.nodes[node1_name].get("kind"),
                        "target_kind": G.nodes[neighbor].get("kind"),
                    })

        return results
    
    def search_single(self, node1_name, topk=10, cutoff=1):
        """Search neighbors of a single node, return topk results + total count."""
        results = self.get_direct_relations(node1_name, cutoff=cutoff)
        count = len(results)
        return results[:topk], count

    def search_pair(self, node1_name, node2_name, topk=10, cutoff=2):
        """Search paths between two nodes, return topk results + total count."""
        results = self.get_direct_relations(node1_name, node2_name, cutoff=cutoff)
        count = len(results)
        return results[:topk], count





    


