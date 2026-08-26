# hetionet_init.py
import json
import os
from tqdm import tqdm
import pandas as pd
import networkx as nx
import pickle
import sys

project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.realpath(__file__))))
sys.path.insert(0, project_root)
from utils.hetionet_utils import match_node_name, normalize_name  

HETIONET_PATH = os.path.join(os.path.dirname(__file__), "../../data/hetionet")
HETIONET_PATH = os.path.abspath(HETIONET_PATH)


RAW_JSON = os.path.join(HETIONET_PATH, "raw/hetionet-v1.0.json")
OUT_DIR = os.path.join(HETIONET_PATH, "data_hetionet_processed")
os.makedirs(OUT_DIR, exist_ok=True)

def load_hetionet_json(path=RAW_JSON):
    """Load Hetionet JSON file."""
    with open(path, 'r', encoding='utf-8') as f:
        return json.load(f)

def build_graph(he_json, save_pickle=True):
    """
    Build a directed multi-graph (MultiDiGraph) from Hetionet JSON.
    Preserve node attributes (kind, id, name) and edge attributes (kind, direction).
    Returns: G, node_df, edge_df
    """
    nodes = he_json.get("nodes", [])
    edges = he_json.get("edges", [])

    # Process nodes
    node_rows = []
    for n in nodes:
        node_rows.append({
            "kind": n.get("kind"),
            "id": n.get("identifier"),
            "name": n.get("name")
        })
    node_df = pd.DataFrame(node_rows)
    # Normalize node names for matching
    node_df["name_norm"] = node_df["name"].astype(str).str.lower().str.strip()

    # Process edges
    edge_rows = []
    for e in edges:
        src = e.get("source_id")
        tgt = e.get("target_id")
        if isinstance(src, (list, tuple)) and isinstance(tgt, (list, tuple)):
            src_kind, src_id = src
            tgt_kind, tgt_id = tgt
        else:
            src_kind, src_id = e.get("source_kind"), e.get("source_id")
            tgt_kind, tgt_id = e.get("target_kind"), e.get("target_id")
        edge_rows.append({
            "kind": e.get("kind"),
            "direction": e.get("direction"),
            "source_kind": src_kind,
            "source_id": src_id,
            "target_kind": tgt_kind,
            "target_id": tgt_id
        })
    edge_df = pd.DataFrame(edge_rows)

    # Map (kind, id) -> normalized name
    node_map = {(r['kind'], r['id']): r['name_norm'] for _, r in node_df.iterrows()}

    # Create MultiDiGraph to preserve multiple edges & direction
    G = nx.MultiDiGraph()
    for _, r in node_df.iterrows():
        G.add_node(r['name_norm'], kind=r['kind'], original_id=r['id'], display_name=r['name'])

    # Add edges
    missing = 0
    for _, e in tqdm(edge_df.iterrows(), total=edge_df.shape[0], desc="Adding edges"):
        sk, si = e['source_kind'], e['source_id']
        tk, ti = e['target_kind'], e['target_id']
        sname = node_map.get((sk, si))
        tname = node_map.get((tk, ti))
        if sname is None or tname is None:
            missing += 1
            continue
        G.add_edge(sname, tname, kind=e['kind'], direction=e['direction'],
                   source_kind=sk, target_kind=tk)

    # Save pickle
    if save_pickle:
        with open(os.path.join(OUT_DIR, "hetionet_graph.pkl"), "wb") as f:
            pickle.dump(G, f)
    print(f"Graph built. Nodes: {G.number_of_nodes()}, Edges: {G.number_of_edges()}, missing edges: {missing}")

    # Save CSVs for inspection
    node_df.to_csv(os.path.join(OUT_DIR, "nodes.csv"), index=False)
    edge_df.to_csv(os.path.join(OUT_DIR, "edges_raw.csv"), index=False)

    return G, node_df, edge_df

def load_graph(pickle_path=os.path.join(OUT_DIR, "hetionet_graph.pkl")):
    """Load Hetionet graph from pickle."""
    with open(pickle_path, "rb") as f:
        return pickle.load(f)


# ---------- Intermediate datasets ----------

def extract_derived_tables(G):
    """
    Generate derived tables for fast lookups and scoring:
      - drug_sideeffects.csv: drug -> side effect
      - drug_anatomy.csv: drug -> anatomy
      - drug_targets.csv: drug -> gene
      - disease_genes.csv: disease -> gene
      - gene_pathways.csv: gene -> pathway
    """
    rows_se = []
    rows_an = []
    rows_targets = []
    rows_disease_gene = []
    rows_gene_pathway = []

    for u, v, k, data in G.edges(keys=True, data=True):
        ekind = data.get("kind", "").lower()
        sk = (data.get("source_kind") or G.nodes[u].get("kind", "")).lower()
        tk = (data.get("target_kind") or G.nodes[v].get("kind", "")).lower()

        # Drug <-> Side Effect
        if (sk in ["compound", "drug", "chemical"] and tk in ["side effect", "side_effect", "phenotype", "symptom"]) or \
           (sk in ["compound"] and "side" in ekind and "effect" in ekind):
            rows_se.append({"drug": u, "side_effect": v, "edge_kind": ekind})
        # Drug -> Anatomy
        if sk in ["compound"] and tk in ["anatomy"]:
            rows_an.append({"drug": u, "anatomy": v, "edge_kind": ekind})
        # Drug -> Gene (targets)
        if sk in ["compound"] and tk in ["gene", "protein"]:
            rows_targets.append({"drug": u, "gene": v, "edge_kind": ekind})
        # Disease -> Gene
        if sk in ["disease"] and tk in ["gene", "protein"]:
            rows_disease_gene.append({"disease": u, "gene": v, "edge_kind": ekind})
        # Gene -> Pathway
        if sk in ["gene"] and tk in ["pathway", "biological process"]:
            rows_gene_pathway.append({"gene": u, "pathway": v, "edge_kind": ekind})
        # Reverse gene->disease edge
        if sk in ["gene"] and tk in ["disease"]:
            rows_disease_gene.append({"disease": v, "gene": u, "edge_kind": ekind})

    pd.DataFrame(rows_se).drop_duplicates().to_csv(os.path.join(OUT_DIR, "drug_sideeffects.csv"), index=False)
    pd.DataFrame(rows_an).drop_duplicates().to_csv(os.path.join(OUT_DIR, "drug_anatomy.csv"), index=False)
    pd.DataFrame(rows_targets).drop_duplicates().to_csv(os.path.join(OUT_DIR, "drug_targets.csv"), index=False)
    pd.DataFrame(rows_disease_gene).drop_duplicates().to_csv(os.path.join(OUT_DIR, "disease_genes.csv"), index=False)
    pd.DataFrame(rows_gene_pathway).drop_duplicates().to_csv(os.path.join(OUT_DIR, "gene_pathways.csv"), index=False)
    print("Derived tables saved to", OUT_DIR)

# ---------- Path search and scoring ----------

def path_to_structured(path_nodes, G):
    """
    Convert a path to structured format:
      - nodes: list with kind and display_name
      - edges: list of edge kinds between consecutive nodes
    """
    structured = {"nodes": [], "edges": []}
    for i, n in enumerate(path_nodes):
        na = G.nodes[n]
        structured["nodes"].append({"name": n, "display_name": na.get("display_name"), "kind": na.get("kind")})
        if i < len(path_nodes) - 1:
            edge_kinds = [data.get("kind", "") for key, data in G[n][path_nodes[i+1]].items()]
            structured["edges"].append(edge_kinds)
    return structured





if __name__ == "__main__":
    
    graph_pickle = os.path.join(OUT_DIR, "hetionet_graph.pkl")

    # Load Hetionet Graph
    if os.path.exists(graph_pickle):
        print("Graph pickle exists. Loading...")
        with open(graph_pickle, "rb") as f:
            G = pickle.load(f)
        node_df = pd.read_csv(os.path.join(OUT_DIR, "nodes.csv"))
        edge_df = pd.read_csv(os.path.join(OUT_DIR, "edges_raw.csv"))
    else:
        print("Loading Hetionet JSON...")
        he = load_hetionet_json(RAW_JSON)
        print("Building graph (this may take a few minutes)...")
        G, node_df, edge_df = build_graph(he, save_pickle=True)

    # Generate derived tables if missing
    derived_tables = ["drug_sideeffects.csv", "drug_anatomy.csv", "drug_targets.csv",
                      "disease_genes.csv", "gene_pathways.csv"]
    missing_tables = [t for t in derived_tables if not os.path.exists(os.path.join(OUT_DIR, t))]
    if missing_tables:
        print(f"Derived tables missing ({missing_tables}), extracting...")
        extract_derived_tables(G)
    else:
        print("All derived tables already exist. Skipping extraction.")




    "Test Example fast relation retrieval:"
    
    
    # def get_direct_relations(G, node1_name, node2_name=None, cutoff=1):
    #     """
    # Fast retrieval of direct relations or short paths.
    # If node2_name is provided, returns relations connecting node1 -> node2 within cutoff steps.
    # Otherwise, returns all neighbors of node1 up to cutoff.
    # """
    #     node1_name = normalize_name(node1_name)
    #     node1_name = match_node_name(node1_name, G)

    #     if node1_name is None:
    #         return []

    #     results = []

    #     if node2_name:
    #         node2_name = normalize_name(node2_name)
    #         node2_name = match_node_name(node2_name, G)
    #         if node2_name is None:
    #             return []

    #         # Use BFS to find short paths, avoids enumerating everything
    #         for path in nx.all_simple_paths(G, source=node1_name, target=node2_name, cutoff=cutoff):
    #             print(path)
    #             edges = []
    #             for i in range(len(path)-1):
    #                 start, end = path[i], path[i+1]
    #                 edge_data = G.get_edge_data(start, end)
    #                 for key, attr in edge_data.items():
    #                     edges.append({
    #                         "from": start,
    #                         "to": end,
    #                         "edge_kind": attr.get("kind"),
    #                         "source_kind": G.nodes[start].get("kind"),
    #                         "target_kind": G.nodes[end].get("kind")
    #                     })
    #             results.append(edges)
    #     else:
    #         # Just list neighbors up to cutoff
    #         for neighbor in nx.single_source_shortest_path_length(G, node1_name, cutoff=cutoff):
    #             if neighbor == node1_name:
    #                 continue
    #             edge_data = G.get_edge_data(node1_name, neighbor)
    #             for key, attr in edge_data.items():
    #                 results.append({
    #                     "from": node1_name,
    #                     "to": neighbor,
    #                     "edge_kind": attr.get("kind"),
    #                     "source_kind": G.nodes[node1_name].get("kind"),
    #                     "target_kind": G.nodes[neighbor].get("kind")
    #                 })

    #     return results
    
    
    # drug_example = "risperidone"
    # disease_example = "schizophrenia"

    # try:
    #     from pprint import pprint

    #     print(f"\nDirect relations for {drug_example}:")
    #     drug_relations = get_direct_relations(G, drug_example, cutoff=1)
    #     pprint(drug_relations[:10])  # show first 10

    #     print(f"\nDirect relations between {drug_example} and {disease_example}:")
    #     drug_disease_relations = get_direct_relations(G, drug_example, disease_example, cutoff=2)
    #     pprint(drug_disease_relations)

    #     print(f"\nDirect relations for {disease_example}:")
    #     disease_relations = get_direct_relations(G, disease_example, cutoff=1)
    #     pprint(disease_relations[:10])  # show first 10

    # except Exception as e:
    #     print("Relation retrieval error:", e)

    # print("\nDone.")
