import difflib


def normalize_name(name):
    """Normalize node name (lowercase + strip)."""
    return name.strip().lower()

def match_node_name(name, G, prefer_kind=None):
    """
    Fuzzy match a given name to graph nodes.
    First, exact match. Then substring/prefix match. Returns None if not found.
    `prefer_kind` can restrict search to a node type, e.g., 'Compound'.
    """
    name_n = normalize_name(name)
    candidates = []
    for n, attr in G.nodes(data=True):
        if prefer_kind and attr.get("kind") != prefer_kind:
            continue
        if n == name_n:
            return n
        if name_n in n or n in name_n:
            candidates.append(n)
    if len(candidates) == 1:
        return candidates[0]
    elif candidates:

        best = difflib.get_close_matches(name_n, candidates, n=1)
        return best[0] if best else candidates[0]
    return None