"""
disease_search_tool.py

This module provides functionality to search for disease information based on encoded embeddings.
It supports both exact and fuzzy search methods.
"""

import torch
from typing import List, Dict
import os
import sys
seed = 0
# Python builtin
torch.manual_seed(seed)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

cwd_path = os.path.dirname(os.path.realpath(__file__))
project_root = os.path.dirname(os.path.dirname(cwd_path))
sys.path.insert(0, project_root)

from utils.similarity_search import fuzzy_search_rapidfuzz

class DiseaseSearchTool:
    def __init__(self):
        
        combined_db_path = os.path.join(project_root, "data/disease/combined_disease_database.pt")
        self.combined_db = torch.load(combined_db_path)
        self.embeddings = self.combined_db['embeddings']
        self.disease_names = self.combined_db['disease_names']
        self.texts = self.combined_db['texts']
        
        self.disease_name_list = list(set(self.disease_names))  # Unique disease names

        print(f"Loaded {len(self.disease_names)} disease entries.")

    def _exact_lookup(self, query: str) -> List[str]:
        q = query.strip().lower()
        if q in self.disease_name_list:
            return [q]
        return []

    def _fuzzy_lookup(self, query: str, n_matches: int = 1) -> Dict[float, List[str]]:
        return fuzzy_search_rapidfuzz(query, self.disease_name_list, n_matches)

    def retrieve_disease(self, query: str, lookup_type: str = 'exact', top_k: int = 1):
        if not query or not str(query).strip():
            raise ValueError("Query must be a non-empty string")

        if lookup_type == 'exact':
            possible = self._exact_lookup(query)
            if not possible:
                print(f"Disease '{query}' not found with exact match.")
                return None
            return self._fetch_disease_info(possible[0])

        elif lookup_type == 'fuzzy':
            groups = self._fuzzy_lookup(query, n_matches=top_k)
            if not groups:
                print(f"Disease '{query}' not found in top {top_k} fuzzy matches.")
                return None

            # Take the top score group
            top_score = max(groups.keys())
            top_group = groups[top_score]

            if top_k == 1:
                return self._fetch_disease_info(top_group[0])

            return groups

        else:
            print(f"Unknown lookup type: {lookup_type}")
            return None

    def _fetch_disease_info(self, disease_name: str):
        """Fetch full information for the given disease name."""

        indices = [i for i, name in enumerate(self.disease_names) if name.lower() == disease_name.lower()]

        # Assuming you want to return the first match info and can extend this as needed
        index = indices[0]
        return {
            'disease_name': disease_name,
            'related_text': self.texts[index],
            'embedding': self.embeddings[index],
        }




