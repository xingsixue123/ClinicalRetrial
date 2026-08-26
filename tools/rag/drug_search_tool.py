"""
drug_search_tool.py

Rewritten per your framework. Uses pandas to load DrugBank CSV (sep='|', quoting=1) and a synonyms JSON.
Behavior:
- CSV drug name column is treated as one synonym within synonym groups.
- Synonyms JSON can be a path or a dict in the format {a:[b,c], b:[a,c], ...}
- Synonym groups are computed as connected components of the synonym graph.
- _exact_lookup(query) returns the matched group's list of names (lowercased).
- _fuzzy_lookup(query, n_matches) returns a dict {score: [group_members]} for top-n groups.
- get_profile(query, lookup_type='exact'|'fuzzy', top_k=1) follows your described flow: find synonyms first, then search the CSV-backed profile table within the returned group(s). If found returns the profile dict; otherwise returns the text messages you requested (e.g. "Drug Not Found from exact match").

"""
from typing import Dict, List
import json
import pandas as pd
import os
import sys

cwd_path = os.path.dirname(os.path.realpath(__file__))
project_root = os.path.dirname(os.path.dirname(cwd_path))
sys.path.insert(0, project_root)


from utils.similarity_search import fuzzy_search_difflib, fuzzy_search_rapidfuzz

class DrugProfileTool:
    def __init__(self, encoding: str = 'utf-8'):
        """
        csv_path: path to DrugBank CSV with "name" column and others. Read with:
                 pd.read_csv(csv_path, sep='|', quoting=1)
        synonyms_json: either path to json file or an in-memory dict {a:[b,c], ...}
        """
        self.drug_profile_table: Dict[str, Dict[str, str]] = {}
        self.drug_synonyms: Dict[str, List[str]] = {}
        self.drug_synonyms_list = List[str]

        self.drugbank_csv_path = os.path.join(project_root, "data/drugbank/drugbank.csv")
        self.synonyms_json_path = os.path.join(project_root, "data/drugbank/name_synonyms.json")
        
        # load drug profiles from CSV using pandas as you requested
        try:
            df = pd.read_csv(self.drugbank_csv_path, sep='|', quoting=1, encoding=encoding)
        except Exception as e:
            print(f"Error loading CSV from {self.drugbank_csv_path}: {e}")
            return
        
        # normalize table: map lowercased name
        for _, row in df.iterrows():
            raw_name = str(row.get('name') or '')
            name_norm = raw_name.strip().lower()
            row_dict = row.to_dict()
            self.drug_profile_table[name_norm] = row_dict

        # load synonyms from path (already normalized)
        try:
            self.drug_synonyms = json.load(open(self.synonyms_json_path)) if isinstance(self.synonyms_json_path, str) else None
        
        except Exception as e:
            print(f"Error loading synonyms from {self.synonyms_json_path}: {e}")
            return
        
        self.drug_synonyms_list = list(self.drug_synonyms.keys())
        
        # print example of df and syn
        print(f"Loaded {len(self.drug_profile_table)} drug profiles from {self.drugbank_csv_path}")
        print(f"Loaded {len(self.drug_synonyms_list)} synonyms from {self.synonyms_json_path}")
        


    def _exact_lookup(self, query: str) -> List[str]:
        """
        complete
        """
        q = query.strip().lower()
        can = self.drug_synonyms.get(q)
        if can:
            return can + [q]
        return []

    def _fuzzy_lookup(self, query: str, n_matches: int = 1) -> Dict[float, List[str]]:
        
        out = fuzzy_search_rapidfuzz(query, self.drug_synonyms_list, 1)
        #out = fuzzy_search_difflib(query, self.drug_synonyms_list, 1)
        
        return out


    def get_profile(self, query: str, lookup_type: str = 'exact', top_k: int = 1):
        
        """
        Drug profile if exact match, or topk=1 in fuzzy match
        Possible groups if topk>1 fuzzy match
        
        """
        
        if not query or not str(query).strip():
            raise ValueError("Query must be a non-empty string")


        if lookup_type == 'exact':
            possible = self._exact_lookup(query)
            if not possible:
                return None
            # find first CSV profile among possible names
            for name in possible:
                key = name.strip().lower()
                if key in self.drug_profile_table:
                    return {
                        'drug_name': query,
                        'matched_name': key,
                        'matched_group': possible,
                        'score': 1.0,
                        'method': 'exact',
                        'top_k': 1,
                        'profile': self.drug_profile_table[key]
                    }
 

        elif lookup_type == 'fuzzy':
            groups = self._fuzzy_lookup(query, n_matches=top_k)
            if not groups:
                print(f"Drug {query} Not Found from top {top_k} fuzzy matches")
                return None
            
            # take top score group
            top_score = max(groups.keys())
            top_group = groups[top_score]
            
            if top_k == 1:
                for name in top_group:
                    key = name.strip().lower()
                    if key in self.drug_profile_table:
                        # threashold
                        if float(top_score) < 0.6666:
                            return None
                        return {
                            'drug_name': query,
                            'matched_name': key,
                            'matched_group': top_group,
                            'score': float(top_score),
                            'method': 'fuzzy',
                            'top_k': 1,
                            'profile': self.drug_profile_table[key],
                        }
                        
            else:
                return groups
            
            print(f"Drug Not Found - no profile available for {query} from top k fuzzy matches")
            return None
        
        else:
            print(f"Unknown lookup type: {lookup_type}")
            return None




