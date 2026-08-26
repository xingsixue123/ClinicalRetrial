"""
Tool Wrapper: LLM-enhanced validation layer for RAG tools.

Provides validation + fallback for drug/disease/pubmed searches.
"""

import re
from typing import Dict, Optional, List
import os
import sys

cwd_path = os.path.dirname(os.path.realpath(__file__))
project_root = os.path.dirname(cwd_path)
sys.path.insert(0, project_root)


from tools.rag.drug_search_tool import DrugProfileTool
from tools.rag.disease_search_tool import DiseaseSearchTool
from tools.rag.pubmed_search_tool import PubMedSearcher


class ToolWrapper:
    """Wrapper for RAG tools with LLM validation and fallback generation."""
    
    # Entry-specific content requirements (for synthetic generation)
    ENTRY_REQUIREMENTS = {
        'toxicity': 'adverse effects, toxic doses, organ damage',
        'indication': 'diseases/conditions treated',
        'metabolism': 'enzymes (CYP450), metabolic pathways',
        'absorption': 'bioavailability, Tmax, food effects',
        'distribution': 'Vd, protein binding, tissue penetration',
        'excretion': 'renal/hepatic clearance, elimination',
        'description': 'chemical structure, drug class, mechanism',
        'clearance': 'clearance rate, elimination kinetics',
        'half_life': 'elimination half-life, dosing intervals'
    }
    
    def __init__(self, llm_agent, use_gpu: bool = True):
        """
        Args:
            llm_agent: LLMAgent instance for validation and fallback
            use_gpu: Use GPU for PubMed search (default True)
        """
        self.llm = llm_agent
        self.drug_tool = None  # Lazy init
        self.disease_tool = None  # Lazy init
        self.pubmed_tool = None  # Lazy init
        self.use_gpu = use_gpu
    
    def search_drug(
        self,
        query_drugname: str,
        entry: str = 'toxicity'
    ) -> Optional[Dict[str, str]]:
        """
        Search drug profile with name validation and fallback.
        
        Args:
            query_drugname: Drug name to search
            entry: Profile field (toxicity/indication/metabolism/etc)
            
        Returns:
            Dict with: drug_name, matched_name, score, entry_text, is_synthetic
            None if drug not found
        """
        # Lazy init
        if self.drug_tool is None:
            self.drug_tool = DrugProfileTool()
        
        # Retrieve from database
        result = self.drug_tool.get_profile(query=query_drugname, lookup_type='fuzzy')
        
        if result is None:
            print(f"⚠ Drug not found: {query_drugname}")
            return None
        
        matched_name = result['matched_name']
        score = result['score']
        
        # Extract entry
        entry_text = result['profile'].get(entry, "")
        
        if not entry_text or not isinstance(entry_text, str) or not entry_text.strip():
            print(f"⚠ No '{entry}' data for {matched_name}")
            return None
        
        # Validate name match (synonyms OK)
        is_match = self._validate_drug_name(query_drugname, matched_name)
        
        # Fallback if bad match
        is_synthetic = False
        if not is_match:
            print(f"  → Name mismatch, generating synthetic {entry}...")
            entry_text = self._generate_synthetic_drug_entry(
                drug_name=matched_name,
                entry=entry
            )
            is_synthetic = True
        
        return {
            'drug_name': result['drug_name'],
            'matched_name': matched_name,
            'score': score,
            'entry': entry,
            'entry_text': entry_text,
            'is_synthetic': is_synthetic
        }
    
    def search_disease(
        self,
        disease_name: str
    ) -> Optional[Dict[str, str]]:
        """
        Search disease info with name validation and fallback.
        
        Args:
            disease_name: Disease name to search in database
            
        Returns:
            Dict with: disease_name, matched_name, score, related_text, is_synthetic
            None if disease not found
        """
        # Lazy init
        if self.disease_tool is None:
            self.disease_tool = DiseaseSearchTool()
        
        # Retrieve from database
        result = self.disease_tool.retrieve_disease(query=disease_name, lookup_type='fuzzy', top_k=1)
        
        if result is None:
            print(f"⚠ Disease not found: {disease_name}")
            return None
        
        matched_name = result['disease_name']
        score = result.get('score', 1.0)  # Some tools may not return score
        related_text = result['related_text']
        
        if not related_text or not isinstance(related_text, str) or not related_text.strip():
            print(f"⚠ No related_text for {matched_name}")
            return None
        
        # Validate name match
        is_match = self._validate_disease_name(disease_name, matched_name)
        
        is_synthetic = False
        
        if not is_match:
            # Name mismatch → generate synthetic
            print(f"  → Name mismatch, generating synthetic...")
            related_text = self._generate_synthetic_disease(disease_name)
            is_synthetic = True
        else:
            # Name match → truncate to ~500 tokens if long
            # Approximate: 1 token ≈ 0.75 words, so 500 tokens ≈ 375 words
            words = related_text.split()
            if len(words) > 375:
                related_text = ' '.join(words[:375]) + "..."
        
        return {
            'disease_name': result['disease_name'],
            'matched_name': matched_name,
            'score': score,
            'related_text': related_text,
            'is_synthetic': is_synthetic
        }
    
    def search_pubmed_refs(
        self,
        query: str,
        pmid_list: List[str]
    ) -> Optional[Dict[str, str]]:
        """
        Search PubMed by reference list and select most relevant paper.
        
        Args:
            query: Query to find relevant paper (e.g., "Dexmedetomidine experiment design")
            pmid_list: List of PMIDs to search
            
        Returns:
            Dict with: pmid, abstract, date, is_relevant
            None if no relevant paper found
        """
        # Lazy init
        if self.pubmed_tool is None:
            self.pubmed_tool = PubMedSearcher(use_gpu=self.use_gpu, quantize=True)
        
        # Retrieve all abstracts
        abstracts = []
        for pmid in pmid_list:
            result = self.pubmed_tool.search_by_pmid(pmid)
            if result:
                abstracts.append({
                    'pmid': pmid,
                    'abstract': result['abstract'],
                    'date': result.get('date_completed', 'N/A')
                })
        
        if not abstracts:
            print(f"⚠ No valid PMIDs found in reference list")
            return None
        
        # LLM selects most relevant (check first 30 words)
        selected = self._select_relevant_paper(query, abstracts)
        
        if selected is None:
            print(f"  → No relevant paper found in references")
            return None
        
        return {
            'pmid': selected['pmid'],
            'abstract': selected['abstract'],
            'date': selected['date'],
            'is_relevant': True
        }
    
    def search_pubmed_semantic(
        self,
        query: str,
        date_before: str,
        top_k: int = 2
    ) -> Optional[Dict[str, str]]:
        """
        Semantic search in PubMed with validation.
        
        Args:
            query: Semantic query (e.g., "sustained severe hypertension diagnosis")
            date_before: Date cutoff (YYYY-MM-DD)
            top_k: Number of top results to retrieve (default 2)
            
        Returns:
            Dict with: pmid, abstract, score, date, is_synthetic
            None if search fails
        """
        # Lazy init
        if self.pubmed_tool is None:
            self.pubmed_tool = PubMedSearcher(use_gpu=self.use_gpu, quantize=True)
        
        # Semantic search
        results = self.pubmed_tool.search_semantic(query, date_before=date_before, limit=top_k)
        
        if not results:
            print(f"⚠ No PubMed results found for query: {query}")
            return None
        
        # Validate top results (check first 30 words)
        for i, result in enumerate(results[:top_k]):
            is_relevant = self._validate_pubmed_abstract(query, result['abstract'])
            
            if is_relevant:
                print(f"  ✓ Top-{i+1} is relevant")
                return {
                    'pmid': result['pmid'],
                    'abstract': result['abstract'],
                    'score': result['score'],
                    'date': result.get('date_completed', 'N/A'),
                    'is_synthetic': False
                }
        
        # All top-k failed → LLM fallback
        print(f"  → Top-{top_k} not relevant, generating synthetic...")
        synthetic_abstract = self._generate_synthetic_pubmed(query)
        
        return {
            'pmid': 'SYNTHETIC',
            'abstract': synthetic_abstract,
            'score': 0.0,
            'date': 'N/A',
            'is_synthetic': True
        }
    
    def _validate_drug_name(
        self,
        query_name: str,
        matched_name: str
    ) -> bool:
        """
        Validate if matched drug is the queried drug (handles synonyms).
        ~70 tokens total.
        
        Returns:
            True if valid match
        """
        prompt = f"""Query: {query_name}
Match: {matched_name}

Same drug? (synonyms OK)
<r>yes|no</r>"""

        response = self.llm.chat(prompt)
        
        # Parse
        match = re.search(r'<r>(.*?)</r>', response, re.IGNORECASE)
        if not match:
            return False
        
        return match.group(1).strip().lower() in ['yes', 'true']
    
    def _generate_synthetic_drug_entry(
        self,
        drug_name: str,
        entry: str
    ) -> str:
        """
        Generate synthetic entry text for drug.
        ~200 tokens total.
        
        Returns:
            Synthetic entry text
        """
        requirements = self.ENTRY_REQUIREMENTS.get(entry, 'relevant medical info')
        
        prompt = f"""Generate {entry} for {drug_name}.
Include: {requirements}
3-4 sentences, medically accurate.
<r>text here</r>"""

        response = self.llm.chat(prompt)
        
        # Parse
        match = re.search(r'<r>(.*?)</r>', response, re.DOTALL)
        if not match:
            return f"N/A"
        
        return match.group(1).strip()
    
    def _validate_disease_name(
        self,
        query_name: str,
        matched_name: str
    ) -> bool:
        """
        Validate if matched disease is the queried disease (handles synonyms).
        ~50 tokens total.
        
        Returns:
            True if valid match
        """
        prompt = f"""Query: {query_name}
Match: {matched_name}

Same disease? (synonyms OK)
<r>yes|no</r>"""

        response = self.llm.chat(prompt)
        
        # Parse
        match = re.search(r'<r>(.*?)</r>', response, re.IGNORECASE)
        if not match:
            return False
        
        return match.group(1).strip().lower() in ['yes', 'true']
    
    def _generate_synthetic_disease(
        self,
        disease_name: str
    ) -> str:
        """
        Generate synthetic disease text for disease_name.
        ~200 tokens total.
        
        Args:
            disease_name: Disease name
            
        Returns:
            Synthetic disease text
        """
        prompt = f"""Generate disease info for: {disease_name}

Include: symptoms, risk factors, treatment overview
3-5 sentences, medically accurate.
<r>text here</r>"""

        response = self.llm.chat(prompt)
        
        # Parse
        match = re.search(r'<r>(.*?)</r>', response, re.DOTALL)
        if not match:
            return f"N/A"
        
        return match.group(1).strip()
    
    def _select_relevant_paper(
        self,
        query: str,
        abstracts: List[Dict]
    ) -> Optional[Dict]:
        """
        Select 1-2 most relevant papers from reference list.
        ~100 tokens total.
        
        Args:
            query: Query string
            abstracts: List of dicts with pmid, abstract, date
            
        Returns:
            Selected paper dict or None if none relevant
        """
        # Build abstracts preview (first 30 words each)
        previews = []
        for i, item in enumerate(abstracts):
            words = item['abstract'].split()[:30]
            preview = ' '.join(words) + "..."
            previews.append(f"{i}. PMID:{item['pmid']} - {preview}")
        
        previews_text = "\n".join(previews)
        
        prompt = f"""Query: {query}

Papers:
{previews_text}

Select 1-2 most relevant PMIDs (comma-separated).
If none relevant: "none"
<r>0,1 or none</r>"""

        response = self.llm.chat(prompt)
        
        # Parse
        match = re.search(r'<r>(.*?)</r>', response, re.IGNORECASE)
        if not match:
            return None
        
        selection = match.group(1).strip().lower()
        
        if selection == 'none':
            return None
        
        # Parse indices
        try:
            indices = [int(x.strip()) for x in selection.split(',')]
            # Return first selected
            if indices and 0 <= indices[0] < len(abstracts):
                return abstracts[indices[0]]
        except:
            pass
        
        return None
    
    def _validate_pubmed_abstract(
        self,
        query: str,
        abstract: str
    ) -> bool:
        """
        Validate if abstract is relevant to query (first 30 words).
        ~50 tokens total.
        
        Returns:
            True if relevant
        """
        # First 30 words
        words = abstract.split()[:30]
        preview = ' '.join(words) + "..."
        
        prompt = f"""Query: {query}
Abstract: {preview}

Relevant?
<r>yes|no</r>"""

        response = self.llm.chat(prompt)
        
        # Parse
        match = re.search(r'<r>(.*?)</r>', response, re.IGNORECASE)
        if not match:
            return False
        
        return match.group(1).strip().lower() in ['yes', 'true']
    
    def _generate_synthetic_pubmed(
        self,
        query: str
    ) -> str:
        """
        Generate synthetic abstract for query.
        ~200 tokens total.
        
        Returns:
            Synthetic abstract text
        """
        prompt = f"""Generate answer for: {query}

3-5 sentences, scientifically accurate.
<r>text here</r>"""

        response = self.llm.chat(prompt)
        
        # Parse
        match = re.search(r'<r>(.*?)</r>', response, re.DOTALL)
        if not match:
            return f"N/A"
        
        return match.group(1).strip()


# # Example usage and token count test
# if __name__ == '__main__':
#     import os
#     from agents.LLM_Agent import LLMAgent
    
#     # Initialize LLM agent
#     llm_agent = LLMAgent(
#         model="gpt-4o-mini",
#         temperature=0.7,
#         system_prompt="You are a medical validation assistant."
#     )
    
#     # Get disease DB path (adjust as needed)
#     project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
#     disease_db_path = os.path.join(project_root, "data", "disease", "combined_disease_database.pt")
    
#     # Initialize wrapper
#     wrapper = ToolWrapper(llm_agent, disease_db_path=disease_db_path)
    
#     print("="*80)
#     print("TOOL WRAPPER TEST: DRUG + DISEASE SEARCH")
#     print("="*80)
    
#     # ===== DRUG SEARCH TESTS =====
#     print("\n" + "="*80)
#     print("DRUG SEARCH TESTS")
#     print("="*80)
    
#     test_drugs = [
#         ("cisplatin", "toxicity"),
#         ("fenretinide", "indication"),
#         ("Abacavir sulfate", "metabolism"),  # Low score match - should trigger synthetic
#     ]
    
#     for drug_name, entry in test_drugs:
#         print(f"\n--- Testing: {drug_name} ({entry}) ---")
        
#         result = wrapper.search_drug(drug_name, entry=entry)
        
#         if result:
#             print(f"✓ Drug: {result['drug_name']}")
#             print(f"  Matched: {result['matched_name']} (score={result['score']:.3f})")
#             print(f"  Synthetic: {result['is_synthetic']}")
#             print(f"  Text preview: {result['entry_text'][:120]}...")
#         else:
#             print("✗ No result")
    
#     # ===== DISEASE SEARCH TESTS =====
#     print("\n" + "="*80)
#     print("DISEASE SEARCH TESTS")
#     print("="*80)
    
#     test_diseases = [
#         "Type 2 diabetes",
#         "Preeclampsia",
#         "Hypertension",
#     ]
    
#     for disease_name in test_diseases:
#         print(f"\n--- Testing: {disease_name} ---")
        
#         result = wrapper.search_disease(disease_name)
        
#         if result:
#             print(f"✓ Disease: {result['disease_name']}")
#             print(f"  Matched: {result['matched_name']}")
#             print(f"  Synthetic: {result['is_synthetic']}")
#             print(f"  Text preview: {result['related_text'][:150]}...")
#         else:
#             print("✗ No result")
    
#     # ===== PUBMED SEARCH TESTS =====
#     print("\n" + "="*80)
#     print("PUBMED SEARCH TESTS")
#     print("="*80)
    
#     # Test 1: Reference search
#     print("\n--- Test 1: Reference Search ---")
#     pmid_list = ['19735334', '27250658', '26201718', '25528350', '20116842']
#     query_ref = "Dexmedetomidine experiment design"
    
#     result = wrapper.search_pubmed_refs(query_ref, pmid_list)
#     if result:
#         print(f"✓ Selected PMID: {result['pmid']}")
#         print(f"  Date: {result['date']}")
#         print(f"  Abstract preview: {result['abstract']}...")
#     else:
#         print("✗ No relevant paper found")
    
#     # Test 2: Semantic search
#     print("\n--- Test 2: Semantic Search ---")
#     query_sem = "sustained severe hypertension diagnosis criteria"
#     date_before = "2025-08-21"
    
#     result = wrapper.search_pubmed_semantic(query_sem, date_before=date_before, top_k=2)
#     if result:
#         print(f"✓ PMID: {result['pmid']}")
#         print(f"  Synthetic: {result['is_synthetic']}")
#         print(f"  Score: {result['score']}")
#         print(f"  Abstract preview: {result['abstract']}...")
#     else:
#         print("✗ No result")
    
#     # Print token statistics
#     print("\n" + "="*80)
#     print("TOKEN USAGE STATISTICS")
#     print("="*80)
#     stats = llm_agent.get_statistics()
    
#     print(stats)