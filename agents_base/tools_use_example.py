import os
import sys
import time

cwd_path = os.path.dirname(os.path.realpath(__file__))
project_root = os.path.dirname(cwd_path)
sys.path.insert(0, project_root)

print(f"project_root: {project_root}")

from tools.rag.drug_search_tool import DrugProfileTool
from tools.rag.faers_dataset_tool import FaersDataset
from tools.rag.hetionet_search_tool import HetionetSearcher
from tools.rag.disease_search_tool import DiseaseSearchTool
from tools.rag.pubmed_search_tool import PubMedSearcher


def disease_search_tool_test():
    
    print("Test Disease Search Tool")

    # Assuming the combined database is saved at 'combined_disease_database.pt'
    db_path = os.path.join(project_root, "data", "disease", "combined_disease_database.pt")
    disease_search_tool = DiseaseSearchTool()

    # List of disease queries for testing
    disease_names = [
        "Type 2 diabetes risk",
        "Preeclampsia risk",
        "Hypertension",
        "Hypertriglyceridemia",
        "Asthma",
        "Melanoma",
        "Bladder cancer",
        "Carotid Sinus Syndrome",
        "Tuberculous Osteomyelitis",
        "Lipodystrophy",
        "Vulvar Pemphigus"
    ]

    for disease_name in disease_names:
        out = disease_search_tool.retrieve_disease(query=disease_name, lookup_type='fuzzy', top_k=1)
        if out is None:
            print("Disease Not Found:", disease_name)
            continue
        print("Disease:", out["disease_name"], ", Info:", out["related_text"])
        # check what out has
        print(out.keys())



def drug_search_tool_test():
    
    print("Test Drug Search Tool")

    drug_search_tool = DrugProfileTool()

    names = ["Abacavir sulfate", "fenretinide", "cisplatin", "catumaxomab Fluorouracil leucovorin oxaliplatin docetaxel", "Trilaciclib",
                # "Zenapax", "ZD1839", "TaxotereCisplatin", "sPLA2 Inhibitor", "Insulin like growth factor type 1", "PS341 Bortezomib",
                # "Inhaled Nitric Oxide", "FOLFOX regimen", "Lurasidone 20 mg", "Nicotine patch", "BiDil", "Donepezil", "Vitamin E",
                # "Adrenal Cortex Hormones", "temozolomide", "paclitaxel", "perillyl alcohol", "allovectin-7", "biricodar dicitrate",
                # "CHOP regimen", "irinotecan hydrochloride", "bortezomib", "Fluoxetine", "Imatinib mesylate STI57", "CI-1040", "acetate",
                # "CHOP", "biricodar","dicitrate"
                ]
    for drugname in names:
        out = drug_search_tool.get_profile(query=drugname, lookup_type='fuzzy')
        if out is None:
            print("Drug Not Found:", drugname)
            continue
        print("Drug:",out["drug_name"], ", find:" ,out["matched_name"], out["score"])
        # print how many entries in dict out
        print("Profile keys:", out["profile"].keys())
        



# seems irrelevant to enrollment task
def faers_search_tool_test():
    
    print("Test Faers Dataset Tool")

    faers = FaersDataset()
    queries =[
    {
        "serious": "Yes",
        "sex": "All",
        "time": {"min": 20120101, "max": 20250101},
        "age": {"min": 18, "max": 60},
        "active_substance": 'mirabegron',
        "indication": "unknown",
        "occur_country": "United States"
    },
    {
        "serious": "Yes",
        "sex": "All",
        "time": {"min": 20120101, "max": 20250101},
        "age": {"min": 18, "max": 60},
        "active_substance": 'Premarin and Provera',
        "indication": "Systemic Lupus Erythematosus",
        "occur_country": "United States"
    },
    {
        "serious": "Yes",
        "sex": "All",
        "time": {"min": 20120101, "max": 20250101},
        "age": {"min": 18, "max": 60},
        "active_substance": 'octreotide acetate, tamoxifen citrate',
        "indication": "Breast Cancer",
        "occur_country": "United States, Canada"
    }
    ]

    for query in queries:
        print("query:", query)
        print()
        #top_df = faers.top_k_relevant_data_retrieve(query, k=3, fetch_method="word_similarity")
        top_df = faers.top_k_relevant_data_retrieve(query, k=3, fetch_method="encode_similarity")
        # print each
        print("find 3: -------")
        for idx, row in top_df.iterrows():
            
            sumary = faers.row_to_natural_language(idx)
            print(sumary)
            print()


            

# # currently not working
def hetionet_search_tool_test():
    print("Test Hetionet Search Tool")

    from pprint import pprint
    searcher = HetionetSearcher()

    # Single node search
    print("Single Node Search for Risperidone")
    drug_results, drug_count = searcher.search_single("risperidone", topk=10, cutoff=1)
    print(f"Found {drug_count} relations, showing top 10:")
    pprint(drug_results)
    print()
    # Two-node search
    print("Two Node Search for Risperidone and schizophrenia")
    pair_results, pair_count = searcher.search_pair("risperidone", "schizophrenia", topk=5, cutoff=3)
    print(f"Found {pair_count} paths, showing top 5:")
    pprint(pair_results)
    
    
def pubmed_search_tool_test():
    
    print("Test PubMed Search Tool")

    use_gpu = True
    
    start_time = time.time()
    
    searcher = PubMedSearcher(use_gpu=use_gpu, quantize=True)
    # Quantized index saved at first run
    
    curr_time = time.time()
    print(f"Time to load searcher: {curr_time - start_time:.2f} seconds")
    
    # Example 1: PMID hard match
    print("\n=== Example 1: PMID Hard Match ===")
    references_PMID = ['19735334', '27250658', '26201718', '25528350', '20116842']
    for pmid in references_PMID:
        result = searcher.search_by_pmid(pmid)
        if result:
            print(f"PMID: {result['pmid']}, Date: {result['date_completed']}")
            print(f"Abstract: {result['abstract'][:200]}...")
        else:
            print("No result found for PMID {}".format(pmid))
            
    curr_time = time.time()
    print(f"Time taken: {curr_time - start_time:.2f} seconds")
    
    
    # Example 2: Semantic search with date exclusion (exclude time > 2020)
    print("\n=== Example 2: Semantic Search (exclude after 2020-01-01) ===")
    results = searcher.search_semantic("Dexmedetomidine", date_before="2017-08-21", limit=2)
    for r in results[:5]:
        print(f"PMID: {r['pmid']}, Date: {r['date_completed']}, Score: {r['score']:.4f}")
        print(f"Abstract: {r['abstract']}\n")
        
    curr_time = time.time()
    print(f"Time taken: {curr_time - start_time:.2f} seconds")
    
    
    # Example 3: Semantic query search
    print("\n=== Example 3: Semantic Search ===")
    results = searcher.search_semantic("sustained hypertension diagnosis", date_before="2020-08-21", limit=10)
    for r in results[:5]:
        print(f"PMID: {r['pmid']}, Date: {r['date_completed']}, Score: {r['score']:.4f}")
        print(f"Abstract: {r['abstract']}\n")
        
    curr_time = time.time()
    print(f"Time taken: {curr_time - start_time:.2f} seconds")
    
    searcher.close()


if __name__ == "__main__":
    
    #drug_search_tool_test()
    disease_search_tool_test()
    # faers_search_tool_test() # 可以先不跑通
    # hetionet_search_tool_test()
    #pubmed_search_tool_test()  # 可以先不跑通