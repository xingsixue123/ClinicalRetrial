import pandas as pd
from xml.etree import ElementTree as ET
from tqdm import tqdm
from collections import defaultdict
import json
import sys
import os

cwd_path = os.path.dirname(os.path.realpath(__file__))
project_root = os.path.dirname(os.path.dirname(cwd_path))
DRUG_BANK_PATH = os.path.join(project_root, "data/drugbank")

sys.path.insert(0, project_root)


def parse_drugbank_xml(drugbank_xml: str):
    """Parse DrugBank XML and return root element."""
    print("Parsing DrugBank XML...")
    tree = ET.parse(drugbank_xml)
    return tree.getroot()


def extract_drug_info(root):
    """Extract drug info and synonyms from DrugBank XML."""
    ns = '{http://www.drugbank.ca}'
    drug_info_list = []
    name_synonyms = defaultdict(list)

    print("Extracting drug info and synonyms...")

    for i, drug in tqdm(enumerate(root), desc="Processing drugs", unit="drug"):
        name = drug.findtext(ns + "name")
        if name:
            name = name.strip().lower()
        else:
            continue

        synonyms_obj = drug.findall(f"{ns}synonyms/{ns}synonym[@language='english']")
        synonyms = [syn.text.strip().lower() for syn in synonyms_obj if syn.text]

        name_set = set(synonyms)
        name_set.add(name)

        for n in name_set:
            name_synonyms[n].extend(name_set)

        dbid = drug.findtext(ns + "drugbank-id[@primary='true']")

        description = drug.findtext(f"{ns}description")
        indication = drug.findtext(f"{ns}indication")
        smiles = drug.findtext(f"{ns}calculated-properties/{ns}property[{ns}kind='SMILES']/{ns}value")
        absorption = drug.findtext(f"{ns}absorption")
        distribution = drug.findtext(f"{ns}volume-of-distribution")
        metabolism = drug.findtext(f"{ns}metabolism")
        excretion = drug.findtext(f"{ns}route-of-elimination")
        toxicity = drug.findtext(f"{ns}toxicity")
        clearance = drug.findtext(f"{ns}clearance")
        half_life = drug.findtext(f"{ns}half-life")

        info_tuple = (
            dbid, description, indication, smiles,
            absorption, distribution, metabolism,
            excretion, toxicity, clearance, half_life
        )

        for n in name_set:
            drug_info_list.append((n, *info_tuple))

    return drug_info_list, name_synonyms


def save_data(drug_info_list, name_synonyms, drugbank_csv, synonyms_json):
    """Save drug info to CSV and synonyms to JSON."""
    json.dump(name_synonyms, open(synonyms_json, "w"), indent=2)

    columns = [
        "name", "dbid", "description", "indication", "smiles",
        "absorption", "distribution", "metabolism", "excretion",
        "toxicity", "clearance", "half_life"
    ]
    drug_df = pd.DataFrame(drug_info_list, columns=columns)
    drug_df.to_csv(drugbank_csv, index=False, sep='|', quoting=1)  # quoting=csv.QUOTE_ALL



def xml_to_csv():
    
    drugbank_xml = os.path.join(DRUG_BANK_PATH, "raw/full_database.xml")
    drugbank_csv = os.path.join(DRUG_BANK_PATH, "drugbank.csv")
    synonyms_json = os.path.join(DRUG_BANK_PATH, "name_synonyms.json")
    
    print(f"drugbank.xml: {drugbank_xml}")
    print("Saving data to:")
    print(f"drugbank.csv: {drugbank_csv}")
    print(f"synonyms.json: {synonyms_json}")

    root = parse_drugbank_xml(drugbank_xml)
    drug_info_list, name_synonyms = extract_drug_info(root)
    save_data(drug_info_list, name_synonyms, drugbank_csv, synonyms_json)
    
    "read drugbank csv"
    
    # drugbank_csv = os.path.join(DRUG_BANK_PATH, "drugbank.csv")
    # drugbank_csv = pd.read_csv(drugbank_csv, sep='|', quoting=1)
    # print(drugbank_csv.iloc[0])
    # print(drugbank_csv.iloc[10])
    

    
    # # count avg + std and quantiles of each column's str length
    # for col in drugbank_csv.columns:
    #     lengths = drugbank_csv[col].astype(str).str.split().str.len()
    #     avg = lengths.mean()
    #     std = lengths.std()
    #     quantiles = lengths.quantile([0.25, 0.5, 0.75, 0.9, 0.95])

    #     print(f"\nColumn: {col}")
    #     print(f"  Avg length: {avg:.2f}")
    #     print(f"  Std length: {std:.2f}")
    #     print("  Quantiles:")
    #     print(quantiles)
    



if __name__ == "__main__":
    

    xml_to_csv()


