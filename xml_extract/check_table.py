import os
import sys
import pandas as pd
from tqdm import tqdm
import xml.etree.ElementTree as ET
import re
from typing import Dict, List, Optional, Set

# =========================
# Path setup
# =========================
cwd = os.path.dirname(os.path.realpath(__file__))
project_root = os.path.dirname(cwd)
sys.path.insert(0, project_root)

XML_PATH = os.path.join(project_root, "data/clinicaltrial/xmls/trials")





if __name__ == '__main__':
    safety_output_path = "/home/sxing/project/fr_dataset_xuanye/data/clinicaltrial/csv/trial-failure-reason-identification/split/safety/test.csv"
    efficacy_output_path = "/home/sxing/project/fr_dataset_xuanye/data/clinicaltrial/csv/trial-failure-reason-identification/split/efficacy/test.csv"
    safety_df_new = pd.read_csv(safety_output_path)
    efficacy_df_new = pd.read_csv(efficacy_output_path)
    
    # Display sample extracted features, no omit
    print("\nSample Safety Trial Features:")
    for _, row in safety_df_new.sample(100).iterrows():
        print(f"NCT ID: {row['nctid']}")
        print(f"Dosage: {row['dosage']}")
        print(f"Primary Outcome: {row['primary_outcome']}")
        print(f"Adverse Events: {row['adverse_events']}")
        print("-" * 40)
        breakpoint()
    
    # print("\nSample Efficacy Trial Features:")
    # for _, row in efficacy_df_new.sample(100).iterrows():
    #     print(f"NCT ID: {row['nct_id']}")
    #     print(f"Dosage: {row['dosage']}")
    #     print(f"Primary Outcome: {row['primary_outcome']}")
    #     print(f"Adverse Events: {row['adverse_events']}")
    #     print(f"Extraction Error: {row['extraction_error']}")
    #     print("-" * 40)
    #     breakpoint()