import os
import sys
import pandas as pd
from tqdm import tqdm
import xml.etree.ElementTree as ET

# =========================
# Path setup
# =========================
cwd = os.path.dirname(os.path.realpath(__file__))
project_root = os.path.dirname(cwd)
sys.path.insert(0, project_root)

XML_PATH = os.path.join(project_root, "data/clinicaltrial/xmls/trials")

def parse_trial(xml_root):
    """Extract key fields from one XML <clinical_study> root, including locations."""
    def find_text(path):
        el = xml_root.find(path)
        return el.text.strip() if el is not None and el.text else None

    # Extract references
    refs = []
    for ref in xml_root.findall("reference"):
        pmid = ref.findtext("PMID")
        if pmid:
            refs.append(pmid.strip())

    # Extract location countries
    countries = set()
    facilities = xml_root.findall("location/facility")
    num_facilities = len(facilities)

    # 1) From <location><facility><address><country>
    for loc in xml_root.findall("location"):
        country_el = loc.find("facility/address/country")
        if country_el is not None and country_el.text:
            countries.add(country_el.text.strip())

    # 2) From <location_countries><country> (optional fallback)
    for loc_country in xml_root.findall("location_countries/country"):
        if loc_country.text:
            countries.add(loc_country.text.strip())

    return {
        "nct_id": find_text("id_info/nct_id"),
        "start_date": find_text("start_date"),
        "completion_date": find_text("completion_date"),
        "study_design_info": {
            "allocation": find_text("study_design_info/allocation"),
            "intervention_model": find_text("study_design_info/intervention_model"),
            "masking": find_text("study_design_info/masking"),
            "primary_purpose": find_text("study_design_info/primary_purpose"),
        },
        "healthy_volunteers": find_text("eligibility/healthy_volunteers"),
        "planned_enrollment": find_text("enrollment[@type='Anticipated']"),
        "actual_enrollment": find_text("enrollment[@type='Actual']"),
        "references_PMID": refs,
        "location/countries": list(countries),
        "num_facilities": num_facilities,  # new feature
    }

def load_trial_info(nct_id, trials_root=XML_PATH):
    """Locate and parse the XML for a given NCT ID."""
    prefix = nct_id[:7] + "xxxx"
    xml_path = os.path.join(trials_root, prefix, f"{nct_id}.xml")

    if not os.path.exists(xml_path):
        raise FileNotFoundError(f"XML not found for {nct_id}: {xml_path}")

    tree = ET.parse(xml_path)
    root = tree.getroot()
    return parse_trial(root)