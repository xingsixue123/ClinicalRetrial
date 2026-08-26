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


def clean_text(text: Optional[str]) -> Optional[str]:
    """Clean extracted text by removing extra whitespace and newlines."""
    if not text:
        return None
    # Replace multiple whitespaces/newlines with single space
    text = re.sub(r'\s+', ' ', text.strip())
    # Remove XML artifacts
    text = re.sub(r'&#xd;', ' ', text)
    return text.strip() if text else None


def extract_dosage(xml_root) -> str:
    """Extract dosage information as natural language."""
    dosage_parts = []
    
    # Strategy 1: arm_group descriptions (most detailed)
    for arm in xml_root.findall('.//arm_group'):
        label_el = arm.find('arm_group_label')
        desc_el = arm.find('description')
        
        if label_el is not None and label_el.text:
            label = clean_text(label_el.text)
            desc = clean_text(desc_el.text) if desc_el is not None else ""
            
            if desc:
                dosage_parts.append(f"{label}: {desc}")
            else:
                dosage_parts.append(label)
    
    # Strategy 2: intervention descriptions (fallback)
    if not dosage_parts:
        for intervention in xml_root.findall('.//intervention'):
            name_el = intervention.find('intervention_name')
            desc_el = intervention.find('description')
            
            if name_el is not None and name_el.text:
                name = clean_text(name_el.text)
                desc = clean_text(desc_el.text) if desc_el is not None else ""
                
                if desc:
                    dosage_parts.append(f"{name}: {desc}")
                else:
                    dosage_parts.append(name)
    
    # Strategy 3: Parse brief_summary for dose mentions (last resort)
    if not dosage_parts:
        brief_summary = xml_root.find('.//brief_summary/textblock')
        if brief_summary is not None and brief_summary.text:
            summary_text = clean_text(brief_summary.text)
            # Look for dose patterns
            dose_patterns = [
                r'\d+\s*(?:mg|g|mcg|µg|ug|ml|mL)\b',
                r'(?:once|twice|three times)\s+(?:daily|per day|a day)',
                r'(?:QD|BID|TID|QID)',
            ]
            for pattern in dose_patterns:
                matches = re.findall(pattern, summary_text, re.IGNORECASE)
                if matches:
                    # Extract sentence containing dose
                    sentences = re.split(r'[.!?]\s+', summary_text)
                    for sent in sentences:
                        if any(match in sent for match in matches):
                            dosage_parts.append(clean_text(sent))
                            break
                    break
    
    return " | ".join(dosage_parts) if dosage_parts else "Not specified"


def extract_primary_outcome(xml_root) -> str:
    """Extract primary outcome as natural language."""
    outcome_parts = []
    
    # Strategy 1: Structured primary_outcome
    for outcome in xml_root.findall('.//primary_outcome'):
        measure_el = outcome.find('measure')
        desc_el = outcome.find('description')
        time_el = outcome.find('time_frame')
        
        if measure_el is not None and measure_el.text:
            measure = clean_text(measure_el.text)
            desc = clean_text(desc_el.text) if desc_el is not None else ""
            time_frame = clean_text(time_el.text) if time_el is not None else ""
            
            # Build natural language description
            parts = [measure]
            if desc and desc.lower() not in measure.lower():
                parts.append(desc)
            if time_frame:
                parts.append(f"(Time frame: {time_frame})")
            
            outcome_parts.append(" - ".join(parts))
    
    # Strategy 2: Check study_design_info/primary_purpose
    if not outcome_parts:
        primary_purpose = xml_root.find('.//study_design_info/primary_purpose')
        if primary_purpose is not None and primary_purpose.text:
            outcome_parts.append(f"Primary purpose: {clean_text(primary_purpose.text)}")
    
    # Strategy 3: Parse brief_summary (last resort)
    if not outcome_parts:
        brief_summary = xml_root.find('.//brief_summary/textblock')
        official_title = xml_root.find('.//official_title')
        
        # Try to extract from title first
        if official_title is not None and official_title.text:
            title = clean_text(official_title.text)
            if any(word in title.lower() for word in ['safety', 'efficacy', 'pharmacokinetic', 'dose']):
                outcome_parts.append(f"Study objective: {title}")
        
        # Fallback to summary
        if not outcome_parts and brief_summary is not None and brief_summary.text:
            summary_text = clean_text(brief_summary.text)
            # Extract first 2 sentences
            sentences = re.split(r'[.!?]\s+', summary_text)
            outcome_parts.append(" ".join(sentences[:2]))
    
    return " | ".join(outcome_parts) if outcome_parts else "Not specified"


def extract_adverse_events(xml_root) -> str:
    """Extract adverse events as natural language (for safety trials)."""
    
    # Check if results are reported
    has_results = xml_root.find('.//clinical_results') is not None
    
    if not has_results:
        return "Results not yet posted"
    
    sae_list = []
    common_ae_list = []
    
    # CORRECT PATH: .//reported_events/serious_events/category_list/category
    serious_categories = xml_root.findall('.//reported_events/serious_events/category_list/category')
    other_categories = xml_root.findall('.//reported_events/other_events/category_list/category')
    
    # Extract SERIOUS adverse events
    for category in serious_categories:
        title_el = category.find('title')
        # Skip "Total" category
        if title_el is not None and title_el.text and title_el.text.strip().lower() == 'total':
            continue
            
        # Look for events in event_list
        for event in category.findall('.//event_list/event'):
            sub_title_el = event.find('sub_title')
            if sub_title_el is not None and sub_title_el.text:
                event_name = clean_text(sub_title_el.text)
                
                # Sum across all treatment groups
                total_affected = sum([
                    int(counts.get('subjects_affected', 0)) 
                    for counts in event.findall('counts')
                ])
                
                if total_affected > 0:
                    sae_list.append((event_name, total_affected))
    
    # Extract COMMON adverse events (≥5% frequency)
    for category in other_categories:
        title_el = category.find('title')
        # Skip "Total" category
        if title_el is not None and title_el.text and title_el.text.strip().lower() == 'total':
            continue
            
        for event in category.findall('.//event_list/event'):
            sub_title_el = event.find('sub_title')
            if sub_title_el is not None and sub_title_el.text:
                event_name = clean_text(sub_title_el.text)
                
                # Calculate frequency across all groups
                total_affected = 0
                total_at_risk = 0
                for counts in event.findall('counts'):
                    total_affected += int(counts.get('subjects_affected', 0))
                    total_at_risk += int(counts.get('subjects_at_risk', 0))
                
                if total_at_risk > 0:
                    frequency = total_affected / total_at_risk
                    if frequency >= 0.05:  # ≥5% threshold
                        pct = int(frequency * 100)
                        common_ae_list.append((event_name, pct))
    
    # Build natural language summary
    parts = []
    
    if sae_list:
        # Sort by frequency and take top 5
        sae_list_sorted = sorted(sae_list, key=lambda x: x[1], reverse=True)[:5]
        sae_text = ', '.join([f"{name} (n={count})" for name, count in sae_list_sorted])
        parts.append(f"Serious AEs: {sae_text}")
    
    if common_ae_list:
        # Sort by frequency and take top 10
        common_ae_sorted = sorted(common_ae_list, key=lambda x: x[1], reverse=True)[:10]
        common_text = ', '.join([f"{name} ({pct}%)" for name, pct in common_ae_sorted])
        parts.append(f"Common AEs (≥5%): {common_text}")
    
    if parts:
        return " | ".join(parts)
    
    # Check for textual adverse event descriptions (fallback)
    ae_info = xml_root.find('.//adverse_events_module/event_groups_description')
    if ae_info is not None and ae_info.text:
        return clean_text(ae_info.text)
    
    return "No adverse events reported"


def extract_trial_features(nct_id: str, failure_type: str, xml_root_path: str = XML_PATH) -> Dict:
    """
    Extract dosage, primary outcome, and failure-specific features from XML.
    
    Args:
        nct_id: NCT identifier (e.g., 'NCT01234567')
        failure_type: Either 'safety' or 'efficacy'
        xml_root_path: Root directory containing XML files
    
    Returns:
        Dictionary with extracted features
    """
    # Locate XML file
    prefix = nct_id[:7] + "xxxx"
    xml_path = os.path.join(xml_root_path, prefix, f"{nct_id}.xml")
    
    if not os.path.exists(xml_path):
        result = {
            'nct_id': nct_id,
            'dosage': None,
            'primary_outcome': None,
            'extraction_error': f"File not found: {xml_path}"
        }
        if failure_type == 'safety':
            result['adverse_events'] = None
        return result
    
    try:
        # Parse XML
        tree = ET.parse(xml_path)
        root = tree.getroot()
        
        # Extract common features
        features = {
            'nct_id': nct_id,
            'dosage': extract_dosage(root),
            'primary_outcome': extract_primary_outcome(root),
        }
        
        # Extract failure-type-specific features
        if failure_type == 'safety':
            features['adverse_events'] = extract_adverse_events(root)
        
        elif failure_type == 'efficacy':
            # Efficacy trials don't need adverse_events or efficacy_status
            pass
        
        else:
            raise ValueError(f"Invalid failure_type: {failure_type}. Must be 'safety' or 'efficacy'")
        
        features['extraction_error'] = None
        return features
    
    except Exception as e:
        result = {
            'nct_id': nct_id,
            'dosage': None,
            'primary_outcome': None,
            'extraction_error': str(e)
        }
        if failure_type == 'safety':
            result['adverse_events'] = None
        return result


def process_trial_dataset(
    nct_ids: List[str],
    failure_type: str,
    output_path: str,
    xml_root_path: str = XML_PATH
) -> pd.DataFrame:
    """
    Process a list of NCT IDs and extract features.
    
    Args:
        nct_ids: List of NCT identifiers
        failure_type: Either 'safety' or 'efficacy'
        output_path: Path to save the output CSV
        xml_root_path: Root directory containing XML files
    
    Returns:
        DataFrame with extracted features
    """
    print(f"\n{'='*80}")
    print(f"Processing {len(nct_ids)} {failure_type.upper()} trials")
    print(f"{'='*80}\n")
    
    results = []
    errors = []
    
    for nct_id in tqdm(nct_ids, desc=f"Extracting {failure_type} features"):
        features = extract_trial_features(nct_id, failure_type, xml_root_path)
        results.append(features)
        
        if features['extraction_error']:
            errors.append((nct_id, features['extraction_error']))
    
    # Create DataFrame
    df = pd.DataFrame(results)
    
    # Report statistics
    print(f"\n{'='*80}")
    print(f"EXTRACTION SUMMARY")
    print(f"{'='*80}")
    print(f"Total trials: {len(df)}")
    print(f"Successful extractions: {len(df[df['extraction_error'].isna()])}")
    print(f"Failed extractions: {len(df[~df['extraction_error'].isna()])}")
    
    # Feature completeness analysis
    print(f"\n{'='*80}")
    print(f"FEATURE COMPLETENESS")
    print(f"{'='*80}")
    
    # Define which features to check based on failure type
    if failure_type == 'safety':
        features_to_check = ['dosage', 'primary_outcome', 'adverse_events']
    else:  # efficacy
        features_to_check = ['dosage', 'primary_outcome']
    
    for col in features_to_check:
        if col in df.columns:
            # Count non-null, non-empty, non-"Not specified" values
            valid_mask = df[col].notna() & (df[col] != '') & (df[col] != 'Not specified')
            valid_count = valid_mask.sum()
            missing_count = len(df) - valid_count
            pct = (valid_count / len(df)) * 100
            
            print(f"  {col}:")
            print(f"    - Present: {valid_count}/{len(df)} ({pct:.1f}%)")
            print(f"    - Missing/Empty/Not specified: {missing_count}/{len(df)} ({100-pct:.1f}%)")
    
    # Calculate length statistics
    print(f"\n{'='*80}")
    print(f"LENGTH STATISTICS (character counts)")
    print(f"{'='*80}")
    
    for col in features_to_check:
        if col in df.columns:
            # Calculate lengths for non-null values
            lengths = df[col].dropna().astype(str).str.len()
            
            if len(lengths) > 0:
                print(f"  {col}:")
                print(f"    - Mean: {lengths.mean():.1f} chars")
                print(f"    - Median (50%): {lengths.quantile(0.50):.1f} chars")
                print(f"    - 75th percentile: {lengths.quantile(0.75):.1f} chars")
                print(f"    - 90th percentile: {lengths.quantile(0.90):.1f} chars")
                print(f"    - Max: {lengths.max():.0f} chars")
                
                # Show distribution of very long entries
                very_long = (lengths > 1000).sum()
                if very_long > 0:
                    print(f"    - Entries > 1000 chars: {very_long}/{len(lengths)} ({very_long/len(lengths)*100:.1f}%)")
    
    # Additional breakdown for specific patterns
    print(f"\n{'='*80}")
    print(f"DETAILED FEATURE PATTERNS")
    print(f"{'='*80}")
    
    if 'adverse_events' in df.columns and failure_type == 'safety':
        results_not_posted = (df['adverse_events'] == 'Results not yet posted').sum()
        no_aes = (df['adverse_events'] == 'No adverse events reported').sum()
        has_aes = (~df['adverse_events'].isin(['Results not yet posted', 'No adverse events reported', None, ''])).sum()
        
        print(f"  Adverse Events:")
        print(f"    - Has AE data: {has_aes}/{len(df)} ({has_aes/len(df)*100:.1f}%)")
        print(f"    - Results not yet posted: {results_not_posted}/{len(df)} ({results_not_posted/len(df)*100:.1f}%)")
        print(f"    - No AEs reported: {no_aes}/{len(df)} ({no_aes/len(df)*100:.1f}%)")
    
    # Save to CSV
    df.to_csv(output_path, index=False)
    print(f"\n{'='*80}")
    print(f"✓ Saved to: {output_path}")
    print(f"{'='*80}")
    
    # Show sample errors
    if errors:
        print(f"\nSample errors (showing first 5):")
        for nct_id, error in errors[:5]:
            print(f"  {nct_id}: {error}")
    
    return df


# =========================
# MAIN EXECUTION
# =========================
if __name__ == '__main__':
    # Load trial IDs
    safety_df_path = os.path.join(project_root, "data/clinicaltrial/csv/trial-failure-reason-identification/preprocess/safety/filtered.csv")
    efficacy_df_path = os.path.join(project_root, "data/clinicaltrial/csv/trial-failure-reason-identification/preprocess/efficacy/filtered.csv")
    
    safety_df = pd.read_csv(safety_df_path)
    efficacy_df = pd.read_csv(efficacy_df_path)
    
    safety_ids = safety_df['nctid'].tolist()
    efficacy_ids = efficacy_df['nctid'].tolist()
    
    print(f"Number of safety trials: {len(safety_ids)}")
    print(f"Number of efficacy trials: {len(efficacy_ids)}")
    
    # Process safety trials
    safety_output_path = os.path.join(project_root, "xml_extract/safety_features_extracted.csv")
    safety_features_df = process_trial_dataset(
        nct_ids=safety_ids,
        failure_type='safety',
        output_path=safety_output_path
    )
    
    # Process efficacy trials
    efficacy_output_path = os.path.join(project_root, "xml_extract/efficacy_features_extracted.csv")
    efficacy_features_df = process_trial_dataset(
        nct_ids=efficacy_ids,
        failure_type='efficacy',
        output_path=efficacy_output_path
    )
    
    print(f"\n{'='*80}")
    print("EXTRACTION COMPLETE")
    print(f"{'='*80}")
    print(f"Safety features: {safety_output_path}")
    print(f"Efficacy features: {efficacy_output_path}")