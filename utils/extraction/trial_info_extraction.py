"""
Extract additional trial information from XML files:
- locations: list of trial locations (list[str])
- target_recruitment: target enrollment count (int) - corresponds to planned_enrollment
- actual_recruitment: actual enrollment count (int) - corresponds to actual_enrollment
- start_date: trial start date (str) - format: YYYY-MM-DD or YYYYMMDD
- dosage: dosage information extracted from arm_group or interventions (str)
- primary_outcome: primary outcome measures (str)
- adverse_events: adverse events summary (str)
"""

import os
import sys
import pandas as pd
from tqdm import tqdm
import re
import xml.etree.ElementTree as ET
from datetime import datetime
from typing import Optional, Dict

# Add project root to path
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '../..'))
sys.path.insert(0, project_root)

# Import load_trial_info function
from utils.extract_xml_features import load_trial_info

# XML Path configuration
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


def load_xml_root(nctid: str, xml_root_path: str = XML_PATH):
    """Load and parse XML file for a given NCTID."""
    prefix = nctid[:7] + "xxxx"
    xml_path = os.path.join(xml_root_path, prefix, f"{nctid}.xml")
    
    if not os.path.exists(xml_path):
        raise FileNotFoundError(f"XML file not found: {xml_path}")
    
    tree = ET.parse(xml_path)
    return tree.getroot()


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
    """Extract adverse events as natural language."""
    
    # Check if results are reported
    has_results = xml_root.find('.//clinical_results') is not None
    
    if not has_results:
        return "Results not yet posted"
    
    sae_list = []
    common_ae_list = []
    
    # Extract SERIOUS adverse events
    serious_categories = xml_root.findall('.//reported_events/serious_events/category_list/category')
    other_categories = xml_root.findall('.//reported_events/other_events/category_list/category')
    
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


def extract_locations(trial_info):
    """
    Extract trial location list
    
    Args:
        trial_info: Dictionary returned from load_trial_info
    
    Returns:
        list[str]: List of locations (countries)
    """
    locations = []
    
    # Get from location/countries
    if 'location/countries' in trial_info and trial_info['location/countries']:
        countries = trial_info['location/countries']
        if isinstance(countries, list):
            locations = countries
        elif isinstance(countries, str):
            locations = [countries]
    
    return locations if locations else []


def extract_target_recruitment(trial_info):
    """
    Extract target recruitment count (corresponds to planned_enrollment)
    
    Args:
        trial_info: Dictionary returned from load_trial_info
    
    Returns:
        int: Target recruitment count, returns None if not found
    """
    # Prioritize planned_enrollment
    if 'planned_enrollment' in trial_info and trial_info['planned_enrollment']:
        try:
            value = trial_info['planned_enrollment']
            if isinstance(value, (int, float)):
                return int(value)
            elif isinstance(value, str):
                # Remove non-digit characters
                value_cleaned = ''.join(filter(str.isdigit, value))
                if value_cleaned:
                    return int(value_cleaned)
        except (ValueError, TypeError):
            pass
    
    # Alternate fields
    alternate_keys = ['enrollment', 'target_enrollment']
    for key in alternate_keys:
        if key in trial_info and trial_info[key]:
            try:
                value = trial_info[key]
                if isinstance(value, (int, float)):
                    return int(value)
                elif isinstance(value, str):
                    value_cleaned = ''.join(filter(str.isdigit, value))
                    if value_cleaned:
                        return int(value_cleaned)
            except (ValueError, TypeError):
                continue
    
    return None


def extract_actual_recruitment(trial_info):
    """
    Extract actual recruitment count (corresponds to actual_enrollment)
    
    Args:
        trial_info: Dictionary returned from load_trial_info
    
    Returns:
        int: Actual recruitment count, returns None if not found
    """
    # Prioritize actual_enrollment
    if 'actual_enrollment' in trial_info and trial_info['actual_enrollment']:
        try:
            value = trial_info['actual_enrollment']
            if isinstance(value, (int, float)):
                return int(value)
            elif isinstance(value, str):
                value_cleaned = ''.join(filter(str.isdigit, value))
                if value_cleaned:
                    return int(value_cleaned)
        except (ValueError, TypeError):
            pass
    
    return None


def parse_date_string(date_str):
    """
    Parse date string and convert to standard format YYYY-MM-DD
    
    Supported input formats:
    - "August 20, 2017" -> "2017-08-20"
    - "2017-08-20" -> "2017-08-20"
    - "August 2017" -> "2017-08-01"
    - "2017" -> "2017-01-01"
    
    Args:
        date_str: Raw date string
    
    Returns:
        str: Formatted date (YYYY-MM-DD), returns None if failed
    """
    if not date_str or not isinstance(date_str, str):
        return None
    
    date_str = date_str.strip()
    
    # Month name mapping
    month_map = {
        'january': 1, 'jan': 1,
        'february': 2, 'feb': 2,
        'march': 3, 'mar': 3,
        'april': 4, 'apr': 4,
        'may': 5,
        'june': 6, 'jun': 6,
        'july': 7, 'jul': 7,
        'august': 8, 'aug': 8,
        'september': 9, 'sep': 9, 'sept': 9,
        'october': 10, 'oct': 10,
        'november': 11, 'nov': 11,
        'december': 12, 'dec': 12,
    }
    
    # Try parsing "Month Day, Year" format (e.g., "August 20, 2017")
    match = re.match(r'([A-Za-z]+)\s+(\d{1,2}),?\s+(\d{4})', date_str)
    if match:
        month_name, day, year = match.groups()
        month = month_map.get(month_name.lower())
        if month:
            try:
                date_obj = datetime(int(year), month, int(day))
                return date_obj.strftime('%Y-%m-%d')
            except ValueError:
                pass
    
    # Try parsing "Month Year" format (e.g., "August 2017")
    match = re.match(r'([A-Za-z]+)\s+(\d{4})', date_str)
    if match:
        month_name, year = match.groups()
        month = month_map.get(month_name.lower())
        if month:
            try:
                date_obj = datetime(int(year), month, 1)
                return date_obj.strftime('%Y-%m-%d')
            except ValueError:
                pass
    
    # Try parsing "YYYY-MM-DD" format
    match = re.match(r'(\d{4})-(\d{2})-(\d{2})', date_str)
    if match:
        year, month, day = match.groups()
        try:
            date_obj = datetime(int(year), int(month), int(day))
            return date_obj.strftime('%Y-%m-%d')
        except ValueError:
            pass
    
    # Try parsing "YYYY/MM/DD" format
    match = re.match(r'(\d{4})/(\d{2})/(\d{2})', date_str)
    if match:
        year, month, day = match.groups()
        try:
            date_obj = datetime(int(year), int(month), int(day))
            return date_obj.strftime('%Y-%m-%d')
        except ValueError:
            pass
    
    # Try parsing "MM/DD/YYYY" format
    match = re.match(r'(\d{2})/(\d{2})/(\d{4})', date_str)
    if match:
        month, day, year = match.groups()
        try:
            date_obj = datetime(int(year), int(month), int(day))
            return date_obj.strftime('%Y-%m-%d')
        except ValueError:
            pass
    
    # Try parsing year-only format
    match = re.match(r'^(\d{4})$', date_str)
    if match:
        year = match.group(1)
        try:
            date_obj = datetime(int(year), 1, 1)
            return date_obj.strftime('%Y-%m-%d')
        except ValueError:
            pass
    
    return None


def extract_start_date(trial_info):
    """
    Extract trial start date, format: YYYY-MM-DD
    
    Args:
        trial_info: Dictionary returned from load_trial_info
    
    Returns:
        str: Start date (YYYY-MM-DD), returns None if not found
    """
    # Prioritize start_date
    if 'start_date' in trial_info and trial_info['start_date']:
        parsed = parse_date_string(trial_info['start_date'])
        if parsed:
            return parsed
    
    # Alternate fields
    alternate_keys = [
        'study_first_submitted_date',
        'study_first_posted_date',
        'first_received_date'
    ]
    
    for key in alternate_keys:
        if key in trial_info and trial_info[key]:
            parsed = parse_date_string(trial_info[key])
            if parsed:
                return parsed
    
    return None


def add_trial_info_columns(df, nctid_column='nctid', verbose=True, date_format='YYYY-MM-DD'):
    """
    Add 7 new columns to DataFrame:
    - locations: list[str]
    - target_recruitment: int
    - actual_recruitment: int
    - start_date: str (YYYY-MM-DD or YYYYMMDD)
    - dosage: str
    - primary_outcome: str
    - adverse_events: str
    
    Args:
        df: pandas DataFrame, must contain nctid column
        nctid_column: name of nctid column (default: 'nctid')
        verbose: whether to show progress bar
        date_format: date format, 'YYYY-MM-DD' or 'YYYYMMDD'
    
    Returns:
        pandas DataFrame: DataFrame with new columns added
    """
    if nctid_column not in df.columns:
        raise ValueError(f"Column '{nctid_column}' not found in DataFrame")
    
    # Initialize new columns
    df['locations'] = None
    df['target_recruitment'] = None
    df['actual_recruitment'] = None
    df['start_date'] = None
    df['dosage'] = None
    df['primary_outcome'] = None
    df['adverse_events'] = None
    
    # Statistics
    success_count = 0
    fail_count = 0
    
    # Print start info
    if verbose:
        print(f"\n{'='*80}")
        print(f"Starting trial info extraction from XML files")
        print(f"{'='*80}")
        print(f"Total trials to process: {len(df)}")
        print(f"Date format: {date_format}")
        print(f"This may take several minutes for large datasets...")
        print(f"Extracting: locations, recruitment, dates, dosage, primary_outcome, adverse_events")
        print(f"{'='*80}\n")
    
    # Iterate through each row
    if verbose:
        iterator = tqdm(
            df.iterrows(), 
            total=len(df), 
            desc="Extracting from XML",
            unit="trial",
            bar_format='{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt}]'
        )
    else:
        iterator = df.iterrows()
    
    for idx, row in iterator:
        nctid = row[nctid_column]
        
        if pd.isna(nctid) or not isinstance(nctid, str):
            fail_count += 1
            continue
        
        try:
            # Update progress bar description to show current NCTID
            if verbose and hasattr(iterator, 'set_postfix'):
                iterator.set_postfix({
                    'current': nctid, 
                    'success': success_count, 
                    'failed': fail_count
                }, refresh=False)
            
            # Load trial info (time-consuming operation)
            trial_info = load_trial_info(nctid)
            
            # Load XML root for additional extractions
            xml_root = load_xml_root(nctid)
            
            # Extract each field
            locations = extract_locations(trial_info)
            target_rec = extract_target_recruitment(trial_info)
            actual_rec = extract_actual_recruitment(trial_info)
            start_date = extract_start_date(trial_info)
            dosage = extract_dosage(xml_root)
            primary_outcome = extract_primary_outcome(xml_root)
            adverse_events = extract_adverse_events(xml_root)
            
            # Convert date format if needed
            if start_date and date_format == 'YYYYMMDD':
                start_date = start_date.replace('-', '')
            
            # Update DataFrame
            # locations stored as string representation of list
            df.at[idx, 'locations'] = str(locations) if locations else '[]'
            df.at[idx, 'target_recruitment'] = target_rec
            df.at[idx, 'actual_recruitment'] = actual_rec
            df.at[idx, 'start_date'] = start_date
            df.at[idx, 'dosage'] = dosage
            df.at[idx, 'primary_outcome'] = primary_outcome
            df.at[idx, 'adverse_events'] = adverse_events
            
            success_count += 1
            
        except FileNotFoundError:
            # XML file doesn't exist
            fail_count += 1
            if verbose:
                tqdm.write(f"[WARN] XML not found for {nctid}")
        except Exception as e:
            # Other errors
            fail_count += 1
            if verbose:
                tqdm.write(f"[ERROR] Failed to process {nctid}: {str(e)}")
    
    if verbose:
        print(f"\n{'='*80}")
        print(f"Trial info extraction completed!")
        print(f"{'='*80}")
        print(f"✓ Successfully processed: {success_count}/{len(df)} ({success_count/len(df)*100:.1f}%)")
        print(f"✗ Failed to process: {fail_count}/{len(df)} ({fail_count/len(df)*100:.1f}%)")
        print(f"Date format used: {date_format}")
        
        # Show data completeness statistics
        print(f"\nData completeness:")
        print(f"  - Locations: {df['locations'].notna().sum()}/{len(df)} ({df['locations'].notna().sum()/len(df)*100:.1f}%)")
        print(f"  - Target recruitment: {df['target_recruitment'].notna().sum()}/{len(df)} ({df['target_recruitment'].notna().sum()/len(df)*100:.1f}%)")
        print(f"  - Actual recruitment: {df['actual_recruitment'].notna().sum()}/{len(df)} ({df['actual_recruitment'].notna().sum()/len(df)*100:.1f}%)")
        print(f"  - Start date: {df['start_date'].notna().sum()}/{len(df)} ({df['start_date'].notna().sum()/len(df)*100:.1f}%)")
        print(f"  - Dosage: {df['dosage'].notna().sum()}/{len(df)} ({df['dosage'].notna().sum()/len(df)*100:.1f}%)")
        print(f"  - Primary outcome: {df['primary_outcome'].notna().sum()}/{len(df)} ({df['primary_outcome'].notna().sum()/len(df)*100:.1f}%)")
        print(f"  - Adverse events: {df['adverse_events'].notna().sum()}/{len(df)} ({df['adverse_events'].notna().sum()/len(df)*100:.1f}%)")
        print(f"{'='*80}\n")
    
    return df


# Test code
if __name__ == "__main__":
    # Create test DataFrame
    test_df = pd.DataFrame({
        'nctid': ['NCT03172897', 'NCT00000102', 'NCT02238496'],
        'some_other_column': ['value1', 'value2', 'value3']
    })
    
    print("Original DataFrame:")
    print(test_df)
    print()
    
    # Test with YYYY-MM-DD format
    print("=" * 80)
    print("Testing with YYYY-MM-DD format:")
    print("=" * 80)
    result_df = add_trial_info_columns(test_df.copy(), date_format='YYYY-MM-DD')
    
    print("\nDataFrame with trial info (YYYY-MM-DD):")
    print(result_df)
    print()
    
    # Show detailed information
    for idx, row in result_df.iterrows():
        print(f"\nNCTID: {row['nctid']}")
        print(f"  Locations: {row['locations']}")
        print(f"  Target Recruitment (planned): {row['target_recruitment']}")
        print(f"  Actual Recruitment: {row['actual_recruitment']}")
        print(f"  Start Date: {row['start_date']}")
        print(f"  Dosage: {row['dosage']}")
        print(f"  Primary Outcome: {row['primary_outcome']}")
        print(f"  Adverse Events: {row['adverse_events']}")