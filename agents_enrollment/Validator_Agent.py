import pandas as pd
import numpy as np
import os
import sys
from typing import Dict, Any, List, Optional, Tuple
import json
from dataclasses import dataclass
import re

cwd_path = os.path.dirname(os.path.realpath(__file__))
project_root = os.path.dirname(cwd_path)
sys.path.insert(0, project_root)

from agents_base.LLM_Agent import LLMAgent
from tools.tool_wrapper import ToolWrapper


class ValidatorAgent:
    """
    Validator Agent adapted for new reasoning chain structure.
    
    Validates MODIFY and ADD actions for safety/integrity.
    DELETE actions skip validation (removal is inherently safe).
    """
    
    def __init__(self, llm_agent: LLMAgent, date: str = None, use_gpu: bool = True):
        self.llm = llm_agent
        self.date = date
        self.agent_name = "ValidatorAgent"
        self.step_type = "validation"
        self.tool_wrapper = ToolWrapper(llm_agent=llm_agent, use_gpu=use_gpu)
        
        # Cache tool results per trial to avoid redundant searches
        self._tool_cache = {
            'drugs': {},      # {drug_name: result}
            'diseases': {},   # {disease_name: result}
            'pubmed': {}      # {query: result}
        }
    
    def execute(self, original_json_path: str, output_dir: str = './results/pruned') -> str:
        """Validate augmentations with action-type awareness."""
        # Clear cache for new trial
        self._tool_cache = {'drugs': {}, 'diseases': {}, 'pubmed': {}}
        
        with open(original_json_path, 'r') as f:
            retrial_chain = json.load(f)
        
        trial_data = retrial_chain["trial_data"]
        aspect_li = retrial_chain["aspect_li"]
        nct_id = trial_data.get("nct_id", "UNKNOWN")
        
        validation_stats = {
            "total_aspects": len(aspect_li),
            "total_augmentations": sum(len(a["augment"]["augment_val_li"]) for a in aspect_li),
            "valid_augmentations": 0,
            "invalid_augmentations": 0,
            "aspects_fully_removed": 0,
            "delete_actions_skipped": 0,
            "tool_calls": {"drug": 0, "disease": 0, "pubmed": 0}
        }
        
        validated_aspect_li = []
        
        for aspect_idx, aspect in enumerate(aspect_li):
            action_type = aspect["analysis"]["action_type"]
            
            # DELETE actions: Skip validation (removal is safe)
            if action_type == "DELETE":
                print(f"\n  [DELETE] Skipping validation for aspect {aspect_idx}")
                validation_stats["delete_actions_skipped"] += 1
                validation_stats["valid_augmentations"] += len(aspect["augment"]["augment_val_li"])
                
                # Mark as valid without LLM call
                aspect["augment"]["validation_results"] = [
                    {
                        "index": i,
                        "augmented_value": aug,
                        "valid": True,
                        "reason": "DELETE action - removal is inherently safe"
                    }
                    for i, aug in enumerate(aspect["augment"]["augment_val_li"])
                ]
                validated_aspect_li.append(aspect)
                continue
            
            # MODIFY and ADD actions: Validate for safety
            validated_aspect = self._validate_single_aspect(
                trial_data=trial_data,
                aspect=aspect,
                validation_stats=validation_stats
            )
            
            if validated_aspect is None:
                validation_stats["aspects_fully_removed"] += 1
                validation_stats["invalid_augmentations"] += len(aspect["augment"]["augment_val_li"])
            else:
                num_original = len(aspect["augment"]["augment_val_li"])
                num_valid = len(validated_aspect["valid_augmentations"])
                num_invalid = num_original - num_valid
                
                validation_stats["valid_augmentations"] += num_valid
                validation_stats["invalid_augmentations"] += num_invalid
                
                if num_valid > 0:
                    updated_aspect = aspect.copy()
                    updated_aspect["augment"]["augment_val_li"] = aspect["augment"]["augment_val_li"]
                    updated_aspect["augment"]["validation_results"] = [
                        {
                            "index": i,
                            "augmented_value": aug,
                            "valid": any(r["index"] == i and r["valid"] for r in validated_aspect["reasons"]),
                            "reason": next((r["reason"] for r in validated_aspect["reasons"] if r["index"] == i), "")
                        }
                        for i, aug in enumerate(aspect["augment"]["augment_val_li"])
                    ]
                    validated_aspect_li.append(updated_aspect)
                else:
                    validation_stats["aspects_fully_removed"] += 1
        
        pruned_chain = {
            "trial_data": trial_data,
            "model_config": retrial_chain.get("model_config", {}),
            "trial_context": retrial_chain.get("trial_context", {}),
            "react_reasoning": retrial_chain.get("react_reasoning", {}),
            "failure_analysis": retrial_chain.get("failure_analysis", ""),
            "aspect_li": validated_aspect_li,
            "validation_stats": validation_stats
        }
        
        os.makedirs(output_dir, exist_ok=True)
        pruned_json_path = os.path.join(output_dir, f"{nct_id}_reasoning_chain_pruned.json")
        
        with open(pruned_json_path, 'w') as f:
            json.dump(pruned_chain, f, indent=2)
        
        return pruned_json_path
    
    def _validate_single_aspect(
        self,
        trial_data: Dict,
        aspect: Dict,
        validation_stats: Dict
    ) -> Optional[Dict]:
        """Validate a single aspect (MODIFY or ADD) with tool augmentation."""
        
        action_type = aspect["analysis"]["action_type"]
        
        # Step 1: Detect tool needs
        tool_needs = self._detect_tool_needs(aspect, trial_data)
        
        # Step 2: Fetch tool context
        tool_context = self._fetch_tool_context(tool_needs, validation_stats)
        
        # Step 3: Build validation prompt
        summary = trial_data.get('summary', 'N/A')
        if len(summary) > 400:
            summary = summary[:400] + "..."
        
        trial_context = f"""<trial_context>
<nct_id>{trial_data.get('nct_id', 'N/A')}</nct_id>
<condition>{trial_data.get('condition', 'N/A')}</condition>
<intervention>{trial_data.get('intervention/intervention_name', 'N/A')}</intervention>
<failure_reason>{trial_data.get('failure_reason', 'N/A')}</failure_reason>
<summary>{summary}</summary>
</trial_context>"""

        tool_context_xml = ""
        if tool_context:
            tool_context_xml = "\n<critical_safety_information>\n"
            tool_context_xml += "USE THIS INFORMATION TO CHECK FOR CONTRAINDICATIONS:\n"
            for key, value in tool_context.items():
                tool_context_xml += f"<{key}>{value}</{key}>\n"
            tool_context_xml += "</critical_safety_information>\n"
        
        # Build aspect XML based on action type
        if action_type == "MODIFY":
            aspect_xml = f"""<aspect>
<action_type>MODIFY</action_type>
<aspect_name>{aspect['aspect_name']}</aspect_name>
<aspect_index>{aspect['aspect_index']}</aspect_index>
<original_value>{aspect['original_value']}</original_value>
<strategy>{aspect['analysis']['strategy']}</strategy>
<augmentations>
{self._format_augmentations_xml(aspect['augment']['augment_val_li'])}
</augmentations>
</aspect>"""
        
        elif action_type == "ADD":
            aspect_xml = f"""<aspect>
<action_type>ADD</action_type>
<aspect_name>{aspect['aspect_name']}</aspect_name>
<strategy>{aspect['analysis']['strategy']}</strategy>
<proposed_new_criteria>
{self._format_augmentations_xml(aspect['augment']['augment_val_li'])}
</proposed_new_criteria>
</aspect>"""
        
        prompt = f"""Validate clinical trial eligibility augmentations for safety and study integrity.

{trial_context}
{tool_context_xml}
<aspect_to_validate>
{aspect_xml}
</aspect_to_validate>

<validation_rules>
For each augmentation, perform systematic safety analysis:

1. CONTRAINDICATION CHECK (if critical_safety_information provided):
   - Extract drug class/mechanism from intervention
   - Extract disease/condition from both original and augmented criteria
   - Check critical_safety_information for known contraindications, toxicity warnings, or adverse interactions
   - Flag if augmentation introduces contraindicated condition that was excluded in original

2. SAFETY ANALYSIS: Does augmentation increase medical risk vs original?
   - Drug-disease interactions (refer to critical_safety_information)
   - Disease-disease interactions and comorbidity risks
   - Procedural and clinical risks
   - Patient vulnerability (age, pregnancy, organ function)
   - Risk of adverse events or complications

3. STUDY DESIGN INTEGRITY: Does augmentation preserve core study mechanism?
   - Alignment with intervention mechanism of action
   - Consistency with study objectives and summary
   - Preservation of target population characteristics
   - Maintenance of scientific validity

Action-specific considerations:
- MODIFY: Compare against original value - is relaxation safe?
- ADD: Is new criterion objective, measurable, and mechanism-aligned?

Mark as INVALID if:
- Introduces contraindicated drug-disease combination found in critical_safety_information
- Significantly increases patient risk compared to original criteria
- Breaks fundamental study design or population definition
- Conflicts with known safety profiles in critical_safety_information
- (ADD only) Uses subjective/vague language or lacks measurable threshold

Provide concise reasoning (1-2 sentences per criterion).
</validation_rules>

<output_format>
<validation_results>
<aug index="0">
<augmented_value>[repeat augmented]</augmented_value>
<reason>
SAFETY: [one sentence on risk analysis]
STUDY DESIGN: [one sentence on design integrity]
</reason>
<valid>true/false</valid>
</aug>
<aug index="1">
...
</aug>
</validation_results>
</output_format>"""
        
        response = self.llm.chat(prompt)
        validation_result = self._parse_validation_response(response, aspect)
        
        # Apply post-validation safety rules
        if validation_result:
            validation_result = self._apply_safety_rules(aspect, trial_data, validation_result)
        
        return validation_result
    
    def _detect_tool_needs(self, aspect: Dict, trial_data: Dict) -> Dict[str, List[str]]:
        """
        Detect if augmentations need tool lookups.
        Optimized: focus on aspect-specific terms, not full trial context.
        """
        tool_needs = {
            'drugs': [],
            'diseases': [],
            'procedures': []
        }
        
        # Focus on aspect + augmentations (not full trial - that's redundant across aspects)
        original_value = aspect.get('original_value', '')
        aspect_text = original_value + " " + " ".join(aspect['augment']['augment_val_li'])
        aspect_text_lower = aspect_text.lower()
        
        # Only add intervention/condition if not already in cache
        if not self._tool_cache['drugs']:
            aspect_text_lower += " " + str(trial_data.get('intervention/intervention_name', '')).lower()
        if not self._tool_cache['diseases']:
            aspect_text_lower += " " + str(trial_data.get('condition', '')).lower()
        
        # Drug detection (expanded patterns)
        drug_patterns = [
            r'\b\w+cillin\b',     # Antibiotics
            r'\b\w+statin\b',     # Statins
            r'\b\w+pril\b',       # ACE inhibitors
            r'\b\w+sartan\b',     # ARBs
            r'\b\w+lol\b',        # Beta-blockers
            r'\b\w+pine\b',       # Calcium channel blockers
            r'\b\w+done\b',       # Opioids
            r'\b\w+sulin\b',      # Insulin variants
            r'\b\w+mab\b',        # Monoclonal antibodies
            r'\b\w+tinib\b',      # Tyrosine kinase inhibitors
            r'\b\w+oxin\b',       # Cardiac glycosides
            r'\b\w+azole\b',      # Antifungals
            r'\b\w+mycin\b',      # Macrolide antibiotics
            r'\b\w+formin\b',     # Antidiabetics
            r'\b\w+prazole\b',    # Proton pump inhibitors
            r'\b\w+farin\b',      # Anticoagulants
            r'\b\w+parin\b',      # Heparin derivatives
            r'\b\w+caine\b',      # Local anesthetics
            r'\b\w+steroid\b',    # Corticosteroids
            r'\b\w+sone\b',       # Corticosteroids (prednisone, etc.)
            r'\bcorticosteroid\b',
            r'\bsteroid\b',
        ]
        
        drug_matches = []
        for pattern in drug_patterns:
            matches = re.findall(pattern, aspect_text_lower)
            for m in matches:
                if m not in drug_matches and m not in self._tool_cache['drugs']:
                    drug_matches.append(m)
        tool_needs['drugs'] = drug_matches
        
        # Disease detection (expanded patterns)
        disease_patterns = [
            r'\b\w+cardia\b',      # Cardiac conditions
            r'\b\w+eclampsia\b',   # Preeclampsia variants
            r'\b\w+tension\b',     # Hypertension variants
            r'\b\w+pnea\b',        # Respiratory conditions
            r'\b\w+emia\b',        # Blood conditions
            r'\b\w+itis\b',        # Inflammatory conditions
            r'\b\w+osis\b',        # Disease states
            r'\b\w+pathy\b',       # Organ pathologies
            r'\b\w+trophy\b',      # Atrophy/hypertrophy
            r'\basthma\b',
            r'\bcopd\b',
            r'\bdiabetes\b',
            r'\bobesity\b',
            r'\bbmi\b',
            r'\brenal\b',          # Kidney-related
            r'\bhepatic\b',        # Liver-related
            r'\bliver\b',
            r'\bkidney\b',
            r'\bpregnancy\b',
            r'\bpregnant\b',
            r'\bgestation\b',
            r'\bbleeding\b',
            r'\bhemorrhage\b',
            r'\bstroke\b',
            r'\bseizure\b',
            r'\bepilepsy\b',
            r'\bcancer\b',
            r'\btumor\b',
            r'\bmalignancy\b',
            r'\bimmuno\w+\b',      # Immunological conditions
            r'\bauto\w+immune\b',
            r'\ballerg\w+\b',      # Allergic conditions
            r'\bthyroid\b',
            r'\bcardiac\b',
            r'\bpulmonary\b',
            r'\bneurologic\b',
            r'\bpsychiatric\b',
            r'\binflammation\b',
            r'\bocular\b',
            r'\bcataract\b',
        ]
        
        disease_matches = []
        for pattern in disease_patterns:
            matches = re.findall(pattern, aspect_text_lower)
            for m in matches:
                if m not in disease_matches and m not in self._tool_cache['diseases']:
                    disease_matches.append(m)
        tool_needs['diseases'] = disease_matches
        
        # Procedure detection (expanded)
        procedure_patterns = [
            r'\b(blood pressure|bp|hypertension)\b',
            r'\b(diagnosis|screening|monitoring|assessment|evaluation)\b',
            r'\b(criteria|threshold|measurement|laboratory|lab)\b',
            r'\b(ecg|ekg|electrocardiogram)\b',
            r'\b(imaging|ultrasound|mri|ct scan|x-ray)\b',
            r'\b(biopsy|surgery|surgical)\b',
            r'\b(function test|clearance|egfr)\b',
            r'\b(inflammation score|grading scale)\b',
        ]
        
        procedure_matches = []
        for pattern in procedure_patterns:
            matches = re.findall(pattern, aspect_text_lower)
            for m in matches:
                if m not in procedure_matches and m not in self._tool_cache['pubmed']:
                    procedure_matches.append(m)
        tool_needs['procedures'] = procedure_matches
        
        return tool_needs
    
    def _fetch_tool_context(self, tool_needs: Dict[str, List[str]], validation_stats: Dict) -> Dict[str, str]:
        """Fetch tool context based on detected needs (with caching)."""
        context = {}
        
        # Drug info (top 2, with cache)
        if tool_needs['drugs']:
            drug_texts = []
            for drug in tool_needs['drugs'][:2]:
                # Check cache first
                if drug in self._tool_cache['drugs']:
                    drug_texts.append(self._tool_cache['drugs'][drug])
                    continue
                
                try:
                    result = self.tool_wrapper.search_drug(drug, entry='toxicity')
                    if result and 'entry_text' in result:
                        text = f"{drug}: {result['entry_text'][:200]}..."
                        drug_texts.append(text)
                        self._tool_cache['drugs'][drug] = text
                        validation_stats['tool_calls']['drug'] += 1
                except:
                    pass
            if drug_texts:
                context['drug_info'] = " | ".join(drug_texts)
        
        # Disease info (top 2, with cache)
        if tool_needs['diseases']:
            disease_texts = []
            for disease in tool_needs['diseases'][:2]:
                # Check cache first
                if disease in self._tool_cache['diseases']:
                    disease_texts.append(self._tool_cache['diseases'][disease])
                    continue
                
                try:
                    result = self.tool_wrapper.search_disease(disease)
                    if result and 'related_text' in result:
                        text = f"{disease}: {result['related_text'][:200]}..."
                        disease_texts.append(text)
                        self._tool_cache['diseases'][disease] = text
                        validation_stats['tool_calls']['disease'] += 1
                except:
                    pass
            if disease_texts:
                context['disease_info'] = " | ".join(disease_texts)
        
        # Procedure info (top 1 via pubmed, with cache)
        if tool_needs['procedures']:
            query = tool_needs['procedures'][0]
            
            # Check cache first
            if query in self._tool_cache['pubmed']:
                context['procedure_info'] = self._tool_cache['pubmed'][query]
            else:
                try:
                    date_before = self.date if self.date else "2025-12-31"
                    result = self.tool_wrapper.search_pubmed_semantic(
                        query=query,
                        date_before=date_before,
                        top_k=1
                    )
                    if result and not result.get('is_synthetic', True) and 'abstract' in result:
                        text = f"{query}: {result['abstract'][:200]}..."
                        context['procedure_info'] = text
                        self._tool_cache['pubmed'][query] = text
                        validation_stats['tool_calls']['pubmed'] += 1
                except:
                    pass
        
        return context
    
    def _format_augmentations_xml(self, augmentations: List[str]) -> str:
        """Format augmentations as XML."""
        xml_items = []
        for idx, aug in enumerate(augmentations):
            aug_escaped = aug.replace('&', '&amp;').replace('<', '&lt;').replace('>', '&gt;')
            xml_items.append(f'<aug index="{idx}">{aug_escaped}</aug>')
        return "\n".join(xml_items)
    
    def _parse_validation_response(self, response: str, aspect: Dict) -> Optional[Dict]:
        """Parse LLM validation response."""
        if '<validation_results>' not in response or '</validation_results>' not in response:
            return None
        
        validation_section = response.split('<validation_results>')[1].split('</validation_results>')[0]
        aug_pattern = r'<aug(?:mentation)? index="(\d+)">.*?<reason>(.*?)</reason>\s*<valid>(.*?)</valid>\s*</aug(?:mentation)?>'
        aug_matches = re.findall(aug_pattern, validation_section, re.DOTALL)
        
        valid_augmentations = []
        reasons = []
        
        for aug_idx_str, reason, valid_str in aug_matches:
            aug_idx = int(aug_idx_str)
            is_valid = valid_str.strip().lower() == 'true'
            reason = reason.strip()
            
            if is_valid:
                if aug_idx < len(aspect["augment"]["augment_val_li"]):
                    valid_augmentations.append(aspect["augment"]["augment_val_li"][aug_idx])
                    reasons.append({"index": aug_idx, "valid": True, "reason": reason})
            else:
                reasons.append({"index": aug_idx, "valid": False, "reason": reason})
        
        if len(aug_matches) == 0:
            simple_valid = len(re.findall(r'<valid>true</valid>', validation_section, re.IGNORECASE))
            if simple_valid > 0:
                valid_augmentations = aspect["augment"]["augment_val_li"]
                reasons = [{"index": i, "valid": True, "reason": "Parsed as valid"} for i in range(len(valid_augmentations))]
            else:
                return None
        
        if len(valid_augmentations) > 0:
            result = {
                "valid_augmentations": valid_augmentations,
                "reasons": reasons
            }
            return result
        else:
            return None
    
    def _apply_safety_rules(self, aspect: Dict, trial_data: Dict, result: Dict) -> Dict:
        """
        Use LLM-based safety check for potential contraindications.
        Lightweight query to detect if deeper validation needed.
        """
        intervention = str(trial_data.get('intervention/intervention_name', ''))
        condition = str(trial_data.get('condition', ''))
        original = aspect.get('original_value', 'N/A')
        action_type = aspect["analysis"]["action_type"]
        
        # Only check augmentations that passed initial validation
        if not result['valid_augmentations']:
            return result
        
        # Build concise check for all valid augmentations at once
        valid_aug_text = " | ".join(result['valid_augmentations'])
        
        safety_prompt = f"""<safety_check>
<intervention>{intervention}</intervention>
<condition>{condition}</condition>
<action_type>{action_type}</action_type>
<original_criteria>{original}</original_criteria>
<validated_augmentations>{valid_aug_text}</validated_augmentations>

Question: Do ANY validated augmentations introduce known drug-disease contraindications NOT present in original criteria?

Answer in 50-100 tokens using XML:
<check>
<has_contraindication>yes/no</has_contraindication>
<indices>comma-separated indices if yes, e.g., "0,2"</indices>
<reason>brief explanation if yes</reason>
</check>
</safety_check>"""
        
        response = self.llm.chat(safety_prompt)
        
        # Parse response
        if '<has_contraindication>yes</has_contraindication>' in response.lower():
            # Extract indices
            indices_match = re.search(r'<indices>(.*?)</indices>', response, re.DOTALL)
            reason_match = re.search(r'<reason>(.*?)</reason>', response, re.DOTALL)
            
            if indices_match:
                try:
                    invalid_indices = [int(i.strip()) for i in indices_match.group(1).split(',')]
                    reason = reason_match.group(1).strip() if reason_match else "Contraindication detected"
                    
                    # Mark those augmentations as invalid
                    for idx in invalid_indices:
                        for reason_entry in result['reasons']:
                            if reason_entry['index'] == idx and reason_entry['valid']:
                                reason_entry['valid'] = False
                                reason_entry['reason'] = f"SAFETY OVERRIDE: {reason}"
                        
                        # Remove from valid list
                        if idx < len(result['valid_augmentations']):
                            result['valid_augmentations'] = [
                                aug for i, aug in enumerate(result['valid_augmentations']) 
                                if i != idx
                            ]
                except:
                    pass
        
        return result