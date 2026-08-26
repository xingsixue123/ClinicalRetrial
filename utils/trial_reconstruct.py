import pandas as pd
import numpy as np
import os
import sys

cols = ['Behavioral intervention Number', 'Biological intervention Number',
       'Combination Product intervention Number',
       'Dietary Supplement intervention Number', 'Drug intervention Number',
       'Experimental Arm Number', 'MaskingType-Care Provider',
       'MaskingType-Investigator', 'MaskingType-Outcomes Assessor',
       'MaskingType-Participant', 'Other Arm Number',
       'Placebo Comparator Arm Number', 'Radiation intervention Number',
       'brief_summary/textblock', 'brief_title', 'condition',
       'condition_browse/mesh_term', 'detailed_description/textblock',
       'eligibility/criteria/textblock', 'eligibility/gender_description',
       'eligibility/healthy_volunteers', 'eligibility/maximum_age',
       'eligibility/minimum_age', 'icdcode', 'intervention/intervention_name',
       'intervention/intervention_type', 'intervention_browse/mesh_term',
       'ipd_info_type-Analytic Code',
       'ipd_info_type-Statistical Analysis Plan (SAP)',
       'ipd_info_type-Study Protocol', 'keyword', 'number_of_arms',
       'oversight_info/has_dmc', 'oversight_info/is_fda_regulated_device',
       'oversight_info/is_fda_regulated_drug', 'phase', 'smiless',
       'study_design_info/allocation', 'study_design_info/intervention_model',
       'study_design_info/intervention_model_description',
       'study_design_info/masking', 'study_design_info/masking_num',
       'study_design_info/primary_purpose', 'study_type']


trial_feature_space = {
    "eligibility/criteria/textblock": ["sentence1", "sentence2", "sentence3", "sentence4", "sentence5"],
    "eligibility/maximum_age": ["18 years", "20 Years", "30 Years"],
    "eligibility/minimum_age": ["60 Years", "70 Years", "80 Years"],
}

cwd_path = os.path.dirname(os.path.realpath(__file__))
project_root = os.path.dirname(cwd_path)
sys.path.insert(0, project_root)

# Load data
# reTrial/data/clinicaltrial/raw/trial-failure-reason-identification/Phase4/test_x.csv
df_path = os.path.join(project_root, "data/clinicaltrial/raw/trial-failure-reason-identification/Phase4/test_x.csv")
fail_df = pd.read_csv(df_path, index_col=0)

print(fail_df.columns)
# frint full row 0, no omit for long text
for col in cols:
    print(col, fail_df[col].iloc[0])