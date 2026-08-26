import os
import sys
import torch
import numpy as np
import lightgbm as lgb
import joblib
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)
from sklearn.model_selection import train_test_split

# Add project root to path for utils module
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
from utils.csv2encode import ClinicalDataset


class FeatureConfig:
    """
    Feature configuration class: control enable/disable for each feature type
    """
    def __init__(
        self,
        use_intervention=True,
        use_condition=True,
        use_criteria=True,
        use_text_features=True,
        use_protocol_inclusion=True,
        use_protocol_exclusion=True,
        use_tabular=True,
        use_admet=True,
        use_icd=True,
        use_dosage=True,  # NEW: Dosage features switch
    ):
        self.use_intervention = use_intervention
        self.use_condition = use_condition
        self.use_criteria = use_criteria
        self.use_text_features = use_text_features
        self.use_protocol_inclusion = use_protocol_inclusion
        self.use_protocol_exclusion = use_protocol_exclusion
        self.use_tabular = use_tabular
        self.use_admet = use_admet
        self.use_icd = use_icd
        self.use_dosage = use_dosage  # NEW
    
    def __repr__(self):
        return (
            f"FeatureConfig(\n"
            f"  intervention: {self.use_intervention}\n"
            f"  condition: {self.use_condition}\n"
            f"  criteria: {self.use_criteria}\n"
            f"  text_features: {self.use_text_features}\n"
            f"  protocol_inclusion: {self.use_protocol_inclusion}\n"
            f"  protocol_exclusion: {self.use_protocol_exclusion}\n"
            f"  tabular: {self.use_tabular}\n"
            f"  admet: {self.use_admet}\n"
            f"  icd: {self.use_icd}\n"
            f"  dosage: {self.use_dosage}\n"
            f")"
        )
    
    def get_active_features(self):
        """Return list of enabled features"""
        active = []
        if self.use_intervention:
            active.append("intervention")
        if self.use_condition:
            active.append("condition")
        if self.use_criteria:
            active.append("criteria")
        if self.use_text_features:
            active.append("text_features")
        if self.use_protocol_inclusion:
            active.append("protocol_inclusion")
        if self.use_protocol_exclusion:
            active.append("protocol_exclusion")
        if self.use_tabular:
            active.append("tabular")
        if self.use_admet:
            active.append("admet")
        if self.use_icd:
            active.append("icd")
        if self.use_dosage:
            active.append("dosage")
        return active


def train_loader(train_data_path, feature_config=None):
    """
    Load encoded training data only.
    
    Args:
        train_data_path: Path to training .pt file
        feature_config: FeatureConfig object to control which features to use
    
    Returns:
        train_X: Feature matrix (numpy array)
        train_y: Label array (numpy array)
    """
    if feature_config is None:
        feature_config = FeatureConfig()
    
    if not os.path.exists(train_data_path):
        raise FileNotFoundError(f"[Error] Train file not found: {train_data_path}")

    print(f"[INFO] Loading training data from: {train_data_path}")
    torch.serialization.add_safe_globals([ClinicalDataset])
    train_data = torch.load(train_data_path, weights_only=False)
    
    train_X, train_y = extract_features(train_data, feature_config=feature_config)
    print(f"[✓] Loaded {len(train_X)} training samples")
    
    return train_X, train_y


def test_loader(test_data_path, feature_config=None):
    """
    Load encoded test data only.
    
    Args:
        test_data_path: Path to test .pt file
        feature_config: FeatureConfig object to control which features to use
    
    Returns:
        test_X: Feature matrix (numpy array)
        test_y: Label array (numpy array)
    """
    if feature_config is None:
        feature_config = FeatureConfig()
    
    if not os.path.exists(test_data_path):
        raise FileNotFoundError(f"[Error] Test file not found: {test_data_path}")

    print(f"[INFO] Loading test data from: {test_data_path}")
    torch.serialization.add_safe_globals([ClinicalDataset])
    test_data = torch.load(test_data_path, weights_only=False)
    
    test_X, test_y = extract_features(test_data, feature_config=feature_config)
    print(f"[✓] Loaded {len(test_X)} test samples")
    
    return test_X, test_y


def data_loader(train_data_path, test_data_path, feature_config=None):
    """
    Load both training and test data (legacy interface for backward compatibility).
    
    Args:
        train_data_path: Path to training .pt file
        test_data_path: Path to test .pt file
        feature_config: FeatureConfig object to control which features to use
    
    Returns:
        train_X, train_y, test_X, test_y
    """
    if feature_config is None:
        feature_config = FeatureConfig()
    
    train_X, train_y = train_loader(train_data_path, feature_config=feature_config)
    test_X, test_y = test_loader(test_data_path, feature_config=feature_config)
    
    return train_X, train_y, test_X, test_y


def extract_features(dataset_list, feature_config=None):
    """
    Extract numerical features and labels from a list of ClinicalDataset objects.
    
    Args:
        dataset_list: List of ClinicalDataset objects
        feature_config: FeatureConfig object to control which features to use
    
    Returns:
        X_array: Feature matrix (numpy array)
        y_array: Label array (numpy array)
    """
    if feature_config is None:
        feature_config = FeatureConfig()
    
    print(f"\n[Feature Configuration]")
    print(feature_config)
    
    X, y = [], []
    feature_dims = {}
    
    # Track missing counts
    missing_counts = {
        'admet': 0,
        'icd': 0,
        'dosage': 0  # NEW
    }
    
    for idx, d in enumerate(dataset_list):
        feature_list = []
        
        # === 1. Intervention features ===
        if feature_config.use_intervention:
            try:
                intervention_emb = getattr(d, 'intervention/intervention_name')
                if not isinstance(intervention_emb, torch.Tensor):
                    intervention_emb = torch.tensor(intervention_emb)
                feature_list.append(intervention_emb.flatten())
                if 'intervention' not in feature_dims:
                    feature_dims['intervention'] = intervention_emb.flatten().shape[0]
            except AttributeError:
                if 'intervention_warning_shown' not in feature_dims:
                    print(f"[Warning] intervention/intervention_name not found in dataset")
                    feature_dims['intervention_warning_shown'] = True
        
        # === 2. Condition features ===
        if feature_config.use_condition:
            try:
                condition_emb = getattr(d, 'condition_browse/mesh_term')
                if not isinstance(condition_emb, torch.Tensor):
                    condition_emb = torch.tensor(condition_emb)
                feature_list.append(condition_emb.flatten())
                if 'condition' not in feature_dims:
                    feature_dims['condition'] = condition_emb.flatten().shape[0]
            except AttributeError:
                if 'condition_warning_shown' not in feature_dims:
                    print(f"[Warning] condition_browse/mesh_term not found in dataset")
                    feature_dims['condition_warning_shown'] = True
        
        # === 3. Criteria features ===
        if feature_config.use_criteria:
            try:
                criteria_emb = getattr(d, 'eligibility/criteria/textblock')
                if not isinstance(criteria_emb, torch.Tensor):
                    criteria_emb = torch.tensor(criteria_emb)
                feature_list.append(criteria_emb.flatten())
                if 'criteria' not in feature_dims:
                    feature_dims['criteria'] = criteria_emb.flatten().shape[0]
            except AttributeError:
                if 'criteria_warning_shown' not in feature_dims:
                    print(f"[Warning] eligibility/criteria/textblock not found in dataset")
                    feature_dims['criteria_warning_shown'] = True
        
        # === 4. Text Features ===
        if feature_config.use_text_features:
            if hasattr(d, 'text_features') and d.text_features is not None:
                text_feat = d.text_features
                if not isinstance(text_feat, torch.Tensor):
                    text_feat = torch.tensor(text_feat)
                feature_list.append(text_feat.flatten())
                if 'text_features' not in feature_dims:
                    feature_dims['text_features'] = text_feat.flatten().shape[0]
        
        # === 5. Protocol Inclusion features ===
        if feature_config.use_protocol_inclusion:
            if hasattr(d, 'protocol_inclusion') and d.protocol_inclusion is not None:
                protocol_incl_emb = d.protocol_inclusion
                if not isinstance(protocol_incl_emb, torch.Tensor):
                    protocol_incl_emb = torch.tensor(protocol_incl_emb)
                feature_list.append(protocol_incl_emb.flatten())
                if 'protocol_inclusion' not in feature_dims:
                    feature_dims['protocol_inclusion'] = protocol_incl_emb.flatten().shape[0]
        
        # === 6. Protocol Exclusion features ===
        if feature_config.use_protocol_exclusion:
            if hasattr(d, 'protocol_exclusion') and d.protocol_exclusion is not None:
                protocol_excl_emb = d.protocol_exclusion
                if not isinstance(protocol_excl_emb, torch.Tensor):
                    protocol_excl_emb = torch.tensor(protocol_excl_emb)
                feature_list.append(protocol_excl_emb.flatten())
                if 'protocol_exclusion' not in feature_dims:
                    feature_dims['protocol_exclusion'] = protocol_excl_emb.flatten().shape[0]
        
        # === 7. Tabular features ===
        if feature_config.use_tabular:
            if hasattr(d, 'tabular_features') and d.tabular_features is not None:
                tabular_feat = d.tabular_features
                if not isinstance(tabular_feat, torch.Tensor):
                    tabular_feat = torch.tensor(tabular_feat)
                feature_list.append(tabular_feat.flatten())
                if 'tabular' not in feature_dims:
                    feature_dims['tabular'] = tabular_feat.flatten().shape[0]
            else:
                if 'tabular_warning_shown' not in feature_dims:
                    print(f"[Warning] tabular_features requested but not found in dataset")
                    feature_dims['tabular_warning_shown'] = True
        
        # === 8. ADMET features ===
        if feature_config.use_admet:
            if hasattr(d, 'admet_features') and d.admet_features is not None:
                admet_feat = d.admet_features
                if not isinstance(admet_feat, torch.Tensor):
                    admet_feat = torch.tensor(admet_feat)
                feature_list.append(admet_feat.flatten())
                if 'admet' not in feature_dims:
                    feature_dims['admet'] = admet_feat.flatten().shape[0]
            else:
                # ADMET features missing, use zero padding
                missing_counts['admet'] += 1
                if 'admet' in feature_dims:
                    zero_vec = torch.zeros(feature_dims['admet'])
                    feature_list.append(zero_vec)
                elif idx == 0:
                    if 'admet_warning_shown' not in feature_dims:
                        print(f"[Warning] admet_features requested but not found in first sample, will use zero padding")
                        feature_dims['admet_warning_shown'] = True
        
        # === 9. ICD features ===
        if feature_config.use_icd:
            if hasattr(d, 'icd_features') and d.icd_features is not None:
                icd_feat = d.icd_features
                if not isinstance(icd_feat, torch.Tensor):
                    icd_feat = torch.tensor(icd_feat)
                feature_list.append(icd_feat.flatten())
                if 'icd' not in feature_dims:
                    feature_dims['icd'] = icd_feat.flatten().shape[0]
            else:
                # ICD features missing, use zero padding
                missing_counts['icd'] += 1
                if 'icd' in feature_dims:
                    zero_vec = torch.zeros(feature_dims['icd'])
                    feature_list.append(zero_vec)
                elif idx == 0:
                    if 'icd_warning_shown' not in feature_dims:
                        print(f"[Warning] icd_features requested but not found in first sample, will use zero padding")
                        feature_dims['icd_warning_shown'] = True
        
        # === 10. Dosage features (NEW) ===
        if feature_config.use_dosage:
            if hasattr(d, 'dosage_features') and d.dosage_features is not None:
                dosage_feat = d.dosage_features
                if not isinstance(dosage_feat, torch.Tensor):
                    dosage_feat = torch.tensor(dosage_feat)
                feature_list.append(dosage_feat.flatten())
                if 'dosage' not in feature_dims:
                    feature_dims['dosage'] = dosage_feat.flatten().shape[0]
            else:
                # Dosage features missing, use zero padding
                missing_counts['dosage'] += 1
                if 'dosage' in feature_dims:
                    zero_vec = torch.zeros(feature_dims['dosage'])
                    feature_list.append(zero_vec)
                elif idx == 0:
                    if 'dosage_warning_shown' not in feature_dims:
                        print(f"[Warning] dosage_features requested but not found in first sample, will use zero padding")
                        feature_dims['dosage_warning_shown'] = True
        
        # Check if at least one feature is present
        if len(feature_list) == 0:
            raise ValueError(f"No features enabled or found in dataset at index {idx}! Please check feature_config.")
        
        # Concatenate all features
        x_vec = torch.cat(feature_list).numpy()
        X.append(x_vec)
        
        # Label
        y.append(int(d.failure_reason))
    
    # Handle second pass for zero padding if needed
    if feature_config.use_admet and 'admet' in feature_dims and missing_counts['admet'] > 0:
        admet_dim = feature_dims['admet']
        expected_dim = sum([dim for key, dim in feature_dims.items() 
                           if not key.endswith('_warning_shown')])
        for i, x_vec in enumerate(X):
            if x_vec.shape[0] < expected_dim:
                zero_padding = np.zeros(admet_dim)
                X[i] = np.concatenate([x_vec, zero_padding])
    
    if feature_config.use_icd and 'icd' in feature_dims and missing_counts['icd'] > 0:
        icd_dim = feature_dims['icd']
        expected_dim = sum([dim for key, dim in feature_dims.items() 
                           if not key.endswith('_warning_shown')])
        for i, x_vec in enumerate(X):
            if x_vec.shape[0] < expected_dim:
                zero_padding = np.zeros(icd_dim)
                X[i] = np.concatenate([x_vec, zero_padding])
    
    if feature_config.use_dosage and 'dosage' in feature_dims and missing_counts['dosage'] > 0:
        dosage_dim = feature_dims['dosage']
        expected_dim = sum([dim for key, dim in feature_dims.items() 
                           if not key.endswith('_warning_shown')])
        for i, x_vec in enumerate(X):
            if x_vec.shape[0] < expected_dim:
                zero_padding = np.zeros(dosage_dim)
                X[i] = np.concatenate([x_vec, zero_padding])
    
    X_array = np.array(X)
    y_array = np.array(y)
    
    # Print feature dimension info
    print(f"\n[Feature Dimensions]")
    total_dim = 0
    for feat_name, dim in feature_dims.items():
        if not feat_name.endswith('_warning_shown'):
            print(f"  {feat_name}: {dim}")
            total_dim += dim
    print(f"  Total: {total_dim}")
    
    # Print missing statistics
    if missing_counts['admet'] > 0 or missing_counts['icd'] > 0 or missing_counts['dosage'] > 0:
        print(f"\n[Missing Features Statistics]")
        if missing_counts['admet'] > 0:
            print(f"  ADMET missing: {missing_counts['admet']}/{len(dataset_list)} samples ({missing_counts['admet']/len(dataset_list)*100:.1f}%) - filled with zeros")
        if missing_counts['icd'] > 0:
            print(f"  ICD missing: {missing_counts['icd']}/{len(dataset_list)} samples ({missing_counts['icd']/len(dataset_list)*100:.1f}%) - filled with zeros")
        if missing_counts['dosage'] > 0:
            print(f"  Dosage missing: {missing_counts['dosage']}/{len(dataset_list)} samples ({missing_counts['dosage']/len(dataset_list)*100:.1f}%) - filled with zeros")
    
    print(f"\n[✓] Final feature matrix shape: {X_array.shape}")
    
    return X_array, y_array


def train_gbdt(X, y, save_model_path):
    """
    Train a GBDT (LightGBM) model.
    
    Args:
        X: Feature matrix
        y: Label array
        save_model_path: Path to save the trained model
    
    Returns:
        model: Trained LightGBM model
    """

    # 80/20 train-validation split
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.2, random_state=0, stratify=y
    )

    print(f"[✓] X_train: {X_train.shape}, X_val: {X_val.shape}, y_train: {y_train.shape}, y_val: {y_val.shape}")

    params = {
        'boosting_type': 'gbdt',
        'objective': 'binary',
        'metric': 'binary_logloss',
        'learning_rate': 0.005,
        'num_leaves': 128,
        'max_depth': 5,
        'min_data_in_leaf': 100,
        'feature_fraction': 0.3,
        'bagging_fraction': 0.6,
        'bagging_freq': 5,
        'lambda_l1': 0.5,
        'lambda_l2': 2.0,
        'min_gain_to_split': 0.01,
        'verbosity': -1,
        'n_jobs': 4,
    }

    lgb_train = lgb.Dataset(X_train, label=y_train)
    lgb_val = lgb.Dataset(X_val, label=y_val, reference=lgb_train)

    model = lgb.train(
        params,
        lgb_train,
        valid_sets=[lgb_val],
        num_boost_round=2000,
        callbacks=[
            lgb.early_stopping(20),
            lgb.log_evaluation(100)
        ]
    )

    # Save model
    if not os.path.exists(os.path.dirname(save_model_path)):
        os.makedirs(os.path.dirname(save_model_path))
    
    model.save_model(save_model_path)
    print(f"[✓] Model saved at: {save_model_path}")

    return model


def test_gbdt(X, y, model_path, threshold=0.5, verbose=True):
    """
    Test a pretrained GBDT model.

    Args:
        X: feature matrix
        y: ground truth labels
        model_path: path to the trained model file
        threshold: decision threshold for binary classification
        verbose: whether to print detailed metrics
    
    Returns:
        pr_auc: Precision-Recall AUC score
        y_pred: Predicted probabilities
    """

    # Check if model exists
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"[Error] Model file not found: {model_path}")
    
    # Load model
    model = lgb.Booster(model_file=model_path)
    print(f"[✓] Model loaded from: {model_path}")

    # Predict probabilities
    y_pred = model.predict(X)

    # Convert probabilities to binary predictions
    y_pred_labels = (y_pred >= threshold).astype(int)

    # Compute metrics
    pr_auc = average_precision_score(y, y_pred)
    
    if verbose:
        
        roc_auc = roc_auc_score(y, y_pred)
        precision = precision_score(y, y_pred_labels)
        recall = recall_score(y, y_pred_labels)
        f1 = f1_score(y, y_pred_labels)
        conf_matrix = confusion_matrix(y, y_pred_labels)
        
        # Extract confusion matrix components for label 0 (failure)
        # conf_matrix[i,j] where i=actual, j=predicted
        TP = conf_matrix[0, 0]  # True Positives: actual 0, predicted 0
        FN = conf_matrix[0, 1]  # False Negatives: actual 0, predicted 1
        FP = conf_matrix[1, 0]  # False Positives: actual 1, predicted 0
        TN = conf_matrix[1, 1]  # True Negatives: actual 1, predicted 1
        
        # Calculate failure detection rate (Recall for label 0)
        failure_detection_rate = TP / (TP + FN) if (TP + FN) > 0 else 0.0
        
        # Display metrics
        print(f"\n[Evaluation Metrics]")
        print(f"ROC AUC: {roc_auc:.4f}")
        print(f"Precision-Recall AUC (PRAUC): {pr_auc:.4f}")
        print(f"Precision: {precision:.4f}")
        print(f"Recall: {recall:.4f}")
        print(f"F1 Score: {f1:.4f}")
        print(f"Confusion Matrix:\n{conf_matrix}")
        
        # NEW: Failure Detection Analysis
        print(f"\n[Failure Detection Analysis (Label 0)]")
        print(f"True Positives (TP):  {TP:4d}  ← Correctly identified failures")
        print(f"False Negatives (FN): {FN:4d}  ← Missed failures")
        print(f"False Positives (FP): {FP:4d}  ← False alarms")
        print(f"True Negatives (TN):  {TN:4d}  ← Correctly identified non-failures")
        print(f"\nFailure Detection Rate: TP/(TP+FN) = {TP}/{TP+FN} = {failure_detection_rate:.4f} ({failure_detection_rate*100:.2f}%)")

    return pr_auc, y_pred


# Convenience functions
def train_pipeline(train_path, model_save_path, feature_config=None):
    """
    Training pipeline: load training data only -> train model
    
    Args:
        train_path: Training data path (.pt file)
        model_save_path: Model save path
        feature_config: FeatureConfig object to control which features to use
    
    Returns:
        model: Trained model
    """
    if feature_config is None:
        feature_config = FeatureConfig()
    
    print("=" * 80)
    print(">>> GBDT Training Pipeline")
    print("=" * 80)
    print(f"[CONFIG] Train data: {train_path}")
    print(f"[CONFIG] Model save: {model_save_path}\n")
    
    # Load training data only
    train_X, train_y = train_loader(train_path, feature_config=feature_config)
    print(f"[✓] Train samples: {len(train_X)}\n")
    
    # Train model
    print("[Training] Starting GBDT training...")
    model = train_gbdt(train_X, train_y, model_save_path)
    
    print("\n" + "=" * 80)
    print("[✓] Training pipeline completed!")
    print("=" * 80)
    
    return model


def test_pipeline(test_path, model_path, feature_config=None):
    """
    Testing pipeline: load test data only -> evaluate model
    
    Args:
        test_path: Test data path (.pt file)
        model_path: Model path
        feature_config: FeatureConfig object to control which features to use
    
    Returns:
        pr_auc: PR-AUC score
        predictions: Predicted probabilities
    """
    if feature_config is None:
        feature_config = FeatureConfig()
    
    print("=" * 80)
    print(">>> GBDT Testing Pipeline")
    print("=" * 80)
    print(f"[CONFIG] Test data: {test_path}")
    print(f"[CONFIG] Model: {model_path}\n")
    
    # Load test data only
    test_X, test_y = test_loader(test_path, feature_config=feature_config)
    print(f"[✓] Test samples: {len(test_X)}\n")
    
    # Test model
    print("[Testing] Evaluating model on test set...")
    pr_auc, predictions = test_gbdt(test_X, test_y, model_path)
    
    print("\n" + "=" * 80)
    print(f"[✓] Testing pipeline completed! PR-AUC: {pr_auc:.4f}")
    print("=" * 80)
    
    return pr_auc, predictions


def full_pipeline(train_path, test_path, model_save_path, feature_config=None):
    """
    Full pipeline: training + testing
    
    Args:
        train_path: Training data path (.pt file)
        test_path: Test data path (.pt file)
        model_save_path: Model save path
        feature_config: FeatureConfig object to control which features to use
    
    Returns:
        model: Trained model
        pr_auc: PR-AUC score
        predictions: Predicted probabilities
    """
    if feature_config is None:
        feature_config = FeatureConfig()
    
    print("=" * 80)
    print(">>> GBDT Full Pipeline (Train + Test)")
    print("=" * 80)
    print(f"[CONFIG] Train data: {train_path}")
    print(f"[CONFIG] Test data: {test_path}")
    print(f"[CONFIG] Model save: {model_save_path}\n")
    
    # Step 1: Training
    print("[Step 1/2] Training...")
    train_X, train_y = train_loader(train_path, feature_config=feature_config)
    model = train_gbdt(train_X, train_y, model_save_path)
    print()
    
    # Step 2: Testing
    print("[Step 2/2] Testing...")
    test_X, test_y = test_loader(test_path, feature_config=feature_config)
    pr_auc, predictions = test_gbdt(test_X, test_y, model_save_path)
    
    print("\n" + "=" * 80)
    print(f"[✓] Full pipeline completed! PR-AUC: {pr_auc:.4f}")
    print("=" * 80)
    
    return model, pr_auc, predictions


def ablation_study(train_path, test_path, model_save_dir):
    """
    Feature ablation study: test impact of each feature on results
    """
    print("=" * 80)
    print(">>> Feature Ablation Study")
    print("=" * 80)
    
    results = {}
    
    # Define test configurations
    test_configs = [
        ("All Features", FeatureConfig(
            use_intervention=True,
            use_condition=True,
            use_criteria=True,
            use_text_features=True,
            use_protocol_inclusion=True,
            use_protocol_exclusion=True,
            use_tabular=True,
            use_admet=True,
            use_icd=True,
            use_dosage=True,  # NEW
        )),
        ("All Except Dosage", FeatureConfig(
            use_intervention=True,
            use_condition=True,
            use_criteria=True,
            use_text_features=True,
            use_protocol_inclusion=True,
            use_protocol_exclusion=True,
            use_tabular=True,
            use_admet=True,
            use_icd=True,
            use_dosage=False,  # NEW
        )),
        ("Only Dosage", FeatureConfig(
            use_intervention=False,
            use_condition=False,
            use_criteria=False,
            use_text_features=False,
            use_protocol_inclusion=False,
            use_protocol_exclusion=False,
            use_tabular=False,
            use_admet=False,
            use_icd=False,
            use_dosage=True,  # NEW
        )),
        ("Dosage + ADMET + ICD", FeatureConfig(
            use_intervention=False,
            use_condition=False,
            use_criteria=False,
            use_text_features=False,
            use_protocol_inclusion=False,
            use_protocol_exclusion=False,
            use_tabular=False,
            use_admet=True,
            use_icd=True,
            use_dosage=True,  # NEW
        )),
        ("All Except ADMET ICD Dosage", FeatureConfig(
            use_intervention=True,
            use_condition=True,
            use_criteria=True,
            use_text_features=True,
            use_protocol_inclusion=True,
            use_protocol_exclusion=True,
            use_tabular=True,
            use_admet=False,
            use_icd=False,
            use_dosage=False,  # NEW
        )),
        ("Only ADMET", FeatureConfig(
            use_intervention=False,
            use_condition=False,
            use_criteria=False,
            use_text_features=False,
            use_protocol_inclusion=False,
            use_protocol_exclusion=False,
            use_tabular=False,
            use_admet=True,
            use_icd=False,
            use_dosage=False,
        )),
        ("Only ICD", FeatureConfig(
            use_intervention=False,
            use_condition=False,
            use_criteria=False,
            use_text_features=False,
            use_protocol_inclusion=False,
            use_protocol_exclusion=False,
            use_tabular=False,
            use_admet=False,
            use_icd=True,
            use_dosage=False,
        )),
        ("ADMET + ICD", FeatureConfig(
            use_intervention=False,
            use_condition=False,
            use_criteria=False,
            use_text_features=False,
            use_protocol_inclusion=False,
            use_protocol_exclusion=False,
            use_tabular=False,
            use_admet=True,
            use_icd=True,
            use_dosage=False,
        )),
        ("Tabular + ADMET + ICD", FeatureConfig(
            use_intervention=False,
            use_condition=False,
            use_criteria=False,
            use_text_features=False,
            use_protocol_inclusion=False,
            use_protocol_exclusion=False,
            use_tabular=True,
            use_admet=True,
            use_icd=True,
            use_dosage=False,
        )),
        ("Tabular + ADMET + ICD + Dosage", FeatureConfig(
            use_intervention=False,
            use_condition=False,
            use_criteria=False,
            use_text_features=False,
            use_protocol_inclusion=False,
            use_protocol_exclusion=False,
            use_tabular=True,
            use_admet=True,
            use_icd=True,
            use_dosage=True,  # NEW
        )),
        ("All Except Tabular", FeatureConfig(
            use_intervention=True,
            use_condition=True,
            use_criteria=True,
            use_text_features=True,
            use_protocol_inclusion=True,
            use_protocol_exclusion=True,
            use_tabular=False,
            use_admet=True,
            use_icd=True,
            use_dosage=True,  # NEW
        )),
        ("Only Tabular", FeatureConfig(
            use_intervention=False,
            use_condition=False,
            use_criteria=False,
            use_text_features=False,
            use_protocol_inclusion=False,
            use_protocol_exclusion=False,
            use_tabular=True,
            use_admet=False,
            use_icd=False,
            use_dosage=False,
        )),
        ("Tabular + Protocols", FeatureConfig(
            use_intervention=False,
            use_condition=False,
            use_criteria=False,
            use_text_features=False,
            use_protocol_inclusion=True,
            use_protocol_exclusion=True,
            use_tabular=True,
            use_admet=False,
            use_icd=False,
            use_dosage=False,
        )),
        ("Without Intervention", FeatureConfig(
            use_intervention=False,
            use_condition=True,
            use_criteria=True,
            use_text_features=True,
            use_protocol_inclusion=True,
            use_protocol_exclusion=True,
            use_tabular=True,
            use_admet=True,
            use_icd=True,
            use_dosage=True,  # NEW
        )),
        ("Without Condition", FeatureConfig(
            use_intervention=True,
            use_condition=False,
            use_criteria=True,
            use_text_features=True,
            use_protocol_inclusion=True,
            use_protocol_exclusion=True,
            use_tabular=True,
            use_admet=True,
            use_icd=True,
            use_dosage=True,  # NEW
        )),
        ("Without Criteria", FeatureConfig(
            use_intervention=True,
            use_condition=True,
            use_criteria=False,
            use_text_features=True,
            use_protocol_inclusion=True,
            use_protocol_exclusion=True,
            use_tabular=True,
            use_admet=True,
            use_icd=True,
            use_dosage=True,  # NEW
        )),
        ("Without Text Features", FeatureConfig(
            use_intervention=True,
            use_condition=True,
            use_criteria=True,
            use_text_features=False,
            use_protocol_inclusion=True,
            use_protocol_exclusion=True,
            use_tabular=True,
            use_admet=True,
            use_icd=True,
            use_dosage=True,  # NEW
        )),
        ("Without Protocol Inclusion", FeatureConfig(
            use_intervention=True,
            use_condition=True,
            use_criteria=True,
            use_text_features=True,
            use_protocol_inclusion=False,
            use_protocol_exclusion=True,
            use_tabular=True,
            use_admet=True,
            use_icd=True,
            use_dosage=True,  # NEW
        )),
        ("Without Protocol Exclusion", FeatureConfig(
            use_intervention=True,
            use_condition=True,
            use_criteria=True,
            use_text_features=True,
            use_protocol_inclusion=True,
            use_protocol_exclusion=False,
            use_tabular=True,
            use_admet=True,
            use_icd=True,
            use_dosage=True,  # NEW
        )),
        ("Without Both Protocols", FeatureConfig(
            use_intervention=True,
            use_condition=True,
            use_criteria=True,
            use_text_features=True,
            use_protocol_inclusion=False,
            use_protocol_exclusion=False,
            use_tabular=True,
            use_admet=True,
            use_icd=True,
            use_dosage=True,  # NEW
        )),
        ("Only Original Features", FeatureConfig(
            use_intervention=True,
            use_condition=True,
            use_criteria=True,
            use_text_features=False,
            use_protocol_inclusion=False,
            use_protocol_exclusion=False,
            use_tabular=False,
            use_admet=False,
            use_icd=False,
            use_dosage=False,
        )),
        ("Only Protocols", FeatureConfig(
            use_intervention=False,
            use_condition=False,
            use_criteria=False,
            use_text_features=False,
            use_protocol_inclusion=True,
            use_protocol_exclusion=True,
            use_tabular=False,
            use_admet=False,
            use_icd=False,
            use_dosage=False,
        )),
        ("Without ADMET", FeatureConfig(
            use_intervention=True,
            use_condition=True,
            use_criteria=True,
            use_text_features=True,
            use_protocol_inclusion=True,
            use_protocol_exclusion=True,
            use_tabular=True,
            use_admet=False,
            use_icd=True,
            use_dosage=True,  # NEW
        )),
        ("Without ICD", FeatureConfig(
            use_intervention=True,
            use_condition=True,
            use_criteria=True,
            use_text_features=True,
            use_protocol_inclusion=True,
            use_protocol_exclusion=True,
            use_tabular=True,
            use_admet=True,
            use_icd=False,
            use_dosage=True,  # NEW
        )),
    ]
    
    for config_name, config in test_configs:
        print(f"\n{'=' * 80}")
        print(f"Testing: {config_name}")
        print(f"{'=' * 80}")
        
        try:
            model_path = os.path.join(model_save_dir, f"model_{config_name.replace(' ', '_').lower()}.txt")
            model, pr_auc, predictions = full_pipeline(
                train_path, 
                test_path, 
                model_path, 
                feature_config=config
            )
            
            results[config_name] = {
                'pr_auc': pr_auc,
                'config': config,
                'model_path': model_path
            }
        except Exception as e:
            print(f"[Error] Failed for {config_name}: {e}")
            import traceback
            traceback.print_exc()
            results[config_name] = {
                'pr_auc': None,
                'config': config,
                'error': str(e)
            }
    
    # Print summary results
    print("\n" + "=" * 80)
    print(">>> Ablation Study Results Summary")
    print("=" * 80)
    print(f"{'Configuration':<40} {'PR-AUC':<10}")
    print("-" * 80)
    
    # Sort by PR-AUC descending
    sorted_results = sorted(
        [(name, res) for name, res in results.items() if res['pr_auc'] is not None],
        key=lambda x: x[1]['pr_auc'],
        reverse=True
    )
    
    for config_name, result in sorted_results:
        pr_auc = result['pr_auc']
        print(f"{config_name:<40} {pr_auc:.4f}")
    
    # Print failed configurations
    failed = [name for name, res in results.items() if res['pr_auc'] is None]
    if failed:
        print("\nFailed configurations:")
        for name in failed:
            print(f"  - {name}")
    
    return results


