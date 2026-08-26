import argparse
from gbdt import train_gbdt, test_gbdt, data_loader, FeatureConfig, train_loader, test_loader
import os

base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../data/clinicaltrial/encodings"))
model_dir = os.path.join(os.path.dirname(__file__), "checkpoints")
os.makedirs(model_dir, exist_ok=True)

if __name__ == "__main__":
    
    # # example to run train and test for enroll
    
    
    "enroll model"
    
    train_data_path = os.path.join(base_dir, "enroll", "train.pt")
    test_data_path = os.path.join(base_dir, "enroll", "test.pt")
    model_path = os.path.join(model_dir, "gbdt_enroll_model.txt")
    
    config = FeatureConfig(
        use_intervention=True,
        use_condition=True,
        use_criteria=False,
        use_text_features=True,
        use_protocol_inclusion=True,
        use_protocol_exclusion=True,
        use_tabular=True,
        use_admet=False,
        use_icd=False,
        use_dosage=False
    )

    train_X, train_y = train_loader(train_data_path, feature_config=config)
    test_X, test_y = test_loader(test_data_path, feature_config=config)
    train_gbdt(train_X, train_y, model_path)
    test_gbdt(test_X, test_y, model_path, threshold=0.6, verbose=True)
    
    
    "safety model"
    
    train_data_path = os.path.join(base_dir, "safety", "train.pt")
    test_data_path = os.path.join(base_dir, "safety", "test.pt")
    model_path = os.path.join(model_dir, "gbdt_safety_model.txt")
    
    config = FeatureConfig(
        use_intervention=True,
        use_condition=True,
        use_criteria=False,
        use_text_features=True,
        use_protocol_inclusion=True,
        use_protocol_exclusion=True,
        use_tabular=True,
        use_admet=True,
        use_icd=True,
        use_dosage=True
    )

    train_X, train_y = train_loader(train_data_path, feature_config=config)
    test_X, test_y = test_loader(test_data_path, feature_config=config)
    train_gbdt(train_X, train_y, model_path)
    test_gbdt(test_X, test_y, model_path, threshold=0.9, verbose=True)
    
    
    "efficacy model"
    
    train_data_path = os.path.join(base_dir, "efficacy", "train.pt")
    test_data_path = os.path.join(base_dir, "efficacy", "test.pt")
    model_path = os.path.join(model_dir, "gbdt_efficacy_model.txt")
    

    
    config = FeatureConfig(
        use_intervention=True,
        use_condition=True,
        use_criteria=False,
        use_text_features=True,
        use_protocol_inclusion=True,
        use_protocol_exclusion=True,
        use_tabular=True,
        use_admet=True,
        use_icd=True,
        use_dosage=True
    )

    train_X, train_y = train_loader(train_data_path, feature_config=config)
    test_X, test_y = test_loader(test_data_path, feature_config=config)
    
    train_gbdt(train_X, train_y, model_path)
    test_gbdt(test_X, test_y, model_path, threshold=0.85, verbose=True)