import pandas as pd
from .mortality import get_ecg_data_from_csv_filenames, get_mortality_30_days_dataset
from ..utils.xml import extract_ecg_dict_from_soup, load_input_ecg
from datetime import datetime, timedelta
import os
from .classificationDataset import ClassificationDataset

# Step 1: Map fu_cau to description
fu_cau_to_description = {
    1: "Anaphylactic shock",
    2: "Asthma/Chronic Obstructive Pulmonary Disease (COPD)",
    3: "Aspiration",
    4: "Other respiratory insufficiency",
    5: "Myocardial infarction/ischemia",
    6: "Other thromboembolism",
    7: "Aortic dissection/rupture",
    8: "Tamponade",
    9: "Stroke",
    10: "Other bleeding",
    11: "Acute abdomen",
    12: "Sepsis",
    13: "Other infection",
    14: "Intoxication",
    15: "Suicide",
    16: "Cancer",
    17: "Technical failure",
    18: "Tension pneumothorax",
    19: "Severe fluid loss, e.g., diarrhea, vomiting",
    20: "Cerebral catastrophe",
    21: "Primary arrhythmia",
    22: "Cardiomyopathy",
    23: "Missing",
    8888: "Uncertain"
}
 
# 1: "Anaphylactic shock", -> 6 -> "Other non-cardiac", -> "Other" -> 3
# 2: "Asthma/Chronic Obstructive Pulmonary Disease (COPD)", ->3 -> "Pulmonary", -> "Pulmonary" -> 2
# 3: "Aspiration",    -> 3 -> "Pulmonary", -> "Pulmonary" -> 2
# 4: "Other respiratory insufficiency", -> 3 -> "Pulmonary", -> "Pulmonary" -> 2
# 5: "Myocardial infarction/ischemia", -> 1 -> "Myocardial ischemia",
# 6: "Other thromboembolism", -> 3 -> "Pulmonary", -> "Pulmonary" -> 2
# 7: "Aortic dissection/rupture", -> 5 -> "Hemorrhage", -> "Other" -> 3
# 8: "Tamponade", -> 2 -> "Other cardiac", ->"Other" -> 3
# 9: "Stroke", -> 6 -> "Other non-cardiac", -> "Other" -> 3
# 10: "Other bleeding", -> 5 -> "Hemorrhage", -> "Other" -> 3
# 11: "Acute abdomen", -> 6 -> "Other non-cardiac", -> "Other" -> 3
# 12: "Sepsis", -> 4 -> "Infection", -> "Other" -> 3
# 13: "Other infection", -> 4 -> "Infection", -> "Other" -> 3
# 14: "Intoxication", -> 6 -> "Other non-cardiac", -> "Other" -> 3
# 15: "Suicide", -> 6 -> "Other non-cardiac", -> "Other" -> 3
# 16: "Cancer", -> 6 -> "Other non-cardiac", -> "Other" -> 3
# 17: "Technical failure", -> 6 -> "Other non-cardiac", -> "Other" -> 3
# 18: "Tension pneumothorax",  -> ??? #
# 19: "Severe fluid loss, e.g., diarrhea, vomiting", -> ???
# 20: "Cerebral catastrophe", -> 6 -> "Other non-cardiac", -> "Other" -> 3
# 21: "Primary arrhythmia", -> 2 "Other cardiac", -> "Other" -> 3
# 22: "Cardiomyopathy", -> 2 "Other cardiac", -> "Other" -> 3
# 23: "Missing", -> 8 -> "Other", -> "Other" -> 3
# 8888: "Uncertain" -> 7 -> "Unknown" -> "Other" -> 3

# Mapping from fu_cau description to code for cau_join
description_to_cau_join = {
    "Myocardial infarction/ischemia": "1",
    "Primary arrhythmia": "2",
    "Cardiomyopathy": "2",
    "Tamponade": "2",
    "Asthma/Chronic Obstructive Pulmonary Disease (COPD)": "3",
    "Other respiratory insufficiency": "3",
    "Aspiration": "3",
    "Other thromboembolism": "3",
    "Sepsis": "4",
    "Other infection": "4",
    "Aortic dissection/rupture": "5",
    "Other bleeding": "5",
    "Anaphylactic shock": "6",
    "Acute abdomen": "6",
    "Suicide": "6",
    "Intoxication": "6",
    "Cancer": "6",
    "Cerebral catastrophe": "6",
    "Stroke": "6",
    "Technical failure": "6",
    "Uncertain": "7",
    "Missing": "8"
}

# Levels and labels for cau_join
# This is used to categorize causes of death into broader categories
cau_join_levels = ['1', '2', '3', '4', '5', '6', '7', '8']
cau_join_labels = [
    "Myocardial ischemia",
    "Other cardiac",
    "Pulmonary",
    "Infection",
    "Hemorrhage",
    "Other non-cardiac",
    "Unknown",
    "Other"
]
 
broad_ternary_categories = {
    "Myocardial ischemia": 1,
    "Pulmonary": 2,
    "Other": 3,
}

broad_binary_categories = {
    "Cardiac": 1,   
    "Other": 2,
}



def get_fu_cau_dataset(
    csv_filename: str,
    num_classes: int = 3,
    datapath: str = "./data",
    format: str = "numpy",
    **kwargs,
):
    """
    Loads and processes ECG dataset with cause-of-arrest labels adapted per source (IHCA vs OHCA).

    Args:
        csv_filename (str): CSV file name with ECG paths and metadata.
        datapath (str): Path to the ECG dataset folder.
        format (str): One of "numpy", "torch", or "pandas".
        num_classes (int): Either 2 or 3 class grouping.
        **kwargs: Extra arguments passed to ECG parser.

    Returns:
        ECG dataset in desired format with causeOfArrest labels.
    """
    import numpy as np

    # Load ECG + metadata
    ecg_data = get_ecg_data_from_csv_filenames(datapath, csv_filename, **kwargs)
    df = pd.DataFrame(ecg_data)

    # IHCA mappings
    fu_cau_to_description = {
        1: "Anaphylactic shock",
        2: "Asthma/Chronic Obstructive Pulmonary Disease (COPD)",
        3: "Aspiration",
        4: "Other respiratory insufficiency",
        5: "Myocardial infarction/ischemia",
        6: "Other thromboembolism",
        7: "Aortic dissection/rupture",
        8: "Tamponade",
        9: "Stroke",
        10: "Other bleeding",
        11: "Acute abdomen",
        12: "Sepsis",
        13: "Other infection",
        14: "Intoxication",
        15: "Suicide",
        16: "Cancer",
        17: "Technical failure",
        18: "Tension pneumothorax",
        19: "Severe fluid loss, e.g., diarrhea, vomiting",
        20: "Cerebral catastrophe",
        21: "Primary arrhythmia",
        22: "Cardiomyopathy",
        23: "Arrhythmia in heart-operated patients",
        8888: "Uncertain",
        9999: "Unknown"
    }

    ihca_desc_to_group = {
        "Myocardial infarction/ischemia": "1",
        "Primary arrhythmia": "2",
        "Cardiomyopathy": "2",
        "Tamponade": "2",
        "Arrhythmia in heart-operated patients": "2",
        "Asthma/Chronic Obstructive Pulmonary Disease (COPD)": "3",
        "Other respiratory insufficiency": "3",
        "Aspiration": "3",
        "Other thromboembolism": "3",
        "Sepsis": "4",
        "Other infection": "4",
        "Aortic dissection/rupture": "5",
        "Other bleeding": "5",
        "Anaphylactic shock": "6",
        "Acute abdomen": "6",
        "Suicide": "6",
        "Intoxication": "6",
        "Cancer": "6",
        "Cerebral catastrophe": "6",
        "Stroke": "6",
        "Technical failure": "6",
        "Severe fluid loss, e.g., diarrhea, vomiting": "6",
        "Uncertain": "7",
        "Unknown": "8"
    }
    
    # OHCA mappings
    ohca_code_to_description = {
        1: "Heart disease",
        2: "Drug overdose",
        3: "Accident",
        4: "Lung disease",
        5: "Asphyxiation",
        6: "Suicide",
        7: "Drowning",
        8: "Sudden infant death",
        9: "Other"
    }

    # Step 1: Apply description column based on source
    df['cause_description'] = None
    df.loc[df['source'] == 'IHCA', 'causeOfArrest_description'] = df.loc[df['source'] == 'IHCA', 'causeOfArrestID'].map(fu_cau_to_description)
    df.loc[df['source'] == 'OHCA', 'causeOfArrest_description'] = df.loc[df['source'] == 'OHCA', 'causeOfArrestID'].map(ohca_code_to_description)

    # Step 2: Map description to groupings
    def map_group(row):
        if row['source'] == 'IHCA':
            return ihca_desc_to_group.get(row['causeOfArrest_description'], None)
        elif row['source'] == 'OHCA':
            return str(row['AR_ArchCarrArrReas']) if not pd.isnull(row['AR_ArchCarrArrReas']) else None
        return None

    df['cause_group'] = df.apply(map_group, axis=1)

    # Step 3: Generate class labels for model under requested granularity
    if num_classes == 3:
        df['causeOfArrest'] = df['cause_group'].map({
            "1": 1,  # Myocardial / cardiac
            "2": 2, "3": 2, "4": 2, "5": 2  # Pulmonary or non-cardiac acute
        }).fillna(3).astype(int)
    elif num_classes == 2:
        df['causeOfArrest'] = df['cause_group'].map({
            "1": 1  # Cardiac
        }).fillna(2).astype(int)
    else:
        raise ValueError("num_classes must be either 2 or 3.")

    # Step 4: Return formatted dataset
    if format == "numpy":
        X = np.stack(df["ecg_data"].values)
        y = np.array(df["causeOfArrest"].values)
        return X, y
    elif format == "torch":
        return ClassificationDataset(
            df,
            data_key="ecg_data",
            label_key="causeOfArrest",
            preprocess_fn=None,
        )
    elif format == "pandas":
        return df
    else:
        raise ValueError("Invalid format. Supported formats are: numpy, torch, pandas.")