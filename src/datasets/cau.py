import os
from datetime import datetime, timedelta

import numpy as np
import pandas as pd

from .mortality import get_ecg_data_from_csv_filenames
from .classificationDataset import ClassificationDataset
import logging
from ..utils.xml import load_input_ecg, extract_ecg_dict_from_soup
from ..utils.ecg import check_ecg_validity
# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# IHCA mapping: fu_cau_code to ternary and binary class
fu_cau_to_ternary = {
    1: 2,    # Anaphylactic shock -> Other (2)
    2: 1,    # Asthma/COPD -> Pulmonary (1)
    3: 1,    # Aspiration -> Pulmonary (1)
    4: 1,    # Other respiratory insufficiency -> Pulmonary (1)
    5: 0,    # Myocardial infarction/ischemia -> Cardiac (0)
    6: 1,    # Other thromboembolism -> Pulmonary (1)
    7: 2,    # Aortic dissection/rupture -> Other (2)
    8: 2,    # Tamponade -> Other (2)
    9: 2,    # Stroke -> Other (2)
    10: 2,   # Other bleeding -> Other (2)
    11: 2,   # Acute abdomen -> Other (2)
    12: 2,   # Sepsis -> Other (2)
    13: 2,   # Other infection -> Other (2)
    14: 2,   # Intoxication -> Other (2)
    15: 2,   # Suicide -> Other (2)
    16: 2,   # Cancer -> Other (2)
    17: 2,   # Technical failure -> Other (2)
    18: 2,   # Tension pneumothorax -> Other (2)
    19: 2,   # Severe fluid loss -> Other (2)
    20: 2,   # Cerebral catastrophe -> Other (2)
    21: 0,   # Primary arrhythmia -> Cardiac (0)
    22: 0,   # Cardiomyopathy -> Cardiac (0)
    23: 0,   # Arrhythmia in heart-operated patients -> Cardiac (0)
    7777: 2, # Missing -> Other (2)
    8888: 2, # Uncertain -> Other (2)
    9999: 2  # Unknown -> Other (2)
}

fu_cau_to_binary = {
    1: 1,    # Anaphylactic shock -> Other (1)
    2: 1,    # Asthma/COPD -> Other (1)
    3: 1,    # Aspiration -> Other (1)
    4: 1,    # Other respiratory insufficiency -> Other (1)
    5: 0,    # Myocardial infarction/ischemia -> Cardiac (0)
    6: 1,    # Other thromboembolism -> Other (1)
    7: 1,    # Aortic dissection/rupture -> Other (1)
    8: 1,    # Tamponade -> Other (1)
    9: 1,    # Stroke -> Other (1)
    10: 1,   # Other bleeding -> Other (1)
    11: 1,   # Acute abdomen -> Other (1)
    12: 1,   # Sepsis -> Other (1)
    13: 1,   # Other infection -> Other (1)
    14: 1,   # Intoxication -> Other (1)
    15: 1,   # Suicide -> Other (1)
    16: 1,   # Cancer -> Other (1)
    17: 1,   # Technical failure -> Other (1)
    18: 1,   # Tension pneumothorax -> Other (1)
    19: 1,   # Severe fluid loss -> Other (1)
    20: 1,   # Cerebral catastrophe -> Other (1)
    21: 0,   # Primary arrhythmia -> Cardiac (0)
    22: 0,   # Cardiomyopathy -> Cardiac (0)
    23: 0,   # Arrhythmia in heart-operated patients -> Cardiac (0)
    7777: 1, # Missing -> Other (1)
    8888: 1, # Uncertain -> Other (1)
    9999: 1  # Unknown -> Other (1)
}
# fu_cau_to_binary = { # Use this for cardiac class is 1 and other is 0
#     1: 0,    # Anaphylactic shock -> Other (0)
#     2: 0,    # Asthma/COPD -> Other (0)
#     3: 0,    # Aspiration -> Other (0)
#     4: 0,    # Other respiratory insufficiency -> Other (0)
#     5: 1,    # Myocardial infarction/ischemia -> Cardiac (1)
#     6: 0,    # Other thromboembolism -> Other (0)
#     7: 0,    # Aortic dissection/rupture -> Other (0)
#     8: 0,    # Tamponade -> Other (0)
#     9: 0,    # Stroke -> Other (0)
#     10: 0,   # Other bleeding -> Other (0)
#     11: 0,   # Acute abdomen -> Other (0)
#     12: 0,   # Sepsis -> Other (0)
#     13: 0,   # Other infection -> Other (0)
#     14: 0,   # Intoxication -> Other (0)
#     15: 0,   # Suicide -> Other (0)
#     16: 0,   # Cancer -> Other (0)
#     17: 0,   # Technical failure -> Other (0)
#     18: 0,   # Tension pneumothorax -> Other (0)
#     19: 0,   # Severe fluid loss -> Other (0)
#     20: 0,   # Cerebral catastrophe -> Other (0)
#     21: 1,   # Primary arrhythmia -> Cardiac (1)
#     22: 1,   # Cardiomyopathy -> Cardiac (1)
#     23: 1,   # Arrhythmia in heart-operated patients -> Cardiac (1)
#     7777: 0, # Missing -> Other (0)
#     8888: 0, # Uncertain -> Other (0)
#     9999: 0  # Unknown -> Other (0)
# }

# OHCA mapping: ar_arch_carr_reas code to ternary and binary class
ar_arch_carr_reas_to_ternary = {
    1: 0,      # Heart disease -> Myocardial ischemia (0)
    2: 2,      # Drug overdose -> Other (2)
    3: np.nan, # Accident -> NaN
    4: 1,      # Lung disease -> Pulmonary (1)
    5: 1,      # Asphyxiation -> Pulmonary (1)
    6: 2,      # Suicide -> Other (2)
    7: np.nan, # Drowning -> NaN
    8: np.nan, # Sudden infant death -> NaN
    9: 2       # Other -> Other (2)
}

ar_arch_carr_reas_to_binary = {
    1: 0,      # Heart disease -> Cardiac (0)
    2: 1,      # Drug overdose -> Other (1)
    3: np.nan, # Accident -> NaN
    4: 1,      # Lung disease -> Other (1)
    5: 1,      # Asphyxiation -> Other (1)
    6: 1,      # Suicide -> Other (1)
    7: np.nan, # Drowning -> NaN
    8: np.nan, # Sudden infant death -> NaN
    9: 1       # Other -> Other (1)
}
# ar_arch_carr_reas_to_binary = { # Use this for cardiac class 1 and other is 0
#     1: 1,      # Heart disease -> Cardiac (1)
#     2: 0,      # Drug overdose -> Other (0)
#     3: np.nan, # Accident -> NaN
#     4: 0,      # Lung disease -> Other (0)
#     5: 0,      # Asphyxiation -> Other (0)
#     6: 0,      # Suicide -> Other (0)
#     7: np.nan, # Drowning -> NaN
#     8: np.nan, # Sudden infant death -> NaN
#     9: 0       # Other -> Other (0)
# }

def get_cau_all_dataset(
    csv_filename: str,
    num_classes: int = 3,
    datapath: str = "./data",
    format: str = "numpy",
    extract_ecg_fun_version: int = 1,
    verbose: bool = False,
    ignore_errors: bool = False,
    **kwargs,
):
    """
    Loads and processes a dataset for cause of arrest classification from ECG XMLs.

    Args:
        csv_filename (str): Name of the CSV file containing ECG file list and metadata.
        num_classes (int): Number of output classes (2 for binary, 3 for ternary). Default is 3.
        datapath (str): Path to the directory where the data is stored. Default is './data'.
        format (str): Output format: 'numpy', 'torch', or 'pandas'. Default is 'numpy'.
        verbose (bool): If True, enables verbose logging.
        **kwargs: Additional keyword arguments passed to get_ecg_data_from_csv_filenames.

    Returns:
        Tuple or DataFrame:
            - If format == 'numpy': (X, y, classes)
            - If format == 'torch': (ClassificationDataset, classes)
            - If format == 'pandas': (DataFrame, classes)

    Raises:
        ValueError: If num_classes is not 2 or 3, or if format is invalid.
    """
    # Extract ECG data from XMLs using the CSV file
    if extract_ecg_fun_version == 1:
        ecg_data = get_ecg_data_from_csv_filenames(datapath, csv_filename, verbose=verbose, **kwargs)
    elif extract_ecg_fun_version == 2:
        ecg_data = get_ecg_data_from_csv_filenames_v2(datapath, csv_filename, verbose=verbose, ignore_errors=ignore_errors, **kwargs) # Use without v2 if you want to use Samuel dataset version for rosc
    else:
        raise ValueError("extract_ecg_fun_version must be either 1 or 2.")
    df = pd.DataFrame(ecg_data)

    # # Remove rows with missing causeOfArrestID and print a warning
    # if df['causeOfArrestID'].isnull().any():
    #     num_rows_with_missing_cause = df['causeOfArrestID'].isnull().sum()
    #     print(f"Warning: {num_rows_with_missing_cause} rows have missing causeOfArrestID.")
    #     for index, row in df[df['causeOfArrestID'].isnull()].iterrows():
    #         print(f"Row {index} with causeOfArrestID: {row['causeOfArrestID']} will be dropped.")
    #     df = df.dropna(subset=['causeOfArrestID'])

    # Map causeOfArrestID to class labels
    if num_classes == 3:
        # IHCA: ternary mapping
        df.loc[df['source'] == 'IHCA', 'cau_label'] = df.loc[df['source'] == 'IHCA', 'causeOfArrestID'].map(fu_cau_to_ternary)
        # OHCA: ternary mapping
        df.loc[df['source'] == 'OHCA', 'cau_label'] = df.loc[df['source'] == 'OHCA', 'causeOfArrestID'].map(ar_arch_carr_reas_to_ternary)
        classes = ["Cardiac", "Pulmonary", "Other"]  # 0, 1, 2
    elif num_classes == 2:
        # IHCA: binary mapping
        df.loc[df['source'] == 'IHCA', 'cau_label'] = df.loc[df['source'] == 'IHCA', 'causeOfArrestID'].map(fu_cau_to_binary)
        # OHCA: binary mapping
        df.loc[df['source'] == 'OHCA', 'cau_label'] = df.loc[df['source'] == 'OHCA', 'causeOfArrestID'].map(ar_arch_carr_reas_to_binary)
        classes = ["Cardiac", "Other"]  # 0, 1
    else:
        raise ValueError("num_classes must be either 2 or 3.")

    # # Remove rows with NaN in cau_label (due to mapping) and print a warning
    # if df['cau_label'].isnull().any():
    #     print("The following causeOfArrestID values will be removed due to NaN mapping:")
    #     mapping = ar_arch_carr_reas_to_ternary if num_classes == 3 else ar_arch_carr_reas_to_binary
    #     for cause_k, cause_v in mapping.items():
    #         if cause_v is np.nan or (isinstance(cause_v, float) and np.isnan(cause_v)):
    #             print(f"causeOfArrestID: {cause_k} will be removed.")
    #     num_rows_with_missing_labels = df['cau_label'].isnull().sum()
    #     print(f"Warning: {num_rows_with_missing_labels} rows have missing cau_label after mapping.")
    #     for index, row in df[df['cau_label'].isnull()].iterrows():
    #         print(f"Row {index} with causeOfArrestID: {row['causeOfArrestID']} will be dropped.")
    #     df = df.dropna(subset=['cau_label'])

    # Set cau_label to "Other" for NaN values (due to mapping)
    if df['cau_label'].isnull().any():
        other_label = 2 if num_classes == 3 else 1 # When 0 is cardiac, 1 or 2 is other
        # other_label = 2 if num_classes == 3 else 0 # TODO update this if ternary classes change
        df.loc[df['cau_label'].isnull(), 'cau_label'] = other_label
        num_rows_fixed = df['cau_label'].isnull().sum()
        print(f"Info: {num_rows_fixed} rows with missing cau_label after mapping were set to 'Other' ({other_label}).")

    # Convert cau_label to integer type
    df['cau_label'] = df['cau_label'].astype(int)
    # Select output format
    return df_to_format(df, format=format), classes
    
def df_to_format(df, format="numpy"):
    """
    Convert a DataFrame to the specified format.

    Args:
        df (pd.DataFrame): The DataFrame to convert.
        format (str): The format to convert to: 'numpy', 'torch', or 'pandas'.

    Returns:
        Union[Tuple[np.ndarray, np.ndarray], ClassificationDataset, pd.DataFrame]:
            - If format == 'numpy': (X, y)
            - If format == 'torch': ClassificationDataset
            - If format == 'pandas': DataFrame
    """
    if format == "numpy":
        X = np.stack(df["ecg_data"].values)
        y = np.array(df["cau_label"].values)
        return X, y
    elif format == "torch":
        return ClassificationDataset(
            df,
            data_key="ecg_data",
            label_key="cau_label",
            preprocess_fn=None,
        )
    elif format == "pandas":
        return df
    else:
        raise ValueError("Invalid format. Supported formats are: numpy, torch, pandas.")

def get_cau_all_dataset_v2(
    csv_filename: str,
    num_classes: int = 3,
    datapath: str = "./data",
    format: str = "numpy",
    verbose: bool = False,
    source_filter: str = None,
    ignore_errors: bool = False,
    **kwargs,
):
    # Same as get_cau_all_dataset but uses the v2 version of get_ecg_data_from_csv_filenames and removes samples with more than 1 flatlined lead
    cau_df, classes = get_cau_all_dataset(
        csv_filename=csv_filename,
        num_classes=num_classes,
        datapath=datapath,
        format="pandas",
        verbose=verbose,
        extract_ecg_fun_version=2,  # Use v2 version
        ignore_errors=ignore_errors,
        **kwargs,
    )
    if source_filter is not None:
        assert source_filter in cau_df['source'].values, f"Source filter '{source_filter}' not found in DataFrame."
        cau_df = cau_df[cau_df['source'] == source_filter]
    
    # Print number of unique patients and number of rows before filtering
    print(f"Initial samples: {len(cau_df)}, unique patients: {cau_df['PatientID'].nunique()}")
    # Check if there is an overlap in patient id between IHCA and OHCA
    if 'IHCA' in cau_df['source'].values and 'OHCA' in cau_df['source'].values:
        ihca_patients = set(cau_df[cau_df['source'] == 'IHCA']['PatientID'].unique())
        ohca_patients = set(cau_df[cau_df['source'] == 'OHCA']['PatientID'].unique())
        overlapping_patients = ihca_patients.intersection(ohca_patients)
        if len(overlapping_patients) > 0:
            print(f"Warning: There are {len(overlapping_patients)} overlapping PatientIDs between IHCA and OHCA sources.")
    else:
        print("Only one source present, no overlap check needed.")
    def _fmt_counts(d):
        # Accept pd.Series (value_counts), dict, or other mapping/iterable
        if isinstance(d, pd.Series):
            items = d.to_dict().items()
        elif isinstance(d, dict):
            items = d.items()
        else:
            try:
                items = dict(d).items()
            except Exception:
                return str(d)
        return ", ".join(f"{k}:{v}" for k, v in items) if items else "none"

    def _patients_per_source(df):
        # returns dict source -> unique PatientID count
        try:
            s = df.groupby("source")["PatientID"].nunique()
            return s.to_dict()
        except Exception:
            return {}

    def _get_src_pat(pdict, key):
        return pdict.get(key, 0)

    # If ignore_errors is True, check if QRSCount matches QRSCountFromSection. Delete the samples where they don't match
    if ignore_errors:
        before_samples = len(cau_df)
        before_patients = cau_df["PatientID"].nunique()
        before_per_source = cau_df["source"].value_counts()
        before_patients_per_source = _patients_per_source(cau_df)

        if "QRSCount" in cau_df.columns and "QRSCountFromSection" in cau_df.columns:
            cau_df = cau_df[cau_df["QRSCount"] == cau_df["QRSCountFromSection"]]
            after_samples = len(cau_df)
            after_patients = cau_df["PatientID"].nunique()
            after_per_source = cau_df["source"].value_counts()
            after_patients_per_source = _patients_per_source(cau_df)

            print(
                f"[QRSCount filter] samples {before_samples}->{after_samples}, "
                f"patients {before_patients}->{after_patients} "
                f"(IHCA { _get_src_pat(before_patients_per_source, 'IHCA') }->{ _get_src_pat(after_patients_per_source, 'IHCA') }, "
                f"OHCA { _get_src_pat(before_patients_per_source, 'OHCA') }->{ _get_src_pat(after_patients_per_source, 'OHCA') }), "
                f"per-source { _fmt_counts(before_per_source) } -> { _fmt_counts(after_per_source) }"
            )
        else:
            print("[QRSCount filter] skipped (missing QRSCount or QRSCountFromSection).")

    # Removing samples with QRSCount less or equal than 3
    before_samples = len(cau_df)
    before_patients = cau_df["PatientID"].nunique()
    before_per_source = cau_df["source"].value_counts()
    before_patients_per_source = _patients_per_source(cau_df)

    cau_df = cau_df[cau_df["QRSCount"] > 3]

    after_samples = len(cau_df)
    after_patients = cau_df["PatientID"].nunique()
    after_per_source = cau_df["source"].value_counts()
    after_patients_per_source = _patients_per_source(cau_df)

    print(
        f"[QRSCount>3] samples {before_samples}->{after_samples}, "
        f"patients {before_patients}->{after_patients} "
        f"(IHCA { _get_src_pat(before_patients_per_source, 'IHCA') }->{ _get_src_pat(after_patients_per_source, 'IHCA') }, "
        f"OHCA { _get_src_pat(before_patients_per_source, 'OHCA') }->{ _get_src_pat(after_patients_per_source, 'OHCA') }), "
        f"per-source { _fmt_counts(before_per_source) } -> { _fmt_counts(after_per_source) }"
    )

    # Filter out samples with frequency not equal to 500 Hz
    before_samples = len(cau_df)
    before_patients = cau_df["PatientID"].nunique()
    before_per_source = cau_df["source"].value_counts()
    before_patients_per_source = _patients_per_source(cau_df)

    cau_df = cau_df[cau_df["frequency"] == 500]

    after_samples = len(cau_df)
    after_patients = cau_df["PatientID"].nunique()
    after_per_source = cau_df["source"].value_counts()
    after_patients_per_source = _patients_per_source(cau_df)

    print(
        f"[frequency==500] samples {before_samples}->{after_samples}, "
        f"patients {before_patients}->{after_patients} "
        f"(IHCA { _get_src_pat(before_patients_per_source, 'IHCA') }->{ _get_src_pat(after_patients_per_source, 'IHCA') }, "
        f"OHCA { _get_src_pat(before_patients_per_source, 'OHCA') }->{ _get_src_pat(after_patients_per_source, 'OHCA') }), "
        f"per-source { _fmt_counts(before_per_source) } -> { _fmt_counts(after_per_source) }"
    )

    # Remove samples with more than 1 flatlined lead (compute)
    before_samples = len(cau_df)
    before_patients = cau_df["PatientID"].nunique()
    before_per_source = cau_df["source"].value_counts()
    before_patients_per_source = _patients_per_source(cau_df)

    cau_df["num_zero_leads"] = cau_df["ecg_data"].apply(lambda x: check_ecg_validity(x, threshold=1e-7))
    print(f"[flatline check] samples checked {before_samples} (num_zero_leads computed), patients {before_patients} (IHCA {_get_src_pat(before_patients_per_source,'IHCA')}, OHCA {_get_src_pat(before_patients_per_source,'OHCA')})")

    # Filter out samples with more than 1 zero lead
    before_samples = len(cau_df)
    before_patients = cau_df["PatientID"].nunique()
    before_per_source = cau_df["source"].value_counts()
    before_patients_per_source = _patients_per_source(cau_df)

    cau_df = cau_df[cau_df["num_zero_leads"] <= 1]

    after_samples = len(cau_df)
    after_patients = cau_df["PatientID"].nunique()
    after_per_source = cau_df["source"].value_counts()
    after_patients_per_source = _patients_per_source(cau_df)

    print(
        f"[num_zero_leads<=1] samples {before_samples}->{after_samples}, "
        f"patients {before_patients}->{after_patients} "
        f"(IHCA { _get_src_pat(before_patients_per_source, 'IHCA') }->{ _get_src_pat(after_patients_per_source, 'IHCA') }, "
        f"OHCA { _get_src_pat(before_patients_per_source, 'OHCA') }->{ _get_src_pat(after_patients_per_source, 'OHCA') }), "
        f"per-source { _fmt_counts(before_per_source) } -> { _fmt_counts(after_per_source) }"
    )

    # Keep only the first chronological sample for each PatientID
    before_samples = len(cau_df)
    before_patients = cau_df["PatientID"].nunique()
    before_per_source = cau_df["source"].value_counts()
    before_patients_per_source = _patients_per_source(cau_df)

    cau_df = cau_df.sort_values("acquisition_datetime").groupby("PatientID", as_index=False).first()

    after_samples = len(cau_df)
    after_patients = cau_df["PatientID"].nunique()
    after_per_source = cau_df["source"].value_counts()
    after_patients_per_source = _patients_per_source(cau_df)

    print(
        f"[keep first per PatientID] samples {before_samples}->{after_samples}, "
        f"patients {before_patients}->{after_patients} "
        f"(IHCA { _get_src_pat(before_patients_per_source, 'IHCA') }->{ _get_src_pat(after_patients_per_source, 'IHCA') }, "
        f"OHCA { _get_src_pat(before_patients_per_source, 'OHCA') }->{ _get_src_pat(after_patients_per_source, 'OHCA') }), "
        f"per-source { _fmt_counts(before_per_source) } -> { _fmt_counts(after_per_source) }"
    )
    # Return in requested format
    return df_to_format(cau_df, format=format), classes
def get_ecg_data_from_csv_filenames_v2(data_path, csv_filename, verbose=False, ignore_errors: bool = False):
    """
    Extract ECG data dictionaries from XML files listed in a CSV.

    Args:
        data_path (str): Path to the data directory.
        csv_filename (str): Name of the CSV file containing ECG file list and metadata.
        verbose (bool, optional): If True, enables verbose logging. Defaults to False.

    Returns:
        list: List of dictionaries, each containing ECG data and metadata.
    """
    csv_path = os.path.join(data_path, csv_filename)
    df = pd.read_csv(csv_path)

    # Check required columns
    if 'file' not in df.columns:
        raise ValueError("CSV file must contain a 'file' column.")
    if 'source' not in df.columns:
        raise ValueError("CSV file must contain a 'source' column.")

    source_to_folder_map = {"IHCA": "IHCA_XML", "OHCA": "OHCA_XML"}

    ecg_data = []
    for row in df.itertuples():
        file_name = row.file
        source = row.source
        folder_path = source_to_folder_map[source]
        subfolder_path = os.path.join(data_path, folder_path)
        file_path = os.path.join(subfolder_path, file_name)

        if os.path.exists(file_path):
            # Parse ECG XML and extract dictionary
            try:
                soup = load_input_ecg(file_path)
                ecg_dict = extract_ecg_dict_from_soup(soup, convert_np_fields_to_str=False, ignore_errors=ignore_errors)
            except Exception as e:
                if verbose:
                    logger.error(f"Error processing file {file_path}: {e}")
                continue
            ecg_dict = ecg_dict["ecg_dict"]
            
            # Add metadata from CSV row to ecg_dict
            # ecg_dict["ecg_number"] = row.ecg_number
            ecg_dict["source"] = source
            ecg_dict["file"] = file_name
            # ecg_dict["qrs_count"] = row.qrs_count
            ecg_dict["acquisition_datetime"] = row.acquisition_datetime
            ecg_dict["alert_datetime"] = row.alert_datetime
            ecg_dict["rosc_datetime"] = row.rosc_datetime
            # Add cause of arrest/cause of death fields
            if source == "IHCA":
                ecg_dict["causeOfArrestID"] = row.FU_Cau
                ecg_dict["fu_cau"] = row.FU_Cau
                ecg_dict["ar_arch_carr_arr_reas"] = float('nan')
                r_arr_val = row.R_Arr # R_Arr is present only in IHCA
                ecg_dict["raw_r_arr"] = row.R_Arr
                ecg_dict["DischAlive"] = row.FU_Dis # Survival at discharge for IHCA
                ecg_dict["witnessed_collapse"] = row.R_CAWitn
                # 
            elif source == "OHCA":
                ecg_dict["causeOfArrestID"] = row.AR_ArchCarrArrReas
                ecg_dict["fu_cau"] = float('nan')
                ecg_dict["AR_ArchCarrArrReas"] = row.AR_ArchCarrArrReas
                # ecg_dict["r_arr"] = float('nan')
                r_arr_val = row.AR_ArchArrhythmias # R_Arr not present in OHCA, use AR_ArchArrhythmias instead
                ecg_dict["raw_r_arr"] = row.AR_ArchArrhythmias 
                ecg_dict["DischAlive"] = row.AFU_DischAlive # Survival at discharge for OHCA
                ecg_dict["witnessed_collapse"] = row.AR_Witn
            else:
                raise ValueError("Unknown source")
            # Create one-hot encoding for r_arr_0 ... r_arr_4 based on r_arr_val
            one_hot = [0, 0, 0, 0, 0]
            if pd.isnull(r_arr_val):
                one_hot[0] = 1
            elif r_arr_val in [1, 2, 3, 4]:
                one_hot[int(r_arr_val)] = 1
            # Assign to r_arr_0 ... r_arr_4
            for i in range(5):
                ecg_dict[f"r_arr_{i}"] = one_hot[i]
            # Compute 30 days mortality based on acquisition and death dates
            acq_datetime_str = getattr(row, 'acquisition_datetime', None)
            death_datetime_str = getattr(row, 'date_of_death', None)

            # Parse datetimes if present and not null
            try:
                acquisition_datetime = datetime.strptime(acq_datetime_str, "%Y-%m-%dT%H:%M:%SZ") if pd.notnull(acq_datetime_str) else None
            except Exception:
                try:
                    acquisition_datetime = datetime.strptime(acq_datetime_str, "%Y-%m-%d") if pd.notnull(acq_datetime_str) else None
                except Exception:
                    acquisition_datetime = None

            try:
                death_datetime = datetime.strptime(death_datetime_str, "%Y-%m-%dT%H:%M:%SZ") if pd.notnull(death_datetime_str) else None
            except Exception:
                try:
                    death_datetime = datetime.strptime(death_datetime_str, "%Y-%m-%d") if pd.notnull(death_datetime_str) else None
                except Exception:
                    death_datetime = None

            # Compute 30 days mortality
            mortality_30d = None
            if acquisition_datetime is not None and death_datetime is not None:
                delta = (death_datetime - acquisition_datetime).days
                mortality_30d = int(0 <= delta <= 30)
            elif death_datetime is None:
                mortality_30d = 0  # Alive at 30 days

            ecg_dict["mortality_30d"] = mortality_30d
            ecg_data.append(ecg_dict)
        else:
            if verbose:
                logger.warning(f"File {file_path} does not exist.")

    return ecg_data


def summarize_cau(
    df,
    dataset_name='cau',
    age_column='PatientAge',
    gender_column='Gender',
    source_column='source',
    label_column='cau_label',
    rhythm_column='raw_r_arr',
    survival_column='DischAlive',
    rhythm_map=None,
    verbose=True
):
    """
    Summary tailored for the 'cau' dataset.
    Prints counts/percentages for source (OHCA/IHCA), age (median/IQR),
    gender (percent male), cau_label distribution (0 = cardiac), rhythm mapping
    (raw_r_arr) and survival at discharge (DischAlive==1).
    Returns a dict with computed metrics.
    """
    import numpy as np
    import pandas as pd

    n = len(df)
    metrics = {'dataset': dataset_name, 'n_total': int(n)}

    def _p(*args, **kwargs):
        if verbose:
            print(*args, **kwargs)

    _p(f"Dataset: {dataset_name} | Rows: {n}")

    # Source OHCA/IHCA
    if source_column in df.columns:
        ohca = int((df[source_column] == 'OHCA').sum())
        ihca = int((df[source_column] == 'IHCA').sum())
        other = n - ohca - ihca
        metrics.update({'n_OHCA': ohca, 'pct_OHCA': float(ohca / n * 100) if n else None,
                        'n_IHCA': ihca, 'pct_IHCA': float(ihca / n * 100) if n else None,
                        'n_other_source': other, 'pct_other_source': float(other / n * 100) if n else None})
        _p(f"OHCA: {ohca} ({metrics['pct_OHCA']:.2f}%), IHCA: {ihca} ({metrics['pct_IHCA']:.2f}%), Other: {other} ({metrics['pct_other_source']:.2f}%)")
    else:
        _p(f"Column '{source_column}' not found. Skipping source summary.")

    # Cardiac/non-cardiac counts by source (IHCA/OHCA)
    if source_column in df.columns and label_column in df.columns:
        _p("Cardiac/non-cardiac by source (IHCA/OHCA):")
        by_source_cc = {}
        for src in ['IHCA', 'OHCA']:
            g = df[df[source_column] == src]
            n_cardiac = int((g[label_column] == 0).sum())
            n_non_cardiac = int((g[label_column] != 0).sum())
            by_source_cc[src] = {'n_cardiac': n_cardiac, 'n_non_cardiac': n_non_cardiac}
            metrics[f"n_cardiac_{src}"] = n_cardiac
            metrics[f"n_non_cardiac_{src}"] = n_non_cardiac
            _p(f"  {src}: cardiac {n_cardiac}, non-cardiac {n_non_cardiac}")
        metrics['by_source_cardiac_non'] = by_source_cc
    else:
        _p(f"Columns '{source_column}' or '{label_column}' not found. Skipping cardiac/non-cardiac by source.")

    # Age extraction and summary (handles '65 YEARS' etc.)
    def _extract_age(val):
        if pd.isnull(val):
            return np.nan
        s = str(val).strip().upper()
        if s.endswith('YEARS'):
            s = s[:-5].strip()
        try:
            return float(s)
        except Exception:
            return np.nan

    if age_column in df.columns:
        raw_col = f"{age_column}_raw"
        if raw_col not in df.columns:
            df[raw_col] = df[age_column].apply(_extract_age)
        ages = df[raw_col].dropna()
        median_age = float(ages.median()) if len(ages) else None
        iqr_age = float(ages.quantile(0.75) - ages.quantile(0.25)) if len(ages) else None
        metrics.update({'age_median': median_age, 'age_iqr': iqr_age, 'n_age': int(len(ages))})
        _p(f"Age (n={len(ages)}): median={median_age}, IQR={iqr_age}")
    else:
        _p(f"Column '{age_column}' not found. Skipping age summary.")

    # Gender / percent male
    if gender_column in df.columns:
        gender_vals = df[gender_column].astype(str).str.upper().fillna('')
        is_male = gender_vals.isin(['MALE', 'M'])
        n_male = int(is_male.sum())
        pct_male = float(n_male / n * 100) if n else None
        metrics.update({'n_male': n_male, 'pct_male': pct_male})
        _p(f"Males: {n_male} / {n} ({pct_male:.2f}%)")
    else:
        _p(f"Column '{gender_column}' not found. Skipping gender summary.")

    # Cardiac/non-cardiac counts by gender (Male/Female)
    if gender_column in df.columns and label_column in df.columns:
        gender_vals = df[gender_column].astype(str).str.upper().fillna('')
        mask_male = gender_vals.isin(['MALE', 'M'])
        mask_female = gender_vals.isin(['FEMALE', 'F'])

        n_cardiac_male = int(((df[label_column] == 0) & mask_male).sum())
        n_non_cardiac_male = int(((df[label_column] != 0) & mask_male).sum())
        n_cardiac_female = int(((df[label_column] == 0) & mask_female).sum())
        n_non_cardiac_female = int(((df[label_column] != 0) & mask_female).sum())

        metrics.update({
            'n_cardiac_male': n_cardiac_male,
            'n_non_cardiac_male': n_non_cardiac_male,
            'n_cardiac_female': n_cardiac_female,
            'n_non_cardiac_female': n_non_cardiac_female,
            'by_gender_cardiac_non': {
                'Male': {'n_cardiac': n_cardiac_male, 'n_non_cardiac': n_non_cardiac_male},
                'Female': {'n_cardiac': n_cardiac_female, 'n_non_cardiac': n_non_cardiac_female}
            }
        })
        _p(f"By gender -> Male: cardiac {n_cardiac_male}, non-cardiac {n_non_cardiac_male} | Female: cardiac {n_cardiac_female}, non-cardiac {n_non_cardiac_female}")
    else:
        _p(f"Columns '{gender_column}' or '{label_column}' not found. Skipping cardiac/non-cardiac by gender.")

    # cau_label == 0 (cardiac) percentage
    if label_column in df.columns:
        n_card = int((df[label_column] == 0).sum())
        pct_card = float(n_card / n * 100) if n else None
        metrics.update({'n_cardiac': n_card, 'pct_cardiac': pct_card})
        _p(f"cau_label == 0 (cardiac): {n_card} ({pct_card:.2f}%)")
    else:
        _p(f"Column '{label_column}' not found. Skipping cau_label summary.")

    # raw_r_arr mapping and counts
    if rhythm_column in df.columns:
        if rhythm_map is None:
            rhythm_map = {
                1: 'VF',
                2: 'VT',
                3: 'PEA',
                4: 'Asystoli/Bradykardi <60 hos barn'
            }
        mapped = df[rhythm_column].map(rhythm_map)
        # keep NaN labels explicit
        mapped_labels = mapped.fillna(df[rhythm_column].astype(str))
        counts = mapped_labels.value_counts(dropna=False)
        metrics['rhythm_counts'] = {str(k): int(v) for k, v in counts.to_dict().items()}
        _p("raw_r_arr rhythm occurrences (mapped):")
        for label, cnt in counts.items():
            _p(f"  {label}: {cnt} ({cnt / n * 100:.2f}%)")
    else:
        _p(f"Column '{rhythm_column}' not found. Skipping rhythm summary.")

    # Cardiac/non-cardiac occurrences by initial rhythm
    if rhythm_column in df.columns and label_column in df.columns:
        _p("Cardiac/non-cardiac by initial rhythm:")
        by_rhythm_cc = {}
        for ir, g in df.groupby(rhythm_column, dropna=False):
            if rhythm_map and pd.notnull(ir) and ir in rhythm_map:
                ir_key = rhythm_map.get(ir)
            else:
                ir_key = 'NaN' if pd.isna(ir) else str(ir)
            n_cardiac = int((g[label_column] == 0).sum())
            n_non_cardiac = int((g[label_column] != 0).sum())
            by_rhythm_cc[ir_key] = {'n_cardiac': n_cardiac, 'n_non_cardiac': n_non_cardiac}
            _p(f"  {ir_key}: cardiac {n_cardiac}, non-cardiac {n_non_cardiac}")
        metrics['by_initial_rhythm_cardiac_non'] = by_rhythm_cc
    else:
        _p(f"Columns '{rhythm_column}' or '{label_column}' not found. Skipping cardiac/non-cardiac by initial rhythm.")

    # Survival at discharge (DischAlive == 1)
    if survival_column in df.columns:
        n_surv = int((df[survival_column] == 1).sum())
        pct_surv = float(n_surv / n * 100) if n else None
        metrics.update({'n_survived_discharge': n_surv, 'pct_survived_discharge': pct_surv})
        _p(f"Survival at discharge ({survival_column}==1): {n_surv} / {n} ({pct_surv:.2f}%)")
    else:
        _p(f"Column '{survival_column}' not found. Skipping survival summary.")

    if survival_column in df.columns and label_column in df.columns:
        _p("Cardiac/non-cardiac survival at discharge:")
        by_surv_cc = {}
        for surv_status, g in df.groupby(survival_column):
            n_cardiac = int((g[label_column] == 0).sum())
            n_non_cardiac = int((g[label_column] != 0).sum())
            by_surv_cc[surv_status] = {'n_cardiac': n_cardiac, 'n_non_cardiac': n_non_cardiac}
            _p(f"  DischAlive={surv_status}: cardiac {n_cardiac}, non-cardiac {n_non_cardiac}")
        # Count nan survival status as well
        if df[survival_column].isnull().any():
            g = df[df[survival_column].isnull()]
            n_cardiac = int((g[label_column] == 0).sum())
            n_non_cardiac = int((g[label_column] != 0).sum())
            by_surv_cc['NaN'] = {'n_cardiac': n_cardiac, 'n_non_cardiac': n_non_cardiac}
            _p(f"  DischAlive=NaN: cardiac {n_cardiac}, non-cardiac {n_non_cardiac}")
        metrics['by_discharge_survival_cardiac_non'] = by_surv_cc
    # Witnessed / percent witnessed
    witnessed_column = 'witnessed_collapse'
    if witnessed_column in df.columns:
        n_witnessed = int((df[witnessed_column] == 1).sum())
        pct_witnessed = float(n_witnessed / n * 100) if n else None
        metrics.update({'n_witnessed': n_witnessed, 'pct_witnessed': pct_witnessed})
        _p(f"Witnessed: {n_witnessed} / {n} ({pct_witnessed:.2f}%)")
    else:
        _p(f"Column '{witnessed_column}' not found. Skipping witnessed summary.")
    
    if witnessed_column in df.columns and label_column in df.columns:
        _p("Cardiac/non-cardiac by witnessed status:")
        by_witnessed_cc = {}
        for wit_status, g in df.groupby(witnessed_column):
            n_cardiac = int((g[label_column] == 0).sum())
            n_non_cardiac = int((g[label_column] != 0).sum())
            by_witnessed_cc[wit_status] = {'n_cardiac': n_cardiac, 'n_non_cardiac': n_non_cardiac}
            _p(f"  witnessed_collapse={wit_status}: cardiac {n_cardiac}, non-cardiac {n_non_cardiac}")
        # Check NaN witnessed status as well
        if df[witnessed_column].isnull().any():
            g = df[df[witnessed_column].isnull()]
            n_cardiac = int((g[label_column] == 0).sum())
            n_non_cardiac = int((g[label_column] != 0).sum())
            by_witnessed_cc['NaN'] = {'n_cardiac': n_cardiac, 'n_non_cardiac': n_non_cardiac}
            _p(f"  witnessed_collapse=NaN: cardiac {n_cardiac}, non-cardiac {n_non_cardiac}")
        metrics['by_witnessed_collapse_cardiac_non'] = by_witnessed_cc
    return metrics


if __name__ == "__main__":
    pass