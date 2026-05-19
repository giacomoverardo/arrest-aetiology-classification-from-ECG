import os
import logging
from datetime import datetime, timedelta

import pandas as pd

from .classificationDataset import ClassificationDataset
from ..utils.xml import extract_ecg_dict_from_soup, load_input_ecg

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def get_ecg_data_from_csv_filenames(data_path, csv_filename, frequency=500, verbose=False):
    """
    Extract ECG data dictionaries from XML files listed in a CSV.

    Args:
        data_path (str): Path to the data directory.
        csv_filename (str): Name of the CSV file containing ECG file list and metadata.
        frequency (int, optional): Expected sample frequency. Defaults to 500.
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
    # if source not in source_to_folder_map:
    #     raise ValueError(f"Source must be one of {list(source_to_folder_map.keys())}.")

    ecg_data = []
    for row in df.itertuples():
        file_name = row.file
        sample_frequency_base = row.ecg_sample_base
        sample_frequency_exponent = row.ecg_sample_exponent
        source = row.source
        folder_path = source_to_folder_map[source]
        subfolder_path = os.path.join(data_path, folder_path)
        file_path = os.path.join(subfolder_path, file_name)
        sample_frequency = sample_frequency_base * 10 ** sample_frequency_exponent

        # Determine if the sample frequency matches the expected frequency
        do_process = False

        if sample_frequency != frequency:
            sample_frequency_base1 = getattr(row, 'ecg_sample_base_1', None)
            sample_frequency_exponent1 = getattr(row, 'ecg_sample_exponent_1', None)
            if sample_frequency_base1 is not None and sample_frequency_exponent1 is not None:
                sample_frequency1 = sample_frequency_base1 * 10 ** sample_frequency_exponent1
                if sample_frequency1 == frequency:
                    do_process = True
                else:
                    if verbose:
                        logger.warning(
                            f"{row}\nWarning: Sample frequency {sample_frequency} and alternative {sample_frequency1} do not match expected frequency {frequency}."
                        )
            else:
                if verbose:
                    logger.warning(
                        f"{row}\nWarning: Sample frequency {sample_frequency} does not match expected frequency {frequency}, and no alternative sample frequency found."
                    )
        else:
            do_process = True

        if do_process:
            if os.path.exists(file_path):
                # Parse ECG XML and extract dictionary
                soup = load_input_ecg(file_path)
                ecg_dict = extract_ecg_dict_from_soup(soup, convert_np_fields_to_str=False)
                ecg_dict = ecg_dict["ecg_dict"]
                
                # Add metadata from CSV row to ecg_dict
                ecg_dict["ecg_number"] = row.ecg_number
                ecg_dict["source"] = source
                ecg_dict["file"] = file_name
                ecg_dict["qrs_count"] = row.qrs_count
                ecg_dict["acquisition_datetime"] = row.acquisition_datetime

                # Add cause of arrest/cause of death fields
                if source == "IHCA":
                    ecg_dict["causeOfArrestID"] = row.fu_cau
                    ecg_dict["fu_cau"] = row.fu_cau
                    ecg_dict["ar_arch_carr_arr_reas"] = float('nan')
                    ecg_dict["r_arr"] = row.R_Arr
                elif source == "OHCA":
                    ecg_dict["causeOfArrestID"] = row.ar_arch_carr_arr_reas
                    ecg_dict["fu_cau"] = float('nan')
                    ecg_dict["ar_arch_carr_arr_reas"] = row.ar_arch_carr_arr_reas
                    ecg_dict["r_arr"] = float('nan')
                else:
                    raise ValueError("Unknown source")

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


def get_mortality_30_days_dataset(
    csv_filename: str,
    datapath: str = "./data",
    format: str = "numpy",
    verbose: bool = False,
    **kwargs,
):
    """
    General function to get a dataset for 30 days mortality prediction from ECG XMLs.

    Args:
        csv_filename (str): The name of the CSV file containing the ECG file list and metadata.
        datapath (str): The path to the directory where the data is stored.
        format (str): The format of the data: 'numpy', 'torch', or 'pandas'.
        verbose (bool): If True, enables verbose logging.
        **kwargs: Additional keyword arguments for get_ecg_data_from_csv_filenames.

    Returns:
        Union[Tuple[Any, Any, List[str]], Tuple[Dataset, List[str]], Tuple[pd.DataFrame, List[str]]]:
            - If format is 'numpy': (X, y, classes)
            - If format is 'torch': (ClassificationDataset, classes)
            - If format is 'pandas': (DataFrame, classes)
        Where:
            - X: ECG data as numpy array
            - y: Labels as numpy array
            - classes: List of class names, ['No Mortality', 'Mortality']
    """
    import numpy as np

    # Step 1: Extract ECG data from XMLs using the CSV file
    ecg_data = get_ecg_data_from_csv_filenames(datapath, csv_filename, verbose=verbose, **kwargs)
    df = pd.DataFrame(ecg_data)

    # Define classes for the dataset
    classes =  ['No Mortality', 'Mortality']
    # Step 2: Select output format
    if format == "numpy":
        # 'ecg_data' is assumed to be the key for ECG signal data, 'mortality_30d' is the label
        X = np.stack(df["ecg_data"].values)
        y = np.array(df["mortality_30d"].values)
        return (X, y), classes
    elif format == "torch":
        # Return a ClassificationDataset for PyTorch
        return ClassificationDataset(
            df,
            data_key="ecg_data",
            label_key="mortality_30d",
            preprocess_fn=None,
        ), classes
    elif format == "pandas":
        # Return the raw DataFrame
        return df, classes
    else:
        raise ValueError("Invalid format. Supported formats are: numpy, torch, pandas.")


if __name__ == "__main__":
    pass