import os
import pandas as pd
import numpy as np
from typing import List, Dict, Any, Tuple, Optional, Union
from torch.utils.data import Dataset
from .classificationDataset import ClassificationDataset

def create_30days_mortality_df_from_last_ecg(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create a dataset for 30 days mortality prediction from the last ECG data.
    The dataset will contain the following columns:
    - 'data': the last ECG data
    - 'label': 1 if the patient died within 30 days, 0 otherwise
    """
    # Create a new dataframe to store the last ECG data and the label
    mortality_df = df[["ecg_data", "30_days_mortality"]].copy()
    # Take the last ECG data in the list contained in the column 'ecg_data'
    mortality_df["ecg_data"] = mortality_df["ecg_data"].apply(
        lambda ecg: np.array(ecg[-1]) if isinstance(ecg, list) and len(ecg) > 0 else None
    )
    # Rename the columns for clarity
    mortality_df.rename(columns={"ecg_data": "data", "30_days_mortality": "label"}, inplace=True)
    return mortality_df

def get_ihca_mortality_30_days_dataset(
    filename: str,
    datapath: str = "./data",
    from_last_ecg: bool = True,
    format: str = "numpy",
    **kwargs: Any,
) -> Union[Tuple[Any, Any], Dataset, pd.DataFrame]:
    """
    Get the IHCA dataset for 30 days mortality prediction.

    Args:
        filename (str): The name of the file containing the processed IHCA data.
        datapath (str): The path to the directory where the data is stored.
        from_last_ecg (bool): If True, use only the last ECG data for each patient for prediction (currently only True is supported).
        format (str): The format of the data: 'numpy', 'torch', or 'pandas'.
        **kwargs: Additional keyword arguments.

    Returns:
        Union[Tuple[Any, Any], Dataset, pd.DataFrame]: A dataset containing the IHCA data for 30 days mortality prediction.
    """
    # Load the IHCA dataset from the specified path
    ihca_df = pd.read_pickle(os.path.join(datapath, filename))
    # Create a new dataframe for 30 days mortality prediction
    if from_last_ecg:
        ihca_mortality_df = create_30days_mortality_df_from_last_ecg(ihca_df)
    else:
        raise NotImplementedError("Only from_last_ecg=True is supported for now.")

    # Select the output format
    if format == "numpy":
        # Ensure features and labels are numpy arrays (not arrays of objects)
        X = np.stack(ihca_mortality_df.data.values)
        y = np.array(ihca_mortality_df.label.values)
        return X, y
    elif format == "torch":
        # Return as a torch Dataset
        return ClassificationDataset(
            ihca_mortality_df,
            data_key="data",
            label_key="label",
            preprocess_fn=None,
        )
    elif format == "pandas":
        # Return as a pandas DataFrame
        return ihca_mortality_df
    else:
        raise ValueError("Invalid format. Supported formats are: numpy, torch, pandas.")
