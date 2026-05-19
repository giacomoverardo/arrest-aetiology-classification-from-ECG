
import os
import pandas as pd
import re
from datetime import datetime

def get_datetime_from_filename(filename: str) -> datetime:
    # Updated regex: allows optional ' (number)' before .xml
    match = re.search(r'(\d{8}_\d{6})(?: \(\d+\))?\.xml$', filename)
    if match:
        date_str = match.group(1)
        return datetime.strptime(date_str, "%Y%m%d_%H%M%S")
    else:
        raise ValueError("Datetime not found in filename")
    
def get_patient_id_from_filename(filename: str) -> str:
    # Split by '.' to get the first part (X-Y)
    first_part = filename.split('.')[0]
    # Check that the patient_id is in the format XXXXXXXX-XXXX
    if len(first_part) != 13 or first_part[8] != '-':
        raise ValueError(f"Invalid patient ID format in filename: {filename}")
    # CHeck they are all digits except the dash
    if not (first_part[:8].isdigit() and first_part[9:].isdigit()):
        raise ValueError(f"Invalid patient ID format in filename: {filename}")
    return first_part


def get_filename_patient_ids_and_datetimes(folder_path: str) -> list[dict]:
    filename_patient_ids_and_datetimes = []
    for filename in os.listdir(folder_path):
        if filename.endswith('.xml'):
            patient_id = get_patient_id_from_filename(filename)
            datetime_value = get_datetime_from_filename(filename)
            filename_patient_ids_and_datetimes.append({
                'file': filename,
                'patient_id': patient_id,
                'acquisition_datetime': datetime_value
            })
    return filename_patient_ids_and_datetimes

def get_rosc_dataset(
    data_path: str,
    ecg_folder: str,
    rosc_filename: str,
    subject_key_col: str,
    alert_date_col: str,
    alert_time_cols: list,
    rosc_date_col:str,
    rosc_time_cols: list,
    sort_by: str,
    source_label: str
) -> pd.DataFrame:
    """
    Loads and processes a ROSC (Return of Spontaneous Circulation) dataset.

    This function reads a ROSC Excel file, renames the patient ID column, merges with ECG identifiers,
    combines multiple time columns to determine the alert time, constructs a datetime column,
    filters to the first event per patient, and merges with ECG data.

    Args:
        data_path (str): Path to the directory containing the data files.
        ecg_folder (str): Name of the folder containing ECG XML files.
        rosc_filename (str): Name of the Excel file with ROSC data.
        subject_key_col (str): Name of the column containing patient IDs in the Excel file.
        alert_date_col (str): Name of the column containing the alert date.
        alert_time_cols (list): List of column names to combine for alert time (priority order).
        rosc_date_col (str): Name of the column containing the ROSC date.
        rosc_time_cols (list): List of column names to combine for ROSC time (priority order).
        sort_by (str): Column name to sort by for event ranking ('alert' or 'rosc').
        source_label (str): Label to assign to the 'source' column (e.g., 'IHCA' or 'OHCA').

    Returns:
        pd.DataFrame: Processed ROSC dataset merged with ECG identifiers.
    """
    if(sort_by not in ['alert', 'rosc']):
        raise ValueError("sort_by must be either 'alert' or 'rosc'")
    # Load the ROSC Excel file
    rosc_data = pd.read_excel(os.path.join(data_path, rosc_filename))
    # Print total number of rows before processing
    print(f"Total rows in {rosc_filename}: {len(rosc_data)}")
    # Rename the patient ID column to 'patient_id' for consistency
    rosc_data = rosc_data.rename(columns={subject_key_col: 'patient_id'})
    # Get ECG identifiers (filenames, patient IDs, datetimes)
    ecg_identifiers_list_dict = get_filename_patient_ids_and_datetimes(os.path.join(data_path, ecg_folder))
    ecg_identifiers_df = pd.DataFrame(ecg_identifiers_list_dict)
    # Print nuber of identifiers found
    print(f"Total ECG identifiers found in {ecg_folder}: {len(ecg_identifiers_df)}")
    # Copy the alert date column to a standard name
    rosc_data['alert_date'] = rosc_data[alert_date_col]
    # Combine multiple time columns to get the first non-null ROSC time
    rosc_time = rosc_data[rosc_time_cols[0]]
    if len(rosc_time_cols) > 1:
        for col in rosc_time_cols[1:]:
            rosc_time = rosc_time.combine_first(rosc_data[col])
    rosc_data['rosc_time'] = rosc_time
    # Create a datetime column from ROSC date and ROSC time
    rosc_data['rosc_datetime'] = pd.to_datetime(
        rosc_data[rosc_date_col].astype(str) + ' ' + rosc_data['rosc_time'].astype(str),
        errors='coerce'
    )
    # Combine multiple time columns to get the first non-null alert time
    alert_time = rosc_data[alert_time_cols[0]]
    for col in alert_time_cols[1:]:
        alert_time = alert_time.combine_first(rosc_data[col])
    rosc_data['alert_time'] = alert_time
    # Create a datetime column from alert date and alert time
    rosc_data['alert_datetime'] = pd.to_datetime(
        rosc_data['alert_date'].astype(str) + ' ' + rosc_data['alert_time'].astype(str),
        errors='coerce'
    )
    # Remove and sort rows depending on sort_by parameter
    if(sort_by == 'alert'):
        column_to_use_for_sorting = 'alert_datetime'
    else:
        column_to_use_for_sorting = 'rosc_datetime'
    print(f"To be deleted {len(rosc_data) - len(rosc_data.dropna(subset=[column_to_use_for_sorting]))} rows with invalid {column_to_use_for_sorting}")
    # Drop rows where alert_datetime could not be parsed
    rosc_data = rosc_data.dropna(subset=[column_to_use_for_sorting])
    # Print number of rows after dropping invalid datetimes
    
    print(f"Rows after dropping invalid {column_to_use_for_sorting}: {len(rosc_data)}")
    # Add a source label (e.g., 'IHCA' or 'OHCA')
    rosc_data['source'] = source_label
    # Sort by alert_datetime for event ranking
    rosc_data = rosc_data.sort_values(column_to_use_for_sorting)
    # Assign event numbers per patient (first event = 1)
    rosc_data['event_number'] = (
        rosc_data.groupby('patient_id')[column_to_use_for_sorting]
        .rank(method='dense', ascending=True)
    )
    # Print number of samples before filtering
    print(f"Total samples before filtering: {len(rosc_data)}")
    # Keep only the first event per patient
    print(f"To be deleted {len(rosc_data) - len(rosc_data[rosc_data['event_number'] == 1])} samples to keep only first event per patient")
    rosc_data = rosc_data[rosc_data['event_number'] == 1]
    # Print number of samples after filtering
    print(f"Total samples after filtering to first event per patient: {len(rosc_data)}")
    # Merge with ECG identifiers on patient_id
    print(f"Number of events having ECG recording available: {len(rosc_data[rosc_data['patient_id'].isin(ecg_identifiers_df['patient_id'])])}")
    print(f"Number of events not having ECG recording available: {len(rosc_data[~rosc_data['patient_id'].isin(ecg_identifiers_df['patient_id'])])}")
    rosc_data = rosc_data.merge(ecg_identifiers_df, on='patient_id', how='inner')
    print(f"Number of events with at least one ECG recording after merge (unique events): {rosc_data['patient_id'].nunique()}")
    # print(f"Total rows after merging with ECG identifiers: {len(rosc_data)}")
    # Compute hour difference from alert to acquisition
    rosc_data['hours_from_alert_to_acquisition'] = (rosc_data['acquisition_datetime'] - rosc_data['alert_datetime']).dt.total_seconds() / (60*60) 
    # Compute hour difference from ROSC to acquisition
    rosc_data['hours_from_rosc_to_acquisition'] = (rosc_data['acquisition_datetime'] - rosc_data['rosc_datetime']).dt.total_seconds() / (60*60)
    return rosc_data


def get_rosc_ihca_dataset(data_path: str, sort_by: str) -> pd.DataFrame:
    """
    Wrapper for IHCA ROSC dataset using standard column names.
    """
    return get_rosc_dataset(
        data_path=data_path,
        ecg_folder="IHCA_XML",
        rosc_filename="erik IHCA2022_04990.xlsx",
        subject_key_col="SubjectKey",
        alert_date_col="R_AlertD",
        alert_time_cols=["R_CAT", "R_AlertT", "R_CPRT"],
        rosc_date_col="R_AlertD",
        rosc_time_cols=["R_ROSCT", "R_CPRStopT"],
        sort_by=sort_by,
        source_label="IHCA"
    )

def get_rosc_ohca_dataset(data_path: str, sort_by: str) -> pd.DataFrame:
    """
    Wrapper for OHCA ROSC dataset using standard column names.
    """
    return get_rosc_dataset(
        data_path=data_path,
        ecg_folder="OHCA_XML",
        rosc_filename="erik OHCA2022_04990.xlsx",
        subject_key_col="SubjectKey",
        alert_date_col="AR_AlertD",
        alert_time_cols=["AR_CardArrT", "AR_AlarmRegT", "AR_AlarmOutT", "AR_CPRStartT", "AR_AmbArrStopT", "AR_AmbArrPatT", "AR_FirstDefT"],
        rosc_date_col="AR_AlertD",
        rosc_time_cols=["AR_ROSCT"],
        sort_by=sort_by,
        source_label="OHCA"
    )

if __name__ == "__main__":
    # # Example usage for IHCA dataset
    # ihca_rosc_data = get_rosc_dataset(
    #     data_path,
    #     ecg_folder="IHCA_XML",
    #     rosc_filename="erik IHCA2022_04990.xlsx",
    #     subject_key_col="SubjectKey",
    #     alert_date_col="R_AlertD",
    #     alert_time_cols=["R_CAT", "R_AlertT", "R_CPRT"],
    #     source_label="IHCA"
    # )

    # # Example usage for OHCA dataset
    # ohca_rosc_data = get_rosc_dataset(
    #     data_path,
    #     ecg_folder="OHCA_XML",
    #     rosc_filename="erik OHCA2022_04990.xlsx",
    #     subject_key_col="SubjectKey",
    #     alert_date_col="AR_AlertD",
    #     alert_time_cols=["AR_CardArrT", "AR_AlarmRegT", "AR_AlarmOutT", "AR_CPRStartT", "AR_AmbArrStopT", "AR_AmbArrPatT", "AR_FirstDefT"],
    #     source_label="OHCA"
    # )
    pass