import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import pickle
from .cau import df_to_format

# Add this mapping for resting ECG measurement columns
RESTING_ECG_MEASUREMENT_COLUMNS_RAW = [
    "ventricular_rate",
    "atrial_rate",
    # "pr_interval",
    "qrs_duration",
    "qt_interval",
    "qt_corrected",
    # "p_axis",
    # "r_axis",
    "t_axis",
    "qrs_count",
    "q_onset",
    "q_offset",
    # "p_onset",
    # "p_offset",
    "t_offset",
    "qtc_frederica"
]
RESTING_ECG_MEASUREMENT_COLUMNS_EXPORT = [
    "VentricularRate",
    "AtrialRate",
    # "PRInterval",
    "QRSDuration",
    "QTInterval",
    "QTCorrected",
    # "PAxis",
    # "RAxis",
    "TAxis",
    "QRSCount",
    "QOnset",
    "QOffset",
    # "POnset",
    # "POffset",
    "TOffset",
    "QTcFrederica"
]
RESTING_ECG_MEASUREMENT_COLUMN_RENAME = dict(zip(RESTING_ECG_MEASUREMENT_COLUMNS_RAW, RESTING_ECG_MEASUREMENT_COLUMNS_EXPORT))

column_map = {
    'ecg_data': 'ecg_data',
    'PatientAge': 'PatientAge',
    'Gender': 'Gender',
    'acquisition_datetime_offset': 'acquisition_datetime',
    'cause_of_cardiac_arrest': 'causeOfArrestID',
    'cau_label': 'cau_label',
    'ventricular_rate': 'VentricularRate',
    'atrial_rate': 'AtrialRate',
    'qrs_duration': 'QRSDuration',
    'qt_interval': 'QTInterval',
    'qt_corrected': 'QTCorrected',
    't_axis': 'TAxis',
    'qrs_count': 'QRSCount',
    'q_onset': 'QOnset',
    'q_offset': 'QOffset',
    't_offset': 'TOffset',
    'qtc_frederica': 'QTcFrederica'
}

RESTING_ECG_MEASUREMENT_COLUMNS = ["ecg_id"] + RESTING_ECG_MEASUREMENT_COLUMNS_EXPORT

def group_qrs_by_ecg_id(df, time_col='time', type_col='type', number_col='number'):
    """
    Group QRS dataframe by ecg_id and aggregate columns into sorted lists by time.
    Returns a DataFrame with columns: ecg_id, QRSTimes, QRSTypes, QRSNumbers, ecg_id.
    """
    df_sorted = df.sort_values(['ecg_id', time_col])
    grouped = (
        df_sorted
        .groupby('ecg_id')
        .agg({
            time_col: lambda x: list(x),
            type_col: lambda x: list(x),
            number_col: lambda x: list(x),
            'ecg_id': 'first'
        })
        .reset_index(drop=True)
        .rename(columns={
            time_col: 'QRSTimes',
            type_col: 'QRSTypes',
            number_col: 'QRSNumbers',
            'ecg_id': 'ecg_id'
        })
    )
    return grouped

def check_qrs_count(df):
    """
    Checks if QRSCount matches the length of QRSTimes for all rows in the DataFrame.
    Prints result and removes the temporary QRSCountComputed column.
    """
    df['QRSCountComputed'] = df['QRSTimes'].apply(lambda x: len(x))
    if not df['QRSCountComputed'].equals(df['QRSCount']):
        print("QRS counts do not match!")
    else:
        print("QRS counts match for all rows.")
    df.drop(columns=['QRSCountComputed'], inplace=True)


def get_nightingale_pandas_dataframe(datapath:str, filter_by:str,hour_before:int=0, hour_after:int=1, hour_after_ihca=None, hour_after_ohca=None)-> pd.DataFrame:
    """
    Load and process the Nightingale dataset, returning a DataFrame filtered by time difference.
    :param datapath: Base path to the dataset
    :param filter_by: 'alert' or 'rosc' to filter based on time difference from alert or rosc
    :param hour_before: Minimum time difference (in hours, negative)
    :param hour_after: Maximum time difference (in hours, positive)
    :return: Processed DataFrame
    """
    # Check for valid filter_by value
    assert filter_by in ['alert', 'rosc'], "filter_by must be either 'alert' or 'rosc'"
    # Paths
    study_group_path = os.path.join(datapath, "v1", "study-group")
    ecg_waveforms_path = os.path.join(study_group_path, "ecg-waveforms")
    rosc_outcomes_path = os.path.join(study_group_path, "rosc-outcomes.csv")
    ecg_csv_path = os.path.join(study_group_path, "ecg.csv")
    cohort_path = os.path.join(study_group_path, "cohort.csv")
    waveform_npy_path = os.path.join(ecg_waveforms_path, "waveform-npy.csv")
    waveform_rhythm_path = os.path.join(ecg_waveforms_path, "waveform-rhythm.npy")
    metadata_folder = os.path.join(study_group_path, "ecg-metadata")
    lead_data_path = os.path.join(metadata_folder, "lead-data.csv")
    lead_data = pd.read_csv(lead_data_path)
    resting_ecg_measurements_path = os.path.join(metadata_folder, "resting-ecg-measurements.csv")
    resting_ecg_measurements = pd.read_csv(resting_ecg_measurements_path)
    qrs_times_types_qrs_path = os.path.join(metadata_folder, "qrs-times-types-qrs.csv")
    qrs_times_types_qrs = pd.read_csv(qrs_times_types_qrs_path)
    qrs_times_types_qrs = group_qrs_by_ecg_id(qrs_times_types_qrs, time_col='time', type_col='type', number_col='number')
    # Use raw column names to select, then rename to export names
    ecg_measurements_names_raw = ["ecg_id"] + RESTING_ECG_MEASUREMENT_COLUMNS_RAW
    resting_ecg_measurements = resting_ecg_measurements[ecg_measurements_names_raw]
    resting_ecg_measurements = resting_ecg_measurements.rename(columns=RESTING_ECG_MEASUREMENT_COLUMN_RENAME)

    # Check that amplitude units and units per bit are always microvolts and 4.88
    assert (lead_data['lead_amplitude_units'] == 'MICROVOLTS').all(), "All leads should have amplitude units in MICROVOLTS"
    assert (lead_data['lead_amplitude_units_per_bit'] == 4.88).all(), "All leads should have amplitude units per bit equal to 4.88"

    # Keep only leads with lead_id I and lead_sample_count_total of 5000
    lead_data = lead_data[(lead_data['lead_id'] == 'I') & (lead_data['lead_sample_count_total'] == 5000)]

    # Helper to load outcomes
    def load_outcomes_df(fp):
        df = pd.read_csv(fp)
        date_cols = [c for c in df.columns if '_offset' in c]
        for c in date_cols:
            df[c] = pd.to_datetime(df[c], format='ISO8601')
        return df

    # Load data
    rosc_outcomes = load_outcomes_df(rosc_outcomes_path)
    ecg_csv_data = load_outcomes_df(ecg_csv_path)
    cohort_df = load_outcomes_df(cohort_path)
    # In cohort_df, remove rows with NaN in age
    cohort_df = cohort_df.dropna(subset=['age'])
    
    # Merge cohort and outcomes
    merged_1 = pd.merge(
        cohort_df,
        rosc_outcomes,
        on=['patient_ngsci_id', 'ecg_id'],
        suffixes=('_cohort', '_rosc')
    )
    df = pd.merge(
        merged_1,
        ecg_csv_data,
        on=['patient_ngsci_id', 'ecg_id'],
        suffixes=('', '_ecg')
    )

    # Only first occurrence per patient
    sort_by_col = 'call_for_help_datetime_offset' if filter_by == 'alert' else 'rosc_datetime_offset'
    df = df.sort_values(by=sort_by_col).drop_duplicates(subset='patient_ngsci_id', keep='first')

    # Compute time differences from alert and rosc to acquisition
    df["time_from_alert_to_acquisition"] = df["acquisition_datetime_offset"] - df["call_for_help_datetime_offset"]
    df["time_from_rosc_to_acquisition"] = df["acquisition_datetime_offset"] - df["rosc_datetime_offset"]

    # Compute time difference based on filter_by
    df['time_difference'] = df["time_from_alert_to_acquisition"] if filter_by == 'alert' else df["time_from_rosc_to_acquisition"]
    # Filter by time difference
    if(hour_after_ihca):
        assert hour_after_ohca, "Both hour_after_ihca and hour_after_ohca should be provided together."
        # Apply different filters for IHCA and OHCA
        mask_ihca = (
            (df['location_of_cardiac_arrest'] == "IHCA") &
            (df['time_difference'] >= pd.Timedelta(hours=hour_before)) &
            (df['time_difference'] <= pd.Timedelta(hours=hour_after_ihca))
        )
        mask_ohca = (
            (df['location_of_cardiac_arrest'] == "OHCA") &
            (df['time_difference'] >= pd.Timedelta(hours=hour_before)) &
            (df['time_difference'] <= pd.Timedelta(hours=hour_after_ohca))
        )
        mask_other = (
            (df['location_of_cardiac_arrest'] == "Other") &
            (df['time_difference'] >= pd.Timedelta(hours=hour_before)) &
            (df['time_difference'] <= pd.Timedelta(hours=hour_after_ohca))
        )
        df = df[mask_ihca | mask_ohca | mask_other]
    else:
        df = df[
            (df['time_difference'] <= pd.Timedelta(hours=hour_after)) &
            (df['time_difference'] >= pd.Timedelta(hours=hour_before))
        ]

    # Map cause_of_cardiac_arrest to ternary and binary
    cause_of_cardiac_arrest_to_ternary = {
        "cardiac event": 0,
        "respiratory event": 1,
        "infectious event": 2,
        "neurology": 2,
        "GI bleeding": 2,
        "unknown": 2,
        "others": 2,
    }
    cause_of_cardiac_arrest_to_binary = {
        "cardiac event": 0,
        "respiratory event": 1,
        "infectious event": 1,
        "neurology": 1,
        "GI bleeding": 1,
        "unknown": 1,
        "others": 1,
    }
    # cause_of_cardiac_arrest_to_binary = { # Use this for cardiac class is 1 and other is 0
    #     "cardiac event": 1,
    #     "respiratory event": 0,
    #     "infectious event": 0,
    #     "neurology": 0,
    #     "GI bleeding": 0,
    #     "unknown": 0,
    #     "others": 0,
    # }
    df["cau_label_ternary"] = df["cause_of_cardiac_arrest"].map(cause_of_cardiac_arrest_to_ternary)
    df["cau_label_binary"] = df["cause_of_cardiac_arrest"].map(cause_of_cardiac_arrest_to_binary)

    # Merge waveform info
    waveform_df = pd.read_csv(waveform_npy_path)
    df = pd.merge(df, waveform_df, on='ecg_id', how='inner')
    waveform_rhythm = np.load(waveform_rhythm_path, allow_pickle=True)
    df['ecg_data'] = df['npy_index'].apply(lambda x: waveform_rhythm[x,:,:])
    # In ecg_data, update the order of leads by swapping lead at index 3 and 4
    df['ecg_data'] = df['ecg_data'].apply(lambda arr: arr[[0,1,2,4,3,5,6,7,8,9,10,11], :])
    # Merge filtered lead_data (only lead I, 5000 samples, microvolts, 4.88) after all filtering
    df = pd.merge(df, lead_data, on='ecg_id', how='inner')
    # Apply scaling to ecg_data based on lead_amplitude_units and lead_amplitude_units_per_bit
    from src.utils.xml import scale_decoded_values
    df['ecg_data'] = df.apply(
        lambda row: scale_decoded_values(
            row['ecg_data'],
            row['lead_amplitude_units'],
            row['lead_amplitude_units_per_bit']
        ),
        axis=1
    )
    # Merge resting_ecg_measurements
    df = pd.merge(df, resting_ecg_measurements, on='ecg_id', how='inner')
    # Merge qrs_times_types_qrs
    df = pd.merge(df, qrs_times_types_qrs, on='ecg_id', how='inner')
    # Divide each element in QRSTimes by 2 to makeup for an error in the original data
    df['QRSTimes'] = df['QRSTimes'].apply(lambda times: [t/2 for t in times])
    # Check QRS count
    check_qrs_count(df)
    return df

def get_nightingale_dataset(datapath:str, filter_by:str, hour_before:int=0, hour_after:int=1, hour_after_ihca:int=None, hour_after_ohca:int=None, num_classes:int=3, format:str="pandas"):
    df = get_nightingale_pandas_dataframe(datapath, filter_by, hour_before, hour_after, hour_after_ihca, hour_after_ohca)
    
    # Create cau_label column based on num_classes
    df["cau_label"] = df["cau_label_ternary"] if num_classes == 3 else df["cau_label_binary"]
    df = df.drop(columns=["cau_label_ternary", "cau_label_binary"])

    # Ensure PatientAge column exists and is correct
    if 'age' in df.columns:
        if df['age'].dtype == object:
            df['age'] = df['age'].replace("90+", "90").astype(float)
        df = df.rename(columns={'age': 'PatientAge'})

    # # Create Gender column by mapping column "sex" from male->0 and female->1
    # df["Gender"] = df["sex"].map({"male": 0, "female": 1})
    # Create Gender column
    df["Gender"] = df["sex"]

    # Apply column conversion
    df = df.rename(columns=column_map)

    # Create classes variable
    if num_classes == 3:
        classes = ["Cardiac", "Pulmonary", "Other"]
    elif num_classes == 2:
        classes = ["Cardiac", "Other"]
    else:
        raise ValueError(f"Unsupported number of classes: {num_classes}. Supported values are 2 or 3.")

    # Remove samples with QRSCount <=3
    print(f"Initial number of samples: {len(df)}")
    df = df[df["QRSCount"] > 3]
    print(f"Number of samples after removing QRSCount <=3: {len(df)}")
    return df_to_format(df, format=format), classes

def summarize_ntuh(df, dataset_name='ntuh', verbose=True):
    """
    Compact summary for the NTUH dataset.
    Prints counts/percentages for location_of_cardiac_arrest, age, sex,
    initial_rhythm, cau_label and discharge/ICU survival. Returns metrics dict.
    """
    import numpy as np
    import pandas as pd

    n = len(df)
    metrics = {'n_total': int(n), 'dataset': dataset_name}

    def _p(msg):
        if verbose:
            print(msg)

    _p(f"Dataset: {dataset_name}")
    _p(f"Total rows: {n}")

    # location_of_cardiac_arrest (IHCA / OHCA)
    if 'location_of_cardiac_arrest' in df.columns:
        ihca = int((df['location_of_cardiac_arrest'] == 'IHCA').sum())
        ohca = int((df['location_of_cardiac_arrest'] == 'OHCA').sum())
        other = n - ihca - ohca
        metrics.update({'n_IHCA': ihca, 'n_OHCA': ohca, 'n_other_location': other})
        _p(f"IHCA: {ihca} ({ihca / n * 100:.2f}%) | OHCA: {ohca} ({ohca / n * 100:.2f}%) | Other: {other} ({other / n * 100:.2f}%)")
    else:
        _p("Column 'location_of_cardiac_arrest' not found. Skipping location summary.")

    # Cardiac (cau_label==0) counts by location: IHCA / OHCA / Other
    if 'location_of_cardiac_arrest' in df.columns and 'cau_label' in df.columns:
        df_c = df[df['cau_label'] == 0]
        n_card_ihca = int((df_c['location_of_cardiac_arrest'] == 'IHCA').sum())
        n_card_ohca = int((df_c['location_of_cardiac_arrest'] == 'OHCA').sum())
        n_card_other = int(len(df_c) - n_card_ihca - n_card_ohca)
        metrics.update({
            'n_cardiac_IHCA': n_card_ihca,
            'n_cardiac_OHCA': n_card_ohca,
            'n_cardiac_other_location': n_card_other
        })
        _p(f"Cardiac (cau_label==0) by location -> IHCA: {n_card_ihca} | OHCA: {n_card_ohca} | Other: {n_card_other}")
    else:
        _p("Columns 'location_of_cardiac_arrest' or 'cau_label' not found. Skipping cardiac-by-location summary.")

    # Non-cardiac (cau_label!=0) counts by location: IHCA / OHCA / Other
    if 'location_of_cardiac_arrest' in df.columns and 'cau_label' in df.columns:
        df_nc = df[df['cau_label'] != 0]
        n_noncard_ihca = int((df_nc['location_of_cardiac_arrest'] == 'IHCA').sum())
        n_noncard_ohca = int((df_nc['location_of_cardiac_arrest'] == 'OHCA').sum())
        n_noncard_other = int(len(df_nc) - n_noncard_ihca - n_noncard_ohca)
        metrics.update({
            'n_non_cardiac_IHCA': n_noncard_ihca,
            'n_non_cardiac_OHCA': n_noncard_ohca,
            'n_non_cardiac_other_location': n_noncard_other
        })
        _p(f"Non-cardiac (cau_label!=0) by location -> IHCA: {n_noncard_ihca} | OHCA: {n_noncard_ohca} | Other: {n_noncard_other}")
    else:
        _p("Columns 'location_of_cardiac_arrest' or 'cau_label' not found. Skipping non-cardiac-by-location summary.")

    # Age: median and IQR (robust extraction)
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

    if 'PatientAge' in df.columns:
        raw_col = 'PatientAge_raw'
        if raw_col not in df.columns:
            df[raw_col] = df['PatientAge'].apply(_extract_age)
        ages = df[raw_col].dropna()
        median_age = float(ages.median()) if len(ages) else None
        iqr_age = float(ages.quantile(0.75) - ages.quantile(0.25)) if len(ages) else None
        metrics.update({'age_median': median_age, 'age_iqr': iqr_age, 'n_age': int(len(ages))})
        _p(f"Age (n={len(ages)}): median={median_age}, IQR={iqr_age}")
    else:
        _p("Column 'PatientAge' not found. Skipping age summary.")

    # Sex / male percentage
    if 'sex' in df.columns:
        sex_vals = df['sex'].astype(str).str.upper().fillna('')
        is_male = sex_vals.isin(['MALE', 'M'])
        n_male = int(is_male.sum())
        pct_male = n_male / n * 100 if n > 0 else None
        metrics.update({'n_male': n_male, 'pct_male': float(pct_male) if pct_male is not None else None})
        _p(f"Males: {n_male} / {n} ({pct_male:.2f}%)")
    else:
        _p("Column 'sex' not found. Skipping sex summary.")

    # Cardiac/non-cardiac counts by sex (Male/Female)
    if 'sex' in df.columns and 'cau_label' in df.columns:
        sex_vals = df['sex'].astype(str).str.upper().fillna('')
        mask_male = sex_vals.isin(['MALE', 'M'])
        mask_female = sex_vals.isin(['FEMALE', 'F'])

        n_card_male = int(((df['cau_label'] == 0) & mask_male).sum())
        n_noncard_male = int(((df['cau_label'] != 0) & mask_male).sum())
        n_card_female = int(((df['cau_label'] == 0) & mask_female).sum())
        n_noncard_female = int(((df['cau_label'] != 0) & mask_female).sum())

        metrics.update({
            'n_cardiac_male': n_card_male,
            'n_non_cardiac_male': n_noncard_male,
            'n_cardiac_female': n_card_female,
            'n_non_cardiac_female': n_noncard_female
        })
        _p(f"By sex -> Male: cardiac {n_card_male}, non-cardiac {n_noncard_male} | Female: cardiac {n_card_female}, non-cardiac {n_noncard_female}")
    else:
        _p("Columns 'sex' or 'cau_label' not found. Skipping cardiac/non-cardiac by sex.")

    # initial_rhythm counts & percentages + missing
    if 'initial_rhythm' in df.columns:
        ir_counts = df['initial_rhythm'].value_counts(dropna=False)
        metrics['initial_rhythm_counts'] = {str(k): int(v) for k, v in ir_counts.to_dict().items()}
        _p("Initial rhythm counts (including NaN):")
        for k, v in ir_counts.items():
            _p(f"  {k}: {v} ({v / n * 100:.2f}%)")
        missing_ir = int(df['initial_rhythm'].isna().sum())
        metrics['initial_rhythm_missing'] = missing_ir
        _p(f"Missing initial_rhythm: {missing_ir} ({missing_ir / n * 100:.2f}%)")
    else:
        _p("Column 'initial_rhythm' not found. Skipping initial rhythm summary.")

    # Cardiac/non-cardiac occurrences for each initial_rhythm
    if 'initial_rhythm' in df.columns and 'cau_label' in df.columns:
        _p("Cardiac/non-cardiac by initial_rhythm:")
        by_ir_cc = {}
        for ir, g in df.groupby('initial_rhythm', dropna=False):
            ir_key = 'NaN' if pd.isna(ir) else str(ir)
            n_cardiac = int((g['cau_label'] == 0).sum())
            n_non_cardiac = int((g['cau_label'] != 0).sum())
            by_ir_cc[ir_key] = {'n_cardiac': n_cardiac, 'n_non_cardiac': n_non_cardiac}
            _p(f"  {ir_key}: cardiac {n_cardiac}, non-cardiac {n_non_cardiac}")
        metrics['by_initial_rhythm_cardiac_non'] = by_ir_cc
    else:
        _p("Columns 'initial_rhythm' or 'cau_label' not found. Skipping cardiac/non-cardiac by initial_rhythm.")

    # cau_label percentages (0 = cardiac, 1 = non-cardiac)
    if 'cau_label' in df.columns:
        n_card = int((df['cau_label'] == 0).sum())
        n_non_card = int((df['cau_label'] == 1).sum())
        metrics.update({'n_cardiac': n_card, 'pct_cardiac': float(n_card / n * 100) if n > 0 else None,
                        'n_non_cardiac': n_non_card, 'pct_non_cardiac': float(n_non_card / n * 100) if n > 0 else None})
        _p(f"cau_label == 0 (cardiac): {n_card} ({n_card / n * 100:.2f}%) | cau_label == 1 (non-cardiac): {n_non_card} ({n_non_card / n * 100:.2f}%)")
    else:
        _p("Column 'cau_label' not found. Skipping cause summary.")

    # Survival percentages
    if 'hospital_discharge_survival' in df.columns:
        n_hosp_surv = int((df['hospital_discharge_survival'] == 1).sum())
        pct_hosp_surv = n_hosp_surv / n * 100 if n > 0 else None
        metrics.update({'n_hospital_discharge_survival': n_hosp_surv, 'pct_hospital_discharge_survival': float(pct_hosp_surv) if pct_hosp_surv is not None else None})
        _p(f"Hospital discharge survival (==1): {n_hosp_surv} ({pct_hosp_surv:.2f}%)")
    else:
        _p("Column 'hospital_discharge_survival' not found. Skipping hospital discharge survival.")

    if 'icu_discharge_survival' in df.columns:
        n_icu_surv = int((df['icu_discharge_survival'] == 1).sum())
        pct_icu_surv = n_icu_surv / n * 100 if n > 0 else None
        metrics.update({'n_icu_discharge_survival': n_icu_surv, 'pct_icu_discharge_survival': float(pct_icu_surv) if pct_icu_surv is not None else None})
        _p(f"ICU discharge survival (==1): {n_icu_surv} ({pct_icu_surv:.2f}%)")
    else:
        _p("Column 'icu_discharge_survival' not found. Skipping ICU discharge survival.")

    if 'witnessed_collapse' in df.columns:
        n_witnessed = int((df['witnessed_collapse'] == 1).sum())
        pct_witnessed = float(n_witnessed / n * 100) if n else None
        metrics.update({'n_witnessed': n_witnessed, 'pct_witnessed': pct_witnessed})
        _p(f"Witnessed: {n_witnessed} / {n} ({pct_witnessed:.2f}%)")

    # Witnessed cardiac/non-cardiac counts
    if 'witnessed_collapse' in df.columns and 'cau_label' in df.columns:
        n_witnessed = int((df['witnessed_collapse'] == 1).sum())
        n_non_witnessed = int((df['witnessed_collapse'] == 0).sum())
        n_other_witnessed = n - n_witnessed - n_non_witnessed
        assert n_other_witnessed == 0
        # Count the number of witnessed cardiac and non-cardiac
        n_witnessed_card = int(((df['witnessed_collapse'] == 1) & (df['cau_label'] == 0)).sum())
        n_witnessed_non_card = int(((df['witnessed_collapse'] == 1) & (df['cau_label'] != 0)).sum())
        n_non_witnessed_card = int(((df['witnessed_collapse'] == 0) & (df['cau_label'] == 0)).sum())
        n_non_witnessed_non_card = int(((df['witnessed_collapse'] == 0) & (df['cau_label'] != 0)).sum())    
        metrics.update({
            'n_witnessed_cardiac': n_witnessed_card,
            'n_witnessed_non_cardiac': n_witnessed_non_card,
            'n_non_witnessed_cardiac': n_non_witnessed_card,
            'n_non_witnessed_non_cardiac': n_non_witnessed_non_card
        })
        _p(f"Witnessed cardiac/non-cardiac -> witnessed: cardiac {n_witnessed_card}, non-cardiac {n_witnessed_non_card} | non-witnessed: cardiac {n_non_witnessed_card}, non-cardiac {n_non_witnessed_non_card}")
    else:
        _p("Columns 'witnessed_collapse' or 'cau_label' not found. Skipping witnessed cardiac/non-cardiac summary.")

    # Cardiac/non-cardiac by ICU discharge survival
    if 'icu_discharge_survival' in df.columns and 'cau_label' in df.columns:
        _p("Cardiac/non-cardiac by ICU discharge survival:")
        by_icu_cc = {}
        for state, g in df.groupby('icu_discharge_survival', dropna=False):
            state_key = 'NaN' if pd.isna(state) else str(state)
            n_cardiac = int((g['cau_label'] == 0).sum())
            n_non_cardiac = int((g['cau_label'] != 0).sum())
            by_icu_cc[state_key] = {'n_cardiac': n_cardiac, 'n_non_cardiac': n_non_cardiac}
            _p(f"  ICU survival == {state_key}: cardiac {n_cardiac}, non-cardiac {n_non_cardiac}")
        metrics['by_icu_discharge_cardiac_non'] = by_icu_cc
    else:
        _p("Columns 'icu_discharge_survival' or 'cau_label' not found. Skipping cardiac/non-cardiac by ICU survival.")

    # Cardiac/non-cardiac by Hospital discharge survival
    if 'hospital_discharge_survival' in df.columns and 'cau_label' in df.columns:
        _p("Cardiac/non-cardiac by Hospital discharge survival:")
        by_hosp_cc = {}
        for state, g in df.groupby('hospital_discharge_survival', dropna=False):
            state_key = 'NaN' if pd.isna(state) else str(state)
            n_cardiac = int((g['cau_label'] == 0).sum())
            n_non_cardiac = int((g['cau_label'] != 0).sum())
            by_hosp_cc[state_key] = {'n_cardiac': n_cardiac, 'n_non_cardiac': n_non_cardiac}
            _p(f"  Hospital survival == {state_key}: cardiac {n_cardiac}, non-cardiac {n_non_cardiac}")
        metrics['by_hospital_discharge_cardiac_non'] = by_hosp_cc
    else:
        _p("Columns 'hospital_discharge_survival' or 'cau_label' not found. Skipping cardiac/non-cardiac by Hospital survival.")

    return metrics

# Example usage:
# metrics_ntuh = summarize_ntuh(df)
# print(metrics_ntuh)

if __name__=="__main__":
    pass