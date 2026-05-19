import pandas as pd
from src.datasets.cau import get_cau_all_dataset_v2
from src.datasets.nightingale_ntuh import get_nightingale_dataset

def load_and_merge_ntuh_cau(
    ntuh_path, cau_path, 
    num_classes,
    filter_by:str, # 'alert' or 'rosc'
    hour_before:int=0,
    hour_after_ihca:int=1,
    hour_after_ohca:int=1,
    format=None, # used only for compatibility, only pandas supported
    ntuh_kwargs=None, cau_kwargs=None
):
    """
    Load NTUH and CAU datasets, align columns, and merge into a single DataFrame.
    Uses the get_nightingale_dataset and get_cau_all_dataset_v2 functions.
    Returns a DataFrame with only the columns present in both, using CAU column names.
    """
    assert filter_by in ['alert', 'rosc'], "filter_by must be either 'alert' or 'rosc'"
    assert hour_before == 0, "hour_before other than 0 not yet supported"
    assert hour_after_ihca in [1], "hour_after_ihca other than 1 not yet supported"
    assert hour_after_ohca in [1,2], "hour_after_ohca other than 1 or 2 not yet supported"
    if filter_by == 'alert':
        if( hour_after_ihca ==1 and hour_after_ohca ==1):
            hour_after = 1
            csv_filename_cau = SPECIFY_CSV_FILENAME_WITH_LABELS_AND_TABULAR_DATA_ALERT_1H
        elif( hour_after_ihca ==1 and hour_after_ohca ==2):
            csv_filename_cau = SPECIFY_CSV_FILENAME_WITH_LABELS_AND_TABULAR_DATA_ALERT_1H_IHCA_2H_OHCA
    else:  # filter_by == 'rosc'
        if( hour_after_ihca ==1 and hour_after_ohca ==1):
            hour_after = 1
            csv_filename_cau = SPECIFY_CSV_FILENAME_WITH_LABELS_AND_TABULAR_DATA_ROSC_1H
        elif( hour_after_ihca ==1 and hour_after_ohca ==2):
            csv_filename_cau = SPECIFY_CSV_FILENAME_WITH_LABELS_AND_TABULAR_DATA_ROSC_1H_IHCA_2H_OHCA
    # Default arguments for dataset loaders
    ntuh_kwargs = ntuh_kwargs or {
        "datapath": ntuh_path,
        "filter_by": filter_by,
        "hour_before": 0,
        # "hour_after": 1,
        # "hour_after_ihca": 1,
        # "hour_after_ohca": 2,
        "num_classes": num_classes,
        "format": "pandas"
    }
    if(locals().get('hour_after') is not None):
        ntuh_kwargs["hour_after"] = hour_after
    else:
        ntuh_kwargs["hour_after_ihca"] = hour_after_ihca
        ntuh_kwargs["hour_after_ohca"] = hour_after_ohca
        
    cau_kwargs = cau_kwargs or {
        "datapath": cau_path,
        "format": "pandas",
        "num_classes": num_classes,
        "csv_filename": csv_filename_cau
    }

    # Load datasets
    df_ntuh, classes_ntuh = get_nightingale_dataset(**ntuh_kwargs)
    df_cau, classes_cau = get_cau_all_dataset_v2(**cau_kwargs)

    summarize_two_datasets(df_ntuh, df_cau, verbose=True)
    # Check that classes are the same
    if classes_ntuh != classes_cau:
        raise ValueError("Incompatible class labels")

    # List of columns to keep (from previous column_map values)
    keep_cols = [
        'ecg_data',
        'PatientAge',
        'Gender',
        'acquisition_datetime',
        'causeOfArrestID',
        'cau_label',
        'VentricularRate',
        'AtrialRate',
        'QRSDuration',
        'QTInterval',
        'QTCorrected',
        'TAxis',
        'QRSCount',
        'QOnset',
        'QOffset',
        'TOffset',
        'QTcFrederica',
        'QRSTimes',
        'QRSTypes',
        'QRSNumbers'
    ]
    keep_cols += [f"r_arr_{i}" for i in range(5)]  # add r_arr_0 ... r_arr_4

    # Only keep columns present in both DataFrames
    matched_cols = [col for col in keep_cols if col in df_ntuh.columns and col in df_cau.columns]

    # Subset and align columns
    df_ntuh_matched = df_ntuh[matched_cols].copy()
    df_cau_matched = df_cau[matched_cols].copy()

    # Concatenate
    merged_df = pd.concat([df_ntuh_matched, df_cau_matched], ignore_index=True)
    # merged_df = pd.concat([df_ntuh, df_cau], ignore_index=True)
    return merged_df, classes_ntuh


def summarize_two_datasets(df_ntuh, df_cau, name_ntuh='ntuh', name_cau='cau', verbose=True):
    """
    Compute consistent summaries for NTUH, CAU and the merged dataframe.
    Detects common column name variants in each DataFrame and reports:
      - total rows
      - OHCA / IHCA counts & percentages (from location/source columns)
      - median age and IQR (robust extractor)
      - percent male (Gender/sex)
      - initial rhythm counts (initial_rhythm / raw_r_arr)
      - cau_label distribution (0 vs 1) if present
      - discharge/ICU survival if present (various common column names)
    Returns dict: {'ntuh': metrics_ntuh, 'cau': metrics_cau, 'merged': metrics_merged}
    """
    import numpy as np
    import pandas as pd

    def _choose_column(df, candidates):
        for c in candidates:
            if c in df.columns:
                return c
        return None

    def _extract_age_val(val):
        if pd.isnull(val):
            return np.nan
        s = str(val).strip().upper()
        if s.endswith('YEARS'):
            s = s[:-5].strip()
        try:
            return float(s)
        except Exception:
            return np.nan

    def summarize(df, dataset_name):
        m = {}
        n = len(df)
        m['n_total'] = int(n)

        # columns detection
        source_col = _choose_column(df, ['location_of_cardiac_arrest', 'source'])
        age_col = _choose_column(df, ['PatientAge', 'age', 'Age'])
        gender_col = _choose_column(df, ['Gender', 'sex', 'gender'])
        rhythm_col = _choose_column(df, ['initial_rhythm', 'raw_r_arr', 'raw_rhythm'])
        label_col = _choose_column(df, ['cau_label', 'label', 'cause_label'])
        hosp_surv_col = _choose_column(df, ['hospital_discharge_survival', 'DischAlive', 'Disch_Alive', 'discharge_alive'])
        icu_surv_col = _choose_column(df, ['icu_discharge_survival', 'ICU_discharge_survival', 'icu_survival'])

        # 1) OHCA / IHCA
        if source_col:
            oh = int((df[source_col] == 'OHCA').sum())
            ih = int((df[source_col] == 'IHCA').sum())
            other = n - oh - ih
            m.update({'source_column': source_col, 'n_OHCA': oh, 'n_IHCA': ih, 'n_other_source': other})
            if verbose:
                print(f"[{dataset_name}] source ({source_col}): OHCA={oh} ({oh/n*100:.2f}%), IHCA={ih} ({ih/n*100:.2f}%), Other={other} ({other/n*100:.2f}%)")
        else:
            if verbose:
                print(f"[{dataset_name}] source column not found among candidates. Skipping OHCA/IHCA summary.")

        # 2) Age median/IQR
        if age_col:
            age_raw_col = f"{age_col}_numeric_extracted"
            if age_raw_col not in df.columns:
                df[age_raw_col] = df[age_col].apply(_extract_age_val)
            ages = df[age_raw_col].dropna()
            median_age = float(ages.median()) if len(ages) else None
            iqr_age = float(ages.quantile(0.75) - ages.quantile(0.25)) if len(ages) else None
            m.update({'age_column': age_col, 'n_age': int(len(ages)), 'age_median': median_age, 'age_iqr': iqr_age})
            if verbose:
                print(f"[{dataset_name}] Age ({age_col}) n={len(ages)} median={median_age} IQR={iqr_age}")
        else:
            if verbose:
                print(f"[{dataset_name}] age column not found. Skipping age summary.")

        # 3) Gender percent male
        if gender_col:
            gender_vals = df[gender_col].astype(str).str.upper().fillna('')
            is_male = gender_vals.isin(['MALE', 'M', 'MAN'])
            n_male = int(is_male.sum())
            pct_male = n_male / n * 100 if n > 0 else None
            m.update({'gender_column': gender_col, 'n_male': n_male, 'pct_male': float(pct_male) if pct_male is not None else None})
            if verbose:
                print(f"[{dataset_name}] Gender ({gender_col}): males={n_male}/{n} ({pct_male:.2f}%)")
        else:
            if verbose:
                print(f"[{dataset_name}] gender column not found. Skipping gender summary.")

        # 4) Rhythm counts
        if rhythm_col:
            counts = df[rhythm_col].value_counts(dropna=False)
            m.update({'rhythm_column': rhythm_col, 'rhythm_counts': {str(k): int(v) for k, v in counts.to_dict().items()}})
            if verbose:
                print(f"[{dataset_name}] Rhythm ({rhythm_col}) counts:")
                for k, v in counts.items():
                    print(f"  {k}: {v} ({v/n*100:.2f}%)")
        else:
            if verbose:
                print(f"[{dataset_name}] rhythm column not found. Skipping rhythm summary.")

        # 5) cau_label distribution (0 vs 1)
        if label_col:
            n_card = int((df[label_col] == 0).sum())
            n_noncard = int((df[label_col] == 1).sum())
            m.update({'label_column': label_col, 'n_cardiac': n_card, 'n_non_cardiac': n_noncard,
                      'pct_cardiac': float(n_card / n * 100) if n else None,
                      'pct_non_cardiac': float(n_noncard / n * 100) if n else None})
            if verbose:
                print(f"[{dataset_name}] {label_col}: cardiac(0)={n_card} ({n_card/n*100:.2f}%), non-cardiac(1)={n_noncard} ({n_noncard/n*100:.2f}%)")
        else:
            if verbose:
                print(f"[{dataset_name}] label column not found. Skipping cau_label summary.")

        # 6) hospital / ICU survival
        if hosp_surv_col:
            n_hosp = int((df[hosp_surv_col] == 1).sum())
            m.update({'hospital_survival_column': hosp_surv_col, 'n_hospital_survived': n_hosp,
                      'pct_hospital_survived': float(n_hosp / n * 100) if n else None})
            if verbose:
                print(f"[{dataset_name}] Hospital survival ({hosp_surv_col}==1): {n_hosp}/{n} ({n_hosp/n*100:.2f}%)")
        else:
            if verbose:
                print(f"[{dataset_name}] hospital survival column not found. Skipping.")

        if icu_surv_col:
            n_icu = int((df[icu_surv_col] == 1).sum())
            m.update({'icu_survival_column': icu_surv_col, 'n_icu_survived': n_icu,
                      'pct_icu_survived': float(n_icu / n * 100) if n else None})
            if verbose:
                print(f"[{dataset_name}] ICU survival ({icu_surv_col}==1): {n_icu}/{n} ({n_icu/n*100:.2f}%)")
        else:
            if verbose:
                print(f"[{dataset_name}] ICU survival column not found. Skipping.")

        return m

    metrics_ntuh = summarize(df_ntuh, name_ntuh)
    metrics_cau = summarize(df_cau, name_cau)
    merged_df = pd.concat([df_ntuh, df_cau], ignore_index=True)
    metrics_merged = summarize(merged_df, 'merged')

    return {'ntuh': metrics_ntuh, name_ntuh: metrics_ntuh, 'cau': metrics_cau, name_cau: metrics_cau, 'merged': metrics_merged}

if __name__ == "__main__":
    pass