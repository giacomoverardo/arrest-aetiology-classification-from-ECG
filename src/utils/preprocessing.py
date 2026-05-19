import os
from scipy.signal import butter, filtfilt
import numpy as np
import pandas as pd
import scipy.signal as signal
import torch
from typing import Tuple
# Add transformers import
from transformers import AutoModel
from sklearn.preprocessing import StandardScaler
from src.datasets.nightingale_ntuh import RESTING_ECG_MEASUREMENT_COLUMNS_EXPORT
from scipy.signal import resample

QRS_SECTION_FIELDS = [
    'QRSNumbers',
    'QRSTypes',
    'QRSTimes'
]

def resample_beat_row(row, fixed_length=100):
    beat = row['beats']
    beat_len = row['beat_lengths']
    # Remove padding (zeros) from beat
    beat = beat[:, :beat_len]
    # If beat is empty after removing padding, return zeros
    if beat.shape[1] == 0:
        return np.zeros((beat.shape[0], fixed_length))  # shape: (n_leads, fixed_length)
    # Resample to fixed length
    resampled_beat = resample(beat, fixed_length, axis=1)
    return resampled_beat

def bandpass_filter(
    data: np.ndarray,
    lowcut: float = 0.05,
    highcut: float = 47,
    fs: float = 500,
    order: int = 4
) -> np.ndarray:
    """
    Apply a Butterworth bandpass filter to the data.

    Parameters:
    - data: 2D or 3D numpy array, the signal to filter
    - lowcut: float, low cutoff frequency in Hz
    - highcut: float, high cutoff frequency in Hz
    - fs: float, sampling frequency in Hz
    - order: int, the order of the filter

    Returns:
    - filtered_data: numpy array, the filtered signal (same shape as input)
    """
    assert data.ndim in [2, 3], f"Data must be 2D or 3D array but got {data.ndim}D"
    nyq = 0.5 * fs
    low = lowcut / nyq
    high = highcut / nyq
    
    sos = butter(order, [low, high], btype='bandpass', output='sos')
    axis = data.ndim - 1 # last axis
    # Apply the filter to each lead
    filtered_data = signal.sosfilt(sos, data, axis=axis) # 12x5000
    # filtered_data = filtfilt(b, a, data)
    return filtered_data

def preprocess_and_apply_hubert_model(
    ecg_data: np.ndarray,
    model: torch.nn.Module or str
) -> torch.Tensor:
    """
    Preprocess the ECG data and apply the HuBERT model.

    Parameters:
    - ecg_data: 2D or 3D numpy array with shape (N, 12, 5000), where
                N is the number of ECGs, 12 is the number of leads and 5000 is the number of samples (500 Hz for 10 seconds)
    - model: the HuBERT model to apply or a string specifying the model ('Edoardo-BS/hubert-ecg-large', 'Edoardo-BS/hubert-ecg-base', 'Edoardo-BS/hubert-ecg-small',)

    Returns:
    - last_hidden_state: torch.Tensor, the output of the model
    """
    # If model is a string, load the model
    if isinstance(model, str):
        # Assert that the model is hubert-ecg-{size}
        assert model in [f"Edoardo-BS/hubert-ecg-{size}" for size in ["large", "base", "small"]], \
            f"Model must be one of 'Edoardo-BS/hubert-ecg-large', 'Edoardo-BS/hubert-ecg-base', 'Edoardo-BS/hubert-ecg-small', but got {model}."
        # Load the model
        model = AutoModel.from_pretrained(model, trust_remote_code=True)
    # Check if the input is 3D or 2D
    if ecg_data.ndim == 2:
        ecg_data = ecg_data[np.newaxis, :]
    elif ecg_data.ndim != 3:
        raise ValueError(f"Input data must be 2D or 3D numpy array, but got {ecg_data.ndim}D array.")
    # Check the shape of the input data
    if ecg_data.shape[1] != 12 or ecg_data.shape[2] != 5000:
        raise ValueError(f"Input data must have shape (N, 12, 5000), but got {ecg_data.shape}.")
    num_samples = ecg_data.shape[0]
    # Apply bandpass filter between 0.05 and 47 Hz
    ecg_data_filtered = bandpass_filter(ecg_data, lowcut=0.5, highcut=47, fs=500, order=4) # Nx12x5000
    # Extract the middle 5 seconds of the filtered data
    ecg_data_filtered = ecg_data_filtered[:, :, 1250:3750] # Nx12x2500
    # # Normalize each lead between -1 and 1
    # ecg_data_filtered = (ecg_data_filtered - np.min(ecg_data_filtered, axis=2, keepdims=True)) / (np.max(ecg_data_filtered, axis=2, keepdims=True) - np.min(ecg_data_filtered, axis=2, keepdims=True))
    # ecg_data_filtered = ecg_data_filtered * 2 - 1 # Normalize between -1 and 1
    # Normalize each lead by subtracting the mean
    ecg_data_filteredy = ecg_data_filtered - np.mean(ecg_data_filtered, axis=2, keepdims=True)
    raise("Normalization by mean is not implemented yet. Please implement it if needed.")
    from scipy import signal
    # Decimate the data to 100 Hz
    ecg_data_filtered = signal.decimate(ecg_data_filtered, 5, axis=2) # Nx12x500
    # Reshape to (-1)
    ecg_data_filtered = ecg_data_filtered.reshape(num_samples,-1) # 1x6000
    # Convert to tensor
    ecg_data_tensor = torch.tensor(ecg_data_filtered, dtype=torch.float32) # Convert to tensor
    # Move to GPU if available
    ecg_data_tensor = ecg_data_tensor.to('cuda') # Move to GPU if available
    # Set the model to evaluation mode
    model.eval()
    # Move the model to GPU if available
    model.to('cuda') # Move to GPU if available
    # Apply the model
    with torch.no_grad():
        output = model(ecg_data_tensor) # Forward pass through the model
        # print(output.last_hidden_state.shape) # Print the output of the model
    return output.last_hidden_state # Return the output of the model

def notch_filter(data, freq=50, fs=500, quality=30):
    # Design notch filter
    b, a = signal.iirnotch(freq, quality, fs)
    axis = data.ndim - 1
    return signal.filtfilt(b, a, data, axis=axis)

def preprocess_ecg_with_train_norm(
    ecg_data: np.ndarray,
    test_ecg_data: np.ndarray,
    do_bandpass_filter: bool,
    do_notch_filter: bool,
    keep_only_middle: bool,
    z_score_norm: bool,
    remove_mean: bool,
    train_norm: bool,
    decimate: bool
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Preprocess ECG data for both train and test, using normalization values from train data.

    Parameters:
    - ecg_data: np.ndarray
        3D numpy array of shape (N_train, 12, 5000), training ECGs.
    - test_ecg_data: np.ndarray
        3D numpy array of shape (N_test, 12, 5000), test ECGs.
    - do_bandpass_filter: bool, optional
        Whether to apply bandpass filtering (default: True).
    - do_notch_filter: bool, optional
        Whether to apply notch filtering at 50 Hz (default: True).
    - keep_only_middle: bool, optional
        Whether to keep only the middle 5 seconds (default: True).
    - remove_mean: bool, optional
        Whether to subtract the mean from each lead (default: True).
    - train_norm: bool, optional
        Whether to normalize using train min/max (default: True).
    - decimate: bool, optional
        Whether to decimate the signal to 100 Hz (default: True).

    Returns:
    - ecg_data_filtered_norm: np.ndarray
        Preprocessed train ECGs, shape (N_train, 12, 500) if decimate=True, else (N_train, 12, 2500).
    - test_ecg_data_filtered_norm: np.ndarray
        Preprocessed test ECGs, shape (N_test, 12, 500) if decimate=True, else (N_test, 12, 2500).
    """
    # Check input dimensions
    if not (isinstance(ecg_data, np.ndarray) and isinstance(test_ecg_data, np.ndarray)):
        raise TypeError("Both ecg_data and test_ecg_data must be numpy arrays.")
    if ecg_data.ndim != 3 or test_ecg_data.ndim != 3:
        raise ValueError(f"Both ecg_data and test_ecg_data must be 3D arrays, got {ecg_data.ndim}D and {test_ecg_data.ndim}D.")
    if ecg_data.shape[1:] != (12, 5000):
        raise ValueError(f"ecg_data must have shape (N_train, 12, 5000), got {ecg_data.shape}.")
    if test_ecg_data.shape[1:] != (12, 5000):
        raise ValueError(f"test_ecg_data must have shape (N_test, 12, 5000), got {test_ecg_data.shape}.")

    # Train_norm and z_score_norm cannot be used together
    if train_norm and z_score_norm:
        raise ValueError("train_norm and z_score_norm cannot be used together. Please choose one of them.")
    ecg_data_filtered, test_ecg_data_filtered = ecg_data, test_ecg_data
    # Filter train and test
    if(do_bandpass_filter):
        ecg_data_filtered = bandpass_filter(ecg_data_filtered, lowcut=0.5, highcut=30, fs=500, order=4)
        test_ecg_data_filtered = bandpass_filter(test_ecg_data_filtered, lowcut=0.5, highcut=30, fs=500, order=4)
    if(do_notch_filter):
        ecg_data_filtered = notch_filter(ecg_data_filtered, freq=50, fs=500, quality=30)
        test_ecg_data_filtered = notch_filter(test_ecg_data_filtered, freq=50, fs=500, quality=30)
    # Extract middle 5 seconds
    if(keep_only_middle):      
        ecg_data_filtered = ecg_data_filtered[:, :, 1250:3750]
        test_ecg_data_filtered = test_ecg_data_filtered[:, :, 1250:3750]
    if(remove_mean):
        # Normalize each lead by subtracting the mean
        ecg_data_filtered = ecg_data_filtered - np.mean(ecg_data_filtered, axis=2, keepdims=True)
        test_ecg_data_filtered = test_ecg_data_filtered - np.mean(test_ecg_data_filtered, axis=2, keepdims=True)
    if(train_norm):
        # Compute min and max from train data for each lead
        train_min = np.min(ecg_data_filtered, axis=(0,2), keepdims=True)  # shape (1,12,1)
        train_max = np.max(ecg_data_filtered, axis=(0,2), keepdims=True)  # shape (1,12,1)
        # Normalize train and test using train min/max
        ecg_data_filtered = (ecg_data_filtered - train_min) / (train_max - train_min)
        ecg_data_filtered = ecg_data_filtered * 2 - 1
        test_ecg_data_filtered = (test_ecg_data_filtered - train_min) / (train_max - train_min)
        test_ecg_data_filtered = test_ecg_data_filtered * 2 - 1
    # if(z_score_norm):
    #     # Compute mean and std from train data for each sample (NOT PER LEAD)
    #     train_mean = np.mean(ecg_data_filtered, axis=(1, 2), keepdims=True)  # shape (N,1,1)
    #     train_std = np.std(ecg_data_filtered, axis=(1, 2), keepdims=True)    # shape (N,1,1)
    #     # Normalize train and test using train mean/std
    #     ecg_data_filtered = (ecg_data_filtered - train_mean) / (train_std + 1e-8)  # Add small value to avoid division by zero
        
    #     test_mean = np.mean(test_ecg_data_filtered, axis=(1, 2), keepdims=True)  # shape (N,1,1)
    #     test_std = np.std(test_ecg_data_filtered, axis=(1, 2), keepdims=True)    # shape (N,1,1)
    #     test_ecg_data_filtered = (test_ecg_data_filtered - test_mean) / (test_std + 1e-8)
    if z_score_norm:
        # Compute mean and std for each lead, per sample (axis=2 is time)
        train_mean = np.mean(ecg_data_filtered, axis=2, keepdims=True)  # shape (N, 12, 1)
        train_std = np.std(ecg_data_filtered, axis=2, keepdims=True)    # shape (N, 12, 1)
        ecg_data_filtered = (ecg_data_filtered - train_mean) / (train_std + 1e-8)

        test_mean = np.mean(test_ecg_data_filtered, axis=2, keepdims=True)  # shape (N, 12, 1)
        test_std = np.std(test_ecg_data_filtered, axis=2, keepdims=True)    # shape (N, 12, 1)
        test_ecg_data_filtered = (test_ecg_data_filtered - test_mean) / (test_std + 1e-8)
    if(decimate):
        # Decimate to 100 Hz
        from scipy import signal
        ecg_data_filtered = signal.decimate(ecg_data_filtered, 5, axis=2)
        test_ecg_data_filtered = signal.decimate(test_ecg_data_filtered, 5, axis=2)
    return ecg_data_filtered, test_ecg_data_filtered


def preprocess_input_data(
    df,
    train_val_indices,
    test_indices,
    ecg_column='ecg_data',
    do_bandpass_filter=True,
    do_notch_filter=True,
    keep_only_middle=False,
    z_score_norm=False,
    remove_mean=True,
    train_norm=False,
    decimate=True
):
    # Make a copy of the DataFrame to avoid overwriting the original
    df = df.copy()

    # Get the train and validation DataFrame
    train_val_df = df.loc[train_val_indices].reset_index(drop=True)
    test_df = df.loc[test_indices].reset_index(drop=True)

    # Stack ECG arrays (each entry is already a (12, 5000) array)
    x_train_val = np.stack(train_val_df[ecg_column].values)
    x_test = np.stack(test_df[ecg_column].values)

    # Preprocess the ECG data with preprocess_ecg_with_train_norm
    x_train_val, x_test = preprocess_ecg_with_train_norm(
        ecg_data=x_train_val,
        test_ecg_data=x_test,
        do_bandpass_filter=do_bandpass_filter,
        do_notch_filter=do_notch_filter,
        keep_only_middle=keep_only_middle,
        z_score_norm=z_score_norm,
        remove_mean=remove_mean,
        train_norm=train_norm,
        decimate=decimate
    )

    # Add processed ECG data as a new column (object dtype)
    df[ecg_column + '_processed'] = None
    df.loc[train_val_indices, ecg_column + '_processed'] = pd.Series(list(x_train_val), index=train_val_indices)
    df.loc[test_indices, ecg_column + '_processed'] = pd.Series(list(x_test), index=test_indices)

    # Extract and clean age data
    age_column = 'PatientAge'
    if age_column in df.columns:
        # Convert to string and extract numbers if present
        def extract_age(val):
            if pd.isnull(val):
                return np.nan
            val_str = str(val)
            if val_str.endswith("YEARS"):
                try:
                    return float(val_str.split()[0])
                except Exception:
                    return np.nan
            try:
                return float(val_str)
            except Exception:
                return np.nan

        df[age_column + '_raw'] = df[age_column].apply(extract_age)
        x_age = df[age_column + '_raw'].values.reshape(-1, 1)
        scaler_PatientAge = StandardScaler()
        # Only fit on non-NaN values
        mask = ~np.isnan(x_age).flatten()
        if np.any(mask):
            x_age_scaled = np.full_like(x_age, np.nan, dtype=np.float64)
            x_age_scaled[mask] = scaler_PatientAge.fit_transform(x_age[mask])
            df[age_column + '_processed'] = x_age_scaled
        else:
            df[age_column + '_processed'] = np.nan
            
    # Extract sex data
    sex_column = 'Gender'
    # Normalize to uppercase for checking and mapping
    if sex_column in df.columns:
        unique_genders = set(df[sex_column].astype(str).str.upper().unique())
        assert unique_genders.issubset({'MALE', 'FEMALE'}), "Gender column contains values other than 'MALE' or 'FEMALE'"
        df[sex_column + '_processed'] = df[sex_column].astype(str).str.upper().map({'MALE': 0, 'FEMALE': 1})

    # Adjust QRSTimes if decimated
    if decimate and 'QRSTimes' in df.columns:
        df['QRSTimes'] = df['QRSTimes'].apply(lambda x: [int(t / 5.0) for t in x])
    # Extract and process tabular data (all except ECG, label, age and sex)
    exclude_cols = [ecg_column, ecg_column + '_processed', 'cau_label', 'PatientAge', 'PatientAge_raw', 'PatientAge_processed', 'Gender', 'Gender_processed']
    exclude_cols.extend(QRS_SECTION_FIELDS) # Exclude QRS section fields from preprocessing


    # Add r_arr_0,1,2,3,4 to exclude_cols if they exist in the dataframe
    for i in range(5):
        if f"r_arr_{i}" in df.columns:
            exclude_cols.append(f"r_arr_{i}")
            df[f"r_arr_{i}_processed"] = df[f"r_arr_{i}"]
    for col in df.columns:
        if col not in exclude_cols and not col.endswith('_processed'):
            if col not in df.columns:
                raise ValueError(f"Column {col} not found in DataFrame.")
            # Normalize each tabular column
            scaler = StandardScaler()
            df[col + '_processed'] = scaler.fit_transform(df[[col]].values)
    # Return the preprocessed DataFrame
    return df


if __name__=="__main__":
    pass