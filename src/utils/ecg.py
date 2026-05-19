import numpy as np
from typing import Dict, Tuple, List
import datetime

def reconstruct_ecg(lead_I: np.ndarray, lead_II: np.ndarray) -> Dict:
    """
    Reconstructs the ECG leads from lead I and lead II.

    Parameters:
    lead_I (np.ndarray): The lead I ECG data.
    lead_II (np.ndarray): The lead II ECG data.

    Returns:
    Dict: A dictionary containing the derived leads:
        - "III": The lead III ECG data.
        - "aVR": The augmented vector right ECG data.
        - "aVL": The augmented vector left ECG data.
        - "aVF": The augmented vector foot ECG data.
    """
    lead_III = lead_II - lead_I
    aVR = -(lead_I + lead_II) / 2
    aVL = (lead_I + lead_II) / 2
    aVF = (lead_II + lead_III) / 2

    return {"III": lead_III, "aVR": aVR, "aVL": aVL, "aVF": aVF}

def convert_ecg_identifier_dict_to_str(ecg_identifier_dict):
    # Convert the dictionary to a string representation
    patient_first_name = ecg_identifier_dict.get("PatientFirstName", "")
    patient_last_name = ecg_identifier_dict.get("PatientLastName", "")
    patient_id = ecg_identifier_dict.get("PatientID", "")
    acquisition_date = ecg_identifier_dict.get("AcquisitionDate", "")
    #ecg_str = f"Patient: {patient_first_name} {patient_last_name}, ID: {patient_id}, Date: {acquisition_date}"
    # Create a string representation of the ECG identifier with _
    ecg_str = f"{patient_first_name}_{patient_last_name}_{patient_id}_{acquisition_date}"
    return ecg_str

def convert_ecg_identifiers_dict_to_str_list(ecg_identifiers):
    # Convert the list of dictionaries to a list of string representations
    return [convert_ecg_identifier_dict_to_str(identifier) for identifier in ecg_identifiers]

def convert_str_to_ecg_identifier_dict(ecg_str):
    # Split the string by _ and create a dictionary
    parts = ecg_str.split("_")
    ecg_identifier_dict = {
        "PatientFirstName": parts[0],
        "PatientLastName": parts[1],
        "PatientID": parts[2],
        "AcquisitionDate": datetime.datetime.strptime(parts[3], "%Y-%m-%d %H:%M:%S")
    }
    return ecg_identifier_dict

def convert_str_list_to_ecg_identifiers_dict(ecg_str_list):
    # Convert the list of strings to a list of dictionaries
    return [convert_str_to_ecg_identifier_dict(ecg_str) for ecg_str in ecg_str_list]


def check_ecg_validity(ecg_leads, threshold=1e-7):
    """
    Check if the ECG is valid by checking if any lead is all zeros.
    :param ecg_leads: numpy array of shape (12, 5000)
    :param threshold: float, values below this are considered zero
    :return: number of leads that are all zeros
    """
    if ecg_leads is None or len(ecg_leads) == 0:
        return 12  # If no leads, consider all leads invalid
    zero_leads = (np.abs(ecg_leads) < threshold).all(axis=1)
    return zero_leads.sum()

def get_beat_bounds(rpeaks, length_data=None):
    """
    Given array of R-peak indices, return (start, end) sample indices for each beat.
    Uses 0.4*RR before and 0.6*RR after each peak.
    """
    rpeaks = np.asarray(rpeaks)
    n = len(rpeaks)
    if n < 2:
        return np.array([])  # Not enough peaks

    # Compute RR intervals
    RR = np.diff(rpeaks)
    medRR = np.median(RR)
    bounds = []

    perc_before = 0.65
    perc_after = 0.75
    for j in range(n):
        if j == 0:
            RRbeat = RR[0] if len(RR) > 0 else medRR
            start = max(0, int(np.floor(rpeaks[j] - perc_before * RRbeat)))
            end = int(np.ceil(rpeaks[j] + perc_after * RRbeat))
        elif j == n - 1:
            RRbeat = RR[-1] if len(RR) > 0 else medRR
            start = int(np.floor(rpeaks[j] - perc_before * RRbeat))
            end = length_data if length_data is not None else int(np.ceil(rpeaks[j] + perc_after * RRbeat))
        else:
            RRbeatL = rpeaks[j] - rpeaks[j - 1]
            RRbeatR = rpeaks[j + 1] - rpeaks[j]
            start = int(np.floor(rpeaks[j] - perc_before * RRbeatL))
            end = int(np.ceil(rpeaks[j] + perc_after * RRbeatR))
        bounds.append([start, end])

    return np.array(bounds)


def _ensure_shape(ecg: np.ndarray) -> Tuple[np.ndarray, int, int]:
    """Return (ecg_2d[n_samples, n_leads], n_samples, n_leads)."""
    ecg = np.asarray(ecg)
    if ecg.ndim != 2:
        raise ValueError("ECG must be 2D: (n_samples, n_leads) or (n_leads, n_samples).")
    # Make time the first dim
    if ecg.shape[0] >= ecg.shape[1]:  # heuristic: usually n_samples >> n_leads (=12)
        return ecg, ecg.shape[0], ecg.shape[1]
    else:
        return ecg.T, ecg.shape[1], ecg.shape[0]
    
def split_ecg_into_beats(ecg_12, rpeaks, max_len):

    # 1. Get R-peaks
    # rpeaks, _ = pan_tompkins_multilead_neurokit(ecg_12, fs)
    if len(rpeaks) < 2:
        return np.empty((0, ecg_12.shape[0], max_len)), np.empty((0,), dtype=int)  # No beats

    # 2. Compute beat bounds
    bounds = get_beat_bounds(rpeaks, length_data=ecg_12.shape[1] if ecg_12.shape[0] < ecg_12.shape[1] else ecg_12.shape[0])

    # 3. Split ECG into beats
    ecg, n_samples, n_leads = _ensure_shape(ecg_12)
    beats = []
    beat_lengths = []
    for start, end in bounds:
        # Clip bounds to valid range
        start = max(0, start)
        end = min(n_samples, end)
        beat = ecg[start:end, :].T  # shape (n_leads, beat_len)
        beat_len = end - start
        beat_lengths.append(beat_len)
        # 4. Pad or truncate to max_len
        if beat_len < max_len:
            pad_width = ((0, 0), (0, max_len - beat_len))
            beat_padded = np.pad(beat, pad_width, mode='constant')
        else:
            beat_padded = beat[:, :max_len]
        beats.append(beat_padded)
    # 5. Return array of beats and lengths
    return np.stack(beats, axis=0), np.array(beat_lengths, dtype=int)

if __name__ == "__main__":
    pass
    # filename = "data/MUSE_20250114_081351_65000 (kopia).txt"
    # values, lead_ids, sample_frequency = extract_numpy_from_yml_ecg(filename)
