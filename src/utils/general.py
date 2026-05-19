import pandas as pd
import json
import numpy as np
import shutil
import os
from typing import List, Tuple
import urllib
# import wget
import random
import pickle
import torch
from datetime import datetime
import ast
import re

class NumpyEncoder(json.JSONEncoder):
    """Special json encoder for numpy types"""

    def default(self, obj):
        if isinstance(
            obj,
            (
                np.int_,
                np.intc,
                np.intp,
                np.int8,
                np.int16,
                np.int32,
                np.int64,
                np.uint8,
                np.uint16,
                np.uint32,
                np.uint64,
            ),
        ):
            return int(obj)
        elif isinstance(obj, (np.float_, np.float16, np.float32, np.float64)):
            return float(obj)
        elif isinstance(obj, (np.ndarray,)):
            return obj.tolist()
        return json.JSONEncoder.default(self, obj)


def delete_folder(path):
    """
    Delete results folder if present
    """
    if os.path.exists(path):
        shutil.rmtree(path)


def get_directories(path: str) -> List[str]:
    dirList = []
    for element in os.listdir(path):
        if os.path.isdir(os.path.join(path, element)):
            dirList.append(element)
    return dirList


def create_folder(path: str, delete_previous: bool = False):
    """
    Create a folder if not already present
    """
    if delete_previous:
        shutil.rmtree(path)
    if not os.path.exists(path):
        os.makedirs(path)
        # os.mkdir(path)


def scalar_to_list(x, list_size):
    """
    Converts a scalar, NumPy scalar, or a list/array to a list of the specified size.

    Args:
        x: Input scalar, NumPy scalar, list, or array.
        list_size: Desired size of the output list.

    Returns:
        A list of the specified size.

    Raises:
        ValueError: If the input is a list or array but its size is not compatible with the desired list size.
    """
    if isinstance(x, (list, np.ndarray)):
        x = np.asarray(x)  # Ensure x is a NumPy array for consistent handling
        x_len = x.size  # Use .size to handle both arrays and scalars
        if x_len == list_size:
            return x.tolist() if isinstance(x, np.ndarray) else x
        elif x_len == 1:
            return [x.item()] * list_size  # Use .item() to extract scalar value
        else:
            raise ValueError(
                f"If input x is a list or array, it should have size {list_size}. "
                f"Input values: {x}, list_size: {list_size}"
            )
    else:
        # Handle scalars (including NumPy scalars)
        return [x] * list_size


def scalar_to_np_array(x, array_size):
    out_list = scalar_to_list(x, array_size)
    return np.array(out_list)


def save_history_to_json(historyDict, filename: str):
    hist_df = pd.DataFrame(historyDict)
    with open(filename, mode="w") as f:
        hist_df.to_json(f)


def save_dict_to_binary(dictionary, filename):
    """
    Save a dictionary to a pickle file.

    Args:
        dictionary (dict): The dictionary to be saved.
        filename (str): The name of the file to save the dictionary to.
    """
    with open(filename, "wb") as file:
        pickle.dump(dictionary, file)


def load_dict_from_binary(filename):
    """
    Load a dictionary from a pickle file.

    Args:
        filename (str): The name of the file to load the dictionary from.

    Returns:
        dict: The loaded dictionary.
    """
    with open(filename, "rb") as file:
        loaded_dict = pickle.load(file)
    return loaded_dict


def get_download_file_name(url):
    # Get file name of the file name that will be downloaded with wget
    _, headers = urllib.request.urlretrieve(url)
    return wget.filename_from_headers(headers)


def set_ml_seeds(seed):
    os.environ["PYTHONHASHSEED"] = str(seed)
    os.environ["TF_CUDNN_DETERMINISTIC"] = "1"  # TF 2.1
    random.seed(seed)
    np.random.seed(seed)
    # tf.random.set_seed(seed)
    # Set pytorch seed
    torch.manual_seed(seed)
    # torch.use_deterministic_algorithms(True) # This causes errors with some operations
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_all_subfolders(folder_path):
    subfolder_paths = []

    for root, dirs, _ in os.walk(folder_path):
        for dir_name in dirs:
            subfolder_paths.append(os.path.join(root, dir_name))

    return subfolder_paths


def get_subfolders_at_depth(folder_path, depth):
    # TODO: DOES NOT WORK FOR DEPTH DIFFERNT THAN 1
    assert depth == 1
    # Source: https://stackoverflow.com/questions/7159607/list-directories-with-a-specified-depth-in-python
    path = folder_path
    path = os.path.normpath(path)
    res = []
    for root, dirs, files in os.walk(path, topdown=True):
        cuurent_depth = root[len(path) + len(os.path.sep) - 1 :].count(os.path.sep)
        if cuurent_depth == depth:
            # We're currently two directories in, so all subdirs have depth 3
            res += [os.path.join(root, d) for d in dirs]
            # dirs[:] = [] # Don't recurse any deeper
    # res.pop(0)
    return res


def format_number_with_sign(number, decimals=0):
    if number >= 0:
        return f"+{number:.{decimals}f}"
    else:
        return f"{number:.{decimals}f}"


def format_numbers_with_sign(numbers):
    formatted_numbers = []
    for num in numbers:
        formatted_numbers.append(format_number_with_sign(num))
    return formatted_numbers


def get_datetime_from_date_and_time(date_str, time_str):
    """
    Combine date and time strings into a datetime object.
    
    Args:
        date_str (str): Date string in the format 'YYYY-MM-DD'.
        time_str (str): Time string in the format 'HH:MM:SS'.
        
    Returns:
        datetime.datetime: Combined datetime object.
    """
    
    # Combine date and time strings
    combined_str = f"{date_str} {time_str}"
    
    # Parse the combined string into a datetime object
    return datetime.strptime(combined_str, "%Y-%m-%d %H:%M:%S")

def safe_mean(x):
    # Handle None / missing scalar
    if x is None:
        return np.nan
    # If x is a string that looks like a list, convert it
    if isinstance(x, str):
        # Extract numbers inside np.<type>(...)
        matches = re.findall(r'np\.(?:int64|int32|float64|float32)\(([-+]?\d*\.?\d+)\)', x)
        if matches:
            arr = np.array([float(m) for m in matches])
            if arr.size == 0:
                return np.nan
            return float(np.nanmean(arr))
        # Fallback: extract all numbers
        matches = re.findall(r'[-+]?\d*\.?\d+', x)
        if matches:
            arr = np.array([float(m) for m in matches])
            if arr.size == 0:
                return np.nan
            return float(np.nanmean(arr))
        try:
            x = ast.literal_eval(x)
        except Exception:
            return np.nan
    # Handle list-like (list, tuple, ndarray, Series)
    if isinstance(x, (list, tuple, np.ndarray, pd.Series)):
        try:
            arr = np.asarray(x, dtype=float)
        except Exception:
            tmp = []
            for v in x:
                try:
                    tmp.append(float(v))
                except Exception:
                    tmp.append(np.nan)
            arr = np.asarray(tmp, dtype=float)
        if arr.size == 0:
            return np.nan
        return float(np.nanmean(arr))
    if pd.isna(x):
        return np.nan
    try:
        return float(x)
    except Exception:
        print(f"Error converting {x} to float")
        print(f"Dtype of x: {type(x)}")
        return np.nan
    
def safe_std(x):
    # Handle None / missing scalar
    if x is None:
        return np.nan
    # If x is a string that looks like a list, convert it
    if isinstance(x, str):
        # Extract numbers inside np.<type>(...)
        matches = re.findall(r'np\.(?:int64|int32|float64|float32)\(([-+]?\d*\.?\d+)\)', x)
        if matches:
            arr = np.array([float(m) for m in matches])
            if arr.size == 0:
                return np.nan
            return float(np.nanstd(arr, ddof=0))
        # Fallback: extract all numbers
        matches = re.findall(r'[-+]?\d*\.?\d+', x)
        if matches:
            arr = np.array([float(m) for m in matches])
            if arr.size == 0:
                return np.nan
            return float(np.nanstd(arr, ddof=0))
        try:
            x = ast.literal_eval(x)
        except Exception:
            return np.nan
    # Handle list-like (list, tuple, ndarray, Series)
    if isinstance(x, (list, tuple, np.ndarray, pd.Series)):
        try:
            arr = np.asarray(x, dtype=float)
        except Exception:
            tmp = []
            for v in x:
                try:
                    tmp.append(float(v))
                except Exception:
                    tmp.append(np.nan)
            arr = np.asarray(tmp, dtype=float)
        if arr.size == 0:
            return np.nan
        return float(np.nanstd(arr, ddof=0))
    if pd.isna(x):
        return np.nan
    # single numeric scalar -> std = 0.0
    try:
        return 0.0
    except Exception:
        return np.nan
    
if __name__ == "__main__":
    pass
