import numpy as np
import os
import shutil
import wget


def get_ecg5000_dataset(datapath: str = "./data", **kwargs):
    # Get ecg 5000 dataset from "http://timeseriesclassification.com/Downloads/ECG5000.zip"
    # train has 500 samples, test 4500. 5 classes
    # Return a dictionary for test and train data and labels. Output
    # dataset_dict["train"]["data"] or ecg5000_dict["train"]["labels"]
    # Same for test
    outname_ecg5000 = "ECG5000.zip"
    outpath_ecg5000 = os.path.join(datapath, outname_ecg5000)
    if not (os.path.exists(outpath_ecg5000)):
        ecg5000_url = "http://timeseriesclassification.com/aeon-toolkit/ECG5000.zip"
        wget.download(ecg5000_url, outpath_ecg5000)
    shutil.unpack_archive(filename=outpath_ecg5000, extract_dir=datapath)
    dataset_dict = {}
    for datatype in ["TRAIN", "TEST"]:
        filepath = os.path.join(datapath, f"ECG5000_{datatype}.txt")
        ecg = np.loadtxt(filepath)
        ecg_labels = (
            ecg[:, 0] - 1
        )  # Decrease by one to have 0-4 classes labels instead of 1-5
        ecg_data = ecg[:, 1:]
        ecg_data = np.expand_dims(ecg_data, axis=-1).astype(np.float32)
        # Transpose to have shape (samples, 1, features)
        ecg_data = np.transpose(ecg_data, (0, 2, 1))
        ecg_labels = ecg_labels.astype(int)
        ecg_data_shape = np.array([ecg_data.shape[1] for _ in ecg_data])
        dataset_dict[str.lower(datatype)] = {
            "data": ecg_data,
            "labels": ecg_labels,
            "sizes": ecg_data_shape,
        }
    dataset_dict["params"] = {
        "normal_class": 0,
        "classes": [
            "Normal",
            "Supraventricular",
            "Ventricular",
            "Fusion",
            "Unclassifiable",
        ],
    }
    return dataset_dict
