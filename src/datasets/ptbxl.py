import pandas as pd
import numpy as np
import os
import shutil
import wget
import wfdb
import ast
from sklearn.preprocessing import MultiLabelBinarizer


def get_ptb_xl_dataset(
    datapath: str = "./data",
    frequency: int = 500,
    delete_multi_label: bool = True,
    lead: int = None,
    num_samples: int = -1,
    **kwargs
):
    """
    Get ECG signals from ptb dataset. (2020)
    Sampling frequency of 100 Hz or 500 Hz are available
    https://physionet.org/static/published-projects/ptb-xl/ptb-xl-a-large-publicly-available-electrocardiography-dataset-1.0.2.zip

    Or in alternative from kaggle:
    https://www.kaggle.com/datasets/khyeh0719/ptb-xl-dataset
    """

    filename = "ptb_xl.zip"
    outpath = os.path.join(datapath, filename)
    folder_name = os.path.join(datapath, "ptb_xl")
    url = "https://physionet.org/static/published-projects/ptb-xl/ptb-xl-a-large-publicly-available-electrocardiography-dataset-1.0.3.zip"
    if not (os.path.exists(outpath)):
        print(f"Downloading ptb xl dataset in {outpath}")
        wget.download(url, outpath)
        shutil.unpack_archive(filename=outpath, extract_dir=datapath)
        os.rename(
            os.path.join(
                datapath,
                "ptb-xl-a-large-publicly-available-electrocardiography-dataset-1.0.3",
            ),
            folder_name,
        )

    def load_raw_data(df, sampling_rate, path):
        if sampling_rate == 100:
            data = [wfdb.rdsamp(path + f) for f in df.filename_lr]
        else:
            data = [wfdb.rdsamp(path + f) for f in df.filename_hr]
        data = np.array([signal for signal, meta in data])
        return data

    path = folder_name + "/"
    sampling_rate = frequency
    # load and convert annotation data
    Y = pd.read_csv(path + "ptbxl_database.csv", index_col="ecg_id")
    Y.scp_codes = Y.scp_codes.apply(lambda x: ast.literal_eval(x))
    # Load raw signal data
    if num_samples is not None and num_samples > 0:
        Y = Y.sample(n=num_samples, random_state=42)
    X = load_raw_data(Y, sampling_rate, path)
    # Load scp_statements.csv for diagnostic aggregation
    agg_df = pd.read_csv(path + "scp_statements.csv", index_col=0)
    agg_df = agg_df[agg_df.diagnostic == 1]

    def aggregate_diagnostic(y_dic):
        tmp = []
        for key in y_dic.keys():
            if key in agg_df.index:
                tmp.append(agg_df.loc[key].diagnostic_class)
        return list(set(tmp))

    # Apply diagnostic superclass
    Y["diagnostic_superclass"] = Y.scp_codes.apply(aggregate_diagnostic)
    # Split data into train, test (fold 10), and validation (fold 9)
    test_fold = 10
    val_fold = 9
    # Train
    X_train = X[np.where((Y.strat_fold != test_fold) & (Y.strat_fold != val_fold))]
    y_train_str = Y[(Y.strat_fold != test_fold) & (Y.strat_fold != val_fold)].diagnostic_superclass

    # for key_name in ["ecg_id","patient_id","age","sex","height","weight"]:
    info_keys = ["ecg_id", "patient_id", "age", "sex", "height", "weight"]
    Y["ecg_id"] = Y.index
    train_info_list = Y[(Y.strat_fold != test_fold) & (Y.strat_fold != val_fold)][info_keys].to_dict(
        orient="records"
    )
    # Test
    X_test = X[np.where(Y.strat_fold == test_fold)]
    y_test_str = Y[Y.strat_fold == test_fold].diagnostic_superclass
    test_info_list = Y[(Y.strat_fold == test_fold)][info_keys].to_dict(orient="records")
    # Validation
    X_val = X[np.where(Y.strat_fold == val_fold)]
    y_val_str = Y[Y.strat_fold == val_fold].diagnostic_superclass
    val_info_list = Y[(Y.strat_fold == val_fold)][info_keys].to_dict(orient="records")

    def delete_multiple_labels(x, y, info_list, mlb):
        # Delete multiple label and no label entries from y and (correspondently) in x.
        # Also, binarize the labels
        y_bin = mlb.transform(y)
        y_sums = np.sum(np.abs(y_bin), axis=1)
        to_delete_rows = np.where(np.logical_or((y_sums == 0), (y_sums > 1)))[0]
        kept_rows = np.setdiff1d(
            np.arange(y_sums.shape[0]), to_delete_rows, assume_unique=False
        )
        y_reduced = np.delete(y_bin, to_delete_rows, axis=0)
        x_reduced = np.delete(x, to_delete_rows, axis=0)
        info_list_reduced = [
            item for index, item in enumerate(info_list) if index not in to_delete_rows
        ]
        return x_reduced, y_reduced, info_list_reduced, kept_rows

    if delete_multi_label:
        mlb = MultiLabelBinarizer()
        mlb.fit(y_train_str)
        # Delete 0 and multi-label samples:
        X_train, y_train, train_info_list, kept_rows_train = delete_multiple_labels(
            X_train, y_train_str, train_info_list, mlb
        )
        X_test, y_test, test_info_list, kept_rows_test = delete_multiple_labels(
            X_test, y_test_str, test_info_list, mlb
        )
        X_val, y_val, val_info_list, kept_rows_val = delete_multiple_labels(
            X_val, y_val_str, val_info_list, mlb
        )

        assert X_train.shape[0] == y_train.shape[0] and X_train.shape[0] == len(
            train_info_list
        )
        assert X_test.shape[0] == y_test.shape[0] and X_test.shape[0] == len(
            test_info_list
        )
        assert X_val.shape[0] == y_val.shape[0] and X_val.shape[0] == len(
            val_info_list
        )
        y_train = np.argwhere(y_train)[:, 1]
        y_test = np.argwhere(y_test)[:, 1]
        y_val = np.argwhere(y_val)[:, 1]
    lead_is_none = lead is None or lead == "None"
    if not (lead_is_none):
        X_train = X_train[:, :, lead]
        X_test = X_test[:, :, lead]
        X_val = X_val[:, :, lead]
    elif kwargs.get("hexad", None):
        # Use heaxad system for lead selection
        # All leads in order: (0I, 1II, 2III, 3AVL, 4AVR, 5AVF, 6V1, 7V2, 8V3, 9V4, 10V5, 11V6)
        # 0,1,2,3,4,5,7,9
        # V1, V3, V5, V6 to be deleted
        hexad_leads = np.array([0, 1, 2, 3, 4, 5, 7, 9])
        X_train = X_train[:, :, hexad_leads]
        X_test = X_test[:, :, hexad_leads]
        X_val = X_val[:, :, hexad_leads]
    leg = (mlb.classes_).tolist()
    normal_class = np.argwhere(mlb.classes_ == "NORM")[0][0]
    out_params = {"classes": leg, "normal_class": normal_class}
    out_dict = {}
    while X_train.ndim < 3:  # Expand dimensions until we get 3 dimensions (sample, )
        X_train = np.expand_dims(X_train, axis=-1).astype(np.float32)
    while X_test.ndim < 3:  # Expand dimensions until we get 3 dimensions (sample, )
        X_test = np.expand_dims(X_test, axis=-1).astype(np.float32)
    while X_val.ndim < 3:  # Expand dimensions until we get 3 dimensions (sample, )
        X_val = np.expand_dims(X_val, axis=-1).astype(np.float32)
    out_dict["train"] = {"data": np.swapaxes(X_train, 1, 2), "labels": y_train, "info": train_info_list}
    out_dict["test"] = {"data": np.swapaxes(X_test, 1, 2), "labels": y_test, "info": test_info_list}
    out_dict["val"] = {"data": np.swapaxes(X_val, 1, 2), "labels": y_val, "info": val_info_list}
    out_dict["params"] = out_params
    return out_dict


if __name__ == "__main__":
    pass
