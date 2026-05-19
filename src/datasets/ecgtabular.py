import numpy as np
import torch
from torch.utils.data import Dataset

class ECGTabularDataset(Dataset):
    """
    PyTorch Dataset for loading ECG signals and associated tabular data.

    Args:
        df (pd.DataFrame): Input DataFrame containing ECG and tabular data.
        ecg_column (str): Name of the column containing ECG arrays.
        tabular_columns (list of str): List of column names for tabular features.
        label_column (str): Name of the column containing the label.

    Attributes:
        df (pd.DataFrame): The input DataFrame (reset index).
        ecg_column (str): ECG column name.
        tabular_columns (list of str): Tabular feature column names.
        label_column (str): Label column name.
        ecg_data (np.ndarray): Stacked ECG data.
        {col}_data (np.ndarray): Tabular data for each column.
        label (np.ndarray): Label data.
    """
    def __init__(self, df, ecg_column, tabular_columns, label_column):
        """
        Initialize the dataset by extracting and storing ECG, tabular, and label data as numpy arrays.
        """
        self.df = df.reset_index(drop=True)
        self.ecg_column = ecg_column
        self.tabular_columns = tabular_columns
        self.label_column = label_column

        # Stack ECG data into a numpy array for efficient access
        self.ecg_data = np.stack(self.df[self.ecg_column].values)

        # Store each tabular column as a separate numpy array attribute
        for col in self.tabular_columns:
            if col not in self.df.columns:
                raise ValueError(f"Column '{col}' not found in DataFrame.")
            # Reshape to (N, 1) for consistency
            setattr(self, f"{col}_data", self.df[col].values.reshape(-1, 1))

        # Store label column as numpy array, reshaped to (N, 1)
        self.label = self.df[self.label_column].values.reshape(-1, 1) 
        # # Convert label to float32 for compatibility with loss functions (ADD THIS FOR BINARY CLASSIFICATION)
        # self.label = self.label.astype(np.float32)
    def __len__(self):
        """
        Return the number of samples in the dataset.
        """
        return len(self.df)

    def __getitem__(self, idx):
        """
        Retrieve a single sample from the dataset.

        Args:
            idx (int): Index of the sample.

        Returns:
            dict: Dictionary containing:
                - 'ecg': ECG signal as a torch.FloatTensor
                - Each tabular column as torch.FloatTensor
                - 'label': Label as a torch.LongTensor (squeezed)
        """
        output_data = {}
        # Convert ECG data to torch tensor
        output_data['ecg'] = torch.tensor(self.ecg_data[idx], dtype=torch.float32)
        # ecg = torch.tensor(self.ecg_data[idx], dtype=torch.float32)
        # ecg_mask = torch.tensor(self.ecg_data[idx] != 0)
        # output_data['ecg'] = torch.masked.masked_tensor(ecg, mask=ecg_mask)
        # output_data['ecg_mask'] = ecg_mask

        # Convert each tabular feature to torch tensor
        if self.tabular_columns is not None:
            for col in self.tabular_columns:
                col_data = getattr(self, f"{col}_data")
                if col_data is not None:
                    output_data[col] = torch.tensor(col_data[idx], dtype=torch.float32)
        # Convert label to torch tensor (long type, squeezed)
        output_data['label'] = torch.tensor(self.label[idx], dtype=torch.long).squeeze() # MULTICLASS CLASSIFICATION
        # output_data['label'] = torch.tensor(self.label[idx], dtype=torch.float32).squeeze() BINARY CLASSIFICATION
        return output_data

if __name__ == "__main__":
    # Example usage or testing can be added here
    pass