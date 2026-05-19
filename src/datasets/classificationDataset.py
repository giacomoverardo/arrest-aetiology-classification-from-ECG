from torch.utils.data import Dataset

class ClassificationDataset(Dataset):
    def __init__(self, df, data_key="data", label_key="label", preprocess_fn=None):
        self.df = df
        self.data_key = data_key
        self.label_key = label_key
        self.preprocess_fn = preprocess_fn
        self.data = df[data_key].values
        self.labels = df[label_key].values
        if(self.preprocess_fn is not None):
            self.data = [self.preprocess_fn(x) for x in self.data]

    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        x = self.data[idx]
        y = self.labels[idx]
        return x, y
    

if __name__ == "__main__":
    pass