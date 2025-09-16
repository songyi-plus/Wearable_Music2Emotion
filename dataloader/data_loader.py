from torch.utils.data import Dataset
import numpy as np
import torch


class BuildDataset(Dataset):
    def __init__(self, data_path):
        self.data_path = data_path
        self.len = len(self.data_path[0])

    def __getitem__(self, index):
        x_data = np.load(self.data_path[0][index])
        y_data = np.load(self.data_path[1][index])
        x_data = torch.from_numpy(np.array(x_data).astype(np.float32))
        y_data = torch.from_numpy(np.array(y_data).astype(np.float32))
        v_label, a_label = y_data[0], y_data[1]
        return x_data, v_label, a_label

    def __len__(self):
        return self.len


class BuildMultiDataset(Dataset):
    def __init__(self, data_path):
        self.data_path = data_path
        self.len = len(self.data_path[0])

    def __getitem__(self, index):
        x_data1 = np.load(self.data_path[0][index])
        x_data2 = np.load(self.data_path[1][index])
        y_data = np.load(self.data_path[2][index])

        x_data1 = torch.from_numpy(np.array(x_data1).astype(np.float32))
        x_data2 = torch.from_numpy(np.array(x_data2).astype(np.float32))
        y_data = torch.from_numpy(np.array(y_data).astype(np.float32))
        v_label, a_label = y_data[0], y_data[1]
        return x_data1, x_data2, v_label, a_label

    def __len__(self):
        return self.len


class BuildAllModalDataset(Dataset):
    def __init__(self, data_path):
        self.data_path = data_path
        self.len = len(self.data_path[0])

    def __getitem__(self, index):
        x_data1 = np.load(self.data_path[0][index])
        x_data2 = np.load(self.data_path[1][index])
        x_data3 = np.load(self.data_path[2][index])
        y_data = np.load(self.data_path[3][index])

        x_data1 = torch.from_numpy(np.array(x_data1).astype(np.float32))
        x_data2 = torch.from_numpy(np.array(x_data2).astype(np.float32))
        x_data3 = torch.from_numpy(np.array(x_data3).astype(np.float32))

        y_data = torch.from_numpy(np.array(y_data).astype(np.float32))
        v_label, a_label = y_data[0], y_data[1]
        return x_data1, x_data2, x_data3, v_label, a_label

    def __len__(self):
        return self.len


class Builder(object):
    def __init__(self, data_path, args):
        super(Builder, self).__init__()
        self.data_path = data_path
        self.Dataset = BuildDataset(self.data_path)
        self.MultiDataset = BuildMultiDataset(self.data_path)
        self.AllDataset = BuildAllModalDataset(self.data_path)


