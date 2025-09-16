import os
import numpy as np
import mne
import matplotlib.pyplot as plt
import pandas as pd
from scipy.signal import butter, cheby1, cheby2, lfilter, firwin


def fir_bandpass(lowcut, highcut, fs, numtaps=64):
    nyq = 0.5 * fs
    low = lowcut / nyq
    high = highcut / nyq
    b = firwin(numtaps, [low, high], pass_zero=False)
    return b

class FirFilter:
    def __init__(self, b):
        self.b = b
        self.zi = np.zeros(len(b) - 1)

    def filter(self, x):
        y, self.zi = lfilter(self.b, [1], x, zi=self.zi)
        return y

    def reset(self):
        self.zi = np.zeros(len(self.b) - 1)



BLOCK_INFO = {1: 'LAHV',
              2: 'HALV',
              3: 'LALV',
              4: 'HAHV'}


def raw_fnirs_save():

    path = sorted(os.listdir('../data/segmented_fnirs'))

    folder = '../data/Rating_GT/fnirs_raw'

    for sub in path:
        sub_path = sorted(os.listdir(f'../data/segmented_fnirs/{sub}'))
        sub_path.remove('label.csv')
        for i, f in enumerate(sub_path):
            sub_file_path = f'../data/segmented_fnirs/{sub}/{f}'
            fnirs = np.load(sub_file_path)
            print(fnirs.shape)
            data = fnirs[:, fnirs.shape[1] - 25*40: fnirs.shape[1] - 25*10]
            if not os.path.exists(folder + f"/{int(sub.split('_')[1])}" + "/data"):
                os.makedirs(folder + f"/{int(sub.split('_')[1])}" + "/data")
            if not os.path.exists(folder + f"/{int(sub.split('_')[1])}" + "/label"):
                os.makedirs(folder + f"/{int(sub.split('_')[1])}" + "/label")

            save_data_path = folder + f"/{int(sub.split('_')[1])}" + f"/data/{i}"

            np.save(save_data_path, data)

def fnirs_HbORT_save():

    path = sorted(os.listdir('../data/segmented_HbORT'))

    folder = '../data/Rating_GT/fnirs_HbORT'

    for sub in path:
        sub_path = sorted(os.listdir(f'../data/segmented_HbORT/{sub}'))
        sub_path.remove('label.csv')
        for i, f in enumerate(sub_path):
            sub_file_path = f'../data/segmented_HbORT/{sub}/{f}'
            fnirs = np.load(sub_file_path)
            print(fnirs.shape)
            data = fnirs[:, fnirs.shape[1] - 25*40: fnirs.shape[1] - 25*10]
            if not os.path.exists(folder + f"/{int(sub.split('_')[1])}" + "/data"):
                os.makedirs(folder + f"/{int(sub.split('_')[1])}" + "/data")
            if not os.path.exists(folder + f"/{int(sub.split('_')[1])}" + "/label"):
                os.makedirs(folder + f"/{int(sub.split('_')[1])}" + "/label")

            save_data_path = folder + f"/{int(sub.split('_')[1])}" + f"/data/{i}"

            np.save(save_data_path, data)
            #

def raw_ppg_save():
    path = sorted(os.listdir('../data/segmented_fnirs'))

    folder = '../data/Rating_GT/ppg'

    for sub in path:
        sub_path = sorted(os.listdir(f'../data/segmented_fnirs/{sub}'))
        sub_path.remove('label.csv')
        for i, f in enumerate(sub_path):
            sub_file_path = f'../data/segmented_fnirs/{sub}/{f}'
            fnirs = np.load(sub_file_path)
            print(fnirs.shape)
            data = fnirs[:, fnirs.shape[1] - 25 * 40: fnirs.shape[1] - 25 * 10]

            # 初始化滤波器
            sample_rate = 25  # 采样率
            total_channel = 8  # 通道数
            fl = 0.1  # 低频截止频率
            fh = 4  # 高频截止频率
            b = fir_bandpass(fl, fh, sample_rate)
            fir_filter = FirFilter(b)
            for col in range(data.shape[0]):
                data[col, :] = fir_filter.filter(data[col, :])

            if not os.path.exists(folder + f"/{int(sub.split('_')[1])}" + "/data"):
                os.makedirs(folder + f"/{int(sub.split('_')[1])}" + "/data")
            if not os.path.exists(folder + f"/{int(sub.split('_')[1])}" + "/label"):
                os.makedirs(folder + f"/{int(sub.split('_')[1])}" + "/label")

            save_data_path = folder + f"/{int(sub.split('_')[1])}" + f"/data/{i}"

            np.save(save_data_path, data)


if __name__ == '__main__':
    fnirs_HbORT_save()


