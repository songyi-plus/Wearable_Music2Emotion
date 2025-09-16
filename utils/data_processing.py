import os
import numpy as np
import mne
import matplotlib.pyplot as plt
import pandas as pd

BLOCK_INFO = {1: 'LAHV',
              2: 'HALV',
              3: 'LALV',
              4: 'HAHV'}


def process_mne(x):
    s_freq = 250
    ch_names = ['fp1', 'fp2']
    ch_types = ['eeg', 'eeg']

    info = mne.create_info(
        ch_names=ch_names,
        sfreq=s_freq,
        ch_types=ch_types
    )

    # 创建Raw对象
    raw = mne.io.RawArray(x, info)
    raw.filter(0.1, 40)
    return raw


def main():

    path = sorted(os.listdir('../data/segmented_data'))

    folder = '../data/Rating_GT/valid_fragments'

    for sub in path:
        sub_path = sorted(os.listdir(f'../data/segmented_data/{sub}'))
        sub_path.remove('label.csv')
        label_csv = pd.read_csv(f'../data/labels/{sub}/label.csv')
        for i, f in enumerate(sub_path):
            sub_file_path = f'../data/segmented_data/{sub}/{f}'
            data = np.load(sub_file_path)
            data = process_mne(data)

            """ Order LAHV HALV LALV HAHV"""
            label_sub = label_csv.loc[:, f.split('.')[0]]
            emotion, rating_v, rating_a = label_sub[0], label_sub[1], label_sub[2]
            if int(rating_v) > 5:
                label_v = 1
            elif int(rating_v) < 5:
                label_v = 0
            else:
                if emotion[2] == 'L':
                    label_v = 0
                elif emotion[2] == 'H':
                    label_v = 1

            if int(rating_a) > 5:
                label_a = 1
            elif int(rating_a) < 5:
                label_a = 0
            else:
                if emotion[0] == 'L':
                    label_a = 0
                elif emotion[0] == 'H':
                    label_a = 1
            # print(rating_v, label_v, rating_a, label_a)
            #
            if not os.path.exists(folder + f"/{int(sub.split('_')[1])}" + "/data"):
                os.makedirs(folder + f"/{int(sub.split('_')[1])}" + "/data")
            if not os.path.exists(folder + f"/{int(sub.split('_')[1])}" + "/label"):
                os.makedirs(folder + f"/{int(sub.split('_')[1])}" + "/label")

            save_data_path = folder + f"/{int(sub.split('_')[1])}" + f"/data/{i}"
            save_label_path = folder + f"/{int(sub.split('_')[1])}" + f"/label/{i}"

            np.save(save_data_path, data.get_data())
            np.save(save_label_path, np.array([label_v, label_a]))


if __name__ == '__main__':
    import shutil
    # path = "/data/xbb/EEG2Music/data/Rating_GT/valid_spilt_10_window_0/"
    # shutil.rmtree(path)
    # path = sorted(os.listdir('../data/Music_GT/valid_fragments'))
    #
    # folder = '../data/Rating_GT/valid_spilt_10_window_5'
    # for sub in path:
    #     sub_path = sorted(os.listdir(f'../data/Music_GT/valid_fragments/{sub}/data'))
    #     print(len(sub_path))
    #     num = 0
    #     for i, f in enumerate(sub_path):
    #
    #         sub_file_path = f'../data/Music_GT/valid_fragments/{sub}/data/{f}'
    #         sub_label_path = f'../data/Rating_GT/full_fragments/{sub}/label/{f}'
    #         print(sub, num, i, f, sub_file_path, folder + f"/{sub}" + f"/data/{i}")
    #         data = np.load(sub_file_path)
    #         label = np.load(sub_label_path)
    #
    #         x = data[:, data.shape[1] - 10000: data.shape[1] - 2500]
    #
    #         for j in range(5):
    #             windows = 5
    #             save_x = x[:, 1250*j: 1250*j+2500]
    #             if not os.path.exists(folder + f"/{sub}" + "/data"):
    #                 os.makedirs(folder + f"/{sub}" + "/data")
    #             if not os.path.exists(folder + f"/{sub}" + "/label"):
    #                 os.makedirs(folder + f"/{sub}" + "/label")
    #
    #             save_data_path = folder + f"/{sub}" + f"/data/{num}"
    #             save_label_path = folder + f"/{sub}" + f"/label/{num}"
    #
    #             np.save(save_data_path, save_x)
    #             np.save(save_label_path, label)
    # #
    #             num += 1


    main()
    #

