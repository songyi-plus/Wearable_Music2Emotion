import pickle
import numpy as np
import os

cnt = []

data_path = 'Your Path to DEAP dataset'

for dat_file in os.listdir(data_path):
    with open(f'{data_path}/{dat_file}', 'rb') as f:
        data = pickle.load(f, encoding='bytes')

    eeg_data = data[b'data'][:, [0, 16], :]
    labels = data[b'labels'][:, :2]
    labels = np.where(labels > 5, 1., 0.)

    os.makedirs(f'data/{dat_file[:-4]}/data', exist_ok=True)
    os.makedirs(f'data/{dat_file[:-4]}/label', exist_ok=True)
    for trial_idx in range(eeg_data.shape[0]):
        trial_data = eeg_data[trial_idx, :, :]
        # trial_data -= np.mean(trial_data[:, :3*128], axis=1, keepdims=True)
        np.save(f'data/{dat_file[:-4]}/data/{trial_idx}.npy', trial_data[:, 4224:])

        trial_label = labels[trial_idx, :]
        np.save(f'data/{dat_file[:-4]}/label/{trial_idx}.npy', trial_label)
    
    values, counts = np.unique(labels, return_counts=True)

    print(f'Processed {dat_file} and saved to data/{dat_file[:-4]}')
    print(f'EEG data shape: {eeg_data.shape}, Labels shape: {labels.shape}')
    print(f'Label counts: {dict(zip(values, counts))}')
