import os
import numpy as np


root_path = 'Your Path to ZBra dataset'
save_path = 'data_ZBra'

for sub in os.listdir(root_path):
    if not sub.startswith('.'):
        os.makedirs(f'{save_path}/{sub}/data', exist_ok=True)
        os.makedirs(f'{save_path}/{sub}/label', exist_ok=True)
        sub_path = f'{root_path}/{sub}'
        for trial in os.listdir(f'{sub_path}/data'):
            eeg_data = np.load(f'{sub_path}/data/{trial}')
            label = np.load(f'{sub_path}/label/{trial}')
            if eeg_data.shape[1] < 250 * 30:
                print(f'Skipping {sub}/{trial} due to insufficient data length.')
                continue
            np.save(f'{save_path}/{sub}/data/{trial}', eeg_data[:, -250 * 35: -250 * 5])
            np.save(f'{save_path}/{sub}/label/{trial}', label)
print(f'Processed ZBra data and saved to {save_path}')
        