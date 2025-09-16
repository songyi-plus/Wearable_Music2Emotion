import os
import mne
import numpy as np
import xml.etree.ElementTree as ET
import mne
mne.set_log_level('WARNING')  # Suppress MNE warnings

def MAHNOB_summary():
    '''
    This function extracts information (trialID, subjectID, stimulation time, valence, arousal) from each trials in MAHNOB-HCI dataset.
    Note, when preprocessing MAHNOB-HCI dataset, this function should be called before video2frames().
    
    '''
    trial_time = {'69.avi': 58,
              '55.avi': 76,
              '58.avi': 58,
              'earworm_f.avi': 53,
              '53.avi':	104,
              '80.avi':	96,
              '52.avi':	96,
              '79.avi':	42,
              '73.avi':	71,
              '90.avi':	85,
              '107.avi': 34,
              '146.avi': 87,
              '30.avi':	70,
              '138.avi': 116,
              'newyork_f.avi': 89,
              '111.avi': 113,
              'detroit_f.avi': 89,
              'cats_f.avi': 98,
              'dallas_f.avi': 89,
              'funny_f.avi': 87
              }

    root_path  = 'Your Path to MAHNOB-HCI dataset/Sessions'
    data = []
    num = 0
    for trial in os.listdir(root_path):
        num += 1
        if not trial[0] == '.':
            xml_path = f'{root_path}/{trial}/session.xml'
            try:
                tree = ET.parse(xml_path)
                root = tree.getroot()
                arousal = root.attrib.get("feltArsl")
                valence = root.attrib.get("feltVlnc")
                media = root.attrib.get("mediaFile")
                sub = root.find("subject").attrib.get("id")
                data.append([int(trial), int(sub), int(trial_time[media]), int(valence), int(arousal)])
            except:
                print(f'Information of trial {trial} is incomplete.')
            
    arr = np.array(data)
    print(arr)
    print(arr.shape)
    print(f'Total {num} trials, {arr.shape[0]} trials with complete information.')
    sub_ids = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 14, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 27, 28, 29, 30]
    
    for trial_id, sub_id, stim_time, valence, arousal in arr:
        os.makedirs(f'data_MAHNOB/s{sub_id:02}/data', exist_ok=True)
        os.makedirs(f'data_MAHNOB/s{sub_id:02}/label', exist_ok=True)
        bdf_path = [f_path for f_path in os.listdir(f'{root_path}/{trial_id}') if f_path.endswith('.bdf')]
        if len(bdf_path) != 1:
            raise ValueError(f'Expected one BDF file for trial {trial_id}, found {len(bdf_path)} files.')
        
        process_eeg_data(f'{root_path}/{trial_id}/{bdf_path[0]}', f'data_MAHNOB/s{sub_id:02}/data/{trial_id}.npy')
        v = 1. if valence > 5 else 0.
        a = 1. if arousal > 5 else 0.
        np.save(f'data_MAHNOB/s{sub_id:02}/label/{trial_id}.npy', np.array([v, a]))


def process_eeg_data(bdf_path, save_path):
    raw = mne.io.read_raw_bdf(bdf_path, preload=True)
    raw.resample(128, npad='auto')  # Resample to 128 Hz
    raw.set_eeg_reference('average', projection=True)
    raw.filter(l_freq=1., h_freq=40., fir_design='firwin')

    available_chs = [ch.upper() for ch in raw.ch_names]
    fp1_name = next((ch for ch in raw.ch_names if ch.upper() == 'FP1'), None)
    fp2_name = next((ch for ch in raw.ch_names if ch.upper() == 'FP2'), None)

    if fp1_name is None or fp2_name is None:
        raise ValueError("FP1 or FP2 channel not found in the data.")
        return raw, fp1_name, fp2_name

    raw_fp = raw.copy().pick_channels([fp1_name, fp2_name])

    # === 5. 获取数据并保存 ===
    eeg_data = raw_fp.get_data()  # shape: (2, n_times)

    if eeg_data.shape[1] < 30 * 128:
        raise ValueError("EEG data is shorter than 30 seconds at 256 Hz.")
    
    eeg_data = eeg_data[:, -30*128:]
    print("data shape:", eeg_data.shape)
    np.save(f'{save_path}', eeg_data)
    print(f"Save to {save_path}.")

    
if __name__ == '__main__':
    MAHNOB_summary()