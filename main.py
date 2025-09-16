from collections import Counter
import torch
import argparse
import os
import numpy as np
from utils.util import fix_randomness
from torch.utils.data import DataLoader
from dataloader.data_loader import Builder
from trainer.pretrainer_conformer import train_block
from trainer.pretrainer_conformer_fnirs import train_block_fnirs
from trainer.pretrainer_conformer_all_modal import train_block_all_modal
from sklearn.model_selection import KFold
from utils.analysis import analysis


# def get_path_loader(params):
#     path = [i for i in range(1, 33)]
#     if not params.multimodal:
#         path_name = {int(j): [[], []] for j in path}
#         if params.is_PPG:
#             print("Using PPG modal solely")
#             modal_path = params.fnirs_ppg_path
#         elif params.is_fNIRS:
#             print("Using fnirs HbORT modal solely")
#             modal_path = params.fnirs_HbORT_path
#         else:
#             print("Using EEG modal solely")
#             modal_path = params.file_path
#         for t_idx in path:
#             num = 0
#             file_path = modal_path + f"/s{t_idx:02}"
#             label_path = params.file_path + f"/s{t_idx:02}"
#             while os.path.exists(label_path + f"/{num}.npy"):
#                 path_name[t_idx][0].append(file_path + f"/{num}.npy")
#                 path_name[t_idx][1].append(label_path + f"/{num}.npy")
#                 num += 1
#     elif len(params.multimodal) == 1:
#         path_name = {int(j): [[], [], []] for j in path}
#         # ['raw_fnirs', 'ppg', 'fnirs_HbORT']
#         add_path = None
#         if params.multimodal[0] == 'raw_fnirs':
#             add_path = params.fnirs_raw_path
#         elif params.multimodal[0] == 'ppg':
#             add_path = params.fnirs_ppg_path
#         elif params.multimodal[0] == 'fnirs_HbORT':
#             add_path = params.fnirs_HbORT_path
#         for t_idx in path:
#             num = 0
#             file_path = params.file_path + f"/{t_idx}/data"
#             addition_modal_path = add_path + f"/{t_idx}/data"
#             label_path = params.file_path + f"/{t_idx}/label"
#             while os.path.exists(file_path + f"/{num}.npy"):
#                 path_name[t_idx][0].append(file_path + f"/{num}.npy")
#                 path_name[t_idx][1].append(addition_modal_path + f"/{num}.npy")
#                 path_name[t_idx][2].append(label_path + f"/{num}.npy")
#                 num += 1
#     elif len(params.multimodal) == 2:
#         path_name = {int(j): [[], [], [], []] for j in path}
#         # ['fnirs_HbORT', 'ppg', ]
#         for t_idx in path:
#             num = 0
#             file_path = params.file_path + f"/{t_idx}/data"
#             fnirs_hbrot_modal_path = params.fnirs_HbORT_path + f"/{t_idx}/data"
#             fnirs_ppg_modal_path = params.fnirs_ppg_path + f"/{t_idx}/data"
#             label_path = params.file_path + f"/{t_idx}/label"
#             while os.path.exists(file_path + f"/{num}.npy"):
#                 path_name[t_idx][0].append(file_path + f"/{num}.npy")
#                 path_name[t_idx][1].append(fnirs_hbrot_modal_path + f"/{num}.npy")
#                 path_name[t_idx][2].append(fnirs_ppg_modal_path + f"/{num}.npy")
#                 path_name[t_idx][3].append(label_path + f"/{num}.npy")
#                 num += 1

#     return path, path_name


# def get_idx(params, path):
#     fix_randomness(params.seed)
#     idx = path
#     path_len = len(idx)
#     train_idx = list(np.random.choice(idx, int(path_len*0.8), replace=False))
#     val_idx = [i for i in idx if i not in train_idx]
#     print(" Train Idx  ", len(train_idx), sorted(train_idx), "\n",
#           "Val Idx  ", len(val_idx), sorted(val_idx), "\n")
#     return train_idx, val_idx

def get_path(params):
    # path = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 14, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 27, 28, 29, 30]
    path = [x for x in range(1, 21)]
    path_name = {int(j): [[], []] for j in path}

    for t_idx in path:
        # num = 0
        file_path = params.file_path + f"/s{t_idx:02}/data"
        label_path = params.file_path + f"/s{t_idx:02}/label"
        # print("label_path", label_path)
        # while os.path.exists(label_path + f"/{num}.npy"):
        #     path_name[t_idx][0].append(file_path + f"/{num}.npy")
        #     path_name[t_idx][1].append(label_path + f"/{num}.npy")
        #     num += 1
        for label_file in os.listdir(label_path):
            if label_file.endswith('.npy'):
                path_name[t_idx][0].append(file_path + f"/{label_file}")
                path_name[t_idx][1].append(label_path + f"/{label_file}")

    return path, path_name


def get_loader(params, train_idx, val_idx, path_name):
    train_path = [[], []]
    val_path = [[], []]
    # train_idx, val_idx = get_idx(params, path)

    for t_idx in train_idx:
        train_path[0].extend(path_name[t_idx][0])
        train_path[1].extend(path_name[t_idx][1])

    for v_idx in val_idx:
        val_path[0].extend(path_name[v_idx][0])
        val_path[1].extend(path_name[v_idx][1])


    params.train_path = train_path
    params.train_len = len(params.train_path[0])
    train_builder = Builder(train_path, params).Dataset
    val_builder = Builder(val_path, params).Dataset

    return train_builder, val_builder

def print_label_distribution(loader, name):
    all_v = []
    all_a = []
    for batch in loader:
        v_label = batch[1]
        a_label = batch[2]
        all_v.extend(v_label.cpu().numpy().tolist())
        all_a.extend(a_label.cpu().numpy().tolist())
    print(f'{name} valence Label Distribution: ', Counter(all_v))
    print(f'{name} arousal Label Distribution: ', Counter(all_a))


def loso(path, params, path_name):
    for sub in path:
        test_idx = [int(sub)]
        train_idx = [i for i in path if i != sub]
        print(f"################Sub {sub}###############")
        print('test:', test_idx, "train: ", train_idx)
        if not params.multimodal:
            train_dataset, val_dataset = get_loader(params, train_idx, test_idx, path_name)

            train_loader = DataLoader(dataset=train_dataset, batch_size=params.batch,
                                      shuffle=True, num_workers=params.num_worker)
            val_loader = DataLoader(dataset=val_dataset, batch_size=params.batch,
                                    shuffle=False, num_workers=params.num_worker)
            
            # print_label_distribution(train_loader, f'Sub {sub} Train')
            # print_label_distribution(val_loader, f'Sub {sub} Val')

            train_block(train_loader, val_loader, params, sub)
    else:
        print(params.Valence)
        print(params.Arousal)
        analysis(params.Valence, params.Arousal)


def intra_sub(path, params, path_name):
    kf = KFold(n_splits=20, shuffle=True, random_state=params.seed)
    data_path = []
    label_path = []
    if not params.multimodal:
        for sub in path_name.keys():
            data_path.extend(path_name[sub][0])
            label_path.extend(path_name[sub][1])
    elif len(params.multimodal) == 1:
        addition_modal_path = []
        for sub in path_name.keys():
            data_path.extend(path_name[sub][0])
            addition_modal_path.extend(path_name[sub][1])
            label_path.extend(path_name[sub][2])
    elif len(params.multimodal) == 2:
        fnirs_hbort_modal_path = []
        fnirs_ppg_modal_path = []
        for sub in path_name.keys():
            data_path.extend(path_name[sub][0])
            fnirs_hbort_modal_path.extend(path_name[sub][1])
            fnirs_ppg_modal_path.extend(path_name[sub][2])
            label_path.extend(path_name[sub][3])
    for fold, (train_idx, val_idx) in enumerate(kf.split(range(len(data_path)))):
        print(f"################Fold {fold}###############")
        if not params.multimodal:
            train_path = [[], []]
            val_path = [[], []]
            for t_idx in train_idx:
                train_path[0].append(data_path[t_idx])
                train_path[1].append(label_path[t_idx])
            for v_idx in val_idx:
                val_path[0].append(data_path[v_idx])
                val_path[1].append(label_path[v_idx])
            train_builder = Builder(train_path, params).Dataset
            val_builder = Builder(val_path, params).Dataset

        elif len(params.multimodal) == 1:
            if params.multimodal[0] == 'raw_fnirs':
                print("Using EEG + Raw fNIRS multimodal")
            elif params.multimodal[0] == 'ppg':
                print("Using EEG + PPG multimodal")
            elif params.multimodal[0] == 'fnirs_HbORT':
                print("Using EEG + fNIRS HbORT multimodal")
            train_path = [[], [], []]
            val_path = [[], [], []]
            for t_idx in train_idx:
                train_path[0].append(data_path[t_idx])
                train_path[1].append(addition_modal_path[t_idx])
                train_path[2].append(label_path[t_idx])
            for v_idx in val_idx:
                val_path[0].append(data_path[v_idx])
                val_path[1].append(addition_modal_path[v_idx])
                val_path[2].append(label_path[v_idx])
            train_builder = Builder(train_path, params).MultiDataset
            val_builder = Builder(val_path, params).MultiDataset

        elif len(params.multimodal) == 2:
            print("Using EEG + fNIRS HbORT + PPG multimodal")
            train_path = [[], [], [], []]
            val_path = [[], [], [], []]
            for t_idx in train_idx:
                train_path[0].append(data_path[t_idx])
                train_path[1].append(fnirs_hbort_modal_path[t_idx])
                train_path[2].append(fnirs_ppg_modal_path[t_idx])
                train_path[3].append(label_path[t_idx])
            for v_idx in val_idx:
                val_path[0].append(data_path[v_idx])
                val_path[1].append(fnirs_hbort_modal_path[v_idx])
                val_path[2].append(fnirs_ppg_modal_path[v_idx])
                val_path[3].append(label_path[v_idx])

            train_builder = Builder(train_path, params).AllDataset
            val_builder = Builder(val_path, params).AllDataset

        train_loader = DataLoader(dataset=train_builder, batch_size=params.batch,
                                  shuffle=False, num_workers=params.num_worker)
        val_loader = DataLoader(dataset=val_builder, batch_size=params.batch,
                                shuffle=True, num_workers=params.num_worker)
        if not params.multimodal:
            train_block(train_loader, val_loader, params, fold)
        elif len(params.multimodal) == 1:
            train_block_fnirs(train_loader, val_loader, params, fold)
        elif len(params.multimodal) == 2:
            train_block_all_modal(train_loader, val_loader, params, fold)
    else:
        print(params.Valence)
        print(params.Arousal)
        analysis(params.Valence, params.Arousal)


def main():
    parser = argparse.ArgumentParser(description='Close-Loop Music Regulation')
    parser.add_argument('--pretrain_epoch', type=int, default=50, help='pretrain epoch')
    parser.add_argument('--gpu', type=int, default=0, help='cuda number(default:0)')
    parser.add_argument('--seed', type=int, default=42, help='random seed')
    parser.add_argument('--batch', type=int, default=32, help='batch size')
    parser.add_argument('--lr', type=float, default=1e-4, help='learning rate')
    parser.add_argument('--duration', type=int, default=30, help='spilt duration')
    parser.add_argument('--window', type=int, default=0, help=' window size')
    parser.add_argument('--optimizer', type=str, default='AdamW', help='optimizer')
    parser.add_argument('--beta1', type=float, default=0.5, help='beta1')
    parser.add_argument('--beta2', type=float, default=0.99, help='beta2')
    parser.add_argument('--weight_decay', type=float, default=3e-4, help='weight decay')
    parser.add_argument('--num_worker', type=int, default=4, help='num worker')
    parser.add_argument('--multimodal', type=list, default=[], help='multi modal')  # ['fnirs_HbORT', 'ppg']
    parser.add_argument('--file_path', type=str, default=f"data_ZBra", help='data file path')
                                                        #  f"valid_spilt_{params.duration}_window_{params.window}",
    parser.add_argument('--fnirs_raw_path', type=str, default=f"data/Rating_GT/"
                                                         f"fnirs_raw",
                                                         help='raw fnirs file path')
    parser.add_argument('--fnirs_ppg_path', type=str, default=f"data/Rating_GT/"
                                                              f"ppg", help='ppg file path')
    parser.add_argument('--fnirs_HbORT_path', type=str, default=f"data/Rating_GT/"
                                                              f"fnirs_HbORT", help='fnirs HbORT file path')
    parser.add_argument('--is_loso', action='store_true', help='cross-subject')
    parser.add_argument('--model', type=str, default='conformer', help='model type: conformer, EEGNet, TSception or ACRNN')
    parser.add_argument('--Valence', type=list, default=[], help='Valence Records')
    parser.add_argument('--Arousal', type=list, default=[], help='Arousal Records')

    parser.add_argument('--is_PPG', type=bool, default=False, help='Solely using PPG')
    parser.add_argument('--is_fNIRS', type=bool, default=False, help='Solely using fnirs HbORT')
    params = parser.parse_args()
    print(params)
    fix_randomness(params.seed)
    torch.multiprocessing.set_start_method('spawn')
    sub_id, path_name = get_path(params)

    if params.is_loso:
        leave_one_out = True
        intra_subject = False
        print(f"Running in LOSO mode.")
    else:
        leave_one_out = False
        intra_subject = True
        print(f"Running in Intra-Subject mode.")

    if leave_one_out:
        loso(sub_id, params, path_name)
    if intra_subject:
        intra_sub(sub_id, params, path_name)


if __name__ == '__main__':
    main()



