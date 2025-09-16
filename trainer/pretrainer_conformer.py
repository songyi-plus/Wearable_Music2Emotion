from model.conformer import Conformer, ClassifierMLP
from model.EEGNet import EEGNet
from model.TSception import TSception
from model.ACRNN import ACRNN
import torch.nn as nn
import torch
from sklearn.metrics import confusion_matrix
import os
from utils.util import Evaluator


def pretraining_conformer(train_dl, val_dl, args):
    """
    multi_modality_model  (feature_extractor, att_encoder, sleep_classifier)
    Pretrain
    """
    multi_modality_model = train_block(train_dl, val_dl, args)
    state_f = multi_modality_model[0].state_dict()
    for key in state_f.keys():
        state_f[key] = state_f[key].to(torch.device("cpu"))

    state_classifier = multi_modality_model[1].state_dict()
    for key in state_classifier.keys():
        state_classifier[key] = state_classifier[key].to(torch.device("cpu"))

    if not os.path.exists(f"model_parameter/model"):
        os.makedirs(f"model_parameter/model")

    torch.save(state_f,
               f"model_parameter/model/rating_conformer_feature_extractor_parameter_{args.seed}.pkl")
    torch.save(state_classifier,
               f"model_parameter/model/rating_conformer_classifier_parameter_{args.seed}.pkl")


def train_block(train_dl, val_dl, args, test_idx):
    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")
    total_acc_v = []
    total_f1_v = []
    best_acc_v = 0
    best_f1_v = 0
    best_acc_a = 0
    best_f1_a = 0

    v_loss = []
    a_loss = []

    total_acc_a = []
    total_f1_a = []

    best_epoch = 0
    # Build model network

    if args.model == "conformer":
        feature_extractor = Conformer(args).float().to(device)
    elif args.model == "EEGNet":
        feature_extractor = EEGNet(num_electrodes=2, datapoints=250*30).float().to(device)
    elif args.model == "TSception":
        feature_extractor = TSception(num_electrodes=2, datapoints=250*30).float().to(device)
    elif args.model == "ACRNN":
        feature_extractor = ACRNN(num_electrodes=2, datapoints=250*30).float().to(device)
    else:
        raise ValueError("Model not supported. Choose from 'conformer', 'EEGNet', 'TSception', 'ACRNN'.")
    print(f"Train and test on model {args.model}")
    classifier = ClassifierMLP(feature_extractor.dim).float().to(device)

    # loss function
    classifier_criterion = nn.CrossEntropyLoss().to(device)

    # optimizer
    optimizer_encoder = torch.optim.Adam(list(feature_extractor.parameters())
                                         + list(classifier.parameters()), lr=args.lr,
                                         betas=(args.beta1, args.beta2),
                                         weight_decay=args.weight_decay)

    for epoch in range(1, args.pretrain_epoch + 1):
        print(f"Sub{test_idx}----------------Epoch{epoch}----Train---------")
        feature_extractor.train()
        classifier.train()
        running_loss = 0.0
        for batch_idx, data in enumerate(train_dl):
            optimizer_encoder.zero_grad()
            x, v_label, a_label = data[0].to(device), data[1].to(device), data[2].to(device)

            ff = feature_extractor(x)
            pred_v, pred_a = classifier(ff)

            loss_classifier_v = classifier_criterion(pred_v, v_label.long())
            loss_classifier_a = classifier_criterion(pred_a, a_label.long())

            loss = loss_classifier_v + loss_classifier_a
            loss.backward()

            torch.nn.utils.clip_grad_norm_(classifier.parameters(), 1.0)
            torch.nn.utils.clip_grad_norm_(feature_extractor.parameters(), 1.0)

            # for name, param in classifier.named_parameters():
            #     if param.grad is not None:
            #         print(f"{name} grad mean: {param.grad.mean().item():.6f}, std: {param.grad.std().item():.6f}")
            #     break
            # for name, param in feature_extractor.named_parameters():
            #     if param.grad is not None:
            #         print(f"{name} grad mean: {param.grad.mean().item():.6f}, std: {param.grad.std().item():.6f}")
            #     break

            optimizer_encoder.step()

            # with torch.no_grad():
            #     for name, param in classifier.named_parameters():
            #         print(f"{name} mean: {param.data.mean().item():.6f}, std: {param.data.std().item():.6f}")
            #         break  
            #     for name, param in feature_extractor.named_parameters():
            #         print(f"{name} mean: {param.data.mean().item():.6f}, std: {param.data.std().item():.6f}")
            #         break  

            running_loss += loss.item()
            v_loss.append(loss_classifier_v.item())
            a_loss.append(loss_classifier_a.item())
            # if batch_idx % 10 == 9:  # 输出每次的平均loss
            print('\n Sub %d [%d,  %5d] total_loss: %.3f ' % (test_idx, epoch, batch_idx + 1, running_loss))
            running_loss = 0.0

        if epoch % 1 == 0:
            print(f" Sub{test_idx}----------------Epoch{epoch}---Val------")
            report = dev_block((feature_extractor, classifier),
                               val_dl, args)
            total_acc_v.append(report[0])
            total_f1_v.append(report[1])

            total_acc_a.append(report[2])
            total_f1_a.append(report[3])

        if total_acc_v[-1] + total_acc_a[-1] > best_acc_v + best_acc_a:
            best_acc_v = total_acc_v[-1]
            best_f1_v = total_f1_v[-1]

            best_acc_a = total_acc_a[-1]
            best_f1_a = total_f1_a[-1]

            best_epoch = epoch
            best_modality_feature = (feature_extractor, classifier)
        print("dev_acc_valence:", total_acc_v)
        print("dev_macro_f1_valence:", total_f1_v)

        print("dev_acc_arousal:", total_acc_a)
        print("dev_macro_f1_arousal:", total_f1_a)
    else:
        print(f"Pretraining: Best Epoch:{best_epoch}  "
              f"Best Epoch Valence ACC:{best_acc_v}  "
              f"Best Epoch Valence F1:{best_f1_v}"
              f"Best Epoch Arousal ACC:{best_acc_a}  "
              f"Best Epoch Arousal F1:{best_f1_a}")

        print("#################################")

        print(f"Best Valence ACC:{max(total_acc_v)}  "
              f"Best Valence F1:{max(total_f1_v)}"
              f"Best Arousal ACC:{max(total_acc_a)}  "
              f"Best Arousal F1:{max(total_f1_a)}")

        print("#################################")
        #
        # print(f"Total Valence ACC:{total_acc_v}  "
        #       f"Total Valence F1:{total_f1_v}"
        #       f"Total Arousal ACC:{total_acc_a}  "
        #       f"Total Arousal F1:{total_f1_a}")
        # print("#################################")
        # print(f"Total Valence Loss:{v_loss}  "
        #       f"Total Arousal Loss:{a_loss}")
        args.Valence.append([best_acc_v, best_f1_v, max(total_acc_v), max(total_f1_v)])
        args.Arousal.append([best_acc_a, best_f1_a, max(total_acc_a), max(total_f1_a)])
        print(args.Valence, args.Arousal)
    return best_modality_feature


def dev_block(model, val_dl, args):
    if type(model) == tuple:
        model[0].eval()
        model[1].eval()
    else:
        model.eval()

    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")
    criterion = nn.CrossEntropyLoss()

    y_pred_v = []
    y_test_v = []

    y_pred_a = []
    y_test_a = []

    with torch.no_grad():

        dev_mean_loss_v = 0.0
        dev_mean_loss_a = 0.0
        for batch_idx, data in enumerate(val_dl):
            x, v_label, a_label = data[0].to(device), data[1].to(device), data[2].to(device)

            ff = model[0](x)
            pred_v, pred_a = model[1](ff)

            dev_loss_v = criterion(pred_v, v_label.long())
            dev_mean_loss_v += dev_loss_v.item()

            dev_loss_a = criterion(pred_a, a_label.long())
            dev_mean_loss_a += dev_loss_a.item()

            dev_mean_loss = dev_mean_loss_a + dev_mean_loss_v
            """compute valence"""
            _, predicted_v = torch.max(pred_v.data, dim=1)
            predicted_v, v_label = torch.flatten(predicted_v), torch.flatten(v_label)

            """compute arousal"""
            _, predicted_a = torch.max(pred_a.data, dim=1)
            predicted_a, a_label = torch.flatten(predicted_a), torch.flatten(a_label)

            count = batch_idx+1
            predicted_v = predicted_v.tolist()
            v_label = v_label.tolist()
            y_pred_v.extend(predicted_v)
            y_test_v.extend(v_label)

            predicted_a = predicted_a.tolist()
            a_label = a_label.tolist()
            y_pred_a.extend(predicted_a)
            y_test_a.extend(a_label)

        evaluator_v = Evaluator(y_test_v, y_pred_v)
        evaluator_a = Evaluator(y_test_a, y_pred_a)

        print('dev loss:', dev_mean_loss / count,
              'Valence Accuracy:', evaluator_v.metric_acc(),
              'Valence Macro-F1 :', evaluator_v.metric_mf1(),
              'Arousal Accuracy:', evaluator_a.metric_acc(),
              'Arousal Macro-F1 :', evaluator_a.metric_mf1(),
              )

        print("######Classification Report Valence######")
        print(evaluator_v.classification_report_valence())
        confusion_mtx_v = confusion_matrix(y_test_v, y_pred_v)
        print(confusion_mtx_v)
        print("######Classification Report Arousal######")
        print(evaluator_a.classification_report_arousal())
        confusion_mtx_a = confusion_matrix(y_test_a, y_pred_a)
        print(confusion_mtx_a)

        report = (evaluator_v.metric_acc(), evaluator_v.metric_mf1(), evaluator_a.metric_acc(), evaluator_a.metric_mf1())
        return report
