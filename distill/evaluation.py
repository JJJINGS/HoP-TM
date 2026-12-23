import os
import sys
import json
import time
sys.path.append("../")
import argparse
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.utils
from tqdm import tqdm
from utils.utils_baseline import get_dataset, get_network, get_eval_pool, evaluate_synset, ParamDiffAug
from utils.device_utils import resolve_device
import copy
from reparam_module import ReparamModule

import warnings
warnings.filterwarnings("ignore", category=DeprecationWarning)



def main(args):

    
    print("CUDNN STATUS: {}".format(torch.backends.cudnn.enabled))

    args.dsa = True if args.dsa == 'True' else False
    args.device = resolve_device(args.device)
    print("USING DEVICE: {}".format(args.device))


    channel, im_size, num_classes, mean, std, dst_train, dst_test, testloader, loader_train_dict, class_map, class_map_inv = get_dataset(args.dataset, args.data_path, args.batch_real, args=args)
    model_eval_pool = get_eval_pool(args.eval_mode, args.model, args.model)

    args.im_size = im_size
    data_save = []

    args.dc_aug_param = None
    if not args.dsa:
        args.no_aug = True

    args.dsa_param = ParamDiffAug()

    dsa_params = args.dsa_param
    if args.zca:
        zca_trans = args.zca_trans
    else:
        zca_trans = None


    args.dsa_param = dsa_params
    args.zca_trans = zca_trans

    args.distributed = False

    print('Hyper-parameters: \n', args.__dict__)
    print('Evaluation model pool: ', model_eval_pool)
    
    def SoftCrossEntropy(inputs, target, reduction='average'):
        input_log_likelihood = -F.log_softmax(inputs, dim=1)
        target_log_likelihood = F.softmax(target, dim=1)
        batch = inputs.shape[0]
        loss = torch.sum(torch.mul(input_log_likelihood, target_log_likelihood)) / batch
        return loss

    soft_cri = SoftCrossEntropy

    image_syn_eval = torch.load(args.data_dir, map_location=args.device, weights_only=False)
    label_syn_eval = torch.load(args.label_dir, map_location=args.device, weights_only=False)
    syn_lr_distilled = None
    if args.lr_dir and os.path.isfile(args.lr_dir):
        lr_loaded = torch.load(args.lr_dir, map_location="cpu", weights_only=False)
        syn_lr_distilled = float(lr_loaded.item()) if isinstance(lr_loaded, torch.Tensor) else float(lr_loaded)

    if str(args.eval_optimizer).lower() == "sgd":
        args.lr_net = syn_lr_distilled if syn_lr_distilled is not None else float(args.lr_teacher)
    else:
        args.lr_net = float(args.eval_lr)

    results_by_model = {}
    for model_eval in model_eval_pool:
        accs_test = []
        last_accs_test = []
        accs_train = []
        print('Evaluating: '+model_eval)
        for it_eval in range(args.num_eval):
            network = get_network(model_eval, channel, num_classes, im_size, dist=False).to(args.device)  # get a random model
            net_eval_out, acc_train, acc_test = evaluate_synset(it_eval, copy.deepcopy(network), image_syn_eval, label_syn_eval, testloader, args, texture=False, train_criterion=None)
            accs_test.append(float(acc_test))
            last_accs_test.append(float(getattr(net_eval_out, "_eval_last_acc", acc_test)))
            accs_train.append(float(acc_train[-1]) if isinstance(acc_train, list) else float(acc_train))
        accs_test_np = np.array(accs_test)
        acc_test_mean = float(np.mean(accs_test_np))
        acc_test_std = float(np.std(accs_test_np))
        last_accs_np = np.array(last_accs_test)
        last_acc_mean = float(np.mean(last_accs_np))
        last_acc_std = float(np.std(last_accs_np))
        print("best mean: ", acc_test_mean, "std", acc_test_std, "| last mean: ", last_acc_mean, "std", last_acc_std)
        results_by_model[model_eval] = {
            "accs_test": accs_test,
            "acc_test_mean": acc_test_mean,
            "acc_test_std": acc_test_std,
            "last_accs_test": last_accs_test,
            "last_acc_test_mean": last_acc_mean,
            "last_acc_test_std": last_acc_std,
        }

    if args.save_result_json:
        out_dir = os.path.dirname(os.path.abspath(args.save_result_json))
        os.makedirs(out_dir, exist_ok=True)
        primary = results_by_model[model_eval_pool[0]]
        payload = {
            "dataset": args.dataset,
            "model": args.model,
            "ipc": args.ipc,
            "im_size": list(im_size),
            "num_classes": num_classes,
            "eval_optimizer": args.eval_optimizer,
            "eval_lr": float(args.lr_net),
            "eval_interval": int(args.eval_interval),
            "batch_train": int(args.batch_train),
            "no_aug": bool(args.no_aug),
            "dsa": bool(args.dsa),
            "epoch_eval_train": args.epoch_eval_train,
            "num_eval": args.num_eval,
            "lr_net": args.lr_net,
            "syn_lr_distilled": syn_lr_distilled,
            "acc_test_mean": primary["acc_test_mean"],
            "acc_test_std": primary["acc_test_std"],
            "accs_test": primary["accs_test"],
            "last_acc_test_mean": primary["last_acc_test_mean"],
            "last_acc_test_std": primary["last_acc_test_std"],
            "last_accs_test": primary["last_accs_test"],
            "all_models": results_by_model,
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime()),
        }
        with open(args.save_result_json, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, ensure_ascii=False)
        print("Saved evaluation JSON to:", args.save_result_json)


        


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Parameter Processing')

    parser.add_argument('--dataset', type=str, default='PathMnist', help='dataset')

    parser.add_argument('--subset', type=str, default='imagenette', help='ImageNet subset. This only does anything when --dataset=ImageNet')

    parser.add_argument('--model', type=str, default='BaselineConvNet4', help='model')
    parser.add_argument('--device', type=str, default='0', help='device id or name (e.g. 0, npu:0, cuda:0, cpu)')

    parser.add_argument('--eval_mode', type=str, default='S',
                        help='eval_mode, check utils.py for more info')

    parser.add_argument('--epoch_eval_train', type=int, default=1000, help='epochs to train a model with synthetic data')
    parser.add_argument('--eval_interval', type=int, default=100, help='test evaluation interval in epochs')
    parser.add_argument('--eval_optimizer', type=str, default='adamw', choices=['adamw', 'sgd'], help='optimizer for evaluation')
    parser.add_argument('--eval_lr', type=float, default=0.001, help='fixed learning rate for AdamW evaluation')
    parser.add_argument('--batch_real', type=int, default=256, help='batch size for real data')
    parser.add_argument('--dsa', type=str, default='False', choices=['True', 'False'],
                        help='whether to use differentiable Siamese augmentation.')
    parser.add_argument('--dsa_strategy', type=str, default='none',
                        help='differentiable Siamese augmentation strategy')
    parser.add_argument('--data_path', type=str, default='../../datasets/medmnist_224', help='dataset path')
    parser.add_argument('--zca', action='store_true', help="do ZCA whitening")
    parser.add_argument('--lr_teacher', type=float, default=0.01, help='initialization for synthetic learning rate')
    parser.add_argument('--no_aug', type=lambda x: str(x).lower() in ('true', '1', 'yes'), default=True, help='disable all data augmentation during evaluation')
    parser.add_argument('--batch_train', type=int, default=8, help='batch size for training networks')

    parser.add_argument('--parall_eva', type=bool, default=False, help='dataset')

    parser.add_argument('--data_dir', type=str, default='path', help='dataset')
    parser.add_argument('--label_dir', type=str, default='path', help='dataset')
    parser.add_argument('--lr_dir', type=str, default='path', help='dataset')
    parser.add_argument('--ipc', type=int, default=-1, help='IPC value for result logging')
    parser.add_argument('--num_eval', type=int, default=5, help='number of random evaluation runs')
    parser.add_argument('--save_result_json', type=str, default='', help='optional JSON output path')

    args = parser.parse_args()
    main(args)
