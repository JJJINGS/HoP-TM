import os
import sys

sys.path.append("../")

import json
import argparse
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint as cp
import torchvision.utils
from tqdm import tqdm
from utils.utils_baseline import get_dataset, get_network, get_eval_pool, evaluate_synset, get_time, DiffAugment, ParamDiffAug
from utils.medmnist_loader import is_medmnist_224, NPZMedMNISTDataset
from utils.device_utils import resolve_device, seed_all
import copy
import random
from utils.cfg import CFG as cfg
from reparam_module import ReparamModule

try:
    import wandb as _wandb_lib
except ImportError:
    _wandb_lib = None

import warnings
warnings.filterwarnings("ignore", category=DeprecationWarning)


class _DummyRun:
    def __init__(self, name):
        self.name = name


class _LocalLogger:
    """Drop-in fallback when wandb is disabled or not installed."""

    def __init__(self, run_name):
        self.run = _DummyRun(run_name)
        self.records = []

    def log(self, data, step=None):
        entry = {}
        if step is not None:
            entry["step"] = int(step)
        for k, v in data.items():
            if isinstance(v, (int, float, str, bool)):
                entry[k] = v
            elif isinstance(v, torch.Tensor) and v.numel() == 1:
                entry[k] = float(v.item())
        if entry:
            self.records.append(entry)

    def Histogram(self, x):
        return None

    def Image(self, x):
        return None

    def finish(self):
        pass


def manual_seed(seed=0):
    seed_all(seed)


def main(args):

    manual_seed()

    device_arg = args.device
    if args.zca and args.texture:
        raise AssertionError("Cannot use zca and texture together")

    if args.texture and args.pix_init == "real":
        print("WARNING: Using texture with real initialization will take a very long time to smooth out the boundaries between images.")

    if args.max_experts is not None and args.max_files is not None:
        args.total_experts = args.max_experts * args.max_files

    print("CUDNN STATUS: {}".format(torch.backends.cudnn.enabled))

    args.device = resolve_device(device_arg)
    print("USING DEVICE: {}".format(args.device))

    if args.skip_first_eva == False:
        eval_it_pool = np.arange(0, args.Iteration + 1, args.eval_it).tolist()
    else:
        eval_it_pool = np.arange(args.eval_it, args.Iteration + 1, args.eval_it).tolist()

    channel, im_size, num_classes, mean, std, dst_train, dst_test, testloader, loader_train_dict, class_map, class_map_inv = get_dataset(args.dataset, args.data_path, args.batch_real, args=args)
    model_eval_pool = get_eval_pool(args.eval_mode, args.model, args.model)

    im_res = im_size[0]

    args.im_size = im_size

    accs_all_exps = dict() # record performances of all experiments
    for key in model_eval_pool:
        accs_all_exps[key] = []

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

    use_wandb = bool(getattr(args, "use_wandb", False)) and (_wandb_lib is not None)
    default_run_name = getattr(args, "save_name", "") or f"IPC{args.ipc}_{args.model}"

    if use_wandb:
        wandb = _wandb_lib
        wandb.init(
            sync_tensorboard=False,
            project=args.project,
            job_type="CleanRepo",
            config=args,
        )
        new_args = type('', (), {})()
        for key in wandb.config._items:
            setattr(new_args, key, wandb.config._items[key])
        args = new_args
    else:
        wandb = _LocalLogger(default_run_name)

    args.dsa_param = dsa_params
    args.zca_trans = zca_trans

    if args.batch_syn is None:
        args.batch_syn = num_classes * args.ipc

    args.distributed = (
        isinstance(device_arg, (list, tuple))
        and len(device_arg) > 1
        and args.device.startswith("cuda")
        and torch.cuda.device_count() > 1
    )

    print('Hyper-parameters: \n', args.__dict__)
    print('Evaluation model pool: ', model_eval_pool)

    ''' organize the real dataset '''
    if isinstance(dst_train, NPZMedMNISTDataset):
        labels_arr = dst_train.labels
        for c in range(num_classes):
            print('class c = %d: %d real images' % (c, int((labels_arr == c).sum())))

        def get_images(c, n):  # get random n images from class c directly without loading whole dataset
            return dst_train.sample_per_class(c, n)
    else:
        images_all = []
        labels_all = []
        indices_class = [[] for c in range(num_classes)]
        print("BUILDING DATASET")
        for i in tqdm(range(len(dst_train))):
            sample = dst_train[i]
            images_all.append(torch.unsqueeze(sample[0], dim=0))
            labels_all.append(class_map[torch.tensor(sample[1]).item()])

        for i, lab in tqdm(enumerate(labels_all)):
            indices_class[lab].append(i)
        images_all = torch.cat(images_all, dim=0).to("cpu")
        labels_all = torch.tensor(labels_all, dtype=torch.long, device="cpu")

        for c in range(num_classes):
            print('class c = %d: %d real images'%(c, len(indices_class[c])))

        for ch in range(channel):
            print('real images channel %d, mean = %.4f, std = %.4f'%(ch, torch.mean(images_all[:, ch]), torch.std(images_all[:, ch])))

        def get_images(c, n):  # get random n images from class c
            idx_shuffle = np.random.permutation(indices_class[c])[:n]
            return images_all[idx_shuffle]


    ''' initialize the synthetic data '''
    label_syn = torch.tensor(np.array([np.ones(args.ipc, dtype=np.int64) * i for i in range(num_classes)]), dtype=torch.long, requires_grad=False, device=args.device).view(-1) # [0,0,0, 1,1,1, ..., 9,9,9]

    if args.texture:
        image_syn = torch.randn(size=(num_classes * args.ipc, channel, im_size[0]*args.canvas_size, im_size[1]*args.canvas_size), dtype=torch.float)
    else:
        image_syn = torch.randn(size=(num_classes * args.ipc, channel, im_size[0], im_size[1]), dtype=torch.float)

    syn_lr = torch.tensor(args.lr_teacher).to(args.device)

    if args.pix_init == 'real':
        print('initialize synthetic data from random real images')
        if args.texture:
            for c in range(num_classes):
                for i in range(args.canvas_size):
                    for j in range(args.canvas_size):
                        image_syn.data[c * args.ipc:(c + 1) * args.ipc, :, i * im_size[0]:(i + 1) * im_size[0],
                        j * im_size[1]:(j + 1) * im_size[1]] = torch.cat(
                            [get_images(c, 1).detach().data for s in range(args.ipc)])
        for c in range(num_classes):
            image_syn.data[c * args.ipc:(c + 1) * args.ipc] = get_images(c, args.ipc).detach().data
    else:
        print('initialize synthetic data from random noise')


    ''' training '''
    image_syn = image_syn.detach().to(args.device).requires_grad_(True)
    syn_lr = syn_lr.detach().to(args.device).requires_grad_(True)
    optimizer_img = torch.optim.SGD([image_syn], lr=args.lr_img, momentum=0.5)
    optimizer_lr = torch.optim.SGD([syn_lr], lr=args.lr_lr, momentum=0.5)
    optimizer_img.zero_grad()

    criterion = nn.CrossEntropyLoss().to(args.device)
    print('%s training begins'%get_time())

    expert_dir = os.path.join(args.buffer_path, args.dataset)
    if (is_medmnist_224(args.dataset) or args.dataset == "COVID") and not args.zca:
        expert_dir += "_NO_ZCA"
    expert_dir = os.path.join(expert_dir, args.model)
    print("Expert Dir: {}".format(expert_dir))

    if args.load_all:
        buffer = []
        n = 0
        while os.path.exists(os.path.join(expert_dir, "replay_buffer_{}.pt".format(n))):
            buffer = buffer + torch.load(os.path.join(expert_dir, "replay_buffer_{}.pt".format(n)), weights_only=False)
            n += 1
        if n == 0:
            raise AssertionError("No buffers detected at {}".format(expert_dir))

    else:
        expert_files = []
        n = 0
        while os.path.exists(os.path.join(expert_dir, "replay_buffer_{}.pt".format(n))):
            expert_files.append(os.path.join(expert_dir, "replay_buffer_{}.pt".format(n)))
            n += 1
        if n == 0:
            raise AssertionError("No buffers detected at {}".format(expert_dir))
        file_idx = 0
        expert_idx = 0
        random.shuffle(expert_files)
        if args.max_files is not None:
            expert_files = expert_files[:args.max_files]
        print("loading file {}".format(expert_files[file_idx]))
        buffer = torch.load(expert_files[file_idx], weights_only=False)
        if args.max_experts is not None:
            buffer = buffer[:args.max_experts]
        random.shuffle(buffer)

    best_acc = {m: 0 for m in model_eval_pool}

    best_std = {m: 0 for m in model_eval_pool}

    for it in range(0, args.Iteration+1):
        save_this_it = False

        # writer.add_scalar('Progress', it, it)
        wandb.log({"Progress": it}, step=it)
        ''' Evaluate synthetic data '''
        if it in eval_it_pool:
            for model_eval in model_eval_pool:
                print('-------------------------\nEvaluation\nmodel_train = %s, model_eval = %s, iteration = %d'%(args.model, model_eval, it))
                if args.dsa:
                    print('DSA augmentation strategy: \n', args.dsa_strategy)
                    print('DSA augmentation parameters: \n', args.dsa_param.__dict__)
                else:
                    print('DC augmentation parameters: \n', args.dc_aug_param)

                accs_test = []
                accs_train = []
                for it_eval in range(args.num_eval):
                    net_eval = get_network(model_eval, channel, num_classes, im_size, dist=False).to(args.device) # get a random model

                    eval_labs = label_syn
                    with torch.no_grad():
                        image_save = image_syn
                    image_syn_eval, label_syn_eval = copy.deepcopy(image_save.detach()), copy.deepcopy(eval_labs.detach()) # avoid any unaware modification

                    if str(getattr(args, "eval_optimizer", "adamw")).lower() == "sgd":
                        args.lr_net = syn_lr.item()
                    else:
                        args.lr_net = float(getattr(args, "eval_lr", 0.001))
                    _, acc_train, acc_test = evaluate_synset(it_eval, net_eval, image_syn_eval, label_syn_eval, testloader, args, texture=args.texture)
                    accs_test.append(acc_test)
                    accs_train.append(acc_train)
                accs_test = np.array(accs_test)
                accs_train = np.array(accs_train)
                acc_test_mean = np.mean(accs_test)
                acc_test_std = np.std(accs_test)
                if acc_test_mean > best_acc[model_eval]:
                    best_acc[model_eval] = acc_test_mean
                    best_std[model_eval] = acc_test_std
                    save_this_it = True
                print('Evaluate %d random %s, mean = %.4f std = %.4f\n-------------------------'%(len(accs_test), model_eval, acc_test_mean, acc_test_std))
                wandb.log({'Accuracy/{}'.format(model_eval): acc_test_mean}, step=it)
                wandb.log({'Max_Accuracy/{}'.format(model_eval): best_acc[model_eval]}, step=it)
                wandb.log({'Std/{}'.format(model_eval): acc_test_std}, step=it)
                wandb.log({'Max_Std/{}'.format(model_eval): best_std[model_eval]}, step=it)

        if it in eval_it_pool and (save_this_it or it % 1000 == 0):
            with torch.no_grad():
                image_save = image_syn.detach().cpu()

                save_dir = os.path.join(".", "logged_files", args.dataset, wandb.run.name)

                if not os.path.exists(save_dir):
                    os.makedirs(save_dir)

                torch.save(image_save, os.path.join(save_dir, "images_{}.pt".format(it)))
                torch.save(label_syn.detach().cpu(), os.path.join(save_dir, "labels_{}.pt".format(it)))
                torch.save(syn_lr.detach().cpu(), os.path.join(save_dir, "lr_{}.pt".format(it)))

                if save_this_it:
                    torch.save(image_save, os.path.join(save_dir, "images_best.pt"))
                    torch.save(label_syn.detach().cpu(), os.path.join(save_dir, "labels_best.pt"))
                    torch.save(syn_lr.detach().cpu(), os.path.join(save_dir, "lr_best.pt"))

                if not use_wandb:
                    with open(os.path.join(save_dir, "best_metrics.json"), "w", encoding="utf-8") as mf:
                        json.dump({"iter": it, "best_acc": best_acc, "best_std": best_std}, mf, indent=2)

                if use_wandb:
                    wandb.log({"Pixels": wandb.Histogram(torch.nan_to_num(image_save))}, step=it)

                    if args.ipc < 50 or args.force_save:
                        upsampled = image_save
                        if args.dataset != "ImageNet" and im_size[0] < 64:
                            upsampled = torch.repeat_interleave(upsampled, repeats=4, dim=2)
                            upsampled = torch.repeat_interleave(upsampled, repeats=4, dim=3)
                        grid = torchvision.utils.make_grid(upsampled, nrow=10, normalize=True, scale_each=True)
                        wandb.log({"Synthetic_Images": wandb.Image(torch.nan_to_num(grid.detach().cpu()))}, step=it)
                        wandb.log({'Synthetic_Pixels': wandb.Histogram(torch.nan_to_num(image_save))}, step=it)

                        for clip_val in [2.5]:
                            std_v = torch.std(image_save)
                            mean_v = torch.mean(image_save)
                            upsampled = torch.clip(image_save, min=mean_v-clip_val*std_v, max=mean_v+clip_val*std_v)
                            if args.dataset != "ImageNet" and im_size[0] < 64:
                                upsampled = torch.repeat_interleave(upsampled, repeats=4, dim=2)
                                upsampled = torch.repeat_interleave(upsampled, repeats=4, dim=3)
                            grid = torchvision.utils.make_grid(upsampled, nrow=10, normalize=True, scale_each=True)
                            wandb.log({"Clipped_Synthetic_Images/std_{}".format(clip_val): wandb.Image(torch.nan_to_num(grid.detach().cpu()))}, step=it)

                        if args.zca:
                            image_save_dev = image_save.to(args.device)
                            image_save_dev = args.zca_trans.inverse_transform(image_save_dev).cpu()

                            torch.save(image_save_dev, os.path.join(save_dir, "images_zca_{}.pt".format(it)))

                            upsampled = image_save_dev
                            if args.dataset != "ImageNet" and im_size[0] < 64:
                                upsampled = torch.repeat_interleave(upsampled, repeats=4, dim=2)
                                upsampled = torch.repeat_interleave(upsampled, repeats=4, dim=3)
                            grid = torchvision.utils.make_grid(upsampled, nrow=10, normalize=True, scale_each=True)
                            wandb.log({"Reconstructed_Images": wandb.Image(torch.nan_to_num(grid.detach().cpu()))}, step=it)
                            wandb.log({'Reconstructed_Pixels': wandb.Histogram(torch.nan_to_num(image_save_dev))}, step=it)

        wandb.log({"Synthetic_LR": syn_lr.detach().cpu()}, step=it)

        student_net = get_network(args.model, channel, num_classes, im_size, dist=False).to(args.device)  # get a random model

        student_net = ReparamModule(student_net)

        if args.distributed:
            student_net = torch.nn.DataParallel(student_net)

        student_net.train()

        num_params = sum([np.prod(p.size()) for p in (student_net.parameters())])

        if args.load_all:
            expert_trajectory = buffer[np.random.randint(0, len(buffer))]
        else:
            expert_trajectory = buffer[expert_idx]
            expert_idx += 1
            if expert_idx == len(buffer):
                expert_idx = 0
                file_idx += 1
                if file_idx == len(expert_files):
                    file_idx = 0
                    random.shuffle(expert_files)
                print("loading file {}".format(expert_files[file_idx]))
                if args.max_files != 1:
                    del buffer
                    buffer = torch.load(expert_files[file_idx], weights_only=False)
                if args.max_experts is not None:
                    buffer = buffer[:args.max_experts]
                random.shuffle(buffer)

        start_epoch = np.random.randint(args.min_start_epoch, args.max_start_epoch)
        starting_params = expert_trajectory[start_epoch]

        mid_epoch = (start_epoch + args.expert_epochs + start_epoch) // 2
        mid_params_teacher = expert_trajectory[mid_epoch]
        mid_params_teacher = torch.cat([p.data.to(args.device).reshape(-1) for p in mid_params_teacher], 0)

        target_params = expert_trajectory[start_epoch+args.expert_epochs]
        target_params = torch.cat([p.data.to(args.device).reshape(-1) for p in target_params], 0)

        student_params = [torch.cat([p.data.to(args.device).reshape(-1) for p in starting_params], 0).requires_grad_(True)]

        starting_params = torch.cat([p.data.to(args.device).reshape(-1) for p in starting_params], 0)

        teacher = torch.stack([starting_params, mid_params_teacher, target_params], dim=0)

        syn_images = image_syn

        y_hat = label_syn.to(args.device)

        param_loss_list = []
        param_dist_list = []
        indices_chunks = []

        use_grad_ckpt = bool(getattr(args, "grad_checkpoint", False))

        def _inner_step(cur_param, cur_lr, x_batch, y_batch, step_seed):
            if args.dsa and (not args.no_aug):
                cpu_state = torch.get_rng_state()
                dev_state = None
                if x_batch.device.type == "cuda":
                    dev_state = torch.cuda.get_rng_state(x_batch.device)
                elif x_batch.device.type == "npu":
                    dev_state = torch.npu.get_rng_state(x_batch.device)
                torch.manual_seed(step_seed)
                if x_batch.device.type == "cuda":
                    torch.cuda.manual_seed(step_seed)
                elif x_batch.device.type == "npu":
                    torch.npu.manual_seed(step_seed)
                x_aug = DiffAugment(x_batch, args.dsa_strategy, param=args.dsa_param)
                torch.set_rng_state(cpu_state)
                if dev_state is not None:
                    if x_batch.device.type == "cuda":
                        torch.cuda.set_rng_state(dev_state, x_batch.device)
                    elif x_batch.device.type == "npu":
                        torch.npu.set_rng_state(dev_state, x_batch.device)
            else:
                x_aug = x_batch

            if args.distributed:
                forward_params = cur_param.unsqueeze(0).expand(torch.cuda.device_count(), -1)
            else:
                forward_params = cur_param
            out = student_net(x_aug, flat_param=forward_params)
            ce_loss = criterion(out, y_batch)
            grad = torch.autograd.grad(ce_loss, cur_param, create_graph=True)[0]
            return cur_param - cur_lr * grad

        for step in range(args.syn_steps):

            if not indices_chunks:
                indices = torch.randperm(len(syn_images))
                indices_chunks = list(torch.split(indices, args.batch_syn))

            these_indices = indices_chunks.pop()

            x = syn_images[these_indices]
            this_y = y_hat[these_indices]

            if args.texture:
                x = torch.cat([torch.stack([torch.roll(im, (torch.randint(im_size[0]*args.canvas_size, (1,)), torch.randint(im_size[1]*args.canvas_size, (1,))), (1,2))[:,:im_size[0],:im_size[1]] for im in x]) for _ in range(args.canvas_samples)])
                this_y = torch.cat([this_y for _ in range(args.canvas_samples)])

            if use_grad_ckpt:
                step_seed = random.randint(0, 2**31 - 1)
                next_param = cp.checkpoint(
                    _inner_step, student_params[-1], syn_lr, x, this_y, step_seed, use_reentrant=False
                )
            else:
                if args.dsa and (not args.no_aug):
                    x = DiffAugment(x, args.dsa_strategy, param=args.dsa_param)
                if args.distributed:
                    forward_params = student_params[-1].unsqueeze(0).expand(torch.cuda.device_count(), -1)
                else:
                    forward_params = student_params[-1]
                x = student_net(x, flat_param=forward_params)
                ce_loss = criterion(x, this_y)
                grad = torch.autograd.grad(ce_loss, student_params[-1], create_graph=True)[0]
                next_param = student_params[-1] - syn_lr * grad

            student_params.append(next_param)

        student = torch.stack([starting_params, student_params[args.syn_steps // 2], student_params[-1]], dim=0)

        param_loss = torch.tensor(0.0).to(args.device)
        param_dist = torch.tensor(0.0).to(args.device)

        param_losses = torch.nn.functional.mse_loss(student_params[-1], target_params, reduction="none")
        param_dists = torch.nn.functional.mse_loss(starting_params, target_params, reduction="none")

        if it == 0:
            v = torch.zeros_like(param_losses).to(args.device)
        base_threshold = float(args.base_threshold)
        growing_factor = float(args.growing_factor)
        threshold = growing_factor ** (it // 500) * base_threshold
        v[param_losses < threshold] = 1.0
        utilization = v.sum() / len(v)
        v_eff = v if v.sum() > 0 else torch.ones_like(v)

        param_loss += (v_eff * param_losses).sum()
        param_dist += (v_eff * param_dists).sum()

        param_loss_list.append(param_loss)
        param_dist_list.append(param_dist)

        param_loss /= num_params
        param_dist /= num_params

        param_loss = param_loss / param_dist.clamp_min(1e-12)

        grand_loss = param_loss
        angle_loss = torch.tensor(0.0, device=args.device)

        if args.high_order:
            td = (teacher.unsqueeze(0) - teacher.unsqueeze(1))
            norm_td = F.normalize(td, p=2, dim=2)
            t_angle = torch.bmm(norm_td, norm_td.transpose(1, 2)).view(-1)

            sd = (student.unsqueeze(0) - student.unsqueeze(1))
            norm_sd = F.normalize(sd, p=2, dim=2)
            s_angle = torch.bmm(norm_sd, norm_sd.transpose(1, 2)).view(-1)

            angle_loss = F.smooth_l1_loss(s_angle, t_angle, reduction='mean') * args.lamb
            grand_loss += angle_loss

        optimizer_img.zero_grad()
        optimizer_lr.zero_grad()

        grand_loss.backward()

        img_grad_ok = image_syn.grad is not None and torch.isfinite(image_syn.grad).all()
        lr_grad_ok = syn_lr.grad is not None and torch.isfinite(syn_lr.grad).all()
        if img_grad_ok and lr_grad_ok:
            optimizer_img.step()
            optimizer_lr.step()
            syn_lr.data.clamp_(min=1e-5)
        else:
            print(f"{get_time()} [WARN] iter = {it:04d}: non-finite gradient detected, skipping optimizer step.")

        wandb.log({"Grand_Loss": grand_loss.detach().cpu(), "Angle_Loss": angle_loss.detach().cpu(),
                   "Start_Epoch": start_epoch, "Utilization": utilization.cpu()})

        for _ in student_params:
            del _

        if it%10 == 0:
            print('%s iter = %04d, loss = %.4f, angle_loss = %.4f, utilization = %.4f' % (get_time(), it, grand_loss.item(), angle_loss.item(), utilization.item()))

    wandb.finish()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Parameter Processing')

    parser.add_argument("--cfg", type=str, default="")
    known_args, _ = parser.parse_known_args()

    if known_args.cfg:
        cfg.merge_from_file(known_args.cfg)
    for key, value in cfg.items():
        arg_name = '--' + key
        if isinstance(value, bool):
            parser.add_argument(arg_name, type=lambda x: str(x).lower() in ('true', '1', 'yes'), default=value)
        elif isinstance(value, list):
            parser.add_argument(arg_name, nargs='+', type=int, default=value)
        elif value is None:
            parser.add_argument(arg_name, default=None)
        else:
            parser.add_argument(arg_name, type=type(value), default=value)
    args = parser.parse_args()
    main(args)


