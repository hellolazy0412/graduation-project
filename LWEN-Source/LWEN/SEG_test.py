# import argparse
# import importlib

# parser = argparse.ArgumentParser()
# parser.add_argument("--config_file", default='default_LWEN')
# parser.add_argument("--dataset", default='LISAP_test')
# parser.add_argument("--seg_results",default='path/to/py_results_with_ID_and_Weight')
# parser.add_argument("--seg_mode",default='PY') #PY,IMG,MSK
# parser.add_argument('--checkpoint', default='path/to/pth')
# parser.add_argument('--process', default='ORIGIN')
# args = parser.parse_args()
# cfg = importlib.import_module('configs.' + args.config_file)

# from network import make_network
# from train import make_recorder
# from Utils import load_network,make_data_loader
# from evaluators import make_evaluator
# from tqdm import tqdm
# import time
# import torch

# network = make_network()
# cfg.val.dataset = args.dataset

# val_loader = make_data_loader(args)
# evaluator = make_evaluator(cfg)
# recorder = make_recorder(cfg)
# epoch = load_network(network, args.checkpoint, resume=cfg.resume)
# network = network.cuda()
# network.eval()

# data_size = len(val_loader)
# total_time = 0
# for batch in tqdm(val_loader):
#     if batch is None:
#         continue

#     for k in batch:
#         batch[k] = batch[k].cuda()

#     with torch.no_grad():
#         start = time.time()
#         predict_weights = network(batch[cfg.input_mode])
#         total_time += time.time() - start
#         output = {'predict_weights': predict_weights, 'true_weights': batch['weight'], 'catids': batch['cls_id']}
#         evaluator.evaluate(output, batch)

# print(total_time / data_size, '{} FPS'.format(data_size / total_time))
# result, fig_stat = evaluator.summarize()

# recorder.record_fig('Seg_test', epoch, fig_stat)

# import argparse
# import importlib

# from network import make_network
# from train import make_recorder
# from Utils import load_network,make_data_loader
# from evaluators import make_evaluator
# from tqdm import tqdm
# import time
# import torch

# def main():
#     parser = argparse.ArgumentParser()
#     parser.add_argument("--config_file", default='default_LWEN')
#     parser.add_argument("--dataset", default='LISAP_test')
#     parser.add_argument("--seg_results",default='path/to/py_results_with_ID_and_Weight')
#     parser.add_argument("--seg_mode",default='PY') #PY,IMG,MSK
#     parser.add_argument('--checkpoint', default='path/to/pth')
#     parser.add_argument('--process', default='ORIGIN')
#     args = parser.parse_args()
#     cfg = importlib.import_module('configs.' + args.config_file)

#     network = make_network()
#     cfg.val.dataset = args.dataset

#     val_loader = make_data_loader(args)
#     evaluator = make_evaluator(cfg)
#     recorder = make_recorder(cfg)
#     epoch = load_network(network, args.checkpoint, resume=cfg.resume)
#     network = network.cuda()
#     network.eval()

#     data_size = len(val_loader)
#     total_time = 0
#     for batch in tqdm(val_loader):
#         if batch is None:
#             continue

#         for k in batch:
#             batch[k] = batch[k].cuda()

#         with torch.no_grad():
#             start = time.time()
#             predict_weights = network(batch[cfg.input_mode])
#             total_time += time.time() - start
#             output = {'predict_weights': predict_weights, 'true_weights': batch['weight'], 'catids': batch['cls_id']}
#             evaluator.evaluate(output, batch)

#     print(total_time / data_size, '{} FPS'.format(data_size / total_time))
#     result, fig_stat = evaluator.summarize()

#     recorder.record_fig('Seg_test', epoch, fig_stat)

# if __name__ == '__main__':
#     multiprocessing.freeze_support()   # Windows 必须
#     main()


import argparse
import importlib
import time
import torch
import multiprocessing
from tqdm import tqdm

from network import make_network
from train import make_recorder
from Utils import load_network, make_data_loader
from evaluators import make_evaluator


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config_file", default='default_LWEN')
    parser.add_argument("--dataset", default='LISAP_test')
    parser.add_argument("--seg_results", required=True)
    parser.add_argument("--seg_mode", default='PY')  # PY, IMG, MSK
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--process', default='ORIGIN')
    args = parser.parse_args()

    # 加载配置
    cfg = importlib.import_module('configs.' + args.config_file)

    # 设置参数到 cfg
    cfg.val.dataset = args.dataset
    cfg.val.seg_results = args.seg_results
    cfg.val.seg_mode = args.seg_mode
    cfg.val.process = args.process

    # 构建网络
    network = make_network()


    # 构建数据加载器
    val_loader = make_data_loader(args)

    evaluator = make_evaluator(cfg)
    recorder = make_recorder(cfg)

    # 加载模型
    epoch = load_network(network, args.checkpoint, resume=cfg.resume)

    # 自动选择设备
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    network = network.to(device)
    network.eval()

    data_size = len(val_loader)
    total_time = 0

    for batch in tqdm(val_loader):
        if batch is None:
            continue

        for k in batch:
            batch[k] = batch[k].to(device)

        with torch.no_grad():
            start = time.time()
            predict_weights = network(batch[cfg.input_mode])
            total_time += time.time() - start

            output = {
                'predict_weights': predict_weights,
                'true_weights': batch['weight'],
                'catids': batch['cls_id']
            }
            evaluator.evaluate(output, batch)

    print(total_time / data_size, '{} FPS'.format(data_size / total_time))

    result, fig_stat = evaluator.summarize()
    recorder.record_fig('Seg_test', epoch, fig_stat)


if __name__ == '__main__':
    multiprocessing.freeze_support()   # Windows 必须
    main()