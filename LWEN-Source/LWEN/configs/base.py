# commen


gpus = [0, 1, 2, 3]
ct_score = 0.05
resume = True
save_ep = 1
eval_ep = 1
skip_eval = False
demo_path = ''
parallel = True
input_mode = 'norm_poly'
input_w = 768
input_h = 576


class train(object):
    # dataset = 'LISAP_train' #TODO: 切换数据集
    dataset = 'cow_train' #TODO: 切换数据集
    batch_size = 80
    epoch = 300
    gamma = 0.5
    lr = 0.0001
    milestones = [80, 120, 150, 170]
    # num_workers = 64
    num_workers = 4
    optim = 'adam'
    scheduler = ''
    warmup = True
    warm_iter = 5
    warm_factor = 0.3
    weight_decay = 0.0005


class val(object):
    # dataset = 'LISAP_val'
    dataset = 'cow_val'
    batch_size = 1
    epoch = -1


class test(object):
    # dataset = 'LISAP_test'
    dataset = 'cow_test'
    batch_size = 1
    epoch = -1
