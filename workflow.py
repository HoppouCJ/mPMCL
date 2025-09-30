import os, sys, time, json
import numpy as np
import time
import utils
from utils import recorder
from data_provider.data_provider import HSIDataLoader 
from trainer import get_trainer, BaseTrainer, CrossTransformerTrainer
import evaluation
import spectral as spy
import matplotlib.pyplot as plt
import random
import torch
# from torchsummary import summary
# from torchstat import stat
# from ptflops import get_model_complexity_info

DEFAULT_RES_SAVE_PATH_PREFIX = "./res/"
def set_seed(seed):
    # 设置Python的随机种子
    random.seed(seed)
    
    # 设置NumPy的随机种子
    np.random.seed(seed)
    
    # 设置PyTorch的随机种子
    torch.manual_seed(seed)  # CPU
    torch.cuda.manual_seed(seed)  # 单GPU
    # torch.cuda.manual_seed_all(seed)  # 多GPU
    
    # 设置cudnn的相关配置
    torch.backends.cudnn.deterministic = True  # 强制确定性操作
    torch.backends.cudnn.benchmark = False  
def train_by_param(param):
    # #0. recorder reset防止污染数据
    set_seed(4)
    # seed = 4
    # torch.manual_seed(seed)
    # torch.cuda.manual_seed(seed)
    # torch.cuda.manual_seed_all(seed)
    # random.seed(seed)
    # np.random.seed(seed)
    # os.environ['PYTHONHASHSEED'] = str(seed)
    # torch.backends.cudnn.deterministic = True  # 强制确定性操作
    # torch.backends.cudnn.benchmark = False
    recorder.reset()
    # 1. 数据生成
    dataloader = HSIDataLoader(param)
    train_loader,unlabel_loader, test_loader, all_loader = dataloader.generate_torch_dataset()   

    # 2. 训练和测试
    trainer = get_trainer(param)
    trainer.train(train_loader, unlabel_loader,test_loader)
    #3. record all information
    recorder.record_param(param)
    # recorder.record_eval(eval_res)
    # recorder.record_pred(pred_matrix)

    return recorder

def train_convention_by_param(param):
    #0. recorder reset防止污染数据
    recorder.reset()
    # 1. 数据生成
    
    dataloader = HSIDataLoader(param)
    trainX, trainY, testX, testY, allX = dataloader.generate_torch_dataset() 

    # 2. 训练和测试
    trainer = get_trainer(param)
    trainer.train(trainX, trainY)
    eval_res = trainer.final_eval(testX, testY)
    pred_all = trainer.test(allX)
    pred_matrix = dataloader.reconstruct_pred(pred_all)

    #3. record all information
    recorder.record_param(param)
    recorder.record_eval(eval_res)
    recorder.record_pred(pred_matrix)

    return recorder 




include_path = [
    'aug_contra_mask.json'
    # 'muufl_contra_mask.json'
    # 'houston_contra_mask.json'
    # 'indian_contra_mask.json'
    # ,
    # 'pavia_contra_mask.json'
    # 'salinas_contra_mask.json'
    # 'HongHu_contra_mask.json'
    # 'pavia_SSRN.json',
    # 'indian_SSRN.json',
    # 'salinas_SSRN.json'
    # 'houston_SSRN.json'

]

def check_convention(name):
    for a in ['knn', 'random_forest', 'svm']:
        if a in name:
            return True
    return False

def run_all():
    
    save_path_prefix = './res/GGCL/'
    if not os.path.exists(save_path_prefix):
        os.makedirs(save_path_prefix)
    for name in include_path:
        convention = check_convention(name)
        path_param = './params/%s' % name
        with open(path_param, 'r') as fin:
            param = json.loads(fin.read())
        print('start to train %s...' % name)
        list = [10]
        for i in list:
            param['data']['perclass'] = i
    # for n in range(4,6):
    #     for m in range(4,7,2):
        for _ in range(1): #总体跑5次
            if convention:
                train_convention_by_param(param)
            else:
                
                train_by_param(param)
            print('model eval done of %s...' % param['data']['data_sign'])
        # 保存路径，首先添加compared模型的名称
            path=save_path_prefix+param['net']['trainer']+'/'
            if not os.path.exists(path):
                os.mkdir(path)
        # 添加dataset
            path=path+param['data']['data_sign']+'/'
            if not os.path.exists(path):
                os.mkdir(path)
        # 添加perclass
            path = path + str('no seed') + '/'
            if not os.path.exists(path):
                os.mkdir(path)

            path=path+str(param['data']['perclass']) +'/'
            if not os.path.exists(path):
                os.mkdir(path)
            path = path + str('new test') + '/'
            if not os.path.exists(path):
                os.mkdir(path)
            path = path + str('1') + '/'
            if not os.path.exists(path):
                os.mkdir(path)
        #添加sample
            # path=path+str(param['data']['ratio'])+'/'
            # if not os.path.exists(path):
            #     os.mkdir(path)
            recorder.to_file(path)


if __name__ == "__main__":
    run_all()
    