import numpy as np
import scipy.io as sio
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, accuracy_score, classification_report, cohen_kappa_score
import torch
import torch.nn as nn
import random
import torch.optim as optim
from operator import truediv
import torch.nn.functional as F
from skimage.metrics import structural_similarity as compare_ssim
import time
import matplotlib.pyplot as plt
import spectral as spy
import cv2
import math
import os, sys
from simple_tokenizer import SimpleTokenizer as _Tokenizer
from typing import Union, List
from packaging import version

""" 读取数据重新划分"""

_tokenizer = _Tokenizer()
def tokenize(texts: Union[str, List[str]], context_length: int = 77, truncate: bool = False) -> Union[torch.IntTensor, torch.LongTensor]:
    """
    Returns the tokenized representation of given input string(s)

    Parameters
    ----------
    texts : Union[str, List[str]]
        An input string or a list of input strings to tokenize

    context_length : int
        The context length to use; all CLIP models use 77 as the context length

    truncate: bool
        Whether to truncate the text in case its encoding is longer than the context length

    Returns
    -------
    A two-dimensional tensor containing the resulting tokens, shape = [number of input strings, context_length].
    We return LongTensor when torch version is <1.8.0, since older index_select requires indices to be long.
    """
    if isinstance(texts, str):
        texts = [texts]

    sot_token = _tokenizer.encoder["<|startoftext|>"]
    eot_token = _tokenizer.encoder["<|endoftext|>"]
    all_tokens = [[sot_token] + _tokenizer.encode(text) + [eot_token] for text in texts]
    if version.parse(torch.__version__) < version.parse("1.8.0"):
        result = torch.zeros(len(all_tokens), context_length, dtype=torch.long)
    else:
        result = torch.zeros(len(all_tokens), context_length, dtype=torch.int)

    for i, tokens in enumerate(all_tokens):
        if len(tokens) > context_length:
            if truncate:
                tokens = tokens[:context_length]
                tokens[-1] = eot_token
            else:
                raise RuntimeError(f"Input {texts[i]} is too long for context length {context_length}")
        result[i, :len(tokens)] = torch.tensor(tokens)

    return result




class DataSetIter(torch.utils.data.Dataset):
    def __init__(self, _base_img1, _base_img2, _base_labels, _index2pos, _margin, _patch_size, _append_dim) -> None:
        self.base_img1 = _base_img1 #全量数据包括margin (145+2margin * 145+2margin * spe)
        self.base_img2 = _base_img2
        self.base_labels = _base_labels #全量数据无margin (145 * 145)
        self.index2pos = _index2pos #训练数据 index -> (x, y) 对应margin后base_img的中心点坐标
        self.size = len(_index2pos)
        self.margin = _margin
        self.patch_size = _patch_size
        self.append_dim = _append_dim
        # self.text_token = text_token
    
    def __getitem__(self, index):
        start_x, start_y = self.index2pos[index]
        patch_HSI = self.base_img1[start_x:start_x+2*self.margin+1 , start_y:start_y+2*self.margin+1,:]
        patch_LiDAR = self.base_img2[start_x:start_x+2*self.margin+1 , start_y:start_y+2*self.margin+1]
        # sim = self.compute_block_similarity(patch, 8)
        # patch2 = sim[-1][0]
        # if self.append_dim:
        #     patch = np.expand_dims(patch, 0) # [channel=1, h, w, spe]
        #     patch = patch.transpose((0,3,1,2)) # [c, spe, h, w]
        # else:
        # if index%2 != 0:
        #     sim = self.compute_block_similarity(patch, 10)
        #     patch = sim[-1][0]
        patch_HSI = patch_HSI.transpose((2, 0, 1))
        patch_LiDAR = patch_LiDAR.transpose((2, 0, 1))
        # print("yaokande",patch_HSI.shape())
        # print("yaokande",patch_LiDAR.shape())
            # patch2 = patch2.transpose((2, 0, 1)) #[spe, h, w]
        # if self.TE[start_x,start_y] == 0:
        #     label = self.base_labels[start_x, start_y] - 1
            
        # else:
        label = self.base_labels[start_x, start_y] - 1
        # text = self.text_token[label+1]
        # if index%2 !=0:
        #     patch = patch2

        # print(index, patch.shape, start_x, start_y, label)
        return torch.FloatTensor(patch_HSI), torch.FloatTensor(patch_LiDAR), torch.LongTensor(label.reshape(-1))[0]  #将patch和标签组成元组返回，patch格式为FloatTensor，形状为(1，c,h,w),标签数据格式为LongTensor
    

    def __len__(self):
        return self.size
    
class DataSetIter_test(torch.utils.data.Dataset):
    def __init__(self, _base_img1,_base_img2, _base_labels, _index2pos, _margin, _patch_size, _append_dim) -> None:
        self.base_img1 = _base_img1 #全量数据包括margin (145+2margin * 145+2margin * spe)
        self.base_img2 = _base_img2
        self.base_labels = _base_labels #全量数据无margin (145 * 145)
        self.index2pos = _index2pos #训练数据 index -> (x, y) 对应margin后base_img的中心点坐标
        self.size = len(_index2pos)
        self.margin = _margin
        self.patch_size = _patch_size
        self.append_dim = _append_dim

    
    def __getitem__(self, index):
        start_x, start_y = self.index2pos[index]
        patch_HSI = self.base_img1[start_x:start_x+2*self.margin+1 , start_y:start_y+2*self.margin+1,:]
        patch_LiDAR = self.base_img2[start_x:start_x+2*self.margin+1 , start_y:start_y+2*self.margin+1]
        # sim = self.compute_block_similarity(patch, 8)
        # patch2 = sim[-1][0]
        # if self.append_dim:
        #     patch = np.expand_dims(patch, 0) # [channel=1, h, w, spe]
        #     patch = patch.transpose((0,3,1,2)) # [c, spe, h, w]
        # else:
        # if index%2 != 0:
        #     sim = self.compute_block_similarity(patch, 10)
        #     patch = sim[-1][0]
        patch_HSI = patch_HSI.transpose((2, 0, 1))
        patch_LiDAR = patch_LiDAR.transpose((2, 0, 1))
      
            # patch2 = patch2.transpose((2, 0, 1)) #[spe, h, w]
        # if self.TE[start_x,start_y] == 0:
        #     label = self.base_labels[start_x, start_y] - 1
            
        # else:
        label = self.base_labels[start_x, start_y] - 1

        # if index%2 !=0:
        #     patch = patch2

        # print(index, patch.shape, start_x, start_y, label)
        return torch.FloatTensor(patch_HSI),torch.FloatTensor(patch_LiDAR)  ,torch.LongTensor(label.reshape(-1))[0]  #将patch和标签组成元组返回，patch格式为FloatTensor，形状为(1，c,h,w),标签数据格式为LongTensor
    

    def __len__(self):
        return self.size


class HSIDataLoader(object):
    def __init__(self, param) -> None: #n为大patch为margin的n倍， m为取几个负样本
        # self.n = n
        # self.m = m
        self.data_param = param['data']
        self.data_path_prefix = "../data/data"
        self.data = None #原始读入X数据 shape=(h,w,c)
        self.labels = None #原始读入Y数据 shape=(h,w,1)
        self.TR = None #标记训练数据
        self.TE = None #标记测试数据

        # 参数设置
        self.if_numpy = self.data_param.get('if_numpy', False)
        self.data_sign = self.data_param.get('data_sign', 'Augsburg')
        if self.data_sign == 'Houston2013':
            self.text = ["Alfalfa",
                        "Corn notill",
                        "Corn mintill", 
                        "Corn", 
                        "Grass pasture", 
                        "Grass trees", 
                        "Grass pasture mowed", 
                        "Hay windrowed", 
                        "Oats", 
                        "Soybean notill", 
                        "Soybean mintill", 
                        "Soybean clean", 
                        "Wheat", 
                        "Woods", 
                        "Buildings Grass Trees Drives", 
                        "Stone Steel Towers"]
        self.patch_size = self.data_param.get('patch_size', 13) # n * n
        self.remove_zeros = self.data_param.get('remove_zeros', True)
        self.test_ratio = self.data_param.get('test_ratio', 0.9)
        self.batch_size = self.data_param.get('batch_size', 128)
        self.none_zero_num = self.data_param.get('none_zero_num', 0)
        self.spectracl_size = self.data_param.get("spectral_size", 0)
        self.append_dim = self.data_param.get("append_dim", False)
        self.use_norm = self.data_param.get("use_norm", True)
        self.perclass=self.data_param.get("perclass", 10)
        self.sample=self.data_param.get("sample", 1)
        self.weight=self.data_param.get("weight",'spe')


        self.diffusion_sign = self.data_param.get('diffusion_sign', False)
        self.diffusion_data_sign_path_prefix = self.data_param.get("diffusion_data_sign_path_prefix", '')
        self.diffusion_data_sign = self.data_param.get("diffusion_data_sign", "unet3d_27000.pkl")

    def load_raw_data(self):
        # self.run()
        data, labels = None, None
        assert self.data_sign in ['Indian', 'Pavia', 'Houston2013','Salinas', 'HongHu', 'Augsburg','Muufl']

        # data_path = '%s/%s/%s_%d_split%d.mat' % (self.data_path_prefix, self.data_sign, self.data_sign,self.perclass,self.sample)
        data_path = '%s/%s/%s_%d_split.mat' % (self.data_path_prefix, self.data_sign, self.data_sign,self.perclass)
        all_data = sio.loadmat(data_path)
        data = all_data['HSI']
        data_LiDAR = all_data['LiDAR']
        TR = all_data['TR'] # train label
        TE = all_data['TE'] # test label
        labels = TR + TE
        return data, labels, TR, TE, data_LiDAR

    def load_data(self):
        ori_data, labels, TR, TE, data_LiDAR = self.load_raw_data()
        if self.diffusion_sign:
            diffusion_data, diffusion_labels = self.load_data_from_diffusion(ori_data, labels)
            return diffusion_data, diffusion_labels, TR, TE
        else:
            return ori_data, labels, TR, TE, data_LiDAR

    def _padding(self, X, margin=6):
        # pading with zeros
        if len(X.shape) != 3:
            X = np.expand_dims(X, axis=-1)
        w,h,c = X.shape
        new_x, new_h, new_c = w+margin*2, h+margin*2, c
        returnX = np.zeros((new_x, new_h, new_c))
        start_x, start_y = margin, margin
        returnX[start_x:start_x+w, start_y:start_y+h,:] = X
        # elif len(X.shape) == 2:
        #     w,h = X.shape
        #     new_x, new_h = w+margin*2, h+margin*2
        #     returnX = np.zeros((new_x, new_h))
        #     start_x, start_y = margin, margin
        #     returnX[start_x:start_x+w, start_y:start_y+h] = X
        return returnX
    
    def get_valid_num(self, y):
        tempy = y.reshape(-1)
        validy = tempy[tempy > 0]
        print('valid y shape is ', validy.shape)
        return validy.shape[0]

    def get_train_test_num(self, TR, TE):
        train_num, test_num = TR[TR>0].reshape(-1).size, TE[TE>0].reshape(-1).size
        print("train_num=%s, test_num=%s" % (train_num, test_num))
        return train_num, test_num

        
    def get_train_test_patches(self, X1, X2, y, TR, TE):
        
        h, w, c = X1.shape
        print(c)
        i=0
        # 给 X 做 padding
        windowSize = self.patch_size
        margin = int((windowSize - 1) / 2)
        zeroPaddedX1 = self._padding(X1, margin=margin)
        zeroPaddedX2 = self._padding(X2, margin=margin)
        # 确定train和test的数据量
        train_num, test_num = self.get_train_test_num(TR, TE)
        trainX_index2pos = {}
        testX_index2pos = {}
        all_index2pos = {}

        patchIndex = 0
        trainIndex = 0
        testIndex = 0
        for r in range(margin, zeroPaddedX1.shape[0] - margin):
            for c in range(margin, zeroPaddedX1.shape[1] - margin):
                start_x, start_y = r-margin, c-margin
                tempy = y[start_x, start_y]
                temp_tr = TR[start_x, start_y] 
                temp_te = TE[start_x, start_y]
                if temp_tr > 0 and temp_te > 0:
                    print("here", temp_tr, temp_te, r, c)
                    raise Exception("data error, find sample in trainset as well as testset.")

                if temp_tr > 0: #train data
                    trainX_index2pos[trainIndex] = [start_x, start_y]
                    trainIndex += 1 #循环m次
                elif temp_te > 0:
                    testX_index2pos[testIndex] = [start_x, start_y]
                    testIndex += 1

                all_index2pos[patchIndex] =[start_x, start_y]
                patchIndex = patchIndex + 1
        # trainX_index2pos = np.load('train_zidian.npy', allow_pickle=True).item()
        # testX_index2pos = np.load('test_zidian.npy', allow_pickle=True).item()
        # print(len(testX_index2pos))
        return zeroPaddedX1, zeroPaddedX2, y, trainX_index2pos, testX_index2pos, all_index2pos, margin, self.patch_size,train_num #返回扩展后的图像，目标标签，训练集、测试集、所有块像素块位置信息，填充大小和patch大小


    def applyPCA(self,   X, numComponents=30):
        newX = np.reshape(X, (-1, X.shape[2]))
        pca = PCA(n_components=numComponents, whiten=True)
        newX = pca.fit_transform(newX)
        newX = np.reshape(newX, (X.shape[0], X.shape[1], numComponents))
        return newX

    def data_preprocessing(self, data, data_LiDAR):
        '''
        1. normalization
        2. pca
        3. spectral filter
        data: [h, w, spectral]
        '''
        if self.use_norm:
            norm_data = np.zeros(data.shape)
            norm_data_LiDAR = np.zeros(data.shape)
            for i in range(data.shape[2]):
                input_max = np.max(data[:,:,i])
                input_min = np.min(data[:,:,i])
                norm_data[:,:,i] = (data[:,:,i]-input_min)/(input_max-input_min)
            input_LiDAR_max = np.max(data_LiDAR)
            input_LiDAR_min = np.min(data_LiDAR)
            norm_data_LiDAR = (data_LiDAR-input_LiDAR_min)/(input_LiDAR_max-input_LiDAR_min)
        else:
            norm_data = data 
        pca_num = self.data_param.get('pca', 0)
        if pca_num > 0:
            
            pca_data = self.applyPCA(norm_data, int(self.data_param['pca']))
            norm_data = pca_data
        # if self.spectracl_size > 0: # 按照给定的spectral size截取数据
        #     norm_data = norm_data[:,:,:self.spectracl_size]
        return norm_data, norm_data_LiDAR   



    def generate_numpy_dataset(self):
        #1. 根据data_sign load data
        self.data, self.labels, self.TR, self.TE, self.data_LiDAR = self.load_data()
        print('[load data done.] load data shape data=%s, label=%s' % (str(self.data.shape), str(self.labels.shape)))

        #2. 数据预处理 主要是norm化
        norm_data, norm_data_LiDAR = self.data_preprocessing(self.data,self.data_LiDAR) 
        
        print('[data preprocessing done.] data shape data=%s, label=%s' % (str(norm_data.shape), str(self.labels.shape))) 

        # 3. reshape & filter
        h, w, c = norm_data.shape
        norm_data = norm_data.reshape((h*w,c))
        norm_label = self.labels.reshape((h*w))
        TR_reshape = self.TR.reshape((h*w))
        TE_reshape = self.TE.reshape((h*w))
        TrainX = norm_data[TR_reshape>0]
        TrainY = norm_label[TR_reshape>0]
        TestX = norm_data[TE_reshape>0]
        TestY = norm_label[TE_reshape>0]
        
        print('------[data] split data to train, test------')
        print("X_train shape : %s" % str(TrainX.shape))
        print("Y_train shape : %s" % str(TrainY.shape))
        print("X_test shape : %s" % str(TestX.shape))
        print("Y_test shape : %s" % str(TestY.shape))

        return TrainX, TrainY, TestX, TestY, norm_data, norm_data_LiDAR

    def reconstruct_pred(self, y_pred):
        '''
        根据原始label信息 对一维预测结果重建图像
        y_pred: [h*w]
        return: pred: [h, w]
        '''
        h, w = self.labels.shape
        return y_pred.reshape((h,w))
    
    # def shuffle_position(self, train_index2pos, batch_size):
        
    #     keys = list(train_index2pos.keys())
    #     groups = [keys[i:i+4] for i in range(0, len(train_index2pos), 4)]
    #     random.shuffle(groups)
    #     shuffl_keys = [key for group in groups for key in group]
    #     groups_2 = [shuffl_keys[i:i+batch_size] for i in range(0, len(train_index2pos), batch_size)]
    #     shuffled_groups = [random.sample(group, len(group)) for group in groups_2]
    #     shuffled_keys = [key for group in shuffled_groups for key in group]
    #     shuffled_dict = {key: train_index2pos[key] for key in shuffled_keys}
    #     return shuffled_dict
    def tokenize(self,texts: Union[str, List[str]], context_length: int = 77, truncate: bool = False) -> Union[torch.IntTensor, torch.LongTensor]:
        """
        Returns the tokenized representation of given input string(s)

        Parameters
        ----------
        texts : Union[str, List[str]]
            An input string or a list of input strings to tokenize

        context_length : int
            The context length to use; all CLIP models use 77 as the context length

        truncate: bool
            Whether to truncate the text in case its encoding is longer than the context length

        Returns
        -------
        A two-dimensional tensor containing the resulting tokens, shape = [number of input strings, context_length].
        We return LongTensor when torch version is <1.8.0, since older index_select requires indices to be long.
        """
        if isinstance(texts, str):
            texts = [texts]

        sot_token = _tokenizer.encoder["<|startoftext|>"]
        eot_token = _tokenizer.encoder["<|endoftext|>"]
        all_tokens = [[sot_token] + _tokenizer.encode(text) + [eot_token] for text in texts]
        if version.parse(torch.__version__) < version.parse("1.8.0"):
            result = torch.zeros(len(all_tokens), context_length, dtype=torch.long)
        else:
            result = torch.zeros(len(all_tokens), context_length, dtype=torch.int)

        for i, tokens in enumerate(all_tokens):
            if len(tokens) > context_length:
                if truncate:
                    tokens = tokens[:context_length]
                    tokens[-1] = eot_token
                else:
                    raise RuntimeError(f"Input {texts[i]} is too long for context length {context_length}")
            result[i, :len(tokens)] = torch.tensor(tokens)

        return result


    def generate_torch_dataset(self):
        # 0. 判断是否使用numpy数据集
        if self.if_numpy:
            return self.generate_numpy_dataset()

        #1. 根据data_sign load data
        self.data, self.labels, self.TR, self.TE, self.data_LiDAR = self.load_data()
        print('[load data done.] load data shape data=%s, label=%s' % (str(self.data.shape), str(self.labels.shape)))
        #2. 数据预处理 主要是norm化
        norm_data, norm_data_LiDAR = self.data_preprocessing(self.data, self.data_LiDAR)
        print(norm_data.shape)
        
        print('[data preprocessing done.] data shape data=%s, label=%s' % (str(norm_data.shape), str(self.labels.shape)))

        #3. 获取patch 并形成batch型数据
        base_img1, base_img2,labels, train_index2pos, test_index2pos, all_index2pos, margin, patch_size, train_num \
              = self.get_train_test_patches(norm_data, norm_data_LiDAR, self.labels, self.TR, self.TE)
        # print(base_img1.shape)
        
        #4. 获取token
        # text_token = self.tokenize(self.text, context_length=77, truncate=True)
        
        # sim_train = self.compute_hn(base_img, labels,train_index2pos, margin, patch_size, train_num, self.TR)
        # train_index2pos = self.hn(train_index2pos, sim_train, train_num)
      

        print('------[data] split data to train, test------')
        print("train len: %s" % len(train_index2pos ))
        print("test len : %s" % len(test_index2pos ))
        print("all len: %s" % len(all_index2pos ))
        # unlabel_lenth = int(len(test_index2pos)*0.8)
        # test_index2pos2 = test_index2pos
        # random.shuffle(test_index2pos2)
        # unlabel_index2pos = test_index2pos2[:unlabel_lenth]
        # print(unlabel_index2pos)
        multi=self.data_param.get('unlabelled_multiple',1)
        # print(train_index2pos)
        trainset = DataSetIter(base_img1,base_img2, labels, train_index2pos, margin, patch_size, self.append_dim) 
        unlabelset=DataSetIter_test(base_img1, base_img2,labels,test_index2pos,margin, patch_size, self.append_dim)
        testset = DataSetIter_test(base_img1, base_img2 ,labels, test_index2pos , margin, patch_size, self.append_dim) 
        allset = DataSetIter_test(base_img1, base_img2,labels, all_index2pos, margin, patch_size, self.append_dim) 
        # new_trainset = self.hn(trainset)
        train_loader = torch.utils.data.DataLoader(dataset=trainset,
                                                batch_size=self.batch_size,
                                                shuffle=True,
                                                drop_last=False
                                                )
        unlabel_loader=torch.utils.data.DataLoader(dataset=unlabelset,
                                                batch_size=int(self.batch_size*multi),
                                                shuffle=True,
                                                num_workers=0,
                                                drop_last=False)
        test_loader = torch.utils.data.DataLoader(dataset=testset,
                                                batch_size=self.batch_size,
                                                shuffle=False,
                                                num_workers=0,
                                                drop_last=False
                                                )
        all_loader = torch.utils.data.DataLoader(dataset=allset,
                                                batch_size=self.batch_size,
                                                shuffle=False,
                                                num_workers=0,
                                                drop_last=False
                                                )
        # dataloader = self.test(train_loader,sim_all)
        # train_loader1 = self.hn(train_loader, sim_train)
        # print("train替换完成")

        # unlabel_loader = self.hn(unlabel_loader,sim_all)
        # print("unlabel替换完成")
        # train_loader = self.hn(train_loader)
        return train_loader, unlabel_loader,test_loader, all_loader
        # return trainset,unlabelset,testset,allset

       


if __name__ == "__main__":
    dataloader = HSIDataLoader({"data":{}})
    train_loader, unlabel_loader, test_loader, all_loader = dataloader.generate_torch_dataset()
    def read(data):
        if len(data.shape) == 3:
            data0 = data.numpy()
            data0 = np.transpose(data0,(1,2,0))
            view = spy.imshow(data0)
        if len(data.shape) == 2:
            data0 = data.numpy()
            data0 = np.transpose(data0,(1,0))
            view = spy.imshow(data0)
    # def shift(data):
    #     b, s, h, w = data.shape
    #     delta = torch.FloatTensor(1, 1, 1).uniform_(-0.1, 0.1)
    #     # expanded_delta = delta_list.expand_as(data)
    #     shifted_data = [image - torch.randn_like(image) * 0.1 for image in data]
    #     return shifted_data
    
    data1,data2, target = next(iter(train_loader))
    # print(len(data2))

    print(data1[0].shape)
    print(data2[0].shape)
    
    
    # shifted_data = shift(data)
    # data0 = shifted_data[0]
    # read(data0)
    # plt.pause(60)

    
    # data, target = next(iter(train_loader))
    # print(target)
    # print("打乱前",train_index2pos)
    # groups = [train_index2pos[i:i+128] for i in range(0,len(train_index2pos),128)]
    # for group in groups:
    #     random.shuffle(group)
    # print("打乱后",train_index2pos)




    
   
