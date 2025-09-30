import numpy as np
import scipy.io as sio
from sklearn.decomposition import PCA
import torch
import torch.nn as nn
import torch.optim as optim
from models import cross_transformer
# from models import conv1d
# from models import conv2d
# from models import conv3d
# from models import SSRN
import utils
from utils import recorder
from evaluation import HSIEvaluation
from augment import do_augment
import itertools
from func import get_fun, get_fun_label

from sklearn import svm
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
import platform
import time
import torchvision.models as models
from ptflops import get_model_complexity_info
# from torchsummary import summary
# model_names = sorted(name for name in models.__dict__
#     if name.islower() and not name.startswith("__")
#     and callable(models.__dict__[name]))

class SKlearnTrainer(object):
    def __init__(self, params) -> None:
        self.params = params
        self.net_params = params['net']
        self.train_params = params['train']
        self.evalator = HSIEvaluation(param=params)


        self.model = None
        self.real_init()

    def real_init(self):
        pass
        

    def train(self, trainX, trainY):
        self.model.fit(trainX, trainY)
        print(self.model, "trian done.") 


    def final_eval(self, testX, testY):
        predictY = self.model.predict(testX)
        temp_res = self.evalator.eval(testY, predictY)
        print(temp_res['oa'], temp_res['aa'], temp_res['kappa'])
        return temp_res

    def test(self, testX):
        return self.model.predict(testX)

            
class SVMTrainer(SKlearnTrainer):
    def __init__(self, params) -> None:
        super(SVMTrainer, self).__init__(params)

    def real_init(self):
        kernel = self.net_params.get('kernel', 'rbf')
        gamma = self.net_params.get('gamma', 'scale')
        c = self.net_params.get('c', 1)
        self.model = svm.SVC(C=c, kernel=kernel, gamma=gamma)

class RandomForestTrainer(SKlearnTrainer):
    def __init__(self, params) -> None:
        super().__init__(params)

    def real_init(self):
        n_estimators = self.net_params.get('n_estimators', 200)
        self.model = RandomForestClassifier(n_estimators = n_estimators, max_features="auto", criterion="entropy")

class KNNTrainer(SKlearnTrainer):
    def __init__(self, params) -> None:
        super().__init__(params)

    def real_init(self):
        n = self.net_params.get('n', 10)
        self.model = KNeighborsClassifier(n_neighbors=n)

class ContraBaseTrainer(object):
    def __init__(self, params) -> None:
        self.params = params
        self.net_params = params['net']
        self.train_params = params['train']
        self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        self.evalator = HSIEvaluation(param=params)
        self.aug=params.get("aug",None)
        self.use_unlabel=params['train'].get('use_unlabel',False)
        self.guided_type = self.train_params.get('guided type', 'logits_argmax')
        self.weight_func = get_fun(self.train_params.get('weight_func', 'multi_linear'))
        self.unlabel_func = get_fun_label(self.train_params.get('unlabel_func', 'label_multi_linear'))

        self.net = None
        self.criterion = None
        self.optimizer = None
        self.clip = 15
        self.unlabel_loader=None
        self.real_init()

        self.cur_epoch = 0

    def real_init(self):
        pass

    def get_loss(self, outputs, target):
        return self.criterion(outputs, target)
    
    def get_next_unlabel(self, cur_epoch=-1):
        i,(data,target)=next(self.unlabel_loader)
        unlabeled=torch.ones_like(target)*-1
        unlabel_num = int(self.unlabel_func(cur_epoch) * data.size(0))
        data, unlabeled = data[:unlabel_num], unlabeled[:unlabel_num]
        return data, unlabeled

       
    def train(self, train_loader, unlabel_loader=None,test_loader=None):
        max_oa=0.
        max_eval={}
        max_model_dict={}
        self.unlabel_loader = enumerate(itertools.cycle(unlabel_loader))
        epochs = self.params['train'].get('epochs', 100)
        total_loss = 0
        epoch_avg_loss = utils.AvgrageMeter()

        for epoch in range(epochs):
            self.cur_epoch = epoch
            self.net.train()
            epoch_avg_loss.reset()
            for i, (data, target) in enumerate(train_loader):
                data,target = data.to(self.device), target.to(self.device)
                label_batch=data.size(0)
                if self.use_unlabel:
                    unlabel_data,unlabel_target=self.get_next_unlabel(self.cur_epoch)
                    data=torch.cat([data,unlabel_data],dim=0)
                    target=torch.cat([target,unlabel_target],dim=0)
                # if self.aug:
                #     left_data, right_data = do_augment(self.aug,data)
                #     left_data, right_data = [d.to(self.device) for d in [left_data, right_data]]
                #     outputs = self.net(data,left_data,right_data)
                # else:
                    outputs = self.net(data,None,None)
                # 都过infoNCE，但unlabel不过ce，只有labelled过ce
                # weight = self.weight_func(self.cur_epoch) 
                loss1 = self.guided_contra_loss(outputs[1], outputs[2], outputs[0], target, temperature=self.train_params['temp']) 
                target[label_batch:]=torch.argmax(outputs[0][label_batch:],axis=1)
                loss2=nn.CrossEntropyLoss()(outputs[0], target)
                # loss2=nn.CrossEntropyLoss(ignore_index=-1)(outputs[0], target)*(1-weight)
                # loss = loss1+loss2
                loss=loss2 
                self.optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.net.parameters(), self.clip)
                self.optimizer.step()
                # batch stat
                total_loss += loss.item()
                epoch_avg_loss.update(loss.item(), data.shape[0])
            recorder.append_index_value("epoch_loss", epoch + 1, epoch_avg_loss.get_avg())
            print('[Epoch: %d]  [epoch_loss: %.5f]  [all_epoch_loss: %.5f] [current_batch_loss: %.5f] [batch_num: %s]' % (epoch + 1,
                                                                             epoch_avg_loss.get_avg(), 
                                                                             total_loss / (epoch + 1),
                                                                             loss.item(), epoch_avg_loss.get_num()))
            # 一定epoch下进行一次eval
            if test_loader and (epoch+1) % 10 == 0:
                y_pred_test, y_test = self.test(test_loader)
                temp_res = self.evalator.eval(y_test, y_pred_test)
                if temp_res['oa']>max_oa:
                    max_eval=temp_res.copy()
                    max_oa=temp_res['oa']
                recorder.append_index_value("train_oa", epoch+1, temp_res['oa'])
                recorder.append_index_value("train_aa", epoch+1, temp_res['aa'])
                recorder.append_index_value("train_kappa", epoch+1, temp_res['kappa'])
                print('[--TEST--] [Epoch: %d] [oa: %.5f] [aa: %.5f] [kappa: %.5f] [num: %s]' % (epoch+1, temp_res['oa'], temp_res['aa'], temp_res['kappa'], str(y_test.shape)))
                print('max oa: %.3f'%max_oa)
        print('Finished Training')
        recorder.record_eval(max_eval)
        return True


    def final_eval(self, test_loader):
        y_pred_test, y_test = self.test(test_loader)
        temp_res = self.evalator.eval(y_test, y_pred_test)
        return temp_res

    def logits_max_guided_contra_loss(self, A_vecs, B_vecs, logits, targets, temperature=0.5):
        guided_target = torch.argmax(logits, dim=1)
        guided_target = torch.where(targets>0, targets, guided_target)
        # guided_contra_loss = self.infoNCE_diag(A_vecs, B_vecs, guided_target, temperature) 
        guided_contra_loss = self.infoNCE_diag(A_vecs, B_vecs, temperature) 
        return guided_contra_loss

    def guided_contra_loss(self, A_vecs, B_vecs, logits, targets, temperature=0.5):
        '''
            1. logits : the main tower logits, not softmax probs
            2. targets: -1: unlabel data
        '''
        if self.guided_type == 'logits_argmax':
            # print("调用成功")
            return self.logits_max_guided_contra_loss(A_vecs, B_vecs, logits, targets, temperature)
        else:
            assert "not Implemented error."

    def infoNCE(self, A_vecs, B_vecs, targets, temperature=15):
        '''
        targets: [batch]  dtype is int
        '''
        A_vecs = torch.divide(A_vecs, torch.norm(A_vecs, p=2, dim=1, keepdim=True))
        B_vecs = torch.divide(B_vecs, torch.norm(B_vecs, p=2, dim=1, keepdim=True))
        matrix_logits = torch.matmul(A_vecs, torch.transpose(B_vecs, 0, 1)) * temperature # [batch, batch] each row represents one A item match all B
        # tempa = matrix_logits.detach().cpu().numpy()
        # print("logits,", tempa.max(), tempa.min())
        matrix_softmax = torch.softmax(matrix_logits, dim=1) # softmax by dim=1
        tempb = matrix_softmax.detach().cpu().numpy()
        # print("softmax,", tempb)
        # print("label,", targets)
        matrix_log = -1 * torch.log(matrix_softmax)

        l = targets.shape[0]
        tb = torch.repeat_interleave(targets.reshape([-1,1]), l, dim=1)
        tc = torch.repeat_interleave(targets.reshape([1,-1]), l, dim=0)
        mask_matrix = tb.eq(tc).int()
        # here just use dig part
        loss_nce = torch.sum(matrix_log * mask_matrix) / torch.sum(mask_matrix)
        return loss_nce

    def infoNCE_diag(self, A_vecs, B_vecs, temperature=10):
        '''
        targets: [batch]  dtype is int
        '''
        # print("A_vecs:", A_vecs)
        A_vecs = torch.divide(A_vecs, torch.norm(A_vecs, p=2, dim=1, keepdim=True))
        B_vecs = torch.divide(B_vecs, torch.norm(B_vecs, p=2, dim=1, keepdim=True))
        matrix_logits = torch.matmul(A_vecs, torch.transpose(B_vecs, 0, 1)) * temperature # [batch, batch] each row represents one A item match all B
        tempa = matrix_logits.detach().cpu().numpy()
        # print("logits,", tempa.max(), tempa.min())
        matrix_softmax = torch.softmax(matrix_logits, dim=1) # softmax by dim=1
        # print(matrix_softmax)
        tempb = matrix_softmax.detach().cpu().numpy()
        # print(np.diag(tempb))
        # print("softmax,", tempb.max(), tempb.min())
        matrix_log = -1 * torch.log(matrix_softmax)
        # here just use dig part
        loss_nce = torch.mean(torch.diag(matrix_log))
        
        return loss_nce

    def get_logits(self, output):
        if type(output) == tuple:
            return output[0]
        return output

    def test(self, test_loader):
        """
        provide test_loader, return test result(only net output)
        """
        # self.net = cross_transformer.HSINet(self.params).to(self.device)
        count = 0
        self.net.eval()
        # self.modal.eval()
       
        y_pred_test = 0
        y_test = 0
        for inputs, inputs2, labels in test_loader:
            # conv = nn.Conv2d(in_channels=1, out_channels=32, kernel_size=1)
            # inputs2 = conv(inputs2)
            inputs = inputs.to(self.device)
            inputs2 = inputs2.to(self.device)
            # if self.aug:
            # left_data, right_data = do_augment(self.aug,inputs,inputs2)
                # left_data, right_data = [d.to(self.device) for d in [left_data, right_data]]
                # outputs = self.get_logits(self.net(left_data, right_data))
            # else:
                # outputs = self.get_logits(self.net(inputs))
            # inputs, inputs2 = self.net.augment(inputs, inputs2)
            # data3 = self.auto(inputs2)
            outputs = self.net(inputs,inputs2)
            output = self.get_logits(outputs)
            output = np.argmax(output.detach().cpu().numpy(), axis=1)
            if count == 0:
                y_pred_test = output
                y_test = labels
                count = 1
            else:
                y_pred_test = np.concatenate((y_pred_test, output))
                y_test = np.concatenate((y_test, labels))
        return y_pred_test, y_test

class BaseTrainer(object):
    def __init__(self, params) -> None:
        self.params = params
        self.net_params = params['net']
        self.train_params = params['train']
        self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        self.evalator = HSIEvaluation(param=params)

        self.net = None
        self.criterion = None
        self.optimizer = None
        self.clip = 15
        self.real_init()

    def real_init(self):
        pass

    def get_loss(self, outputs, target):
        return self.criterion(outputs, target)
    
        
    def train(self, train_loader, unlabel_loader=None,test_loader=None):
        max_oa=0.
        max_eval={}
        max_model_dict={}
        total_loss = 0
        epochs=self.train_params['epochs']
        epoch_avg_loss = utils.AvgrageMeter()
        for epoch in range(epochs):
            self.net.train()
            epoch_avg_loss.reset()
            for i, (data, target) in enumerate(train_loader):
                data, target = data.to(self.device), target.to(self.device)
                outputs = self.net(data)
                loss = self.get_loss(outputs, target)
                self.optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.net.parameters(), self.clip)
                self.optimizer.step()
                # batch stat
                total_loss += loss.item()
                epoch_avg_loss.update(loss.item(), data.shape[0])
            recorder.append_index_value("epoch_loss", epoch + 1, epoch_avg_loss.get_avg())
            print('[Epoch: %d]  [epoch_loss: %.5f]  [all_epoch_loss: %.5f] [current_batch_loss: %.5f] [batch_num: %s]' % (epoch + 1,
                                                                             epoch_avg_loss.get_avg(), 
                                                                             total_loss / (epoch + 1),
                                                                             loss.item(), epoch_avg_loss.get_num()))
            # 一定epoch下进行一次eval
            if test_loader and (epoch+1) % 10 == 0:
                y_pred_test, y_test = self.test(test_loader)
                temp_res = self.evalator.eval(y_test, y_pred_test)
                if temp_res['oa']>max_oa:
                    max_eval=temp_res.copy()
                    max_oa=temp_res['oa']
                    max_model_dict=self.net.state_dict()
                recorder.append_index_value("train_oa", epoch+1, temp_res['oa'])
                recorder.append_index_value("train_aa", epoch+1, temp_res['aa'])
                recorder.append_index_value("train_kappa", epoch+1, temp_res['kappa'])
                print('[--TEST--] [Epoch: %d] [oa: %.5f] [aa: %.5f] [kappa: %.5f] [num: %s]' % (epoch+1, temp_res['oa'], temp_res['aa'], temp_res['kappa'], str(y_test.shape)))
                print('max oa: %.3f'%max_oa)
        print('Finished Training')
        recorder.record_eval(max_eval)
        recorder.record_model_state(max_model_dict)
        return True

    def final_eval(self, test_loader):
        print('------------------Final Eval-----------------')
        t1=time.perf_counter()
        y_pred_test, y_test = self.test(test_loader)
        t2=time.perf_counter()
        print('Serving time: %.5f ms'%((t2-t1)*1000.))
        # temp_res = self.evalator.eval(y_test, y_pred_test)
        temp_res=None
        return temp_res

    def get_logits(self, output):
        return output

    def test(self, test_loader):
        """
        provide test_loader, return test result(only net output)
        """
        count = 0
        
        self.net.eval()
        y_pred_test = 0
        y_test = 0
        for inputs, labels in test_loader:
            inputs = inputs.to(self.device)
            outputs = self.get_logits(self.net(inputs))
            outputs = np.argmax(outputs.detach().cpu().numpy(), axis=1)
            if count == 0:
                y_pred_test = outputs
                y_test = labels
                count = 1
            else:
                y_pred_test = np.concatenate((y_pred_test, outputs))
                y_test = np.concatenate((y_test, labels))
        return y_pred_test, y_test


# class SSRNTrainer(BaseTrainer):
#     def __init__(self, params) -> None:
#         super().__init__(params)

#     def real_init(self):
#         # net
#         self.net = SSRN.SSRN(self.params).to(self.device) #这边传入SSRN需要的参数
#         # optimizer
#         self.lr = self.train_params.get('lr', 0.001)
#         self.weight_decay = self.train_params.get('weight_decay', 5e-3)
#         self.optimizer = optim.Adam(self.net.parameters(), lr=self.lr, weight_decay=self.weight_decay)
#         # loss
#         self.criterion = nn.CrossEntropyLoss()
class WrappedModel(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model
        # 如果 x2 是固定的，可以在这里提前构造
        self.fake_x2 = torch.randn(1, 1, 7, 7)  # 替换成你真实 x2 的形状

    def forward(self, x1):
        # 注意：ptflops 默认 batch size 是 1，所以这里 fake_x2 不需要 B 维扩展
        return self.model(x1, self.fake_x2.to(x1.device))
# 把这个当作backbone，使用CE-only的训练
class CrossTransformerTrainer(BaseTrainer):
    def __init__(self, params):
        super(CrossTransformerTrainer, self).__init__(params)


    def real_init(self):
        # net
        self.net = cross_transformer.HSINet(self.params).to(self.device)
        # loss
        self.criterion = nn.CrossEntropyLoss()
        # optimizer
        self.lr = self.train_params.get('lr', 0.001)
        self.weight_decay = self.train_params.get('weight_decay', 5e-3)
        self.optimizer = optim.Adam(self.net.parameters(), lr=self.lr, weight_decay=self.weight_decay)

class GuidedContraCrossTransformerTrainer(ContraBaseTrainer):
    def __init__(self, params):
        super(GuidedContraCrossTransformerTrainer,self).__init__(params)

    def real_init(self):
        # net
        
        self.net = cross_transformer.HSINet(self.params).to(self.device)

        # checkpoint = torch.load("_1736877310.pth")
        # self.net.load_state_dict(checkpoint,False)
        # optimizer
        self.lr = self.train_params.get('lr', 0.001)
        self.weight_decay = self.train_params.get('weight_decay', 5e-3)
        self.optimizer = optim.Adam(self.net.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        # self.optimizer = optim.Adam(self.net.parameters(), lr=self.lr)
        # self.optimizer = optim.SGD(self.net.parameters(), lr=0.05)
        

    def train(self, train_loader, unlabel_loader,test_loader=None):

        max_oa=0.
        max_eval={}
        max_model_dict={}
        self.unlabel_loader = enumerate(itertools.cycle(unlabel_loader))
        epochs = self.params['train'].get('epochs', 100)
        total_loss = 0
        epoch_avg_loss = utils.AvgrageMeter()
        criterion = nn.CosineSimilarity(dim=1).cuda(0)  #simsiam要用的损失值
        # sim_train = np.load('./data_provider/test.npy', allow_pickle=True).item()
        # weights = torch.ones(15)
        # weights = weights.to(self.device)
        # criterion = nn.CrossEntropyLoss(weight=weights)
        wrapped = WrappedModel(self.net)
        for epoch in range(epochs):
            self.net.train()
            # self.modal.train()
            epoch_avg_loss.reset()
            with torch.cuda.device(0):
                flops, params = get_model_complexity_info(
                    wrapped, (32, 7, 7),  # x1 的形状（不含 batch 维）
                    as_strings=True,
                    print_per_layer_stat=False
                )
                # print('FLOPs:', flops)
                # print('Params:', params)
            # if epoch < 100:
            #     for i, (data1,data2, _) in enumerate(unlabel_loader):
            #         data1 = data1.to(self.device)
            #         data2 = data2.to(self.device)
            #         outputs = self.net(data1, data2)
            #         loss1 = (((-(criterion(outputs[1], outputs[4]).mean() + criterion(outputs[2], outputs[3]).mean()))+2))
            #         loss3 = (((-(criterion(outputs[1], outputs[5]).mean() + criterion(outputs[2], outputs[6]).mean()))+2))
            #         loss = loss1
            #         self.optimizer.zero_grad()
            #         loss.backward()
            #         torch.nn.utils.clip_grad_norm_(self.net.parameters(), self.clip)
            #         self.optimizer.step()
            #         # batch stat
            #         total_loss += loss.item()
            #         epoch_avg_loss.update(loss.item(), data1.shape[0])

            # if epoch >= 100:
            for i, (data1,data2, target) in enumerate(train_loader):

                if self.aug:
                        # print("增强前",data1.shape,data2.shape)
                    # data1, data2 = do_augment(self.aug,data1,data2)
                        # print("增强后",left_data.shape,right_data.shape)
                        # left_data, right_data = [d.to(self.device) for d in [left_data, right_data]]
                        # print("增强后",left_data.shape,right_data.shape)
                    data1 = data1.to(self.device)
                    data2 = data2.to(self.device)
                        # print(data1.shape,data2.shape)
                        # text = text.to(self.device)
                    target =  target.to(self.device)
                    outputs = self.net(data1, data2)
                        # f_T = self.net.encode_text(text) #过bert
                    # print("最终：",p_H.shape,p_L.shape,f_H.shape,f_L.shape,f_T.shape) #128*64
                    # 都过infoNCE，但unlabel不过ce，只有labelled过ce
                weight = self.weight_func(epoch) 
                    # print("outputs1",outputs[1])
                    # loss1 = self.guided_contra_loss(outputs[1], outputs[2], outputs[0], target, temperature=self.train_params['temp'])* weight
                    # print(criterion(p_H, f_L).mean(), criterion(p_L, f_H).mean(), criterion(p_H, f_T).mean())
                    # loss4 = nn.MSELoss()(data2, data3)*0.01
                loss1 = (((-(criterion(outputs[1], outputs[4]).mean() + criterion(outputs[2], outputs[3]).mean()))+2))*0.001#0.1  #1 0.01
                loss3 = (((-(criterion(outputs[1], outputs[8]).mean() + criterion(outputs[2], outputs[7]).mean()))+2))*0.001#0.001
                # loss4 = (((-(criterion(outputs[1], outputs[6]).mean() + criterion(outputs[2], outputs[5]).mean()))+2))*0.001
                # loss5 = (((-(criterion(outputs[4], outputs[8]).mean() + criterion(outputs[3], outputs[7]).mean()))+2))*0.001
                # loss4 = (((-(criterion(outputs[5], outputs[8]).mean() + criterion(outputs[6], outputs[7]).mean()))+2))
                    # loss4 = (((-(criterion(outputs[3], outputs[-1]).mean() + criterion(outputs[4], outputs[-2]).mean()))+2)) #(simsiam损失值)
                    # print("p_H",p_H.shape,p_L.shape,f_H.shape,f_L.shape,f_T.shape)
                    # loss = -(criterion(p_H, f_T).mean())
                    # target[label_batch:]=torch.argmax(outputs[0][label_batch:],axis=1) #存疑
                loss2 = nn.CrossEntropyLoss(ignore_index=-1)(outputs[0], target)
                # loss4 = nn.CrossEntropyLoss(ignore_index=-1)(outputs[-1], target)
                # loss5 = nn.CrossEntropyLoss(ignore_index=-1)(outputs[-2], target)
                # loss6 = nn.CrossEntropyLoss(ignore_index=-1)(outputs[-3], target)
                # print(loss1,loss2,loss3)
                loss = loss2 + loss1
                # loss = (loss2+loss1)
                # loss = loss2
                self.optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.net.parameters(), self.clip)
                self.optimizer.step()
                    # batch stat
                total_loss += loss.item()
                epoch_avg_loss.update(loss.item(), data1.shape[0])
            recorder.append_index_value("epoch_loss", epoch + 1, epoch_avg_loss.get_avg())
            print('[Epoch: %d]  [epoch_loss: %.5f]  [all_epoch_loss: %.5f] [current_batch_loss: %.5f] [batch_num: %s]' % (epoch + 1,
                                                                             epoch_avg_loss.get_avg(), 
                                                                             total_loss / (epoch + 1),
                                                                             loss.item(), epoch_avg_loss.get_num()))
            # 一定epoch下进行一次eval
            if test_loader and (epoch+1) % 10 == 0:
                y_pred_test, y_test = self.test(test_loader)
                print("预测",y_pred_test)
                print("真实",y_test)
                temp_res = self.evalator.eval(y_test, y_pred_test)
                if temp_res['oa']>max_oa:
                    max_eval=temp_res.copy()
                    max_oa=temp_res['oa']
                    max_model_dict=self.net.state_dict()
                print('max oa: %.3f'%max_oa)
                recorder.append_index_value("train_oa", epoch+1, temp_res['oa'])
                recorder.append_index_value("train_aa", epoch+1, temp_res['aa'])
                recorder.append_index_value("train_kappa", epoch+1, temp_res['kappa'])
                print('[--TEST--] [Epoch: %d] [oa: %.5f] [aa: %.5f] [kappa: %.5f] [num: %s]' % (epoch+1, temp_res['oa'], temp_res['aa'], temp_res['kappa'], str(y_test.shape)))
        print('Finished Training')
        recorder.record_eval(max_eval)
        recorder.record_model_state(max_model_dict)
        return True

class ContraCrossTransformerTrainer(BaseTrainer):
    def __init__(self, params):
        super(ContraCrossTransformerTrainer,self).__init__(params)

    def real_init(self):
        # net
        self.net = cross_transformer.HSINet(self.params).to(self.device)
        # optimizer
        self.lr = self.train_params.get('lr', 0.001)
        self.weight_decay = self.train_params.get('weight_decay', 5e-3)
        self.optimizer = optim.Adam(self.net.parameters(), lr=self.lr, weight_decay=self.weight_decay)

    def get_loss(self, outputs, target):
        '''
            A_vecs: [batch, dim]
            B_vecs: [batch, dim]
            logits: [batch, class_num]
        '''
        logits, A_vecs, B_vecs = outputs
        
        weight_nce = 0.1
        # loss_nce_1 = self.infoNCE_diag(A_vecs, B_vecs) * weight_nce
        loss_nce_2 = self.infoNCE_diag(A_vecs, B_vecs, target,self.train_params['temp']) * weight_nce
        loss_nce = loss_nce_2
        loss_main = nn.CrossEntropyLoss()(logits, target) * (1 - weight_nce)

        # print('nce=%s, main=%s, loss=%s' % (loss_nce.detach().cpu().numpy(), loss_main.detach().cpu().numpy(), (loss_nce + loss_main).detach().cpu().numpy()))

        return loss_nce + loss_main  
    
    def infoNCE_diag(self, A_vecs, B_vecs, temperature=10):
        '''
        targets: [batch]  dtype is int
        '''
        # print(A_vecs, B_vecs)
        A_vecs = torch.divide(A_vecs, torch.norm(A_vecs, p=2, dim=1, keepdim=True))
        B_vecs = torch.divide(B_vecs, torch.norm(B_vecs, p=2, dim=1, keepdim=True))
        matrix_logits = torch.matmul(A_vecs, torch.transpose(B_vecs, 0, 1)) * temperature # [batch, batch] each row represents one A item match all B
        tempa = matrix_logits.detach().cpu().numpy()
        # print("logits,", tempa.max(), tempa.min())
        matrix_softmax = torch.softmax(matrix_logits, dim=1) # softmax by dim=1
        tempb = matrix_softmax.detach().cpu().numpy()
        print(np.diag(tempb))
        # print("softmax,", tempb.max(), tempb.min())
        matrix_log = -1 * torch.log(matrix_softmax)
        # here just use dig part
        loss_nce = torch.mean(torch.diag(matrix_log))
        return loss_nce

    def infoNCE(self, A_vecs, B_vecs, targets, temperature=15):
        '''
        targets: [batch]  dtype is int
        '''
        A_vecs = torch.divide(A_vecs, torch.norm(A_vecs, p=2, dim=1, keepdim=True))
        B_vecs = torch.divide(B_vecs, torch.norm(B_vecs, p=2, dim=1, keepdim=True))
        matrix_logits = torch.matmul(A_vecs, torch.transpose(B_vecs, 0, 1)) * temperature # [batch, batch] each row represents one A item match all B
        # tempa = matrix_logits.detach().cpu().numpy()
        # print("logits,", tempa.max(), tempa.min())
        matrix_softmax = torch.softmax(matrix_logits, dim=1) # softmax by dim=1
        tempb = matrix_softmax.detach().cpu().numpy()
        # print("softmax,", tempb)
        # print("label,", targets)
        matrix_log = -1 * torch.log(matrix_softmax)

        l = targets.shape[0]
        tb = torch.repeat_interleave(targets.reshape([-1,1]), l, dim=1)
        tc = torch.repeat_interleave(targets.reshape([1,-1]), l, dim=0)
        mask_matrix = tb.eq(tc).int()
        # here just use dig part
        loss_nce = torch.sum(matrix_log * mask_matrix) / torch.sum(mask_matrix)
        return loss_nce


def get_trainer(params):
    trainer_type = params['net']['trainer']
    if trainer_type == "cross_trainer":
        return CrossTransformerTrainer(params)
    # if trainer_type == "conv1d":
    #     return Conv1dTrainer(params)
    # if trainer_type == "conv2d":
    #     return Conv2dTrainer(params)
    # if trainer_type == "conv3d":
    #     return Conv3dTrainer(params)
    if trainer_type == "svm":
        return SVMTrainer(params) 
    if trainer_type == "random_forest":
        return RandomForestTrainer(params)
    if trainer_type == "knn":
        return KNNTrainer(params)
    if trainer_type == "contra_cross_transformer":
        return ContraCrossTransformerTrainer(params)
    # if trainer_type =='SSRN':
    #     return SSRNTrainer(params)
    if trainer_type == "guided_contra_cross_transformer":
        return GuidedContraCrossTransformerTrainer(params)

    assert Exception("Trainer not implemented!")

