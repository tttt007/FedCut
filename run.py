from __future__ import print_function

import datetime

import nd_aggregation
import torch
from torch import autograd, nn
from torch.utils.data import DataLoader
from torchvision import datasets
from torchvision.transforms import ToTensor
import numpy as np
import random
import argparse
import os
import time
import itertools
from sklearn.metrics import roc_auc_score
from byz_emum import ATTACK, TRAIN_MODEL, DATASET
import logging
import torchvision.transforms as transforms
from torch.utils.tensorboard import SummaryWriter
import traceback
import sys
import torchvision.models as models
import pickle, json
from torch.utils.data import Dataset, TensorDataset

if not os.path.exists("../LOG/"):
    os.makedirs("../LOG/")
log = 0


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--server_pc", help="the number of data the server holds", type=int, default=100)
    parser.add_argument("--dataset", help="dataset", type=str, default="MNIST")
    parser.add_argument("--bias", help="degree of non-iid", type=float, default=-1)
    parser.add_argument("--net", help="net", type=str, default="lenet")
    parser.add_argument("--batch_size", help="batch size", type=int, default=32)
    parser.add_argument("--lr", help="learning rate", type=float, default=0.006)
    parser.add_argument("--nworkers", help="# workers", type=int, default=20)
    parser.add_argument("--niter", help="# iterations", type=int, default=1000)
    parser.add_argument("--gpu", help="index of gpu", type=int, default=-1)
    parser.add_argument("--nrepeats", help="seed", type=int, default=1)
    parser.add_argument("--nbyz", help="# byzantines", type=int, default=0)
    parser.add_argument("--byz_type", help="type of attack", type=str, default="no")
    parser.add_argument("--aggregation", help="aggregation", type=str, default="fltrust")
    parser.add_argument("--p", help="bias probability of 1 in server sample", type=float, default=0.5)
    parser.add_argument("--train_num", help="number of training", type=int, default=1)
    parser.add_argument("--dp_delta", help="delta of gaussian differential privacy", type=float, default=0)
    parser.add_argument("--add_ag", help="Average of Gradients (AG) framework", type=int, default=-1)
    parser.add_argument("--lam", help="Lambda to leverage between losses in adaptive attack", type=float, default=0.5)
    return parser.parse_args()


def get_device(device):
    # define the device to use
    if device == -1:
        ctx = torch.device("cpu")
    else:
        ctx = torch.cuda.device("cuda:%d" % device)
    return ctx


def init_weights(m):
    if isinstance(m, nn.Linear):
        torch.nn.init.xavier_uniform_(m.weight)
        m.bias.data.fill_(0.001)


def get_lr(in_features, num_outputs=10):
    # define the architecture of the LR
    cnn = nn.Sequential()
    cnn.add_module(module=nn.Flatten(), name="ff")
    cnn.add_module(module=nn.Linear(in_features=in_features, out_features=num_outputs), name="fc1")

    return cnn



def get_shapes(dataset):
    # determine the input/output shapes
    if dataset == DATASET.MNIST.value:
        num_inputs = 28 * 28
        num_outputs = 10
        num_labels = 10
    else:
        raise NotImplementedError
    return num_inputs, num_outputs, num_labels


def evaluate_accuracy(data_iterator, net, ctx, trigger=False, target=None):
    # print(trigger)
    # evaluate the (attack) accuracy of the model

    correct = 0
    total = 0
    loss = 0
    softmax_cross_entropy = torch.nn.CrossEntropyLoss(reduction="sum")

    for i, (data, label) in enumerate(data_iterator):
        if ctx.gpu >= 0:
            data = data.cuda(ctx.gpu)
            label = label.cuda(ctx.gpu)
        with torch.no_grad():
            output = net(data)
            predictions = torch.argmax(output, axis=1)
            labels = label
            total += labels.size(0)
            correct += (predictions == labels).sum().item()
            loss += softmax_cross_entropy(output, label)
    # print(correct, total)
    acc = correct / total
    loss = loss / total
    return acc, loss


def evaluate_auc(data_iterator, net, ctx, trigger=False, target=None):
    # print(trigger)
    # evaluate the (attack) accuracy of the model

    correct = 0
    total = 0
    loss = 0
    softmax_cross_entropy = torch.nn.CrossEntropyLoss(reduction="sum")
    predictions_all = []
    label_all = []
    for i, (data, label) in enumerate(data_iterator):
        if ctx.gpu >= 0:
            data = data.cuda(ctx.gpu)
            label = label.cuda(ctx.gpu)
        with torch.no_grad():
            output = net(data)
            predictions = torch.sigmoid(output[:, 1])
            predictions = list(predictions.cpu().numpy())
            predictions_all += predictions
            label_all += list(label.cpu().numpy())
            labels = label
            total += labels.size(0)
            loss += softmax_cross_entropy(output, label)
    # print(correct, total)
    auc = roc_auc_score(label_all, predictions_all)
    acc = auc
    loss = loss / total
    return acc, loss


def load_data(dataset):
    # load the dataset
    if dataset == DATASET.MNIST.value:
        def transform(data, label):
            return torch.transpose(data.astype(np.float32), (2, 0, 1)) / 255, label.astype(np.float32)

        transform = transforms.Compose(
            [transforms.ToTensor(),
             transforms.Normalize((0.1307,), (0.3081,))])
        train_data = datasets.MNIST(root="../data/mnist/", train=True, transform=transform, download=True)
        test_data = datasets.MNIST(root="../data/mnist/", train=False, transform=transform, download=True)
        train_data = DataLoader(train_data, shuffle=True, batch_size=60000)
        test_data = DataLoader(test_data, shuffle=False)
    else:
        raise NotImplementedError
    return train_data, test_data


import numpy as np
import os
import pickle
import torch

def assign_data(train_data, bias, ctx, num_labels=10, num_workers=20, server_pc=20, p=0.1, dataset="FashionMNIST",
                seed=1, num_byz=0, byz_type="label_flipping", batch_size=32, writer=None, comment_board=None, gpu=-1):
    
    dirs = "../data/dumps/"
    dump_file = dirs + dataset + "_" + str(bias) + "_" + str(num_workers)

    if os.path.isfile(dump_file):
        print("Read data from dumped file: %s" % dump_file)
        with open(dump_file, 'rb') as fp:
            server_data, server_label, each_worker_data, each_worker_label, num_labels_server_count = pickle.load(fp)
    else:
        each_worker_data = [[] for _ in range(num_workers)]
        each_worker_label = [[] for _ in range(num_workers)]
        server_data = []
        server_label = []

        num_labels_server = server_pc/num_labels
        num_labels_server_count = {}
        server_sample_index = []

        for data, label in train_data:
            # 提取 Server 验证数据
            for i in range(data.shape[0]):
                l = label[i].cpu().numpy().reshape(-1)[0]
                if l not in num_labels_server_count:
                    num_labels_server_count[l] = 0
                if len(num_labels_server_count.keys()) == num_labels:
                    if sum(num_labels_server_count.values()) >= server_pc:
                        break
                if num_labels_server_count[l] < num_labels_server:
                    num_labels_server_count[l] += 1
                    server_sample_index.append(i)
                else:
                    continue

            server_data = data[server_sample_index]
            server_label = label[server_sample_index]

            client_index = list(set(list(range(data.shape[0]))).difference(set(server_sample_index)))
            client_data = data[client_index]
            client_label = label[client_index]

            if bias == -1:
                # === IID 分配 ===
                indices = np.arange(client_data.shape[0])
                np.random.seed(seed)
                np.random.shuffle(indices)
                # 平均切分
                split_indices = np.array_split(indices, num_workers)
                
                for i in range(num_workers):
                    each_worker_data[i] = client_data[split_indices[i]]
                    each_worker_label[i] = client_label[split_indices[i]]


        if not os.path.exists(dirs):
            os.makedirs(dirs)
        with open(dump_file, 'wb') as fp:
            pickle.dump((server_data, server_label, each_worker_data, each_worker_label, num_labels_server_count), fp)
                
    if writer is not None:
        for key in num_labels_server_count:
            writer.add_histogram("Data/server: "+str(comment_board), num_labels_server_count[key], key)

    if gpu >= 0:
        for i in range(len(each_worker_data)):
            each_worker_data[i] = each_worker_data[i].cuda(gpu)
            each_worker_label[i] = each_worker_label[i].cuda(gpu)
        server_data = server_data.cuda(gpu)
        server_label = server_label.cuda(gpu)

    return server_data, server_label, each_worker_data, each_worker_label

def get_net(net_type, num_inputs, num_outputs=10, dataset=""):
    # define the model architecture
    if net_type == TRAIN_MODEL.LR.value:
        net = get_lr(num_inputs, num_outputs)
    else:
        raise NotImplementedError
    return net

def lr_decrease(learning_rate, epoch):
    learning_rate = max(learning_rate * 1 / (1 + 0.0001 * epoch), 0.0000000001)
    return learning_rate


def main_(args, rounds):
    # device to use
    # fix the seeds for loading data
    global grad_ag_list
    byz_type = args.byz_type
    seed = args.nrepeats
    if seed > 0:
        torch.random.manual_seed(int(time.time()))
        random.seed(time.time())
        np.random.seed(int(time.time()))

    comment_board = "_".join(
        [model, dataset, byz_type, str(num_byz), defence, str(-1), str(-1), str(args.add_ag),
         str(rounds)])
    writer = SummaryWriter(log_dir="../board_log/%s/%s" % (model, dataset), comment=comment_board)
    ctx = get_device(args.gpu)
    batch_size = args.batch_size
    num_inputs, num_outputs, num_labels = get_shapes(args.dataset)
    num_workers = args.nworkers
    lr = args.lr
    niter = args.niter
    # with torch.device("cpu"):
    # model architecture
    net = get_net(args.net, num_inputs, num_outputs, dataset=dataset)
    if args.gpu >= 0:
        net.cuda(args.gpu)
    optimizer = torch.optim.SGD(net.parameters(), lr=0.125, momentum=0.9, weight_decay=0.0)
    #optimizer = torch.optim.SGD(net.parameters(), lr=0.125, momentum=0.0, weight_decay=0.0)
    #optimizer = torch.optim.Adam(net.parameters(),  lr=0.005, weight_decay=0.001 )
    #optimizer = torch.optim.Adam(net.parameters(),  lr=0.125, weight_decay=0.001 )

    net.apply(init_weights)
    # loss
    softmax_cross_entropy = torch.nn.CrossEntropyLoss()

    grad_list = []
    test_acc_list = []

    # load the data

    train_data, test_data = load_data(args.dataset)
    # assign data to the server and clients
    server_data, server_label, each_worker_data, each_worker_label = assign_data(
        train_data, args.bias, ctx, num_labels=num_labels, num_workers=num_workers,
        server_pc=args.server_pc, p=args.p, dataset=args.dataset, seed=seed, num_byz=args.nbyz, byz_type=byz_type,
        batch_size=batch_size, writer=writer, comment_board=comment_board, gpu=args.gpu)

    grad_ag_list = []
    t = 0
    pre_grads = None

    grads_dir = "../data/grads/"
    if not os.path.exists(grads_dir):
        os.makedirs(grads_dir)
    grad_file = open(grads_dir + comment_board, "w")
    labels = None
    s = [1 for _ in range(num_workers)]
    pre_max = -1
    exploration_num_count = {}
    for i in range(num_workers):
        exploration_num_count[i] = 0

        
    fpr = []
    fnr = []
    dacc = []
    true_labels = np.zeros(args.nworkers)
    for w in range(args.nworkers-args.nbyz, args.nworkers):
        true_labels[w] = 1
    
    for e in range(niter):

        train_loss = []
        global_weights = [x.clone() for x in net.parameters()]

        param_groups = optimizer.param_groups.copy()
        state = optimizer.state.copy()


        for i in range(num_workers):
            for j, (param) in enumerate(net.parameters()):
                param.requires_grad = False
                param_size = 1
                for i_ in range(len(param.data.size())):
                    param_size *= param.data.size()[i_]
                param.set_(global_weights[j].clone().data)
            # if False:
            
            for k in range(1):
                    for param in net.parameters():
                        param.requires_grad = True
                    net.zero_grad()
                    minibatch = np.random.choice(list(range(each_worker_data[i].shape[0])), size=batch_size, replace=False)
                    x = each_worker_data[i][minibatch]
                    y = each_worker_label[i][minibatch]
                    output = net(x)
                    loss = softmax_cross_entropy(output, y)
                    # train_loss += loss
                    train_loss.append(loss)
                    loss.backward()

            grad_list.append([param.grad.clone() for param in net.parameters()])
        if True:

            for param in net.parameters():
                param.requires_grad = True
            net.zero_grad()
            output = net(server_data)
            loss = softmax_cross_entropy(output, server_label)
            writer.add_scalar('Loss/train_' + comment_board, sum(train_loss)/len(train_loss), e)
            writer.add_scalar('Loss/ser_' + comment_board, loss, e)

            loss.backward()
            grad_list.append([param.grad.clone() for param in net.parameters()])
            # perform the aggregation
            optimizer.zero_grad()
            pre_grads, grad_ag_list, labels, s, pre_max, exploration_num_count, optimizer = nd_aggregation.avg_(grad_list, net, lr, args.nbyz, byz_type=byz_type,
                                                             device=args.gpu,
                                                             defence_type=args.aggregation,
                                                             grad_ag_list=grad_ag_list,
                                                             t=e,
                                                             pre_grads=pre_grads,
                                                             writer=writer,
                                                             comment_board=comment_board,
                                                             optimizer=optimizer,
                                                             grad_file=grad_file,

                                                             log=log,
                                                             labels=labels,
                                    
                                                             each_worker_data = each_worker_data,
                                                             each_worker_label = each_worker_label,
                                                             s=s,
                                                             pre_max=pre_max,
                                                             exploration_num_count = exploration_num_count,
                                                             
                                                             lam=args.lam
                                                            )
            t += 1
            
            fp = np.sum((labels==1)&(true_labels==0))
            tn = np.sum((labels==0)&(true_labels==0))
            fn = np.sum((labels==0)&(true_labels==1))
            tp = np.sum((labels==1)&(true_labels==1))
            
            fpr.append(fp/(fp+tn))
            fnr.append(fn/(fn+tp))
            dacc.append((tp+tn)/args.nworkers)

        del grad_list
        grad_list = []
        if (e + 1) % 100 == 0:
            lr = lr_decrease(learning_rate=lr, epoch=e)
            log.info("learning rate : %s" % str(optimizer.param_groups[0]['lr']))
        # evaluate the model accuracy
        if (e + 1) % 10 == 0:
            test_accuracy, loss_test = evaluate_accuracy(test_data, net, args)
            test_acc_list.append(test_accuracy)
            writer.add_scalar('Accuracy/test_' + comment_board, test_accuracy, e)
            writer.add_scalar('Loss/test_' + comment_board, loss_test, e)
            log.info("Iteration %02d. Test_acc %0.4f" % (e, test_accuracy))
            log.info("Iteration %02d. Test_loss %0.4f" % (e, loss_test))
            print("Iteration %02d. Test_acc %0.4f" % (e, test_accuracy))
            train_loss.append(loss)
            line_loss = ",".join([str(k)+":"+str(v.item()) for k, v in enumerate(train_loss)])
            log.info("Iteration %02d. Train_loss %0.4f all:\n %s" % (e, sum(train_loss)/num_workers, line_loss))

            if not os.path.exists("../data/model/"):
                os.makedirs("../data/model/")
            if (e + 1) % 500 == 0:
                torch.save(net, "../data/model/" + comment_board + "_" + str(e))
    grad_file.close()
    save_result(args, rounds, test_acc_list)
    if defence == "fedcut":
        json_file = f"../dacc_fpr_fnr/Kmeans_{byz_type}_dacc_fpr_fnr_"+str(time.strftime("%Y_%m_%d_%H%M%S", time.localtime()))+".json"
        with open(json_file,"w+") as f:
            res = dict()
            res["dacc"] = dacc
            res["fpr"] = fpr
            res["fnr"] = fnr
            json.dump(res, f, indent=4)
    del test_acc_list
    test_acc_list = []
    del server_data, server_label, each_worker_data, each_worker_label


def update_adam(net, global_update, p, lr=1, optimizer_=None):
    idx = 0

    optimizer_.zero_grad()

    for j, (param) in enumerate(net.parameters()):
        # param.requires_grad = False
        param_size = 1
        for i in range(len(param.data.size())):
            param_size *= param.data.size()[i]
        # param.set_(param.data - lr * global_update[idx: idx + param_size].reshape(param.data.shape))
        # param.set_()
        with torch.no_grad():
            param.grad = global_update[idx: idx + param_size].reshape(param.data.shape)
        idx += param_size
    optimizer_.step()

def update_(net, updates, p, lr=0.125):
    idx = 0
    for j, (param) in enumerate(net.parameters()):
        param.requires_grad = False
        param_size = 1
        for i in range(len(param.data.size())):
            param_size *= param.data.size()[i]
        param.set_(p[j].data - lr * updates[idx: idx + param_size].reshape(param.data.shape))

        # with torch.no_grad():
        #    param.grad = updates[idx: idx + param_size].reshape(param.data.shape)
        idx += param_size



# save result to file, model/dataset/[niid,dp]/
def save_result(args, rounds, acc_li):
    # file name : model + dataset + byz_type + num_byz + defence + dp_delta + non_iid_degree + rounds
    model = args.net
    dataset = args.dataset
    byz_type = args.byz_type
    num_byz = args.nbyz
    defence = args.aggregation
    dp_delta = args.dp_delta
    non_iid_degree = args.bias
    file_name = "_".join(
        [model, dataset, byz_type, str(num_byz), defence, str(dp_delta), str(non_iid_degree), str(args.add_ag),str(rounds),str(args.lam)])
    dp_dir = "ndp"
    if dp_delta > 0:
        dp_dir = "dp"
    dirs = "../result_1/%s/%s/%s/" % (model, dataset, dp_dir)
    if not os.path.exists(dirs):
        os.makedirs(dirs)

    f = open(dirs + file_name, "w")
    for val in acc_li:
        f.write(str(val) + "\n")
    f.close()



if __name__ == "__main__":

    args = parse_args()
    args.train_num = 1
    args.nworkers = 100
    args.add_ag = -1
    args.lr = 0.125
    args.niter = 50 
    args.dataset = DATASET.MNIST.value
    args.net = TRAIN_MODEL.LR.value
    args.batch_size = 64
    d_shape = 0
    
    for round in [0]:
      args.nbyz = 20
      try:

        defence, byz_type, args.lam = ("fedcut", ATTACK.ALL_ONES.value, 0.5)
        args.byz_type = byz_type
        args.aggregation = defence

        model = args.net
        dataset = args.dataset
        num_byz = args.nbyz
        defence = args.aggregation
        non_iid_degree = args.bias

        file_name = "_".join(
          [model, dataset, byz_type, str(num_byz), defence, str(-1), str(non_iid_degree), str(args.add_ag),
           str(round), str(args.lam)])
        print(file_name)
        logging.basicConfig(
          format='%(asctime)s.%(msecs)03d [%(levelname)s] [%(filename)s:%(lineno)d] %(message)s',
          datefmt='## v1.2 0909 %Y-%m-%d %H:%M:%S', level=logging.INFO, filename='../LOG/'
                  + file_name+"_"+str(time.strftime("%Y_%m_%d_%H%M%S", time.localtime())) + '.log',
          filemode='a')
        log = logging.getLogger()
        logging.info(file_name)
        main_(args, round)

      except Exception as e:
        # logging.error(file_name +"\n"+ str(e))
        exc_type, exc_value, exc_obj = sys.exc_info()
        logging.error(file_name + traceback.format_exc())


                            
