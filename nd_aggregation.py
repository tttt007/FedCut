
import math,random
import torch
from torch.nn import functional as F
from byz_emum import ATTACK
import attack
import numpy as np
import copy as cp
from sklearn.metrics import precision_recall_fscore_support
from sklearn.cluster._kmeans import k_means
from kmedians import KMeans, KMedians

def avg_(gradients, net, lr, f, byz_type="full", device=-1, defence_type="fedcut", grad_ag_list=None,
            add_ag=False, t=0, pre_grads=None, writer=None, comment_board=None, optimizer=None, grad_file=None,
           log=None, labels=None, collusion_num=None, collusion_s=None, each_worker_data=None,
            each_worker_label=None, s=None, pre_max=None, exploration_num_count=None, add_dp_flag=False, dp_delta=None,
            clustering=None, lam=1, fld=None):
    """
    gradients: list of gradients. The last one is the server update.
    net: model parameters.
    lr: learning rate.
    f: number of malicious clients. The first f clients are malicious.
    byz: attack type.
    """
        
    param_list = []
    for x in gradients:
        x = torch.cat([xx.reshape((-1, 1)) for xx in x], dim=0)
        param_list.append(x)
    # param_list = [torch.cat(*[xx.reshape((-1, 1)) for xx in x], dim=0) for x in gradients]
    # let the malicious clients (last f clients) perform the byzantine attack
    n = len(param_list) - 1
    num_machines = n
    num_byz = f
    
    ## Perform attacks
    if byz_type == ATTACK.ALL_ONES.value:
        param_list = attack.all_ones_attack(param_list, num_machines, num_byz)
    elif byz_type == ATTACK.SIGN_FLIPPING.value:
        param_list = attack.sign_flipping_attack(param_list, num_machines, num_byz)
    else:
        raise ValueError(f"Invalid attack type: {byz_type}")
    
    ## Perform defences
    if defence_type in ["fedcut"]:
        global_update, grad_ag_list, labels = fedcut(param_list[:-1], grad_ag_list=grad_ag_list, add_ag=False, t=t
                                                      , writer=writer, comment_board=comment_board,
                                                      defence_type=defence_type, workers=n, num_byz=num_byz,
                                                      attack=byz_type,
                                                      grad_file=grad_file,
                                                      clustering=clustering,
                                                      log=log,pre_cluster=labels)
    else:
        raise ValueError(f"Invalid defence type: {defence_type}")
    param_update(net, global_update, param_list, each_worker_data, s)

    del param_list
    return pre_grads, grad_ag_list, labels, s, pre_max, exploration_num_count, optimizer

# update parameters
# use 0.1 as the learning rate
def param_update(net, global_update, param_list, each_worker_data, s):
    idx = 0
    with torch.no_grad():
        for j, (param) in enumerate(net.parameters()):
            # 计算参数的元素个数 
            param_size = param.numel() 
            
            # 获取当前参数对应的 update 切片，并 reshape 成参数的形状
            current_update = global_update[idx: idx + param_size].reshape(param.data.shape)
            
            # 关键修改 2: 使用 sub_() 进行原地减法更新
            param.data.sub_(0.1 * current_update)
            
            # 手动设置 .grad 
            # 既然已经在 no_grad 中，直接赋值即可，或者用 copy_
            if param.grad is None:
                param.grad = current_update.clone()
            else:
                param.grad.copy_(current_update)
            
            idx += param_size


def avg(grad_li, drop=0.5):

    global_update = torch.mean(torch.cat(grad_li, dim=1), axis=-1)
    return global_update


def fedcut(param_list, grad_ag_list=None, add_ag=False, t=0, writer=None, comment_board=None, defence_type="",
                    workers=0, num_byz=0, attack=None, grad_file=None, clustering=None, log=None, pre_cluster=None):
    from sklearn.cluster import KMeans as KMeans_sk
    from sklearn.cluster import SpectralClustering
    global iteration_results
    baseline = param_list[-1].squeeze()
    n = len(param_list) - 1
    add_ag = False
    if add_ag:
        if len(grad_ag_list) == 0:
            grad_ag_list = param_list
        else:
            for i in range(len(grad_ag_list)):
                alpha = 0.9
                # grad_ag_list[i] = grad_ag_list[i] * alpha + param_list[i] * (1 - alpha)
                grad_ag_list[i] = grad_ag_list[i] + param_list[i] * math.pow(0.95, math.floor(t / 3))
                # grad_ag_list[i] = grad_ag_list[i] * (t / (t + 1)) + (param_list[i]) * (1 / (t + 1))
    if add_ag:
        p = [s.squeeze().cpu().numpy() for s in grad_ag_list]
    else:
        p = [s.squeeze().cpu().numpy() for s in param_list]

    abnormal_set = []

    if defence_type == 'fedcut':
            v = np.array(p)[:]
            b = min(v.shape[1] - 1, 10000)
            idx = np.random.choice(v.shape[1] - 1, b, replace=False)
            v_new = v[:, idx]
            cs, abnormal_set = fltrust_cos_sim_all_1(v_new)

            max_gap = -1
            if True:
                v = np.array(p)[:]
                b = min(v.shape[1] - 1, 10000)
                idx = np.random.choice(v.shape[1] - 1, b, replace=False)
                v_new = v[:, idx]
                cs, abnormal_set = fltrust_cos_sim_all_1(v_new)
                # for gamma1 in [0.0005, 0.001, 0.005, 0.01, 0.02, 0.04,  0.08,  0.1, 0.2, 0.5, 1, 2]:
                """
                for gamma1 in np.arange(0.1, 5000, 1):
                    log.info("Iteration %s gamma1 %s" %(str(t), gamma1))

                    aff_matrix = rbf_kernel(v_new, gamma=gamma1)
                    index, gaps = gap(aff_matrix, gamma=gamma1, log=log)
                    if gaps > max_gap and index > 0:
                        max_gap = gaps
                        max_index = index
                        max_aff_matrix = aff_matrix
                        #break

                if max_gap == -1:
                    max_gap = gaps
                    max_index = index
                    max_aff_matrix = aff_matrix
                
                print("kmeans...start... max_index: ", max_index)
                clustering = KMeans(k=max_index + 1, max_iter=1000, random_state=0).fit(
                    normalize(u[:, -(max_index + 1):], axis=0))
                labels = clustering.labels_
                print("kmeans...end...")
                """
                #clustering = KMeans_sk(n_clusters=max_index+1, random_state=0).fit(normalize(u[:, -(max_index + 1):], axis=0))

                max_gap, max_index, max_aff_matrix = get_max_gap(v_new, t, log)
                D = np.diag(np.sum(max_aff_matrix, 0))
                D1 = np.diag(np.sum(max_aff_matrix, 0) ** (-0.5))
                M = D1.dot(D - max_aff_matrix).dot(D1)
                # print(str(t) + "#" + ",".join([str(v) for v in list(M.reshape(-1))]))
                if t == 0:
                    grad_ag_list = M
                else:
                    # 
                    #grad_ag_list = M
                    # add more weight to the new gradient
                    grad_ag_list = grad_ag_list*0.01 + M*0.99
                    #grad_ag_list = grad_ag_list + M*0.1
                    #grad_ag_list = grad_ag_list * (t / (t + 1)) + M * (1 / (t + 1))
                u, s, v = np.linalg.svd(grad_ag_list)
                eigen_gaps = np.diff(s[::-1])
                max_index = np.argmax(eigen_gaps)
                
                # if max_index is too large, set it to 1 or less to avoid overfitting
                # TODO: add a more intelligent way to set max_index
                if max_index > 10:
                    max_index = 1

                from sklearn.preprocessing import Normalizer, normalize
                
                print("kmeans...start... max_index: ", max_index)
                clustering = KMeans(k=max_index + 1, max_iter=1000, random_state=0).fit(
                    normalize(u[:, -(max_index + 1):], axis=0))
                # using sklearn.cluster.KMeans to do clustering. Have better performance than KMeans in our experiments.
                # but have bug in local  
                # clustering = KMeans_sk(n_clusters=max_index+1, random_state=0).fit(normalize(u[:, -(max_index + 1):], axis=0))
                labels = clustering.labels_
                print("kmeans...end...")
                
                """
                # print(clustering.labels_)
                """


            log.info("labels: %s ,\n max_gap: %s  index: %s" % (str(labels), str(max_gap), str(max_index)))

    mask = np.unique(labels)
    tmp = []
    for v in mask:
        tmp.append(np.sum(labels == v))
    max_v = mask[np.argmax(tmp)]
    no_byz = max_v

    if t == 0:
        iteration_results = labels.copy()
        iteration_results[labels == no_byz] = 1
        for w_ in abnormal_set:
            iteration_results[w_] = 0
        iteration_results[labels != no_byz] = 0

    if t != 0:
        for w_ in range(len(iteration_results)):
            if w_ not in abnormal_set:
                iteration_results[w_] += 1

    # print("step:", t, " sp:", labels, " no_byz: ", no_byz)
    new_param_list = []

    # keep top 10% clients
    thresholds = 0.6

    selected_index = time_filter(iteration_results, t, n, filter_type="cluster_")

    for i in range(n):
        if defence_type == 'fedcut':
            if labels[i] == no_byz and (i not in abnormal_set):
                new_param_list.append(param_list[i] * (1.0 / sum(labels == no_byz)))

    if (t + 1) % 100 == 0:
        log.info("Iteration %02d. all:\n%s " % (t, str(iteration_results)))
        grad_file.write(str(t) + "iteration_all,%s,%s,%s\n" % (defence_type, attack, str(iteration_results)))
        log.info("Iteration %02d. sp:%s no_byz:\n%s" % (t, str(labels), str(no_byz)))
        grad_file.write(
            str(t) + "iteration_sp,%s,%s,%s,nbyz_%s\n" % (defence_type, attack, str(labels), str(no_byz)))

    if len(new_param_list) == 0:
        r_ = np.random.choice(n - 1, 10, replace=False)
        for i in list(r_):
            new_param_list.append(param_list[i] / 10)

    global_update = torch.sum(torch.cat(new_param_list, dim=1), axis=-1)

    return global_update, grad_ag_list, clustering



from sklearn.metrics.pairwise import chi2_kernel, laplacian_kernel, rbf_kernel


def get_max_gap(p, t, log):
    gamma_arr = list(np.arange(1e-8, 1, 1e-8))
    # gamma_arr = [0.0005, 0.001, 0.005, 0.01, 0.02, 0.04, 0.08, 0.1, 0.2, 0.5]
    l = 0
    r = len(gamma_arr) - 1
    # v = np.array(p)[:-1]
    v = np.array(p)
    l_aff_matrix = rbf_kernel(v, gamma=gamma_arr[l])
    l_index, l_v = gap(l_aff_matrix, gamma=gamma_arr[l], log=log)
    r_aff_matrix = rbf_kernel(v, gamma=gamma_arr[r])
    r_index, r_v = gap(r_aff_matrix, gamma=gamma_arr[r], log=log)

    max_gap, max_index, max_aff_matrix = binarySearch(gamma_arr, l, l_index, l_v, l_aff_matrix, r, r_index, r_v,
                                                      r_aff_matrix,
                                                      v, t, log)

    return max_gap, max_index, max_aff_matrix


def binarySearch(arr, l, l_index, l_v, l_aff_matrix, r, r_index, r_v, r_aff_matrix, v, t, log):
    # 基本判断

    if l_index > 0:
        return l_v, l_index, l_aff_matrix
    elif r_index > 0:
        mid = int(l + (r - l) / 2)
        if mid == l:
            return r_v, r_index, r_aff_matrix
        else:
            mid_aff_matrix = rbf_kernel(v, gamma=arr[mid])
            mid_index, mid_v = gap(mid_aff_matrix, gamma=arr[mid], log=log)
            if mid_index > 0 or mid_v < 0.1:
                return binarySearch(arr, l, l_index, l_v, l_aff_matrix, mid, mid_index, mid_v, mid_aff_matrix, v, t,
                                    log)
            else:
                return binarySearch(arr, mid, mid_index, mid_v, mid_aff_matrix, r, r_index, r_v, r_aff_matrix, v, t,
                                    log)
    else:
        return l_v, l_index, l_aff_matrix



def time_filter(iteration_results, t, n, filter_type="cluster"):
    selected_index = []
    if filter_type != "cluster":
       
        thresholds = (sum(iteration_results) / (n * (t + 1))) * 1

        # print("thresholds: ", thresholds)
        weights = calculate_weights(t=t, thresholds=thresholds)
        num_thres = 0
        for k, v in enumerate(iteration_results):
            if v / (t + 1.0) >= thresholds:
                num_thres += 0
                selected_index.append(k)
        # print("new weights", weights)

    else:
        # labels = discretize(np.array(iteration_results).reshape(-1, 1), random_state=0)
        _, labels, _ = k_means(np.array(iteration_results).reshape(-1, 1), 2, random_state=0,
                               n_init=2000)
        labels = list(labels)
        set01 = set(labels)
        dict01 = {}
        for item in set01:
            dict01.update({item: labels.count(item)})
        no_byz = 0
        if len(dict01.keys()) > 1:
            if dict01[no_byz] < dict01[1]:
                no_byz = 1

        for i, label_value in enumerate(labels):
            if label_value == no_byz:
                selected_index.append(i)

    top_percent = 0.1
    if len(selected_index) / n < top_percent:
        selected_index = maxk(iteration_results[:-1], int(top_percent * n))
    return selected_index

def maxk(arraylist, k):
    arraylist = [i for i in arraylist]
    maxlist = []
    maxlist_id = list(range(0, k))
    m = [maxlist, maxlist_id]
    for i in maxlist_id:
        maxlist.append(arraylist[i])
    for i in range(k, len(arraylist)):
        if arraylist[i] > min(maxlist):
            mm = maxlist.index(min(maxlist))
            del m[0][mm]
            del m[1][mm]
            m[0].append(arraylist[i])
            m[1].append(i)
    return maxlist_id

def calculate_weights(t=0, thresholds=1):
    y_pred = [v/(t+1.0) for v in iteration_results]
    for i, v in enumerate(y_pred):
        if v < thresholds:
            y_pred[i] = 0
    sum_pred = sum(y_pred)
    y_pred = [v/(sum_pred + 1e-8) for v in y_pred]
    return y_pred

def fltrust_cos_sim_all_1(param_list):
    # use the last gradient (server update) as the trusted source
    cos_sim_all = []
    abnormal_set = []
    for i in range(len(param_list)):
        baseline = param_list[i].squeeze()
        cos_sim = []

        # compute cos similarity
        j = 0
        for each_param_list in param_list:
            # print("compute cos similarity")
            # print(each_param_list)
            each_param_array = each_param_list.squeeze()

            cos = np.dot(baseline, each_param_array) / (np.linalg.norm(baseline) + 1e-9) / (
                    np.linalg.norm(each_param_array) + 1e-9)
            cos_sim.append(cos.item())
            if cos > 1-1e-4 and i != j:
                abnormal_set += [i, j]
            j+=1

        cos_sim_all.append(cos_sim)
    cos_sim_all = np.array(cos_sim_all)
    return cos_sim_all, list(set(abnormal_set))

def gap(aff_matrix, gamma=0.01, log=None):
    D = np.diag(np.sum(aff_matrix, 0))
    D1 = np.diag(np.sum(aff_matrix, 0) ** (-0.5))
    u, s, v = np.linalg.svd(D1.dot(D - aff_matrix).dot(D1))
    # eigen_gaps = np.diff(s[::-1])[:50]
    eigen_gaps = np.diff(s[::-1])[:50]
    index = np.argmax(eigen_gaps)
    
    # log.info(" eigen gaps%s \n max_gap: %s max_gap value: %s" % (str(eigen_gaps), str(index), str(eigen_gaps[index])))
    return index, eigen_gaps[index]