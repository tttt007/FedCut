import math
import torch
from byz_emum import ATTACK
import numpy as np
from copy import deepcopy
import time
import numpy as np
import random

from scipy.stats import norm
import copy as cp


def sign_flipping_attack(param_list, n, f):
    # 遍历最后 f 个恶意节点
    # 范围通常是 [n-f, n)，即最后 f 个
    for mac in range(n - f-1, n-1):
        # 将参数符号取反
        param_list[mac] = -param_list[mac]
    return param_list


def all_ones_attack(param_list, n, f):
    """
    All Ones Attack: 将恶意节点的参数/梯度全部替换为 1。
    有时为了破坏性更强，也可以设置为 -1 或者乘上一个系数。
    """
    # 遍历最后 f 个恶意节点
    for mac in range(n - f -1, n-1):
        # 将该节点的参数全部置为 1，保持形状不变
        param_list[mac] = torch.ones_like(param_list[mac])
        
    return param_list


