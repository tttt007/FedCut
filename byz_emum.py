from enum import Enum


class Defence(Enum):
    GRAPH_2 = "fedcut"
    

class ATTACK(Enum):
    ALL_ONES = "all_ones"
    SIGN_FLIPPING = "sign_flipping"


class TRAIN_MODEL(Enum):
    LR = "lr"

class DATASET(Enum):
    MNIST = "mnist"

class CONFIG:
    NON_IID_DEGREE = [0.5, 0.1, 0.05]
    DP_DELRA = [0.1, 0.01, 0.001]
    DP_C = 32