from PREFix import DevicePfix
from mainutils import getParamValue, getPapramStr, dataList, CSWDstr
from trainMoptWDnorm import trainMopt
from paramData import dataParam, getParseKNN

cudaint = 1

import torch.cuda
torch.cuda.set_device(cudaint)
def eval_auto(dataset, paramstr):
    cluster_num = dataParam[dataset]["cluster_num"]
    pargs = getParseKNN(dataset, cluster_num, times=10, dcuda="cuda:"+str(cudaint))
    paramValue = getParamValue(paramstr)
    print(dataset + DevicePfix + str(paramValue))
    pargs.alpha = paramValue["alpha"]
    pargs.lr = paramValue["lr"]
    pargs.t = paramValue["t"]
    pargs.threshold = paramValue["threshold"]
    pargs.knn = paramValue["knn"]
    pargs.beta = paramValue["beta"]
    pargs.lamdat = paramValue["lamdat"]
    pargs.dataset = dataset
    avgDataF1 = trainMopt(pargs)
    return avgDataF1

def main():
    search_string = CSWDstr#+"tt"
    paramDict = getPapramStr(search_string, dataList)
    for dataset in paramDict:
        paramstr = paramDict[dataset]
        avgDataF1 = eval_auto(dataset, paramstr)
        print(dataset+DevicePfix+str(avgDataF1))

if __name__ == "__main__":

    main()