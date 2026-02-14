import codecs
import datetime
from os.path import join
import numpy
from hyperopt import fmin, rand, tpe, space_eval, Trials, partial
from PREFix import DcuList
from trainMoptWDnorm import trainMopt
from paramData import dataParam, getParseKNN
from mainutils import spaceKNNTr, CSWDstr, SAVEPath, dataList
from functools import partial as parti
spaceStr = spaceKNNTr
saveStr = CSWDstr

intcuda = 0
import torch.cuda
torch.cuda.set_device(intcuda)
def metamain(args, dataset, cluster_num):

    pargs = getParseKNN(dataset, cluster_num, dcuda=DcuList[intcuda])
    pargs.alpha = args["alpha"]
    pargs.lr = args["lr"]
    pargs.t = args["t"]
    pargs.threshold = args["threshold"]

    pargs.knn = args["knn"]
    pargs.beta = args["beta"]
    pargs.lamdat = args["lamdat"]

    pargs.dataset = dataset
    avgDataF1 = trainMopt(pargs)
    print(avgDataF1)
    return -avgDataF1

if __name__ == "__main__":

    for dataset in dataList:
        print(dataset)
        cluster_num = dataParam[dataset]["cluster_num"]
        obj_metamain = parti(metamain, dataset=dataset, cluster_num=cluster_num)
        max_evals = 200
        allstart = datetime.datetime.now()
        algo = partial(tpe.suggest, n_startup_jobs=4)
        trials = Trials()
        best = fmin(obj_metamain, spaceStr, algo=algo, trials=trials, max_evals=max_evals, rstate=numpy.random.default_rng(seed=0))
        wf = codecs.open(join(SAVEPath, saveStr+dataset), 'w', encoding='utf-8')
        for t in trials.trials:
            result = t['result']
            if result is not None:
                line = "Params:"+ str(t['misc']['vals']) +"acc:"+ str(result['loss'])+"\n"
                wf.write(line)
        allend = datetime.datetime.now()
        allevaltime = allend - allstart
        wf.write('Param Times:'+str(allevaltime))
        wf.write("Best Param:"+str(best))
        wf.flush()
        wf.close()