import argparse
def getParseKNN(dataset, cluster_num, times=1, dcuda="cuda:1"):
    parser = argparse.ArgumentParser()
    parser.add_argument('--times', type=int, default=times, help="run times")
    parser.add_argument('--t', type=int, default=4, help="Number of gnn layers")
    parser.add_argument('--linlayers', type=int, default=1, help="Number of hidden layers")
    parser.add_argument('--knn', type=int, default=10, help="Number of hidden layers")
    parser.add_argument('--epochs', type=int, default=400, help='Number of epochs to train.')
    parser.add_argument('--dims', type=int, default=500, help='feature dim')
    parser.add_argument('--lr', type=float, default=1e-4, help='Initial learning rate.')
    parser.add_argument('--dataset', type=str, default=dataset, help='name of dataset.')
    parser.add_argument('--cluster_num', type=int, default=cluster_num, help='number of cluster.')
    parser.add_argument('--device', type=str, default=dcuda, help='the training device')
    parser.add_argument('--threshold', type=float, default=0.5, help='the threshold of high-confidence')
    parser.add_argument('--alpha', type=float, default=0.5, help='trade-off of loss')
    parser.add_argument('--beta', type=float, default=0.5, help='trade-off of loss')
    parser.add_argument('--lamdat', type=float, default=0.5, help='trade-off of loss')
    return parser.parse_args()

dataParam = {
    "cora":{
        "cluster_num":7,
    },
"citeseer":{
        "cluster_num":6,
    },
"amap":{
        "cluster_num":8,
    },
"bat":{
        "cluster_num":4,
    },
"eat":{
        "cluster_num":4,
    },
"uat":{
        "cluster_num":4,
    },
}