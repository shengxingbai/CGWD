import os
import torch.nn.functional as F
import torch
import random
import numpy as np
import pickle as pkl
import networkx as nx
import scipy.sparse as sp
from sklearn import metrics
from munkres import Munkres
import matplotlib.pyplot as plt
from kmeans_gpu import kmeans
import sklearn.preprocessing as preprocess
from sklearn.metrics import adjusted_rand_score as ari_score
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.metrics.cluster import normalized_mutual_info_score as nmi_score


from time import perf_counter as t

#新增2.1.1构建图中计算两点之间距离的方法
def pairwise_euclidean_distances(x, y):
    x_norm = (x ** 2).sum(1).view(-1, 1)
    y_t = torch.transpose(y, 0, 1)
    y_norm = (y ** 2).sum(1).view(1, -1)
    dist = x_norm + y_norm - 2.0 * torch.mm(x, y_t)
    return torch.clamp(dist, 0.0, np.inf).sqrt()
#新增2.1构件图的方式
def knn_graph(X, k):
    assert k < X.shape[0]
    D = pairwise_euclidean_distances(X, X)
    D.fill_diagonal_(0.0)
    D_low_k, _ = torch.topk(D, k=k, largest=False, dim=-1)
    D_ml_k, _ = torch.max(D_low_k, dim=-1)
    adj = (D - D_ml_k.unsqueeze(dim=-1) <= 0).float().fill_diagonal_(0.0)
    adj = (adj + adj.T) / 2.0
    adj.fill_diagonal_(1.0)
    return adj
def FL_Loss(clusters, h1, h2, centers1, centers2, label, temperature=0.5):
    """
    Feature-level contrastive learning
    """
    loss = 0
    indicator = torch.ones(h1.size(0), clusters).to(h1.device)
    for i in range(clusters):
        indicator[i, label[i]] = 0

    sim_positive1 = torch.exp(torch.mm(h1, h2.T) / temperature)
    sim_negative1 = torch.mul(
        torch.exp(torch.mm(h1, centers2.T) / temperature), indicator)
    loss1 = - torch.log(torch.diagonal(sim_positive1) /
                       (torch.diagonal(sim_positive1) + torch.sum(sim_negative1, dim=1)))

    sim_positive2 = torch.exp(torch.mm(h2, h1.T) / temperature)
    sim_negative2 = torch.mul(
        torch.exp(torch.mm(h2, centers1.T) / temperature), indicator)

    loss2 = - torch.log(torch.diagonal(sim_positive2) /
                        (torch.diagonal(sim_positive2) + torch.sum(sim_negative2, dim=1)))
    loss = (loss1.mean()+loss2.mean())/2
    return loss
def CL_Loss(u1, u2, temperature=0.5):
    """
    cluster-level contrastive learning
    """
    sim_cross1 = torch.exp(torch.mm(u1, u2.T) / temperature)
    sim_cross2 = torch.exp(torch.mm(u2, u1.T) / temperature)

    sim_same1 = torch.exp(torch.mm(u1, u1.T) / temperature)
    sim_same2 = torch.exp(torch.mm(u2, u2.T) / temperature)

    loss = 0
    loss += -torch.log(torch.diagonal(sim_cross1) / torch.sum(sim_cross1, dim=1)
                       ) + (torch.sum(sim_same1, dim=1) - torch.diagonal(sim_same1))
    loss += -torch.log(torch.diagonal(sim_cross2) / torch.sum(sim_cross2, dim=1)
                       ) + (torch.sum(sim_same2, dim=1) - torch.diagonal(sim_same2))

    return loss.mean()

def loss_dcglori(z1, z2, class_num, key, index, high_confidence_idx, predict_labels, pargs):
    centers_1 = torch.tensor([], device=pargs.device)
    centers_2 = torch.tensor([], device=pargs.device)

    for i in range(len(key[:-1]) + 1):
        i = i - 1
        if i == -1:
            now = index[0:class_num[key[0]]]
        else:
            class_num[key[i + 1]] = class_num[key[i]] + class_num[key[i + 1]]
            now = index[class_num[key[i]]:class_num[key[i + 1]]]
        centers_1 = torch.cat([centers_1, torch.mean(z1[now], dim=0).unsqueeze(0)], dim=0)
        centers_2 = torch.cat([centers_2, torch.mean(z2[now], dim=0).unsqueeze(0)], dim=0)

    centers_1 = F.normalize(centers_1, dim=1, p=2)
    centers_2 = F.normalize(centers_2, dim=1, p=2)
    if len(centers_1) == pargs.cluster_num:
        # continue
        fl_loss = FL_Loss(pargs.cluster_num, z1[high_confidence_idx], z2[high_confidence_idx], centers_1, centers_2, predict_labels[high_confidence_idx])
        cl_loss = CL_Loss(centers_1, centers_2, temperature=0.5)

        loss = fl_loss + pargs.alpha * cl_loss
    else:
        new_label = []
        nldict = {}
        ib = 0
        for i in predict_labels[high_confidence_idx]:
            if i in nldict:
                continue
            else:
                nldict[i] = ib
                ib = ib + 1
        for i in predict_labels[high_confidence_idx]:
            new_label.append(nldict[i])
        fl_loss = FL_Loss(len(centers_1), z1[high_confidence_idx], z2[high_confidence_idx], centers_1, centers_2, np.array(new_label))
        cl_loss = CL_Loss(centers_1, centers_2, temperature=0.5)
        loss = fl_loss + pargs.alpha * cl_loss
    return loss

def loss_dcgloriNalpha(z1, z2, class_num, key, index, high_confidence_idx, predict_labels, pargs):
    centers_1 = torch.tensor([], device=pargs.device)
    centers_2 = torch.tensor([], device=pargs.device)

    for i in range(len(key[:-1]) + 1):
        i = i - 1
        if i == -1:
            now = index[0:class_num[key[0]]]
        else:
            class_num[key[i + 1]] = class_num[key[i]] + class_num[key[i + 1]]
            now = index[class_num[key[i]]:class_num[key[i + 1]]]
        centers_1 = torch.cat([centers_1, torch.mean(z1[now], dim=0).unsqueeze(0)], dim=0)
        centers_2 = torch.cat([centers_2, torch.mean(z2[now], dim=0).unsqueeze(0)], dim=0)

    centers_1 = F.normalize(centers_1, dim=1, p=2)
    centers_2 = F.normalize(centers_2, dim=1, p=2)
    if len(centers_1) == pargs.cluster_num:
        # continue
        fl_loss = FL_Loss(pargs.cluster_num, z1[high_confidence_idx], z2[high_confidence_idx], centers_1, centers_2, predict_labels[high_confidence_idx])
        cl_loss = CL_Loss(centers_1, centers_2, temperature=0.5)

        loss = fl_loss + cl_loss
    else:
        new_label = []
        nldict = {}
        ib = 0
        for i in predict_labels[high_confidence_idx]:
            if i in nldict:
                continue
            else:
                nldict[i] = ib
                ib = ib + 1
        for i in predict_labels[high_confidence_idx]:
            new_label.append(nldict[i])
        fl_loss = FL_Loss(len(centers_1), z1[high_confidence_idx], z2[high_confidence_idx], centers_1, centers_2, np.array(new_label))
        cl_loss = CL_Loss(centers_1, centers_2, temperature=0.5)
        loss = fl_loss +cl_loss
    return loss

def loss_dcglFL(z1, z2, class_num, key, index, high_confidence_idx, predict_labels, pargs):
    centers_1 = torch.tensor([], device=pargs.device)
    centers_2 = torch.tensor([], device=pargs.device)

    for i in range(len(key[:-1]) + 1):
        i = i - 1
        if i == -1:
            now = index[0:class_num[key[0]]]
        else:
            class_num[key[i + 1]] = class_num[key[i]] + class_num[key[i + 1]]
            now = index[class_num[key[i]]:class_num[key[i + 1]]]
        centers_1 = torch.cat([centers_1, torch.mean(z1[now], dim=0).unsqueeze(0)], dim=0)
        centers_2 = torch.cat([centers_2, torch.mean(z2[now], dim=0).unsqueeze(0)], dim=0)

    centers_1 = F.normalize(centers_1, dim=1, p=2)
    centers_2 = F.normalize(centers_2, dim=1, p=2)
    if len(centers_1) == pargs.cluster_num:
        # continue
        fl_loss = FL_Loss(pargs.cluster_num, z1[high_confidence_idx], z2[high_confidence_idx], centers_1, centers_2, predict_labels[high_confidence_idx])
        # cl_loss = CL_Loss(centers_1, centers_2, temperature=0.5)

        loss = fl_loss #+ pargs.alpha * cl_loss
    else:
        new_label = []
        nldict = {}
        ib = 0
        for i in predict_labels[high_confidence_idx]:
            if i in nldict:
                continue
            else:
                nldict[i] = ib
                ib = ib + 1
        for i in predict_labels[high_confidence_idx]:
            new_label.append(nldict[i])
        fl_loss = FL_Loss(len(centers_1), z1[high_confidence_idx], z2[high_confidence_idx], centers_1, centers_2, np.array(new_label))
        # cl_loss = CL_Loss(centers_1, centers_2, temperature=0.5)
        loss = fl_loss #+ pargs.alpha * cl_loss
    return loss

def loss_dcglCL(z1, z2, class_num, key, index, high_confidence_idx, predict_labels, pargs):
    centers_1 = torch.tensor([], device=pargs.device)
    centers_2 = torch.tensor([], device=pargs.device)

    for i in range(len(key[:-1]) + 1):
        i = i - 1
        if i == -1:
            now = index[0:class_num[key[0]]]
        else:
            class_num[key[i + 1]] = class_num[key[i]] + class_num[key[i + 1]]
            now = index[class_num[key[i]]:class_num[key[i + 1]]]
        centers_1 = torch.cat([centers_1, torch.mean(z1[now], dim=0).unsqueeze(0)], dim=0)
        centers_2 = torch.cat([centers_2, torch.mean(z2[now], dim=0).unsqueeze(0)], dim=0)

    centers_1 = F.normalize(centers_1, dim=1, p=2)
    centers_2 = F.normalize(centers_2, dim=1, p=2)
    if len(centers_1) == pargs.cluster_num:
        # continue
        # fl_loss = FL_Loss(pargs.cluster_num, z1[high_confidence_idx], z2[high_confidence_idx], centers_1, centers_2, predict_labels[high_confidence_idx])
        cl_loss = CL_Loss(centers_1, centers_2, temperature=0.5)

        loss =  cl_loss
    else:
        new_label = []
        nldict = {}
        ib = 0
        for i in predict_labels[high_confidence_idx]:
            if i in nldict:
                continue
            else:
                nldict[i] = ib
                ib = ib + 1
        for i in predict_labels[high_confidence_idx]:
            new_label.append(nldict[i])
        # fl_loss = FL_Loss(len(centers_1), z1[high_confidence_idx], z2[high_confidence_idx], centers_1, centers_2, np.array(new_label))
        cl_loss = CL_Loss(centers_1, centers_2, temperature=0.5)
        loss =  cl_loss
    return loss

def sample_graph_own(dataset, feature, edge_index, remove_pct, k=None, savepath = 'load_data'):
    edges_index = np.asarray(edge_index).T   # ndarray: (m, 2) cora: (10556, 2)
    n = feature.shape[0]

    G = nx.Graph()
    G.add_edges_from(edges_index)
    nodelist = [node for node in range(n)]
    G.add_nodes_from(nodelist)
    print('There are %d nodes.' % G.number_of_nodes())  # n_nodes = G.number_of_nodes()
    print('There are %d edges.' % G.number_of_edges())  # n_edges = G.number_of_edges()
    g_edges = np.asarray(G.edges)


    # compute edge betweenness and save for time consuming
    if k:
        if os.path.exists('{}/ebc_{}_{}knn.npy'.format(savepath, dataset, k)):
            print("Loading edge betweenness of knn graph.....")
            edge_b = np.load('{}/ebc_{}_{}knn.npy'.format(savepath, dataset, k), allow_pickle=True).item()
        else:
            start = t()
            edge_b = nx.edge_betweenness_centrality(G)
            print("compute edge betweenness of {}nn-graph cost time {}\n".format(k, (t() - start)))
            np.save('{}/ebc_{}_{}knn'.format(savepath, dataset, k), edge_b)
    else:
        if os.path.exists('{}/ebc_{}.npy'.format(savepath, dataset)):
            print("Loading edge betweenness.....")
            edge_b = np.load('{}/ebc_{}.npy'.format(savepath, dataset), allow_pickle=True).item()
        else:
            start = t()
            edge_b = nx.edge_betweenness_centrality(G)
            print("compute edge betweenness cost time {}\n".format(t() - start))
            np.save('{}/ebc_{}'.format(savepath, dataset), edge_b)

    eb_value = [value for key, value in edge_b.items()]

    if remove_pct:
        n_remove = int(G.number_of_edges() * remove_pct)
        eb_probs = np.array(eb_value)
        e_index_remove = np.argpartition(eb_probs, -n_remove)[-n_remove:]

        mask = np.ones(len(g_edges), dtype=bool)
        mask[e_index_remove] = False
        edges_new = g_edges[mask]   # array
    else:
        edges_new = g_edges

    G_new = nx.Graph()
    G_new.add_edges_from(edges_new)
    G_new.add_nodes_from(nodelist)
    edge_new = nx.to_numpy_array(G_new)
    return edge_new

def sample_mask(idx, l):
    """Create mask."""
    mask = np.zeros(l)
    mask[idx] = 1
    return np.array(mask, dtype=bool)


def load_data(dataset, folder="../dataclu/"):
    # load the data: x, tx, allx, graph
    names = ['x', 'y', 'tx', 'ty', 'allx', 'ally', 'graph']
    objects = []
    if dataset == 'wiki':
        adj, features, label = load_wiki()
        return adj, features, label, 0, 0, 0

    for i in range(len(names)):
        '''
        fix Pickle incompatibility of numpy arrays between Python 2 and 3
        https://stackoverflow.com/questions/11305790/pickle-incompatibility-of-numpy-arrays-between-python-2-and-3
        '''
        with open(folder+"/ind.{}.{}".format(dataset, names[i]), 'rb') as rf:
            u = pkl._Unpickler(rf)
            u.encoding = 'latin1'
            cur_data = u.load()
            objects.append(cur_data)
        # objects.append(
        #     pkl.load(open("data/ind.{}.{}".format(dataset, names[i]), 'rb')))
    x, y, tx, ty, allx, ally, graph = tuple(objects)
    test_idx_reorder = parse_index_file(
        folder+"/ind.{}.test.index".format(dataset))
    test_idx_range = np.sort(test_idx_reorder)

    if dataset == 'citeseer':
        # Fix citeseer dataset (there are some isolated nodes in the graph)
        # Find isolated nodes, add them as zero-vecs into the right position
        test_idx_range_full = range(
            min(test_idx_reorder), max(test_idx_reorder) + 1)
        tx_extended = sp.lil_matrix((len(test_idx_range_full), x.shape[1]))
        tx_extended[test_idx_range - min(test_idx_range), :] = tx
        tx = tx_extended
        ty_extended = np.zeros((len(test_idx_range_full), y.shape[1]))
        ty_extended[test_idx_range - min(test_idx_range), :] = ty
        ty = ty_extended

    features = sp.vstack((allx, tx)).tolil()
    features[test_idx_reorder, :] = features[test_idx_range, :]
    features = torch.FloatTensor(np.array(features.todense()))
    adj = nx.adjacency_matrix(nx.from_dict_of_lists(graph))

    labels = np.vstack((ally, ty))
    labels[test_idx_reorder, :] = labels[test_idx_range, :]

    idx_test = test_idx_range.tolist()
    idx_train = range(len(y))
    idx_val = range(len(y), len(y) + 500)

    train_mask = sample_mask(idx_train, labels.shape[0])
    val_mask = sample_mask(idx_val, labels.shape[0])
    test_mask = sample_mask(idx_test, labels.shape[0])

    y_train = np.zeros(labels.shape)
    y_val = np.zeros(labels.shape)
    y_test = np.zeros(labels.shape)
    y_train[train_mask, :] = labels[train_mask, :]
    y_val[val_mask, :] = labels[val_mask, :]
    y_test[test_mask, :] = labels[test_mask, :]

    return adj, features, np.argmax(labels, 1), idx_train, idx_val, idx_test

def parse_index_file(filename):
    index = []
    for line in open(filename):
        index.append(int(line.strip()))
    return index


def sparse_to_tuple(sparse_mx):
    if not sp.isspmatrix_coo(sparse_mx):
        sparse_mx = sparse_mx.tocoo()
    coords = np.vstack((sparse_mx.row, sparse_mx.col)).transpose()
    values = sparse_mx.data
    shape = sparse_mx.shape
    return coords, values, shape


def decompose(adj, dataset, norm='sym', renorm=True):
    adj = sp.coo_matrix(adj)
    ident = sp.eye(adj.shape[0])
    if renorm:
        adj_ = adj + ident
    else:
        adj_ = adj

    rowsum = np.array(adj_.sum(1))

    if norm == 'sym':
        degree_mat_inv_sqrt = sp.diags(np.power(rowsum, -0.5).flatten())
        adj_normalized = adj_.dot(degree_mat_inv_sqrt).transpose().dot(degree_mat_inv_sqrt).tocoo()
        laplacian = ident - adj_normalized
    evalue, evector = np.linalg.eig(laplacian.toarray())
    np.save(dataset + ".npy", evalue)
    print(max(evalue))
    exit(1)
    fig = plt.figure()
    ax = fig.add_subplot(1, 1, 1)
    n, bins, patches = ax.hist(evalue, 50, facecolor='g')
    plt.xlabel('Eigenvalues')
    plt.ylabel('Frequncy')
    fig.savefig("eig_renorm_" + dataset + ".png")


def preprocess_graph(adj, layer, norm='sym', renorm=True):
    adj = sp.coo_matrix(adj)
    ident = sp.eye(adj.shape[0])
    if renorm:
        adj_ = adj + ident
    else:
        adj_ = adj

    rowsum = np.array(adj_.sum(1))

    if norm == 'sym':
        degree_mat_inv_sqrt = sp.diags(np.power(rowsum, -0.5).flatten())
        adj_normalized = adj_.dot(degree_mat_inv_sqrt).transpose().dot(degree_mat_inv_sqrt).tocoo()
        laplacian = ident - adj_normalized
    elif norm == 'left':
        degree_mat_inv_sqrt = sp.diags(np.power(rowsum, -1.).flatten())
        adj_normalized = degree_mat_inv_sqrt.dot(adj_).tocoo()
        laplacian = ident - adj_normalized

    # reg = [2 / 3] * (layer)
    reg = [1] * (layer)

    adjs = []
    for i in range(len(reg)):
        adjs.append(ident - (reg[i] * laplacian))

    return adjs


def laplacian(adj):
    rowsum = np.array(adj.sum(1))
    degree_mat = sp.diags(rowsum.flatten())
    lap = degree_mat - adj
    return torch.FloatTensor(lap.toarray())


def sparse_mx_to_torch_sparse_tensor(sparse_mx):
    """Convert a scipy sparse matrix to a torch sparse tensor."""
    sparse_mx = sparse_mx.tocoo().astype(np.float32)
    indices = torch.from_numpy(
        np.vstack((sparse_mx.row, sparse_mx.col)).astype(np.int64))
    values = torch.from_numpy(sparse_mx.data)
    shape = torch.Size(sparse_mx.shape)
    return torch.sparse.FloatTensor(indices, values, shape)


def get_roc_score(emb, adj_orig, edges_pos, edges_neg):
    def sigmoid(x):
        return 1 / (1 + np.exp(-x))

    # Predict on test set of edges
    adj_rec = np.dot(emb, emb.T)
    preds = []
    pos = []
    for e in edges_pos:
        preds.append(sigmoid(adj_rec[e[0], e[1]]))
        pos.append(adj_orig[e[0], e[1]])

    preds_neg = []
    neg = []
    for e in edges_neg:
        preds_neg.append(sigmoid(adj_rec[e[0], e[1]]))
        neg.append(adj_orig[e[0], e[1]])

    preds_all = np.hstack([preds, preds_neg])
    labels_all = np.hstack([np.ones(len(preds)), np.zeros(len(preds))])
    roc_score = roc_auc_score(labels_all, preds_all)
    ap_score = average_precision_score(labels_all, preds_all)

    return roc_score, ap_score


def cluster_acc(y_true, y_pred):
    """
    calculate clustering acc and f1-score
    Args:
        y_true: the ground truth
        y_pred: the clustering id

    Returns: acc and f1-score
    """
    y_true = y_true - np.min(y_true)
    l1 = list(set(y_true))
    num_class1 = len(l1)
    l2 = list(set(y_pred))
    num_class2 = len(l2)
    ind = 0
    if num_class1 != num_class2:
        for i in l1:
            if i in l2:
                pass
            else:
                y_pred[ind] = i
                ind += 1
    l2 = list(set(y_pred))
    numclass2 = len(l2)
    if num_class1 != numclass2:
        print('error')
        return
    cost = np.zeros((num_class1, numclass2), dtype=int)
    for i, c1 in enumerate(l1):
        mps = [i1 for i1, e1 in enumerate(y_true) if e1 == c1]
        for j, c2 in enumerate(l2):
            mps_d = [i1 for i1 in mps if y_pred[i1] == c2]
            cost[i][j] = len(mps_d)
    m = Munkres()
    cost = cost.__neg__().tolist()
    indexes = m.compute(cost)
    new_predict = np.zeros(len(y_pred))
    for i, c in enumerate(l1):
        c2 = l2[indexes[i][1]]
        ai = [ind for ind, elm in enumerate(y_pred) if elm == c2]
        new_predict[ai] = c
    acc = metrics.accuracy_score(y_true, new_predict)
    f1_macro = metrics.f1_score(y_true, new_predict, average='macro')
    return acc, f1_macro


def eva(y_true, y_pred, show_details=True):
    """
    evaluate the clustering performance
    Args:
        y_true: the ground truth
        y_pred: the predicted label
        show_details: if print the details
    Returns: None
    """
    acc, f1 = cluster_acc(y_true, y_pred)
    nmi = nmi_score(y_true, y_pred, average_method='arithmetic')
    ari = ari_score(y_true, y_pred)
    if show_details:
        print(':acc {:.4f}'.format(acc), ', nmi {:.4f}'.format(nmi), ', ari {:.4f}'.format(ari),
              ', f1 {:.4f}'.format(f1))
    return acc, nmi, ari, f1


def load_graph_data(dataset_name, show_details=False, folder="../dataclu/"):
    """
    load graph data
    :param dataset_name: the name of the dataset
    :param show_details: if show the details of dataset
    - dataset name
    - features' shape
    - labels' shape
    - adj shape
    - edge num
    - category num
    - category distribution
    :return: the features, labels and adj
    """
    load_path = folder + dataset_name + "/" + dataset_name
    feat = np.load(load_path+"_feat.npy", allow_pickle=True)
    label = np.load(load_path+"_label.npy", allow_pickle=True)
    adj = np.load(load_path+"_adj.npy", allow_pickle=True)
    if show_details:
        print("++++++++++++++++++++++++++++++")
        print("---details of graph dataset---")
        print("++++++++++++++++++++++++++++++")
        print("dataset name:   ", dataset_name)
        print("feature shape:  ", feat.shape)
        print("label shape:    ", label.shape)
        print("adj shape:      ", adj.shape)
        print("undirected edge num:   ", int(np.nonzero(adj)[0].shape[0]/2))
        print("category num:          ", max(label)-min(label)+1)
        print("category distribution: ")
        for i in range(max(label)+1):
            print("label", i, end=":")
            print(len(label[np.where(label == i)]))
        print("++++++++++++++++++++++++++++++")

    return feat, label, adj


def normalize_adj(adj, self_loop=True, symmetry=False):
    """
    normalize the adj matrix
    :param adj: input adj matrix
    :param self_loop: if add the self loop or not
    :param symmetry: symmetry normalize or not
    :return: the normalized adj matrix
    """
    # add the self_loop
    if self_loop:
        adj_tmp = adj + np.eye(adj.shape[0])
    else:
        adj_tmp = adj

    # calculate degree matrix and it's inverse matrix
    d = np.diag(adj_tmp.sum(0))
    d_inv = np.linalg.inv(d)

    # symmetry normalize: D^{-0.5} A D^{-0.5}
    if symmetry:
        sqrt_d_inv = np.sqrt(d_inv)
        norm_adj = np.matmul(np.matmul(sqrt_d_inv, adj_tmp), adj_tmp)

    # non-symmetry normalize: D^{-1} A
    else:
        norm_adj = np.matmul(d_inv, adj_tmp)

    return norm_adj


def setup_seed(seed):
    """
    setup random seed to fix the result
    Args:
        seed: random seed
    Returns: None
    """
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def clustering(feature, true_labels, cluster_num):
    predict_labels, dis, initial = kmeans(X=feature, num_clusters=cluster_num, distance="euclidean", device="cuda")
    acc, nmi, ari, f1 = eva(true_labels, predict_labels.numpy(), show_details=False)
    return 100 * acc, 100 * nmi, 100 * ari, 100 * f1, predict_labels.numpy(),dis