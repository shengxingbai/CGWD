from utils import *
from tqdm import tqdm
from torch import optim
from model import Encoder_shareWNet
import torch.nn.functional as F
from scipy.sparse import csr_matrix

def trainMopt(pargs):
    # load data
    if pargs.dataset in ["cora", "citeseer"]:
        adj, features, true_labels, idx_train, idx_val, idx_test = load_data(pargs.dataset)
    else:
        features, true_labels, adj = load_graph_data(pargs.dataset)
        adj = csr_matrix(adj, dtype=np.int64)
        features = torch.from_numpy(features.astype(np.float32))
        true_labels = true_labels.astype(np.int64)

    fea_adj = knn_graph(features, pargs.knn)
    fea_adj = csr_matrix(fea_adj)
    fea_adj = fea_adj - sp.dia_matrix((fea_adj.diagonal()[np.newaxis, :], [0]), shape=fea_adj.shape)
    fea_adj.eliminate_zeros()

    # Laplacian Smoothing
    high_adj_norm_s = preprocess_graph(fea_adj, pargs.t, norm='sym', renorm=True)
    high_fea = sp.csr_matrix(features).toarray()
    for a in high_adj_norm_s:
        high_fea = a.dot(high_fea)
    high_fea = torch.FloatTensor(high_fea)

    adj = adj - sp.dia_matrix((adj.diagonal()[np.newaxis, :], [0]), shape=adj.shape)
    adj.eliminate_zeros()

    # Laplacian Smoothing
    adj_norm_s = preprocess_graph(adj, pargs.t, norm='sym', renorm=True)
    smooth_fea = sp.csr_matrix(features).toarray()
    for a in adj_norm_s:
        smooth_fea = a.dot(smooth_fea)
    smooth_fea = torch.FloatTensor(smooth_fea)

    acc_list = []
    nmi_list = []
    ari_list = []
    f1_list = []

    for seed in range(pargs.times):

        setup_seed(seed)

        init_fea = pargs.lamdat * smooth_fea + (1 - pargs.lamdat) * high_fea
        best_acc, best_nmi, best_ari, best_f1, predict_labels, dis = clustering(init_fea, true_labels, pargs.cluster_num)

        # MLP
        model = Encoder_shareWNet(pargs.linlayers, [features.shape[1]] + [pargs.dims])
        optimizer = optim.Adam(model.parameters(), lr=pargs.lr)

        # GPU
        model.to(pargs.device)
        smooth_fea = smooth_fea.to(pargs.device)
        high_fea = high_fea.to(pargs.device)
        sample_size = features.shape[0]
        target = torch.eye(smooth_fea.shape[0]).to(pargs.device)

        for epoch in tqdm(range(pargs.epochs)):
            model.train()
            z1, z2, W = model(smooth_fea, high_fea)
            if epoch > 50:

                high_confidence = torch.min(dis, dim=1).values
                threshold = torch.sort(high_confidence).values[int(len(high_confidence) * pargs.threshold)]
                high_confidence_idx = np.argwhere(high_confidence < threshold)[0]

                # pos samples
                index = torch.tensor(range(smooth_fea.shape[0]), device=pargs.device)[high_confidence_idx]
                y_sam = torch.tensor(predict_labels, device=pargs.device)[high_confidence_idx]
                index = index[torch.argsort(y_sam)]
                class_num = {}

                for label in torch.sort(y_sam).values:
                    label = label.item()
                    if label in class_num.keys():
                        class_num[label] += 1
                    else:
                        class_num[label] = 1
                key = sorted(class_num.keys())
                if len(class_num) < 2:
                    continue

                # WN = F.normalize(W.T, dim=1, p=2)
                # WW = WN.T

                WW = W
                WW = F.normalize(WW, dim=1, p=2)
                z_mat = torch.matmul(WW, WW.T)

                fmi_loss = F.mse_loss(z_mat, torch.eye(WW.shape[0]).to(pargs.device))
                c_loss = loss_dcglori(z1, z2, class_num, key, index, high_confidence_idx, predict_labels, pargs)
                loss = pargs.beta * fmi_loss + c_loss
            else:
                S = z1 @ z2.T
                loss = F.mse_loss(S, target)
            loss.backward(retain_graph=True)
            optimizer.step()

            if epoch % 10 == 0:
                model.eval()
                z1, z2, _ = model(smooth_fea, high_fea)
                hidden_emb = pargs.lamdat * z1 + (1 - pargs.lamdat) * z2
                acc, nmi, ari, f1, predict_labels, dis = clustering(hidden_emb, true_labels, pargs.cluster_num)
                if acc >= best_acc:
                    best_acc = acc
                    best_nmi = nmi
                    best_ari = ari
                    best_f1 = f1

        acc_list.append(best_acc)
        nmi_list.append(best_nmi)
        ari_list.append(best_ari)
        f1_list.append(best_f1)

    acc_list = np.array(acc_list)
    nmi_list = np.array(nmi_list)
    ari_list = np.array(ari_list)
    f1_list = np.array(f1_list)
    print(acc_list.mean(), "±", acc_list.std())
    print(nmi_list.mean(), "±", nmi_list.std())
    print(ari_list.mean(), "±", ari_list.std())
    print(f1_list.mean(), "±", f1_list.std())
    return acc_list.mean() + nmi_list.mean() + ari_list.mean() + f1_list.mean()