
# Cluster-Guided and Weight-Decorrelated Contrastive Network for Graph Clustering


-------------

### Overview

<p align = "justify"> 
We propose a Cluster-Guided and Weight-Decorrelated contrastive network (CGWD). 
Specifically, we design a node-similarity preserving encoder that constructs a feature graph as a complementary view to the original graph. This mitigates noise while retaining feature-space similarity, yielding higher-quality positive samples.
Next, clustering information guides the selection of high-confidence intra-cluster centroids as positives and negatives to improve reliability. 
Node-level and cluster-level contrastive losses are then employed to strengthen node discriminability.
Finally, an orthogonal constraint decorrelates encoder weights, reducing feature redundancy and further enhancing node representations.
Extensive experiments on six graph datasets demonstrate that CGWD consistently outperforms state-of-the-art methods on various clustering tasks.

### Quick Start


The code for parameter tuning and execution is as follows:
```
python meta_org1timesWDnorm.py
```
The parameter tuning results will be saved in the folder named "save".

Based on the parameter tuning results, you can run the following code to obtain the final results.
```
python main10times_WDnorm.py
```



### Citation

We made modifications based on the open-source code released by CCGC, and we thank the authors of the following paper for making their source code publicly available.
```
@inproceedings{CCGC,
  title={Cluster-guided Contrastive Graph Clustering Network},
  author={Yang, Xihong and Liu, Yue and Zhou, Sihang and Wang, Siwei and Tu, Wenxuan and Zheng, Qun and Liu, Xinwang and Fang, Liming and Zhu, En},
  booktitle={Proceedings of the AAAI conference on artificial intelligence},
  volume={37},
  number={9},
  pages={10834--10842},
  year={2023}
}
```