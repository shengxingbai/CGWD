import re
import json
import os
from hyperopt import hp
from PREFix import deviceID

# 设定要搜索的文件夹路径
SAVEPath = "./save/"
KNNSM = "_sm9_"
knnSpace = [20, 30, 40, 50, 60]

CSWDstr = "hyperMod"+deviceID+"_KNN"+KNNSM+"shareTr_DCGL_IdenWTFmiIJ22norm_"

spaceKNNTr = {
    'alpha': hp.choice('alpha', [0.01, 0.1, 1, 10, 100]),  #0.05 0.5 5 50 500
    'lr': hp.choice('lr', [1e-6, 1e-5, 1e-4, 1e-3, 1e-2]),
    't': hp.choice('t', [2, 4, 6, 8, 10]), #3 4 5 6 7
    'threshold': hp.choice('threshold', [0.1, 0.3, 0.5, 0.7, 0.9]),
    'knn': hp.choice('knn', knnSpace),
    'beta': hp.choice('beta', [0.01, 0.1, 1, 10, 100]),
    'lamdat': hp.choice('lamdat', [0.1, 0.3, 0.5, 0.7, 0.9]),
             }

spaceT = {
    'alpha':[0.01, 0.1, 1, 10, 100],
    'beta':[0.01, 0.1, 1, 10, 100],
    'lamda':[0.01, 0.1, 1, 10, 100],
    'lr':[1e-6, 1e-5, 1e-4, 1e-3, 1e-2],
    't':[2, 4, 6, 8, 10],
    'threshold': [0.1, 0.3, 0.5, 0.7, 0.9],
    'knn':knnSpace,
    'lamdat': [0.1, 0.3, 0.5, 0.7, 0.9],
}

# 要搜索的文件名部分
dataList = ["amap", "bat", "citeseer", "cora", "eat", "uat"]

def getParamValue(paramStr):

    # 使用正则表达式提取字典部分
    match = re.search(r"Best Param:(\{.*?\})", paramStr)
    if match:
        # 提取匹配的字符串
        param_str = match.group(1)
        # 将单引号替换为双引号，以符合json格式
        param_str = param_str.replace("'", '"')
        # 使用json.loads转换为字典
        params_dict = json.loads(param_str)
    else:
        params_dict = {}

    paramVaule = {}
    for pkey in params_dict:
        pvalue = spaceT[pkey][params_dict[pkey]]
        paramVaule[pkey] = pvalue
        # print(pkey+"--"+str(pvalue))
    return paramVaule

def getPapramStr(search_string, dataList, folder_path=SAVEPath):

    paramStrDict = {}
    for dataset in dataList:

        # 遍历文件夹中的所有文件
        for filename in os.listdir(folder_path):
            if search_string+dataset in filename:
                # 构建完整的文件路径
                file_path = os.path.join(folder_path, filename)
                try:
                    with open(file_path, 'r') as file:
                        # 读取文件的最后一行
                        # 将文件指针移动到文件的末尾
                        file.seek(0, os.SEEK_END)
                        # 从文件末尾开始，逐行向上查找，直到找到第一个换行符
                        position = file.tell()
                        while position >= 0 and file.read(1) != '\n':
                            position = file.tell()
                            file.seek(position - 2, os.SEEK_SET)
                        # 读取最后一行
                        last_line = file.readline()
                        # print(f"Last line of {filename}: {last_line}")
                        paramStrDict[dataset] = last_line
                except Exception as e:
                    print(f"Error reading {filename}: {e}")
    return paramStrDict

if __name__=="__main__":
    paramStr = "Param Times:0:36:51.560012Best Param:{'RXH_w': 0, 'RXH_w1': 0, 'RXH_w2': 4, 'alpha': 3, 'lr': 0, 't': 1, 'threshold': 3}"
    print(getParamValue(paramStr))

    search_string = 'hyper_beta_org1times_'
    paramStrDict = getPapramStr(folder_path, search_string, dataList)
    print(paramStrDict)
