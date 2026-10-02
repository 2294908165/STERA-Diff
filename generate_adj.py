import numpy as np
import pandas as pd
import torch
import scipy.sparse as sp
import pickle
from sklearn.metrics.pairwise import haversine_distances


def geographical_distance(x=None, to_rad=True):
    _AVG_EARTH_RADIUS_KM = 6371.0088

    # Extract values of X if it is a DataFrame, else assume it is 2-dim array of lat-lon pairs
    latlon_pairs = x.values if isinstance(x, pd.DataFrame) else x

    # If the input values are in degrees, convert them in radians
    if to_rad:
        latlon_pairs = np.vectorize(np.radians)(latlon_pairs)

    distances = haversine_distances(latlon_pairs) * _AVG_EARTH_RADIUS_KM

    # Cast response
    if isinstance(x, pd.DataFrame):
        res = pd.DataFrame(distances, x.index, x.index)
    else:
        res = distances

    return res


def thresholded_gaussian_kernel(x, theta=None, threshold=None, threshold_on_input=False):
    if theta is None:
        theta = np.std(x)
    weights = np.exp(-np.square(x / theta))
    if threshold is not None:
        mask = x > threshold if threshold_on_input else weights < threshold
        weights[mask] = 0.
    return weights


def get_similarity_AQI(dist, thr=0.1, include_self=False, force_symmetric=False, sparse=False):
    theta = np.std(dist[:36, :36])  # use same theta for both air and air36
    adj = thresholded_gaussian_kernel(dist, theta=theta, threshold=thr)
    if not include_self:
        adj[np.diag_indices_from(adj)] = 0.
    if force_symmetric:
        adj = np.maximum.reduce([adj, adj.T])
    if sparse:
        import scipy.sparse as sps
        adj = sps.coo_matrix(adj)
    return adj


def get_adj_AQI36():
    df = pd.read_csv("./data/pm25/SampleData/pm25_latlng.txt")
    df = df[['latitude', 'longitude']]
    res = geographical_distance(df, to_rad=False).values
    adj = get_similarity_AQI(res)
    return adj


def get_similarity_metrla(thr=0.1, force_symmetric=False, sparse=False):
    dist = np.load('./data/metr_la/metr_la_dist.npy')
    finite_dist = dist.reshape(-1)
    finite_dist = finite_dist[~np.isinf(finite_dist)]
    sigma = finite_dist.std()
    adj = np.exp(-np.square(dist / sigma))
    adj[adj < thr] = 0.
    if force_symmetric:
        adj = np.maximum.reduce([adj, adj.T])
    if sparse:
        import scipy.sparse as sps
        adj = sps.coo_matrix(adj)
    return adj


def load_pkl(pickle_file: str) -> object:
    """Load pickle data.

    Args:
        pickle_file (str): file path

    Returns:
        object: loaded objected
    """

    try:
        with open(pickle_file, "rb") as f:
            pickle_data = pickle.load(f)
    except UnicodeDecodeError:
        with open(pickle_file, "rb") as f:
            pickle_data = pickle.load(f, encoding="latin1")
    except Exception as e:
        print("Unable to load data ", pickle_file, ":", e)
        raise
    return pickle_data


def get_similarity_pemsbay(thr=0.1, force_symmetric=True, sparse=False):
    dist = np.load('./data/pems_bay/pems_bay_dist.npy')
    finite_dist = dist.reshape(-1)
    finite_dist = finite_dist[~np.isinf(finite_dist)]
    sigma = finite_dist.std()
    adj = np.exp(-np.square(dist / sigma))
    adj[adj < thr] = 0.
    if force_symmetric:
        adj = np.maximum.reduce([adj, adj.T])
    if sparse:
        import scipy.sparse as sps
        adj = sps.coo_matrix(adj)
    return adj


def get_similarity_pems04(thr=0.1, force_symmetric=True, sparse=False):
    dist = load_pkl('./data/PEMS04/adj_PEMS04_distance.pkl')
    # 创建一个与 dist 相同大小的掩码，对角线上的值为 False，其他为 True
    non_diagonal_mask = np.ones_like(dist, dtype=bool)
    np.fill_diagonal(non_diagonal_mask, False)
    # 将非对角线上的0值替换为无穷大
    dist[non_diagonal_mask & (dist == 0)] = np.inf
    finite_dist = dist.reshape(-1)
    finite_dist = finite_dist[~np.isinf(finite_dist)]
    sigma = finite_dist.std()
    adj = np.exp(-np.square(dist / sigma))
    adj[adj < thr] = 0.
    if force_symmetric:
        adj = np.maximum.reduce([adj, adj.T])
    if sparse:
        import scipy.sparse as sps
        adj = sps.coo_matrix(adj)
    return adj

def get_similarity_pems08(thr=0.1, force_symmetric=True, sparse=False):
    dist = load_pkl('./data/PEMS08/adj_PEMS08_distance.pkl')
    # 创建一个与 dist 相同大小的掩码，对角线上的值为 False，其他为 True
    non_diagonal_mask = np.ones_like(dist, dtype=bool)
    np.fill_diagonal(non_diagonal_mask, False)
    # 将非对角线上的0值替换为无穷大
    dist[non_diagonal_mask & (dist == 0)] = np.inf
    finite_dist = dist.reshape(-1)
    finite_dist = finite_dist[~np.isinf(finite_dist)]
    sigma = finite_dist.std()
    adj = np.exp(-np.square(dist / sigma))
    adj[adj < thr] = 0.
    if force_symmetric:
        adj = np.maximum.reduce([adj, adj.T])
    if sparse:
        import scipy.sparse as sps
        adj = sps.coo_matrix(adj)
    return adj

# distance

# in Graph-wavenet
def asym_adj(adj):
    adj = sp.coo_matrix(adj)
    rowsum = np.array(adj.sum(1)).flatten()
    d_inv = np.power(rowsum, -1).flatten()
    d_inv[np.isinf(d_inv)] = 0.
    d_mat = sp.diags(d_inv)
    return d_mat.dot(adj).astype(np.float32).todense()


def compute_support_gwn(adj, device=None):
    adj_mx = [asym_adj(adj), asym_adj(np.transpose(adj))]
    support = [torch.tensor(i).to(device) for i in adj_mx]
    return support


def calculate_normalized_laplacian(adj):
    adj = sp.coo_matrix(adj)
    d = np.array(adj.sum(1))
    isolated_point_num = np.sum(np.where(d, 0, 1))
    d_inv_sqrt = np.power(d, -0.5).flatten()
    d_inv_sqrt[np.isinf(d_inv_sqrt)] = 0.
    d_mat_inv_sqrt = sp.diags(d_inv_sqrt)
    normalized_laplacian = sp.eye(adj.shape[0]) - adj.dot(d_mat_inv_sqrt).transpose().dot(d_mat_inv_sqrt).tocoo()
    return normalized_laplacian, isolated_point_num


def cal_lape(adj_mx):
    # 归一化拉普拉斯矩阵
    L, isolated_point_num = calculate_normalized_laplacian(adj_mx)
    # 特征值分解
    EigVal, EigVec = np.linalg.eig(L.toarray())
    # 特征值排序，得到排序索引
    idx = EigVal.argsort()
    # 利用特征值得排序索引对特征值和特征向量排序
    EigVal, EigVec = EigVal[idx], np.real(EigVec[:, idx])
    # 去前 self.lape_dim个特征向量组成道路网络的嵌入 $X_{spe}$
    laplacian_pe = torch.from_numpy(EigVec[:, isolated_point_num + 1: 64 + isolated_point_num + 1]).float()
    laplacian_pe.require_grad = False
    return laplacian_pe


def cal_lape_aqi(adj_mx):
    # 归一化拉普拉斯矩阵
    L, isolated_point_num = calculate_normalized_laplacian(adj_mx)
    # 特征值分解
    EigVal, EigVec = np.linalg.eig(L.toarray())
    # 特征值排序，得到排序索引
    idx = EigVal.argsort()
    # 利用特征值得排序索引对特征值和特征向量排序
    EigVal, EigVec = EigVal[idx], np.real(EigVec[:, idx])
    # 去前 self.lape_dim个特征向量组成道路网络的嵌入 $X_{spe}$
    laplacian_pe = torch.from_numpy(EigVec[:, isolated_point_num + 1: 16 + isolated_point_num + 1]).float()
    laplacian_pe.require_grad = False
    return laplacian_pe

