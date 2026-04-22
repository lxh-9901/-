"""
特征选择模块 — 对应 MATLAB main.m 特征选择段落

MATLAB 流程:
  1. all_features = [SYall_features PYall_features TF_features]
  2. Spearman 相关系数: corr([all_features, time_stamps], 'Type', 'Spearman')
  3. 筛选正相关特征, 阈值 = mean(正相关系数)
  4. RMS 归一化 → divide_bearing_life (3σ准则) → 生成 RUL
  5. fscmrmr(high_corr_features, discretize(RUL, 2)) → topK 最优特征
"""

import numpy as np
from scipy.stats import spearmanr
from scipy.special import rel_entr


# ──────────────────────────────────────────────
# 1. Spearman 相关系数 (MATLAB corr(..., 'Type', 'Spearman'))
# ──────────────────────────────────────────────
def compute_spearman_correlation(all_features: np.ndarray,
                                 time_stamps: np.ndarray) -> np.ndarray:
    """
    计算每个特征与时间戳之间的 Spearman 秩相关系数.

    Parameters
    ----------
    all_features : (n_samples, n_features)
    time_stamps  : (n_samples,)

    Returns
    -------
    correlations : (n_features,)  每个特征与 time_stamps 的 Spearman ρ
    """
    n_feat = all_features.shape[1]
    correlations = np.zeros(n_feat)
    for i in range(n_feat):
        rho, _ = spearmanr(all_features[:, i], time_stamps)
        correlations[i] = rho if not np.isnan(rho) else 0.0
    return correlations


def select_by_spearman(correlations: np.ndarray):
    """
    MATLAB 逻辑:
        features_idx = find(time_corr > 0)
        correlation_threshold = mean(time_corr(features_idx))
        high_corr_features_idx = find(time_corr >= correlation_threshold)

    Returns
    -------
    threshold       : float
    high_corr_mask  : (n_features,) bool
    """
    pos_mask = correlations > 0
    if not pos_mask.any():
        return 0.0, np.zeros(len(correlations), dtype=bool)
    threshold = float(np.mean(correlations[pos_mask]))
    high_corr_mask = correlations >= threshold
    return threshold, high_corr_mask


# ──────────────────────────────────────────────
# 2. 3σ 准则划分轴承寿命 (MATLAB divide_bearing_life)
# ──────────────────────────────────────────────
def divide_bearing_life_3sigma(rms_norm: np.ndarray):
    """
    对归一化 [0,1] 的 RMS 序列, 用 3σ 准则划分健康/退化阶段.

    MATLAB 逻辑:
        healthy_mean = mean(RMS(1:round(0.2*len)))
        healthy_std  = std(RMS(1:round(0.2*len)))
        threshold    = healthy_mean + 3*healthy_std
        first_unhealthy = first index where RMS > threshold

    Returns
    -------
    healthy_stage       : np.ndarray
    unhealthy_stage     : np.ndarray
    first_unhealthy_idx : int
    """
    n = len(rms_norm)
    if n == 0:
        return np.array([]), np.array([]), 0

    # 以前 20% 数据作为健康基准
    ref_end = max(int(round(0.2 * n)), 1)
    ref_mean = np.mean(rms_norm[:ref_end])
    ref_std = np.std(rms_norm[:ref_end])

    threshold = ref_mean + 3.0 * ref_std

    # 找到第一个超过阈值的点
    exceed = np.where(rms_norm > threshold)[0]
    if len(exceed) == 0:
        # 全程健康
        return rms_norm.copy(), np.array([]), n

    first_unhealthy = int(exceed[0])
    # 确保退化阶段至少有 1 个点
    if first_unhealthy == 0:
        first_unhealthy = 1

    healthy_stage = rms_norm[:first_unhealthy]
    unhealthy_stage = rms_norm[first_unhealthy:]
    return healthy_stage, unhealthy_stage, first_unhealthy


# ──────────────────────────────────────────────
# 3. RUL 生成 (MATLAB: divide_bearing_life → RUL)
# ──────────────────────────────────────────────
def generate_rul_from_rms_3sigma(rms_norm: np.ndarray) -> np.ndarray:
    """
    对应 MATLAB:
        RMS_datas = normalize(RMS_datas, 'range', [0,1]);
        [healthy_stage, unhealthy_stage, ~] = divide_bearing_life(RMS_datas);
        RUL1 = ones(L1, 1);
        for j = 1:L2; RUL2(j) = (L2 - j) / (L2 - 1); end
        RUL = [RUL1; RUL2];
    """
    healthy, unhealthy, _ = divide_bearing_life_3sigma(rms_norm)
    L1 = len(healthy)
    L2 = len(unhealthy)

    rul = np.ones(L1 + L2)
    if L2 > 1:
        for j in range(L2):
            rul[L1 + j] = (L2 - j) / (L2 - 1)
    elif L2 == 1:
        rul[L1] = 0.0
    return rul


# ──────────────────────────────────────────────
# 4. mRMR 特征选择 (MATLAB fscmrmr)
# ──────────────────────────────────────────────
def mrmr_selection(X: np.ndarray, y: np.ndarray,
                   n_selected: int = 5) -> np.ndarray:
    """
    最小冗余最大相关 (mRMR) 特征选择 — 纯 NumPy 实现.
    对应 MATLAB: fscmrmr(high_corr_features, discretize(RUL, 2))

    Parameters
    ----------
    X          : (n_samples, n_features)  候选特征矩阵
    y          : (n_samples,)             离散化标签
    n_selected : int                       选择特征数

    Returns
    -------
    selected_idx : (min(n_selected, n_features),)  选中特征在 X 中的列索引
    """
    n_samples, n_features = X.shape
    n_selected = min(n_selected, n_features)

    if n_features == 0 or n_samples == 0:
        return np.array([], dtype=int)

    # 离散化特征 (等频分箱)
    X_disc = np.zeros_like(X, dtype=int)
    n_bins = min(5, max(2, n_samples // 10))
    for j in range(n_features):
        col = X[:, j]
        if np.std(col) < 1e-12:
            X_disc[:, j] = 0
        else:
            edges = np.percentile(col, np.linspace(0, 100, n_bins + 1))
            edges = np.unique(edges)
            X_disc[:, j] = np.digitize(col, edges[1:-1])

    classes = np.unique(y)
    n_classes = len(classes)

    def _mutual_info(x_disc, y_disc):
        """计算两个离散变量间的互信息"""
        ux = np.unique(x_disc)
        uy = np.unique(y_disc)
        n = len(x_disc)
        mi = 0.0
        for xv in ux:
            for yv in uy:
                p_xy = np.mean((x_disc == xv) & (y_disc == yv))
                p_x = np.mean(x_disc == xv)
                p_y = np.mean(y_disc == yv)
                if p_xy > 0 and p_x > 0 and p_y > 0:
                    mi += p_xy * np.log2(p_xy / (p_x * p_y))
        return mi

    # 计算每个特征与目标的互信息 (相关性)
    relevance = np.zeros(n_features)
    for j in range(n_features):
        relevance[j] = _mutual_info(X_disc[:, j], y)

    # 贪心 mRMR 选择
    selected = []
    available = set(range(n_features))

    for _ in range(n_selected):
        if not available:
            break
        best_score = -np.inf
        best_j = -1
        for j in available:
            rel = relevance[j]
            # 冗余度: 与已选特征的平均互信息
            if selected:
                red = np.mean([_mutual_info(X_disc[:, j], X_disc[:, s])
                               for s in selected])
            else:
                red = 0.0
            score = rel - red
            if score > best_score:
                best_score = score
                best_j = j
        if best_j >= 0:
            selected.append(best_j)
            available.discard(best_j)

    return np.array(selected, dtype=int)


# ──────────────────────────────────────────────
# 5. 构建时间戳 (MATLAB 约定)
# ──────────────────────────────────────────────
def build_time_stamps(n_samples: int,
                      samples_per_csv: list,
                      csv_interval: float,
                      window_size: int) -> np.ndarray:
    """
    对应 MATLAB:
        time_stamps = zeros(n_samples, 1);
        csv_start = csv_i * csv_interval;
        time_stamps(row_idx) = csv_start + w * (window_size/fs);
    
    但 MATLAB 实际仅用 csv_i * csv_interval 作为时间基准.
    这里提供精确版本: csv_start + w * window_duration

    Parameters
    ----------
    n_samples       : 总窗口数
    samples_per_csv : 各 CSV 的原始样本数列表
    csv_interval    : CSV 文件间隔 (秒), MATLAB 默认 60s
    window_size     : 每个窗口的样本数 (如 32768 = 1.28*25600)
    """
    time_stamps = np.zeros(n_samples)
    row_idx = 0
    window_duration = window_size / 25600.0  # 默认 fs=25600; 可扩展

    for csv_i, spc in enumerate(samples_per_csv):
        csv_start = csv_i * csv_interval
        n_win = spc // window_size
        for w in range(n_win):
            if row_idx >= n_samples:
                break
            time_stamps[row_idx] = csv_start + w * window_duration
            row_idx += 1
    return time_stamps


# ──────────────────────────────────────────────
# 6. 完整特征选择流程 (一键调用)
# ──────────────────────────────────────────────
def run_feature_selection(all_features: np.ndarray,
                          rms_raw: np.ndarray,
                          time_stamps: np.ndarray,
                          n_select: int = 5,
                          all_feature_names: list = None):
    """
    完整的特征选择流程, 对应 MATLAB main.m 特征选择段落.

    Returns
    -------
    result : dict
        correlations      : (n_features,) Spearman ρ
        threshold          : float
        high_corr_mask     : (n_features,) bool
        selected_indices   : 在 all_features 中的列索引
        selected_names     : 选中特征名称
        optimal_features   : (n_samples, n_select) 最优特征矩阵
        rul                : (n_samples,) RUL 向量
    """
    n_feat = all_features.shape[1]
    if all_feature_names is None:
        all_feature_names = [f'F{i}' for i in range(n_feat)]

    # Step A: Spearman 相关系数
    correlations = compute_spearman_correlation(all_features, time_stamps)
    threshold, high_corr_mask = select_by_spearman(correlations)
    high_corr_features = all_features[:, high_corr_mask]

    # Step B: RUL 生成 (3σ 准则)
    rms_norm = (rms_raw - rms_raw.min()) / (rms_raw.max() - rms_raw.min() + 1e-12)
    rul = generate_rul_from_rms_3sigma(rms_norm)

    # Step C: mRMR 特征选择
    ml = min(len(high_corr_features), len(rul))
    if ml > 0 and high_corr_features.shape[1] > 0:
        # 离散化 RUL (MATLAB: discretize(RUL, 2))
        rul_disc = np.digitize(rul[:ml], bins=[0.5])
        sel_idx = mrmr_selection(
            high_corr_features[:ml], rul_disc,
            n_selected=min(n_select, high_corr_features.shape[1]))
    else:
        sel_idx = np.array([], dtype=int)

    # Step D: 映射回原始索引
    if len(sel_idx) > 0:
        orig_idx = np.where(high_corr_mask)[0][sel_idx]
        optimal_features = all_features[:, orig_idx]
        sel_names = [all_feature_names[i] if i < len(all_feature_names)
                     else f'F{i}' for i in orig_idx]
    else:
        orig_idx = np.array([], dtype=int)
        optimal_features = np.array([]).reshape(len(all_features), 0)
        sel_names = []

    return {
        'correlations': correlations,
        'threshold': threshold,
        'high_corr_mask': high_corr_mask,
        'high_corr_features': high_corr_features,
        'selected_indices': orig_idx,
        'selected_names': sel_names,
        'optimal_features': optimal_features,
        'rul': rul,
    }
