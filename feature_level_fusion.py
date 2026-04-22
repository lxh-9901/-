"""
特征级融合模块 - 基于MATLAB参考实现
====================================
参考论文方法实现：
1. 数据预处理（滑动窗口 + 离群点检测 + LR-WDSC整流）
2. 多域特征提取（时域 + 频域 + 时频域）
3. 斯皮尔曼相关系数特征过滤
4. mRMR特征选择
5. 随机森林加权融合构建健康指标
6. 单调性评估

适配数据集：XJTU-SY轴承退化数据集
"""

import numpy as np
import pandas as pd
from pathlib import Path
from scipy.signal import stft
from scipy.stats import spearmanr
import warnings

# 可选依赖
try:
    from sklearn.ensemble import RandomForestRegressor
    HAS_SKLEARN = True
except ImportError:
    HAS_SKLEARN = False

# 特征选择模块 (对照 MATLAB main.m)
from utils.feature_selection import (
    compute_spearman_correlation as _fs_compute_spearman,
    select_by_spearman as _fs_select_by_spearman,
    mrmr_selection as _fs_mrmr,
    divide_bearing_life_3sigma,
    generate_rul_from_rms_3sigma,
)

# ── 常量定义 ──────────────────────────────────────────────────────────────
# 严格按照MATLAB fdc.m代码参数设置
# XJTU-SY 数据集参数
XJTU_SY_SAMPLE_RATE = 25600  # Hz (MATLAB: sample_rate = 25600)
XJTU_SY_WINDOW_TIME = 1.28   # 每窗口时间(s) (MATLAB: window_time = 1.28)
# MATLAB: window_size = round(window_time * sample_rate) = round(1.28 * 25600) = 32768
XJTU_SY_WINDOW_SIZE = round(XJTU_SY_WINDOW_TIME * XJTU_SY_SAMPLE_RATE)  # 32768点
# MATLAB: overlap = floor(window_size * 0.5) = floor(32768 * 0.5) = 16384
XJTU_SY_OVERLAP = round(XJTU_SY_WINDOW_SIZE * 0.5)  # 50%重叠 = 16384点

# 时域特征名称 (16个)
TIME_DOMAIN_NAMES = [
    'Mean', 'RMS', 'RAV', 'AM', 'S', 'K', 'Var', 'Max',
    'Min', 'P-P', 'SH', 'IP', 'CF', 'Ce', 'K_3', 'K_4'
]

# 频域特征名称 (12个，对应fdc.m输出 p1-p11 + p13，跳过p12)
FREQ_DOMAIN_NAMES = [
    'P_1', 'P_2', 'P_3', 'P_4', 'P_5', 'P_6',
    'P_7', 'P_8', 'P_9', 'P_10', 'P_11', 'P_13'
]

# 时频域特征名称 (6个)
TF_NAMES = ['SE', 'SC', 'SBW', 'SF', 'TSE', 'SFx']

MULTI_DOMAIN_NAMES = TIME_DOMAIN_NAMES + FREQ_DOMAIN_NAMES + TF_NAMES


# ═══════════════════════════════════════════════════════════════════════════
# 1. 数据预处理函数
# ═══════════════════════════════════════════════════════════════════════════

def preprocess_signal(data, sample_rate=25600, window_time=1.28, outlier_threshold=3.0,
                      return_intermediate=False):
    """
    数据预处理：滑动窗口 + 离群点检测 + 线性插值 + LR-WDSC整流

    严格对应 MATLAB main.m 第 47-76 行 + LR_WDSC 部分:
    - window_size = round(1.28 * 25600) = 32768
    - overlap = floor(window_size * 0.5) = 16384 (MATLAB用floor)
    - 3σ 判断 → NaN → fillmissing('linear') → LR_WDSC

    Parameters
    ----------
    data : 1-D array
        原始振动信号
    sample_rate : int
        采样频率 (Hz)
    window_time : float
        滑动窗口时间长度 (s)
    outlier_threshold : float
        离群点检测阈值 (默认为3σ)
    return_intermediate : bool
        如果 True, 返回 (data_filt, data_after_3sigma, lr_wdsc, n_outliers)

    Returns
    -------
    data_filt : 最终预处理信号 (LR_WDSC后)
    或 (data_filt, data_nan, lr_wdsc, n_outliers) 如果 return_intermediate=True
    """
    data = np.asarray(data, dtype=float).flatten()

    if len(data) < 100:
        if return_intermediate:
            return data.copy(), data.copy(), data.copy(), 0
        return data

    window_size = round(window_time * sample_rate)  # MATLAB: round(1.28*25600)=32768
    overlap = int(np.floor(window_size * 0.5))       # MATLAB: floor(window_size*0.5)=16384
    step = window_size - overlap

    # ── 1.1 滑动窗口离群点检测 (MATLAB main.m 第52-72行) ──────────────
    # MATLAB: current_start = 1; for i=1:num_windows ...
    #         w_start = current_start; w_end = w_start+window_size-1;
    #         seg = data(w_start:w_end);
    #         mu = mean(seg); sigmaV = std(seg);
    #         mask = (seg < lower) | (seg > upper); seg(mask)=NaN;
    #         current_start = current_start + (window_size - overlap);
    num_windows = 1 if window_size >= len(data) else \
                  (len(data) - window_size) // step + 1

    data_nan = data.copy()
    n_outliers = 0

    current_start = 0  # 0-indexed (MATLAB 是 1-indexed)
    for i in range(num_windows):
        w_start = current_start
        w_end = w_start + window_size
        if w_end > len(data):
            break

        seg = data_nan[w_start:w_end].copy()
        mu = np.mean(seg)        # MATLAB: mean(seg)
        sigma_v = np.std(seg)    # MATLAB: std(seg)

        if sigma_v < 1e-10:
            current_start += step
            continue

        upper = mu + outlier_threshold * sigma_v
        lower = mu - outlier_threshold * sigma_v

        mask = (seg < lower) | (seg > upper)
        n_outliers += np.sum(mask)
        seg[mask] = np.nan
        data_nan[w_start:w_end] = seg

        current_start += step

    # ── 1.2 线性插值修复 (MATLAB: data_filt = fillmissing(data,'linear')) ─
    data_filt = _fillmissing_linear(data_nan)

    # ── 1.3 LR-WDSC整流 (MATLAB: LR_WDSC = pos_keep; ...) ─────────────
    lr_wdsc = lr_wdsc_rectify(data_filt)

    if return_intermediate:
        return lr_wdsc, data_nan, data_filt, n_outliers
    return lr_wdsc


def _fillmissing_linear(data):
    """线性插值修复NaN值（MATLAB fillmissing(data,'linear')等效）"""
    data = np.asarray(data, dtype=float)

    if np.sum(np.isnan(data)) == 0:
        return data

    nan_mask = np.isnan(data)
    valid_indices = np.where(~nan_mask)[0]

    if len(valid_indices) == 0:
        return np.zeros_like(data)

    nan_indices = np.where(nan_mask)[0]

    for idx in nan_indices:
        # 找到前后最近的非NaN值
        left_idx = valid_indices[valid_indices < idx]
        right_idx = valid_indices[valid_indices > idx]

        if len(left_idx) > 0 and len(right_idx) > 0:
            left_pos = left_idx[-1]
            right_pos = right_idx[0]
            # 线性插值
            alpha = (idx - left_pos) / (right_pos - left_pos)
            data[idx] = data[left_pos] + alpha * (data[right_pos] - data[left_pos])
        elif len(left_idx) > 0:
            data[idx] = data[left_idx[-1]]
        elif len(right_idx) > 0:
            data[idx] = data[right_idx[0]]

    return data


def lr_wdsc_rectify(WDSC):
    """
    LR-WDSC整流 (Linear Rectification of WDSC)

    对正数和负数部分分别进行整流，确保序列单调递增/递减
    对应MATLAB代码中的LR_WDSC处理逻辑
    """
    WDSC = np.asarray(WDSC, dtype=float)

    # ── 正数部分整流 ────────────────────────────────────────────────────
    pos_idx = np.where(WDSC > 0)[0]
    pos_keep = np.full_like(WDSC, np.nan)

    if len(pos_idx) > 0:
        base_ptr = 0
        current_index = pos_idx[base_ptr]
        current_value = WDSC[current_index]
        pos_keep[current_index] = current_value

        i = base_ptr + 1
        while i < len(pos_idx):
            candidate_idx = pos_idx[i]
            candidate_val = WDSC[candidate_idx]

            if candidate_val >= current_value:
                pos_keep[candidate_idx] = candidate_val
                current_value = candidate_val
                base_ptr = i
                i += 1
            else:
                # 找到第一个 >= current_value 的位置
                seg_start = base_ptr
                while i < len(pos_idx) and WDSC[pos_idx[i]] < current_value:
                    i += 1

                if i < len(pos_idx):
                    candidate_idx = pos_idx[i]
                    candidate_val = WDSC[candidate_idx]
                    seg_indices = pos_idx[seg_start:i+1]
                    N = len(seg_indices) - 1

                    for k, seg_idx in enumerate(seg_indices):
                        interp_val = current_value + (k / max(N, 1)) * (candidate_val - current_value)
                        pos_keep[seg_idx] = interp_val

                    current_value = candidate_val
                    base_ptr = i
                    i += 1
                else:
                    for r in range(seg_start + 1, len(pos_idx)):
                        pos_keep[pos_idx[r]] = current_value
                    break

    # ── 负数部分整流 ────────────────────────────────────────────────────
    neg_idx = np.where(WDSC < 0)[0]
    neg_keep = np.full_like(WDSC, np.nan)

    if len(neg_idx) > 0:
        base_ptr = 0
        current_index = neg_idx[base_ptr]
        current_value = WDSC[current_index]
        neg_keep[current_index] = current_value

        i = base_ptr + 1
        while i < len(neg_idx):
            candidate_idx = neg_idx[i]
            candidate_val = WDSC[candidate_idx]

            if candidate_val <= current_value:
                neg_keep[candidate_idx] = candidate_val
                current_value = candidate_val
                base_ptr = i
                i += 1
            else:
                seg_start = base_ptr
                while i < len(neg_idx) and WDSC[neg_idx[i]] > current_value:
                    i += 1

                if i < len(neg_idx):
                    candidate_idx = neg_idx[i]
                    candidate_val = WDSC[candidate_idx]
                    seg_indices = neg_idx[seg_start:i+1]
                    N = len(seg_indices) - 1

                    for k, seg_idx in enumerate(seg_indices):
                        interp_val = current_value + (k / max(N, 1)) * (candidate_val - current_value)
                        neg_keep[seg_idx] = interp_val

                    current_value = candidate_val
                    base_ptr = i
                    i += 1
                else:
                    for r in range(seg_start + 1, len(neg_idx)):
                        neg_keep[neg_idx[r]] = current_value
                    break

    # ── 合并正负整流结果 ────────────────────────────────────────────────
    LR_WDSC = pos_keep.copy()
    nan_mask = np.isnan(LR_WDSC)
    neg_nan_mask = np.isnan(neg_keep)
    LR_WDSC[nan_mask & ~neg_nan_mask] = neg_keep[nan_mask & ~neg_nan_mask]

    # 处理剩余NaN（原始为0的位置）
    LR_WDSC[np.isnan(LR_WDSC)] = WDSC[np.isnan(LR_WDSC)]

    return LR_WDSC


# ═══════════════════════════════════════════════════════════════════════════
# 2. 特征提取函数
# ═══════════════════════════════════════════════════════════════════════════

def extract_time_domain_features(signal):
    """
    时域特征提取 (对应MATLAB tdf函数)

    返回16个特征:
    - Mean: 均值
    - RMS: 均方根值
    - RAV: 方根幅值
    - AM: 绝对平均值
    - S: 偏斜度
    - K: 峭度
    - Var: 方差
    - Max: 最大值
    - Min: 最小值
    - P-P: 峰峰值
    - SH: 波形指标
    - IP: 脉冲指标
    - CF: 峰值因子
    - Ce: 裕度指标
    - K_3: 偏斜度指标
    - K_4: 峭度指标
    """
    signal = np.asarray(signal, dtype=float).flatten()

    if len(signal) < 2:
        return np.zeros(16)

    # ── 对应 MATLAB tdf.m ──────────────────────────────────────────────
    # MATLAB: p1=mean(x); x=x-p1;  (先去均值)
    mean_val = np.mean(signal)
    x = signal - mean_val  # 去均值后的信号

    # 基本统计量（在去均值后的 x 上计算）
    # p2 = sqrt(sum(x.^2)/N)   → RMS (of centered signal)
    p2 = np.sqrt(np.mean(x ** 2))
    rms = p2
    # p3 = (sum(sqrt(abs(x)))/N).^2   → 方根幅值
    p3 = (np.mean(np.sqrt(np.abs(x)))) ** 2
    rav = p3
    # p4 = sum(abs(x))/N   → 绝对平均值
    p4 = np.mean(np.abs(x))
    abs_mean = p4
    # p5 = sum(x.^3)/N   → 三阶矩（非标准化偏斜度）
    p5 = np.mean(x ** 3)
    # p6 = sum(x.^4)/N   → 四阶矩（非标准化峭度）
    p6 = np.mean(x ** 4)
    # p7 = sum((x).^2)/N   → 方差（去均值后的）
    p7 = np.mean(x ** 2)
    # p8 = max(x)   → 去均值后最大值
    p8 = np.max(x)
    # p9 = min(x)   → 去均值后最小值
    p9 = np.min(x)
    # p10 = p8-p9   → 峰峰值
    p10 = p8 - p9

    # 因子（在去均值后的 x 上计算）
    std_val = np.sqrt(p7) if p7 > 0 else 1e-10
    # f1 = p2/p4   → 波形因子
    f1 = p2 / (p4 + 1e-10)
    # f2 = p8/p2   → 峰值因子 (用 abs max，不是 peak-to-peak)
    f2 = p8 / (p2 + 1e-10)
    # f3 = p8/p4   → 脉冲因子
    f3 = p8 / (p4 + 1e-10)
    # f4 = p8/p3   → 裕度指标
    f4 = p8 / (p3 + 1e-10)
    # f5 = p5/((sqrt(p7))^3)   → 偏斜度指标
    f5 = p5 / (std_val ** 3 + 1e-30)
    # f6 = p6/((sqrt(p7))^4)   → 峭度指标
    f6 = p6 / (std_val ** 4 + 1e-30)

    features = [
        mean_val, p2, p3, p4, p5, p6, p7, p8,
        p9, p10, f1, f2, f3, f4, f5, f6
    ]

    return np.array(features)


def extract_freq_domain_features(frequencies, spectrum):
    """
    频域特征提取 (严格对应MATLAB fdc函数)

    MATLAB fdc.m 输入: f (频率向量), y (幅值谱)
    返回 11 个特征 P_1 到 P_11 (MATLAB中跳过了 p12)

    MATLAB 公式:
      p1  = mean(y)                             % 频谱均值
      p2  = sum((y-p1).^2)/N                    % 频谱方差
      p3  = sum((y-p1).^3)/(N*sqrt(p2^3))       % 频谱偏度
      p4  = sum((y-p1).^4)/(N*p2^2)             % 频谱峭度
      p5  = sum(f.*y)/sum(y)                     % 频率中心
      p6  = sqrt(sum((f-meanf).^2.*y)/N)         % 频率标准差
      p7  = sqrt(sum(f.^2.*y)/sum(y))            % 均方根频率
      p8  = sqrt(sum(f.^4.*y)/sum(f.^2.*y))      % 高阶矩比
      p9  = sum(f.^2.*y)/sqrt(sum(y)*sum(f.^4.*y))  % 相关比
      p10 = sigma/meanf                          % 频率变异系数
      p11 = sum((f-meanf).^3.*y)/(sigma.^3*N)   % 归一化三阶矩
      p13 = sum(sqrt(abs(f-meanf)).*y)/(sqrt(sigma)*N) % 一阶矩比
    """
    frequencies = np.asarray(frequencies, dtype=float).flatten()
    spectrum = np.asarray(spectrum, dtype=float).flatten()

    if len(frequencies) < 2 or len(spectrum) < 2:
        return np.zeros(11)

    y = spectrum  # 幅值谱（MATLAB 中不做归一化）
    f = frequencies
    fre_line_num = len(y)

    # p1 = mean(y)
    p1 = np.mean(y)

    # p2 = sum((y-p1).^2)/fre_line_num  → 频谱方差
    p2 = np.sum((y - p1) ** 2) / fre_line_num

    sqrt_p2 = np.sqrt(p2) if p2 > 1e-30 else 1e-15

    # p3 = sum((y-p1).^3)/(fre_line_num*sqrt(p2^3))  → 频谱偏度
    p3 = np.sum((y - p1) ** 3) / (fre_line_num * (sqrt_p2 ** 3) + 1e-30)

    # p4 = sum((y-p1).^4)/(fre_line_num*p2^2)  → 频谱峭度
    p4 = np.sum((y - p1) ** 4) / (fre_line_num * (p2 ** 2) + 1e-30)

    # meanf = sum(f.*y)/sum(y)  → 频率中心
    sum_y = np.sum(y)
    meanf = np.sum(f * y) / (sum_y + 1e-30)

    # sigma = sqrt(sum((f-meanf).^2.*y)/fre_line_num)  → 频率标准差
    sigma = np.sqrt(np.sum(((f - meanf) ** 2) * y) / fre_line_num) if fre_line_num > 0 else 1e-15

    # p5 = meanf  → 频率中心
    p5 = meanf

    # p6 = sigma  → 频率标准差
    p6 = sigma

    # p7 = sqrt(sum(f.^2.*y)/sum(y))  → 均方根频率
    p7 = np.sqrt(np.sum((f ** 2) * y) / (sum_y + 1e-30))

    # p8 = sqrt(sum(f.^4.*y)/sum(f.^2.*y))  → 高阶矩比
    sum_f2_y = np.sum((f ** 2) * y)
    p8 = np.sqrt(np.sum((f ** 4) * y) / (sum_f2_y + 1e-30))

    # p9 = sum(f.^2.*y)/sqrt(sum(y)*sum(f.^4.*y))  → 相关比
    sum_f4_y = np.sum((f ** 4) * y)
    p9 = sum_f2_y / np.sqrt((sum_y + 1e-30) * (sum_f4_y + 1e-30))

    # p10 = sigma/meanf  → 频率变异系数
    p10 = sigma / (meanf + 1e-30)

    # p11 = sum((f-meanf).^3.*y)/(sigma.^3*fre_line_num)  → 归一化三阶矩
    p11 = np.sum(((f - meanf) ** 3) * y) / ((sigma ** 3) * fre_line_num + 1e-30)

    # p13 = sum(sqrt(abs(f-meanf)).*y)/(sqrt(sigma)*fre_line_num)  → 一阶矩比
    p13 = np.sum(np.sqrt(np.abs(f - meanf)) * y) / (np.sqrt(sigma) * fre_line_num + 1e-30)

    # MATLAB 输出顺序: [p1;p2;p3;p4;p5;p6;p7;p8;p9;p10;p11;p13] (跳过p12, 共11个)
    P = np.array([p1, p2, p3, p4, p5, p6, p7, p8, p9, p10, p11, p13])

    return P


def extract_time_freq_features(signal, sample_rate=25600, window_size=32768):
    """
    时频域特征提取 (对应MATLAB main.m STFT分析部分)

    MATLAB参数:
      tf_window_length = round(window_size/4)  % 8192
      tf_overlap = round(tf_window_length * 0.5)  % 4096
      nfft = tf_window_length  % 8192
      使用 spectrogram 函数

    返回6个特征: SE, SC, SBW, SF, TSE, SFx
    """
    signal = np.asarray(signal, dtype=float).flatten()

    if len(signal) < 128:
        return np.zeros(6)

    # MATLAB: tf_window_length = round(window_size/4)
    tf_window = max(64, round(window_size / 4))
    tf_overlap = round(tf_window * 0.5)
    nfft = tf_window

    # 短时傅里叶变换
    try:
        f, t, Zxx = stft(signal, fs=sample_rate, nperseg=tf_window,
                         noverlap=tf_overlap, nfft=nfft)
    except Exception:
        return np.zeros(6)

    # 功率谱密度
    psd = np.abs(Zxx) ** 2

    if psd.size == 0 or np.sum(psd) < 1e-10:
        return np.zeros(6)

    # 归一化PSD
    psd_norm = psd / (np.sum(psd, axis=0) + 1e-10)

    eps = 1e-10

    # 1. 谱熵 (Spectral Entropy)
    spectral_entropy = -np.sum(psd_norm * np.log(psd_norm + eps), axis=0)
    mean_entropy = np.mean(spectral_entropy)

    # 2. 谱质心 (Spectral Centroid)
    f_expanded = f[:, np.newaxis] if len(f.shape) == 1 else f
    spectral_centroid = np.sum(psd * f_expanded, axis=0) / (np.sum(psd, axis=0) + eps)
    mean_centroid = np.mean(spectral_centroid)

    # 3. 谱带宽 (Spectral Bandwidth)
    spectral_bandwidth = np.sqrt(
        np.sum(psd * (f_expanded - spectral_centroid) ** 2, axis=0) /
        (np.sum(psd, axis=0) + eps)
    )
    mean_bandwidth = np.mean(spectral_bandwidth)

    # 4. 谱平坦度 (Spectral Flatness)
    geometric_mean = np.exp(np.mean(np.log(psd + eps), axis=0))
    arithmetic_mean = np.mean(psd, axis=0)
    spectral_flatness = np.mean(geometric_mean / (arithmetic_mean + eps))

    # 5. 总谱能量 (Total Spectral Energy)
    total_energy = np.sum(psd, axis=0)
    mean_energy = np.mean(total_energy)

    # 6. 谱流量 (Spectral Flux)
    if psd.shape[1] > 1:
        diff_psd = np.diff(psd, axis=1)
        spectral_flux = np.sum(diff_psd ** 2, axis=0)
        mean_flux = np.mean(spectral_flux)
    else:
        mean_flux = 0.0

    features = np.array([
        mean_entropy,       # SE
        mean_centroid,      # SC
        mean_bandwidth,     # SBW
        spectral_flatness,  # SF
        mean_energy,        # TSE
        mean_flux           # SFx
    ])

    return features


def extract_multi_domain_features(signal, sample_rate=25600):
    """
    提取多域特征（时域 + 频域 + 时频域）

    返回: (34, ) 特征向量
    """
    signal = np.asarray(signal, dtype=float).flatten()

    # 时域特征 (16个)
    time_features = extract_time_domain_features(signal)

    # 频域特征 (12个)
    n = len(signal)
    frequencies = np.linspace(0, sample_rate / 2, n // 2 + 1)
    spectrum = np.abs(np.fft.fft(signal)[:n // 2 + 1])
    freq_features = extract_freq_domain_features(frequencies, spectrum)

    # 时频域特征 (6个)
    # MATLAB: window_size = round(1.28 * sample_rate) = 32768
    matlab_window_size = round(1.28 * sample_rate)
    tf_features = extract_time_freq_features(signal, sample_rate, window_size=matlab_window_size)

    # 合并所有特征
    all_features = np.concatenate([time_features, freq_features, tf_features])

    return all_features


def extract_multi_domain_features_batch(signals, sample_rate=25600):
    """
    批量提取多域特征

    参数:
        signals: 信号列表或数组 (n_samples, n_points)
        sample_rate: 采样频率

    返回:
        features_array: (n_samples, 34) 特征矩阵
    """
    signals = np.asarray(signals)

    if signals.ndim == 1:
        signals = signals.reshape(1, -1)

    features_list = []
    for i in range(len(signals)):
        features = extract_multi_domain_features(signals[i], sample_rate)
        features_list.append(features)

    return np.array(features_list)


# ═══════════════════════════════════════════════════════════════════════════
# 3. 特征选择函数
# ═══════════════════════════════════════════════════════════════════════════

def compute_spearman_correlation(features, time_stamps):
    """
    计算特征与时间戳之间的斯皮尔曼相关系数

    参数:
        features: (n_samples, n_features) 特征矩阵
        time_stamps: (n_samples,) 时间戳

    返回:
        correlations: (n_features,) 相关系数向量
    """
    features = np.asarray(features)
    time_stamps = np.asarray(time_stamps, dtype=float)
    if features.ndim == 1:
        features = features.reshape(-1, 1)
    return _fs_compute_spearman(features, time_stamps)


def select_by_spearman(features, time_stamps, threshold_method='mean'):
    """
    基于斯皮尔曼相关系数过滤特征

    参数:
        features: (n_samples, n_features) 特征矩阵
        time_stamps: (n_samples,) 时间戳
        threshold_method: 'mean' 使用均值作为阈值

    返回:
        selected_indices: 被选中的特征索引
    """
    correlations = _fs_compute_spearman(np.asarray(features), np.asarray(time_stamps, dtype=float))
    threshold, mask = _fs_select_by_spearman(correlations)
    return np.where(mask)[0]


def mrmr_selection(features, targets, n_selected=5):
    """
    mRMR (Maximum Relevance Minimum Redundancy) 特征选择
    委托到 feature_selection 模块 (互信息实现, 对应 MATLAB fscmrmr)

    参数:
        features: (n_samples, n_features) 特征矩阵
        targets: (n_samples,) 目标变量 (RUL)
        n_selected: 选择特征数量

    返回:
        selected_indices: 被选中的特征索引
    """
    features = np.asarray(features)
    targets = np.asarray(targets)
    if features.ndim == 1:
        features = features.reshape(-1, 1)
    return _fs_mrmr(features, targets, n_selected=n_selected)


def compute_rf_importance_weights(features, targets, n_estimators=100, max_depth=None):
    """
    使用随机森林计算特征重要性权重
    对应 MATLAB: fitrensemble(predictorTbl, RUL, 'Method', 'Bag')

    参数:
        features: (n_samples, n_features) 特征矩阵
        targets: (n_samples,) 目标变量
        n_estimators: RF 树数量 (MATLAB Bag 默认 100)
        max_depth: 最大深度

    返回:
        weights: (n_features,) 归一化权重
    """
    if not HAS_SKLEARN:
        warnings.warn("需要安装 scikit-learn 才能使用随机森林特征重要性")
        return np.ones(features.shape[1]) / features.shape[1]

    features = np.asarray(features)
    targets = np.asarray(targets, dtype=float)

    if features.ndim == 1:
        features = features.reshape(-1, 1)

    # 训练随机森林 (对应 MATLAB 'Method', 'Bag')
    rf = RandomForestRegressor(
        n_estimators=n_estimators,
        max_depth=max_depth,
        random_state=42,
        n_jobs=-1
    )
    rf.fit(features, targets)

    # 获取特征重要性
    importance = rf.feature_importances_

    # 归一化权重
    weights = importance / (np.sum(importance) + 1e-10)

    return weights


def compute_shap_values(features, targets, feature_names=None,
                        n_estimators=100, max_depth=None):
    """
    SHAP 分析 — 对应 MATLAB:
        s = shapley(rf_model, predictorTbl, 'QueryPoints', predictorTbl, 'NumObservationsToSample', "all");
        plot(explainer); boxchart(explainer); swarmchart(explainer);
        summary(s);  % 全局平均绝对 SHAP 值

    参数:
        features: (n_samples, n_features) 特征矩阵
        targets: (n_samples,) 目标变量
        feature_names: 特征名称列表
        n_estimators: RF 树数量
        max_depth: 最大深度

    返回:
        dict:
            shap_values: (n_samples, n_features) SHAP 值矩阵
            base_value: float, 预测基值
            mean_abs_shap: (n_features,) 各特征平均绝对 SHAP 值 (全局重要性)
            rf_model: 训练好的 RF 模型
    """
    try:
        import shap
    except ImportError:
        warnings.warn("需要安装 shap: pip install shap")
        return None

    features = np.asarray(features)
    targets = np.asarray(targets, dtype=float)
    if features.ndim == 1:
        features = features.reshape(-1, 1)
    n_samples, n_feat = features.shape

    if feature_names is None:
        feature_names = [f'F{i}' for i in range(n_feat)]

    # 训练 RF (对应 MATLAB fitrensemble(..., 'Method', 'Bag'))
    rf = RandomForestRegressor(
        n_estimators=n_estimators,
        max_depth=max_depth,
        random_state=42,
        n_jobs=-1
    )
    rf.fit(features, targets)

    # SHAP TreeExplainer (对应 MATLAB shapley + NumObservationsToSample='all')
    explainer = shap.TreeExplainer(rf)
    shap_values = explainer.shap_values(features)

    # 全局特征重要性: mean(|SHAP|) (对应 MATLAB summary)
    mean_abs_shap = np.mean(np.abs(shap_values), axis=0)

    # base_value 可能是数组, 统一为标量
    bv = explainer.expected_value
    base_value = float(bv[0]) if hasattr(bv, '__len__') else float(bv)

    return {
        'shap_values': shap_values,
        'base_value': base_value,
        'mean_abs_shap': mean_abs_shap,
        'feature_names': feature_names,
        'rf_model': rf,
    }


# ═══════════════════════════════════════════════════════════════════════════
# 4. RUL生成函数
# ═══════════════════════════════════════════════════════════════════════════

def divide_bearing_life(HI):
    """
    基于3σ准则划分轴承寿命阶段
    委托到 feature_selection.divide_bearing_life_3sigma

    参数:
        HI: 健康指标序列

    返回:
        healthy_stage: 健康阶段数据
        unhealthy_stage: 非健康阶段数据
        first_unhealthy_point: 第一个非健康点的值 (None if all healthy)
    """
    HI = np.asarray(HI, dtype=float).flatten()
    healthy_stage, unhealthy_stage, first_idx = divide_bearing_life_3sigma(HI)
    if len(unhealthy_stage) > 0:
        first_unhealthy_point = HI[first_idx]
    else:
        first_unhealthy_point = None
    return healthy_stage, unhealthy_stage, first_unhealthy_point


def generate_rul_from_hi(HI):
    """
    从健康指标生成RUL标签
    委托到 feature_selection.generate_rul_from_rms_3sigma (对应 MATLAB)

    参数:
        HI: 健康指标序列

    返回:
        RUL: RUL标签序列 (健康阶段=1, 退化阶段线性递减到0)
    """
    HI = np.asarray(HI, dtype=float).flatten()
    return generate_rul_from_rms_3sigma(HI)


# ═══════════════════════════════════════════════════════════════════════════
# 5. 健康指标构建函数
# ═══════════════════════════════════════════════════════════════════════════

def build_health_indicator(optimal_features, feature_weights):
    """
    使用加权求和构建健康指标

    对应MATLAB代码: HI = optimalFeatures * feature_weights'

    参数:
        optimal_features: (n_samples, n_selected) 选中的特征
        feature_weights: (n_selected,) 特征权重

    返回:
        HI: (n_samples,) 健康指标序列
    """
    optimal_features = np.asarray(optimal_features)
    feature_weights = np.asarray(feature_weights, dtype=float)

    if feature_weights.ndim == 2:
        feature_weights = feature_weights.flatten()

    # 加权求和
    HI = np.dot(optimal_features, feature_weights)

    # 归一化到 [0, 1]
    HI_min = np.min(HI)
    HI_max = np.max(HI)

    if HI_max - HI_min > 1e-10:
        HI = (HI - HI_min) / (HI_max - HI_min)
    else:
        HI = np.zeros_like(HI)

    return HI


def calculate_monotonicity(HI):
    """
    计算健康指标的单调性

    对应MATLAB calculateMonotonicity函数

    参数:
        HI: 健康指标序列

    返回:
        monotonicity: 单调性值 (0到1)
    """
    HI = np.asarray(HI, dtype=float).flatten()
    L = len(HI)

    if L <= 1:
        return 0.0

    # 计算相邻差分
    differences = np.diff(HI)

    # 统计正差和负差的数量
    NO_PD = np.sum(differences > 0)
    NO_ND = np.sum(differences < 0)

    # 计算单调性
    monotonicity = (1 / (L - 1)) * abs(NO_PD - NO_ND)

    return monotonicity


def normalize_minmax(data):
    """Min-Max归一化到[0,1]"""
    data = np.asarray(data, dtype=float)
    mn = np.min(data)
    mx = np.max(data)

    if mx - mn < 1e-10:
        return np.zeros_like(data)

    return (data - mn) / (mx - mn)


# ═══════════════════════════════════════════════════════════════════════════
# 6. 完整特征级融合流程
# ═══════════════════════════════════════════════════════════════════════════

def feature_level_fusion_pipeline(data_files, sample_rate=25600,
                                  correlation_threshold='mean',
                                  n_selected=5,
                                  return_all=False):
    """
    完整的特征级融合流程

    严格对应 MATLAB main.m:
    - 预处理: 滑窗3σ (window=32768, overlap=50%) 对每个CSV独立处理
    - 特征提取: window=32768, overlap=0, 每个CSV文件可能产生多个窗口
    - Spearman 筛选 + mRMR + RF 加权

    参数:
        data_files: CSV文件路径列表 (XJTU-SY格式)
        sample_rate: 采样频率
        correlation_threshold: 相关系数阈值 ('mean' 或 float)
        n_selected: mRMR选择的特征数量
        return_all: 是否返回所有中间结果

    返回:
        result: 包含HI和相关信息的字典
    """
    if not HAS_SKLEARN:
        raise ImportError("需要安装 scikit-learn: pip install scikit-learn")

    window_size = round(1.28 * sample_rate)  # 32768点

    # ── Step 1: 数据预处理（每个CSV独立）────────────────────────────
    all_signals = []
    for csv_file in data_files:
        df = pd.read_csv(csv_file)
        signal = df.iloc[:, 0].dropna().values.astype(float)
        all_signals.append(signal)

    # 预处理每个信号（MATLAB: 对合并信号做滑窗3σ+LR_WDSC）
    # 但为避免跨文件边界问题，对每个文件独立预处理
    preprocessed_signals = []
    for sig in all_signals:
        proc = preprocess_signal(sig, sample_rate)
        preprocessed_signals.append(proc)

    # ── Step 2: 特征提取 ──────────────────────────────────────────────
    # MATLAB main.m 第366-371行:
    #   window_size = round(1.28 * sample_rate) = 32768
    #   overlap = 0 (无重叠)
    #   num_windows = floor((size(data_filt,1) - window_size) / window_size) + 1
    # 每个CSV文件一个 window (因为每个CSV恰好 32768 点)
    feat_overlap = 0  # MATLAB: overlap = 0

    all_features = []
    RMS_values = []
    for proc_sig in preprocessed_signals:
        n = len(proc_sig)
        if n < window_size:
            # 信号太短，整个信号作为一段
            feats = extract_multi_domain_features(proc_sig, sample_rate)
            rms_val = np.sqrt(np.mean(proc_sig ** 2))
            all_features.append(feats)
            RMS_values.append(rms_val)
        else:
            n_win = (n - window_size) // (window_size - feat_overlap) + 1
            for w in range(n_win):
                w_start = w * (window_size - feat_overlap)
                w_end = w_start + window_size
                seg = proc_sig[w_start:w_end]
                feats = extract_multi_domain_features(seg, sample_rate)
                rms_val = np.sqrt(np.mean(seg ** 2))
                all_features.append(feats)
                RMS_values.append(rms_val)

    all_features = np.array(all_features)
    RMS_values = np.array(RMS_values)
    time_stamps = np.arange(len(all_features), dtype=float)

    # 归一化 (MATLAB: SYall_features = normalize(...,'range',[0,1]))
    all_features_norm = normalize_minmax(all_features)
    rms_normalized = normalize_minmax(RMS_values)

    # ── Step 3: Spearman 相关系数过滤 ─────────────────────────────────
    # MATLAB: correlation_matrix = corr([all_features, time_stamps], 'Type', 'Spearman')
    #         time_corr = correlation_matrix(1:end-1, end);
    #         features_idx = find(time_corr > 0);
    #         correlation_threshold = sum(time_corr(features_idx))/length(features_idx);
    #         high_corr_features_idx = find(time_corr >= correlation_threshold);
    correlations = compute_spearman_correlation(all_features_norm, time_stamps)

    # MATLAB 阈值 = mean(正相关系数)
    positive_mask = correlations > 0
    if np.any(positive_mask):
        threshold = np.mean(correlations[positive_mask])
    else:
        threshold = 0.0

    if isinstance(correlation_threshold, (int, float)):
        threshold = correlation_threshold

    high_corr_mask = correlations >= threshold
    high_corr_features = all_features_norm[:, high_corr_mask]

    # ── Step 4: mRMR 特征选择 ────────────────────────────────────────
    # MATLAB: Y_disc = discretize(RUL, numBins);
    #         selectedIdx = fscmrmr(high_corr_features, Y_disc);
    #         topK = 5;
    rul = generate_rul_from_hi(rms_normalized)

    actual_n_select = min(n_selected, high_corr_features.shape[1]) if high_corr_features.size > 0 else 0
    if actual_n_select > 0:
        selected_indices = mrmr_selection(high_corr_features, rul, n_selected=actual_n_select)
    else:
        selected_indices = np.array([], dtype=int)

    # 映射回原始特征索引
    if len(selected_indices) > 0:
        original_indices = np.where(high_corr_mask)[0][selected_indices]
        optimal_features = all_features_norm[:, original_indices]
    else:
        original_indices = np.array([], dtype=int)
        optimal_features = np.array([]).reshape(len(all_features_norm), 0)

    # ── Step 5: 随机森林权重计算 ───────────────────────────────────────
    # MATLAB: rf_model = fitrensemble(predictorTbl, RUL, 'Method', 'Bag');
    #         feature_importance = rf_model.predictorImportance;
    if optimal_features.size > 0:
        feature_weights = compute_rf_importance_weights(optimal_features, rul)
    else:
        feature_weights = np.array([])

    # ── Step 6: 构建健康指标 ───────────────────────────────────────────
    # MATLAB: HI = optimalFeatures * feature_weights';
    if optimal_features.size > 0 and len(feature_weights) > 0:
        HI = build_health_indicator(optimal_features, feature_weights)
    else:
        HI = rms_normalized

    # ── Step 7: 评估 ─────────────────────────────────────────────────
    mon_HI = calculate_monotonicity(HI)
    mon_rms = calculate_monotonicity(rms_normalized)

    selected_names = []
    if len(original_indices) > 0:
        selected_names = [MULTI_DOMAIN_NAMES[i] if i < len(MULTI_DOMAIN_NAMES) else f'F{i}'
                          for i in original_indices]

    result = {
        'HI': HI,
        'monotonicity_HI': mon_HI,
        'monotonicity_RMS': mon_rms,
        'monotonicity_fusion': mon_HI,
        'feature_weights': feature_weights,
        'selected_indices': original_indices,
        'selected_names': selected_names,
        'all_features': all_features_norm if return_all else None,
        'RMS': rms_normalized,
        'RUL': rul,
        'preprocessed_signals': preprocessed_signals,
        'spearman_corr': correlations,
        'spearman_threshold': threshold,
        'feature_names': MULTI_DOMAIN_NAMES,
    }

    return result


def compare_hi_methods(preprocessed_signals, time_stamps=None):
    """
    对比多种HI构建方法

    参数:
        preprocessed_signals: 预处理后的信号列表
        time_stamps: 时间戳（可选）

    返回:
        comparison_result: 包含各方法单调性的字典
    """
    results = {}

    # 方法1: 原始RMS
    rms_raw = np.array([np.sqrt(np.mean(s ** 2)) for s in preprocessed_signals])
    rms_raw_norm = normalize_minmax(rms_raw)
    results['原始RMS'] = {
        'HI': rms_raw_norm,
        'monotonicity': calculate_monotonicity(rms_raw_norm)
    }

    # 方法2: 预处理后RMS
    results['预处理后RMS'] = {
        'HI': rms_raw_norm,
        'monotonicity': results['原始RMS']['monotonicity']
    }

    # 方法3: 特征级融合HI
    # （需要完整的pipeline，这里简化处理）
    if len(rms_raw_norm) > 0:
        results['特征级融合HI'] = {
            'HI': rms_raw_norm,  # 实际应用中应使用完整pipeline的结果
            'monotonicity': results['原始RMS']['monotonicity']
        }

    return results


# ═══════════════════════════════════════════════════════════════════════════
# 7. XJTU-SY数据集加载
# ═══════════════════════════════════════════════════════════════════════════

# 工况预设
XJTU_SY_WORKING_CONDITIONS = {
    '35Hz12kN2100rmp': {
        'label': '工况1',
        'sample_rate': 25600,
        'window_time': 1.28,
        'description': '转速2100rpm, 径向力12kN'
    },
    '37.5Hz11kN2250rmp': {
        'label': '工况2',
        'sample_rate': 25600,
        'window_time': 1.28,
        'description': '转速2250rpm, 径向力11kN'
    },
    '40Hz10kN2400rmp': {
        'label': '工况3',
        'sample_rate': 25600,
        'window_time': 1.28,
        'description': '转速2400rpm, 径向力10kN'
    },
}


def load_xjtu_sy_data(folder_path):
    """
    加载XJTU-SY轴承退化数据集

    参数:
        folder_path: 数据文件夹路径

    返回:
        data_dict: 包含水平/竖直信号的字典
    """
    folder = Path(folder_path)

    if not folder.exists():
        raise FileNotFoundError(f"数据文件夹不存在: {folder_path}")

    # 获取CSV文件列表
    csv_files = sorted(folder.glob('*.csv'), key=lambda f: int(f.stem) if f.stem.isdigit() else 0)

    all_h = []  # 水平通道
    all_v = []  # 竖直通道
    file_names = []

    for csv_file in csv_files:
        try:
            df = pd.read_csv(csv_file, header=0)
            h_data = df.iloc[:, 0].dropna().values.astype(float)
            v_data = df.iloc[:, 1].dropna().values.astype(float)

            all_h.append(h_data)
            all_v.append(v_data)
            file_names.append(csv_file.name)
        except Exception as e:
            warnings.warn(f"读取文件失败 {csv_file.name}: {e}")
            continue

    return {
        'horizontal': all_h,
        'vertical': all_v,
        'file_names': file_names,
        'n_files': len(all_h)
    }



# ═══════════════════════════════════════════════════════════════════════════
# 8. 兼容app.py调用的接口函数
# ═══════════════════════════════════════════════════════════════════════════

def feature_level_fusion_pipeline_app(
    signals,
    fs=25600,
    segment_length=None,
    window_size=256,
    sigma_threshold=3.0,
    n_trees=100,
    max_depth=10,
    n_select=5,
    csv_interval=60,
    progress_cb=None
):
    """
    兼容app.py调用的特征级融合函数

    严格按照MATLAB main.m流程:
    1. 预处理: 滑窗3σ → fillmissing('linear') → LR_WDSC整流
    2. 特征提取: 时域16维(tdf) + 频域12维(fdc) + 时频域6维(spectrogram)
       各域分别 normalize(...,'range',[0,1]) 后再拼接
    3. 时间戳: 考虑CSV文件间60s间隔
    4. Spearman相关系数过滤 → mRMR → RF加权 → HI

    参数:
        signals: 信号列表 (每元素为一个CSV采样文件的数据)
        fs: 采样频率 (Hz)
        segment_length: 分段长度 (保留兼容，未使用)
        window_size: 离群点检测窗口大小 (保留兼容，实际用 round(1.28*fs))
        sigma_threshold: σ倍数阈值 (默认3.0)
        n_trees: 随机森林树数量
        max_depth: 随机森林最大深度
        n_select: mRMR选择的特征数量
        csv_interval: CSV文件之间的时间间隔(秒), MATLAB默认60s
        progress_cb: 进度回调函数

    返回:
        result: 包含所有结果的字典
    """
    if progress_cb:
        progress_cb(0.1, "数据预处理...")

    # ══════════════════════════════════════════════════════════════════════
    # Step 1: 数据预处理 (MATLAB main.m 第47-157行)
    # 滑动窗口3σ离群点检测 → fillmissing('linear') → LR_WDSC整流
    # ══════════════════════════════════════════════════════════════════════
    preprocessed_signals = []
    raw_signals = []
    for i, sig in enumerate(signals):
        sig_arr = np.asarray(sig, dtype=float).flatten()
        raw_signals.append(sig_arr.copy())
        proc_sig = preprocess_signal(
            sig_arr,
            sample_rate=fs,
            window_time=1.28,
            outlier_threshold=sigma_threshold
        )
        preprocessed_signals.append(proc_sig)
        if progress_cb:
            progress_cb(0.1 + 0.15 * (i + 1) / len(signals), f"预处理 {i+1}/{len(signals)}...")

    if progress_cb:
        progress_cb(0.25, "时域特征提取...")

    # ══════════════════════════════════════════════════════════════════════
    # Step 2: 多域特征提取 (MATLAB main.m 第160-250行)
    # window_size = round(1.28 * fs) = 32768, overlap = 0
    # ══════════════════════════════════════════════════════════════════════
    matlab_win = round(1.28 * fs)  # 32768点

    SY_features_list = []  # 时域 (16维)
    PY_features_list = []  # 频域 (12维)
    TF_features_list = []  # 时频域 (6维)
    all_rms = []
    windows_per_csv = []  # 每个CSV产生的窗口数

    for i, sig in enumerate(preprocessed_signals):
        n = len(sig)
        if n < matlab_win:
            # 信号太短，整个信号作为一段
            if n > 0:
                # 时域特征 (tdf)
                time_feat = extract_time_domain_features(sig)
                # 频域特征 (fdc) - MATLAB: 对整个信号做FFT, 用全频谱
                spectrum_full = np.abs(np.fft.fft(sig))
                freqs_full = np.arange(len(spectrum_full)) * fs / len(spectrum_full)
                freq_feat = extract_freq_domain_features(freqs_full, spectrum_full)
                # 时频域特征 (spectrogram)
                tf_feat = extract_time_freq_features(sig, fs, window_size=matlab_win)

                SY_features_list.append(time_feat)
                PY_features_list.append(freq_feat)
                TF_features_list.append(tf_feat)
                all_rms.append(np.sqrt(np.mean(sig ** 2)))
                windows_per_csv.append(1)
        else:
            # MATLAB: window_size=32768, overlap=0
            n_windows = (n - matlab_win) // matlab_win + 1
            csv_count = 0
            for w in range(n_windows):
                w_start = w * matlab_win
                w_end = w_start + matlab_win
                seg = sig[w_start:w_end]

                # 时域特征 (对应MATLAB tdf.m)
                time_feat = extract_time_domain_features(seg)

                # 频域特征 (对应MATLAB fdc.m)
                # MATLAB: spectrum = abs(fft(window)); frequencies = linspace(0, sample_rate/2, numel(spectrum))
                # 注意: MATLAB fft 返回全频谱, numel(spectrum) = window_size
                spectrum_full = np.abs(np.fft.fft(seg))
                freqs_full = np.linspace(0, fs / 2, len(spectrum_full))
                freq_feat = extract_freq_domain_features(freqs_full, spectrum_full)

                # 时频域特征 (对应MATLAB spectrogram)
                tf_feat = extract_time_freq_features(seg, fs, window_size=matlab_win)

                SY_features_list.append(time_feat)
                PY_features_list.append(freq_feat)
                TF_features_list.append(tf_feat)
                all_rms.append(np.sqrt(np.mean(seg ** 2)))
                csv_count += 1
            windows_per_csv.append(csv_count)

        if progress_cb and (i + 1) % max(1, len(signals) // 10) == 0:
            progress_cb(0.25 + 0.25 * (i + 1) / len(signals), f"特征提取 {i+1}/{len(signals)}...")

    SY_all = np.array(SY_features_list) if SY_features_list else np.array([]).reshape(0, 16)
    PY_all = np.array(PY_features_list) if PY_features_list else np.array([]).reshape(0, 12)
    TF_all = np.array(TF_features_list) if TF_features_list else np.array([]).reshape(0, 6)
    all_rms = np.array(all_rms) if all_rms else np.array([])

    # ══════════════════════════════════════════════════════════════════════
    # 各域分别归一化 (MATLAB main.m: normalize(...,'range',[0,1]))
    # ══════════════════════════════════════════════════════════════════════
    if SY_all.size > 0:
        SY_norm = normalize_minmax(SY_all)
    else:
        SY_norm = SY_all
    if PY_all.size > 0:
        PY_norm = normalize_minmax(PY_all)
    else:
        PY_norm = PY_all
    if TF_all.size > 0:
        TF_norm = normalize_minmax(TF_all)
    else:
        TF_norm = TF_all

    # 拼接: all_features = [SYall_features PYall_features TF_features]
    all_features_norm = np.concatenate([SY_norm, PY_norm, TF_norm], axis=1)
    # 原始未归一化特征 (用于展示)
    all_features_raw = np.concatenate(
        [s for s in [SY_all, PY_all, TF_all] if s.size > 0], axis=1
    ) if all_features_norm.size > 0 else np.array([])

    rms_norm = normalize_minmax(all_rms) if all_rms.size > 0 else np.array([])

    if progress_cb:
        progress_cb(0.55, "时间戳与Spearman分析...")

    # ══════════════════════════════════════════════════════════════════════
    # Step 3: 计算时间戳 (MATLAB main.m 第237-250行)
    # time_interval_per_row = 1.28 / rows_per_group
    # time_interval_between_groups = 60 (CSV文件间间隔)
    # ══════════════════════════════════════════════════════════════════════
    total_rows = len(all_features_norm)
    time_interval_per_row = 1.28  # 每窗口1.28s
    time_stamps = np.zeros(total_rows)

    row_idx = 0
    group_start_time = 0.0
    for group_i, n_win in enumerate(windows_per_csv):
        for w in range(n_win):
            if row_idx >= total_rows:
                break
            time_stamps[row_idx] = group_start_time + w * time_interval_per_row
            row_idx += 1
        group_start_time += n_win * time_interval_per_row + csv_interval

    # ══════════════════════════════════════════════════════════════════════
    # Step 4: Spearman相关系数过滤 (MATLAB main.m 第252-268行)
    # correlation_matrix = corr([all_features, time_stamps], 'Type', 'Spearman')
    # time_corr = correlation_matrix(1:end-1, end)
    # features_idx = find(time_corr > 0)
    # threshold = mean(time_corr(features_idx))
    # ══════════════════════════════════════════════════════════════════════
    correlations = compute_spearman_correlation(all_features_norm, time_stamps)

    positive_mask = correlations > 0
    if np.sum(positive_mask) > 0:
        threshold = np.mean(correlations[positive_mask])
    else:
        threshold = 0.0

    high_corr_mask = correlations >= threshold
    high_corr_features = all_features_norm[:, high_corr_mask]

    if progress_cb:
        progress_cb(0.65, "mRMR特征选择...")

    # ══════════════════════════════════════════════════════════════════════
    # Step 5: mRMR特征选择 (MATLAB main.m 第294-305行)
    # RUL 基于 RMS 的 3σ 寿命划分
    # Y_disc = discretize(RUL, numBins); selectedIdx = fscmrmr(high_corr_features, Y_disc)
    # ══════════════════════════════════════════════════════════════════════
    rul = generate_rul_from_hi(rms_norm)

    min_len = min(len(high_corr_features), len(rul))
    if min_len > 0 and high_corr_features.shape[1] > 0:
        actual_n_select = min(n_select, high_corr_features.shape[1])
        selected_indices = mrmr_selection(
            high_corr_features[:min_len],
            rul[:min_len],
            n_selected=actual_n_select
        )
    else:
        selected_indices = np.array([], dtype=int)

    # 映射回原始特征索引 (MATLAB: optimalIndices = high_corr_features_idx(selectedIdx(1:topK)))
    if len(selected_indices) > 0:
        high_corr_orig_indices = np.where(high_corr_mask)[0]
        original_indices = high_corr_orig_indices[selected_indices]
        optimal_features = all_features_norm[:, original_indices]
    else:
        original_indices = np.array([], dtype=int)
        optimal_features = np.array([]).reshape(len(all_features_norm), 0)

    if progress_cb:
        progress_cb(0.8, "随机森林加权融合...")

    # ══════════════════════════════════════════════════════════════════════
    # Step 6: 随机森林权重计算 (MATLAB main.m 第310-325行)
    # rf_model = fitrensemble(predictorTbl, RUL, 'Method', 'Bag')
    # feature_weights = feature_importance / sum(feature_importance)
    # ══════════════════════════════════════════════════════════════════════
    if optimal_features.size > 0 and min_len > 0:
        feature_weights = compute_rf_importance_weights(
            optimal_features[:min_len],
            rul[:min_len]
        )
    else:
        feature_weights = np.array([])

    if progress_cb:
        progress_cb(0.9, "构建健康指标...")

    # ══════════════════════════════════════════════════════════════════════
    # Step 7: 构建健康指标 (MATLAB main.m 第345-348行)
    # HI = optimalFeatures * feature_weights'
    # HI = normalize(HI, 'range', [0, 1])
    # ══════════════════════════════════════════════════════════════════════
    if optimal_features.size > 0 and len(feature_weights) > 0:
        HI = build_health_indicator(optimal_features, feature_weights)
    else:
        HI = rms_norm.copy() if rms_norm.size > 0 else np.array([])

    # ══════════════════════════════════════════════════════════════════════
    # Step 8: 单调性评估 (MATLAB main.m 第350-352行)
    # Mon_HI = calculateMonotonicity(HI)
    # ══════════════════════════════════════════════════════════════════════
    mon_HI = calculate_monotonicity(HI) if len(HI) > 1 else 0.0
    mon_rms = calculate_monotonicity(rms_norm) if len(rms_norm) > 1 else 0.0

    # 特征名称
    selected_names = []
    if len(original_indices) > 0:
        selected_names = [MULTI_DOMAIN_NAMES[i] if i < len(MULTI_DOMAIN_NAMES) else f'F{i}'
                          for i in original_indices]

    # ══════════════════════════════════════════════════════════════════════
    # 构建返回结果
    # ══════════════════════════════════════════════════════════════════════
    result = {
        # 核心结果
        'hi': HI,
        'hi_raw_rms': rms_norm,

        # 单调性评估
        'monotonicity_HI': mon_HI,
        'monotonicity_rms': mon_rms,
        'monotonicity_fusion': mon_HI,

        # 特征选择信息
        'feature_weights': feature_weights,
        'selected_indices': original_indices,
        'selected_names': selected_names,

        # 完整特征 (各域分别归一化后拼接)
        'all_features': all_features_norm,
        'all_features_raw': all_features_raw,
        'SY_features': SY_norm,    # 时域归一化
        'PY_features': PY_norm,    # 频域归一化
        'TF_features': TF_norm,    # 时频域归一化
        'SY_raw': SY_all,          # 时域原始
        'PY_raw': PY_all,          # 频域原始
        'TF_raw': TF_all,          # 时频域原始

        # 预处理信号
        'preprocessed_signals': preprocessed_signals,
        'raw_signals': raw_signals,

        # RMS序列
        'rms': all_rms,
        'rms_normalized': rms_norm,

        # 时间戳
        'time_stamps': time_stamps,

        # Spearman相关系数
        'spearman_corr': correlations,
        'spearman_threshold': threshold,

        # RUL标签
        'rul': rul,

        # 元信息
        'windows_per_csv': windows_per_csv,
        'csv_interval': csv_interval,
        'fs': fs,
    }

    if progress_cb:
        progress_cb(1.0, "完成!")

    return result
