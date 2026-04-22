"""
特征提取模块 - 16 维时域 + 频域 + 统计特征
对应 MATLAB feature_extraction.m + extract_bearing_features.m
"""
import numpy as np
from scipy import signal as sig
from scipy.stats import kurtosis, skew


FEATURE_NAMES = [
    'Max', 'Mean', 'Min', 'Std', 'P2P', 'AbsMean', 'RMS',
    'Skewness', 'Kurtosis', 'WaveformF', 'ImpulseF',
    'SkewF', 'PeakF', 'ClearanceF', 'KurtosisF', 'RootAmp'
]


def extract_features(signal_data):
    """
    提取 16 维特征向量（单个信号段）
    对应 MATLAB feature_extraction.m
    """
    data = np.asarray(signal_data, dtype=float).flatten()
    N = len(data)
    if N < 2:
        return np.zeros(16)

    max_val = np.max(data)
    mean_val = np.mean(data)
    min_val = np.min(data)
    std_val = np.std(data, ddof=1)
    peak_to_peak = max_val - min_val
    abs_mean = np.mean(np.abs(data))
    rms_val = np.sqrt(np.mean(data ** 2))
    skewness_val = np.mean((data - mean_val) ** 3) / (std_val ** 3 + 1e-10)
    kurtosis_val = np.mean((data - mean_val) ** 4) / (std_val ** 4 + 1e-10)

    root_amp = (np.mean(np.sqrt(np.abs(data)))) ** 2

    features = np.array([
        max_val,                                  # 1. 最大值
        mean_val,                                 # 2. 平均值
        min_val,                                  # 3. 最小值
        std_val,                                  # 4. 标准差
        peak_to_peak,                             # 5. 峰峰值
        abs_mean,                                 # 6. 平均幅值
        rms_val,                                  # 7. 均方根值
        skewness_val,                             # 8. 歪度值
        kurtosis_val,                             # 9. 峭度值
        rms_val / (abs_mean + 1e-10),             # 10. 波形指标
        max_val / (abs_mean + 1e-10),             # 11. 脉冲指标
        kurtosis_val / (rms_val + 1e-10),         # 12. 歪度指标
        max_val / (rms_val + 1e-10),              # 13. 峰值指标
        max_val / (root_amp + 1e-10),             # 14. 裕度指标
        kurtosis_val / (rms_val ** 4 + 1e-10),    # 15. 峭度指标
        root_amp                                  # 16. 方根幅值
    ])
    return features


def extract_features_batch(X):
    """
    批量提取特征矩阵
    X: (n_samples, signal_len) → (n_samples, 16)
    """
    N = X.shape[0]
    result = np.zeros((N, 16))
    for i in range(N):
        result[i] = extract_features(X[i])
    return result


def extract_bearing_features(signal_data, fs=48000):
    """
    提取 13 维轴承特征（含频域） - 对应 MATLAB extract_bearing_features.m
    """
    signal_data = np.asarray(signal_data, dtype=float).flatten()
    N = len(signal_data)

    # 1. 峭度
    kurt_val = kurtosis(signal_data, fisher=False)

    # 2. 熵值
    s = (signal_data - signal_data.min()) / (signal_data.max() - signal_data.min() + 1e-10)
    counts, _ = np.histogram(s, bins=50)
    probs = counts / counts.sum()
    probs = probs[probs > 0]
    entropy_val = -np.sum(probs * np.log2(probs))

    # 3. 分形维数（盒计数法近似）
    box_sizes = [2, 4, 5, 8, 10, 16, 20, 25, 32, 40, 50, 64, 80, 100, 128]
    box_sizes = [bs for bs in box_sizes if bs <= N // 2]
    if len(box_sizes) >= 2:
        counts_fd = []
        for bs in box_sizes:
            num_boxes = int(np.ceil(N / bs))
            bc = 0
            for j in range(num_boxes):
                si = j * bs
                ei = min((j + 1) * bs, N)
                bd = signal_data[si:ei]
                if len(bd) > 0 and (bd.max() - bd.min()) > 1e-10:
                    bc += 1
            counts_fd.append(bc)
        valid = np.array(counts_fd) > 0
        if np.sum(valid) >= 2:
            log_sizes = np.log(np.array(box_sizes)[valid])
            log_counts = np.log(np.array(counts_fd)[valid])
            p = np.polyfit(log_sizes, log_counts, 1)
            fractal_dim = max(0.5, min(2.0, p[0]))
        else:
            fractal_dim = 1.0
    else:
        fractal_dim = 1.0

    # 4-7. 时域指标
    rms_val = np.sqrt(np.mean(signal_data ** 2))
    abs_mean = np.mean(np.abs(signal_data))
    waveform_idx = rms_val / (abs_mean + 1e-10)
    peak_val = np.max(np.abs(signal_data))
    peak_idx = peak_val / (rms_val + 1e-10)
    impulse_idx = peak_val / (abs_mean + 1e-10)
    root_amp = (np.mean(np.sqrt(np.abs(signal_data)))) ** 2
    clearance_idx = peak_val / (root_amp + 1e-10)

    # 8-10. 频域特征
    f, pxx = sig.periodogram(signal_data, fs=fs, nfft=N)
    f_norm = f / fs
    spectral_centroid = np.sum(f_norm * pxx) / (np.sum(pxx) + 1e-10)
    pxx_norm = pxx / (pxx.sum() + 1e-10)
    pxx_norm = pxx_norm[pxx_norm > 0]
    spectral_entropy = -np.sum(pxx_norm * np.log2(pxx_norm))
    spectral_variance = np.sum((f_norm - spectral_centroid) ** 2 * pxx) / (np.sum(pxx) + 1e-10)

    # 11-13. 统计特征
    mean_val = np.mean(signal_data)
    std_val = np.std(signal_data, ddof=1)
    skewness_val = skew(signal_data)

    return np.array([
        kurt_val, entropy_val, fractal_dim, waveform_idx,
        peak_idx, impulse_idx, clearance_idx, spectral_centroid,
        spectral_entropy, spectral_variance, mean_val, std_val, skewness_val
    ])


# ── 多域特征提取（用于特征级融合模块）──

def extract_time_domain_features(seg):
    """提取 16 维时域特征"""
    return extract_features(seg)


def extract_freq_domain_features(freqs, spectrum):
    """提取 12 维频域特征（基于功率谱）"""
    spectrum = np.asarray(spectrum, dtype=float)
    total_power = np.sum(spectrum) + 1e-10

    # P_1 ~ P_5: 各频带功率占比（将频谱分为 5 段）
    n = len(spectrum)
    n_bands = min(10, n)
    band_size = max(1, n // n_bands)
    features = []
    for i in range(n_bands):
        start = i * band_size
        end = min((i + 1) * band_size, n)
        features.append(np.sum(spectrum[start:end]) / total_power)

    # P_6: 频谱质心
    spectral_centroid = np.sum(freqs * spectrum) / total_power
    features.append(spectral_centroid)

    # P_7: 频谱方差
    spectral_var = np.sum((freqs - spectral_centroid) ** 2 * spectrum) / total_power
    features.append(spectral_var)

    # P_8: 频谱偏度
    spectral_skew = np.sum((freqs - spectral_centroid) ** 3 * spectrum) / (total_power * (spectral_var ** 1.5 + 1e-10))
    features.append(spectral_skew)

    # P_9: 频谱峰度
    spectral_kurt = np.sum((freqs - spectral_centroid) ** 4 * spectrum) / (total_power * (spectral_var ** 2 + 1e-10))
    features.append(spectral_kurt)

    # P_10: 均方根频率
    rms_freq = np.sqrt(np.sum(freqs ** 2 * spectrum) / total_power)
    features.append(rms_freq)

    # P_11: 频率中位数
    cumsum = np.cumsum(spectrum)
    median_idx = np.searchsorted(cumsum, total_power / 2)
    median_freq = freqs[min(median_idx, len(freqs) - 1)]
    features.append(median_freq)

    # P_13: 谱峰频率
    peak_freq = freqs[np.argmax(spectrum)]
    features.append(peak_freq)

    return np.array(features[:12])


def extract_time_freq_features(seg, fs, window_size):
    """提取 6 维时频域特征"""
    seg = np.asarray(seg, dtype=float)
    N = len(seg)

    # FFT
    spectrum = np.abs(np.fft.fft(seg))
    freqs = np.fft.fftfreq(N, 1.0 / fs)
    pos_mask = freqs >= 0
    spectrum_pos = spectrum[pos_mask]
    freqs_pos = freqs[pos_mask]

    total_energy = np.sum(spectrum_pos ** 2) + 1e-10

    # SE: 谱熵
    psd_norm = spectrum_pos / (np.sum(spectrum_pos) + 1e-10)
    psd_norm = psd_norm[psd_norm > 0]
    spectral_entropy = -np.sum(psd_norm * np.log2(psd_norm))

    # SC: 谱质心
    spectral_centroid = np.sum(freqs_pos * spectrum_pos) / (np.sum(spectrum_pos) + 1e-10)

    # SBW: 频带宽度
    spectral_bandwidth = np.sqrt(np.sum((freqs_pos - spectral_centroid) ** 2 * spectrum_pos) / (np.sum(spectrum_pos) + 1e-10))

    # SF: 频谱平坦度
    geometric_mean = np.exp(np.mean(np.log(spectrum_pos + 1e-10)))
    arithmetic_mean = np.mean(spectrum_pos)
    spectral_flatness = geometric_mean / (arithmetic_mean + 1e-10)

    # TSE: 总谱能量
    total_spectral_energy = total_energy

    # SFx: 最大谱峰频率
    peak_freq = freqs_pos[np.argmax(spectrum_pos)]

    return np.array([spectral_entropy, spectral_centroid, spectral_bandwidth,
                     spectral_flatness, total_spectral_energy, peak_freq])
