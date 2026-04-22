"""
数据处理模块 - 加载 CWRU 格式 .mat 文件 + 多种采样预处理
对应 MATLAB training_stage_prepro.m
"""
import os
import numpy as np
import scipy.io as sio


def read_mat_data(filepath):
    """读取单个 .mat 文件，返回 DE 振动信号 (1D array) 或 None"""
    try:
        mat = sio.loadmat(filepath)
        fields = [k for k in mat.keys() if not k.startswith('__')]
        # 优先找 DE 字段
        for f in fields:
            if 'DE' in f.upper():
                sig = mat[f].flatten()
                if len(sig) > 100:
                    return sig.astype(float)
        # fallback: 找最长的数组字段
        best, best_len = None, 0
        for f in fields:
            val = mat[f]
            if isinstance(val, np.ndarray) and val.size > best_len:
                best, best_len = val, val.size
        if best is not None and best_len > 100:
            return best.flatten().astype(float)
    except Exception:
        pass
    return None


def inspect_mat(filepath):
    """检查 .mat 文件结构，返回可读字符串"""
    try:
        mat = sio.loadmat(filepath)
        lines = []
        for k, v in mat.items():
            if k.startswith('__'):
                continue
            if isinstance(v, np.ndarray):
                lines.append(f"  {k}: shape={v.shape}, dtype={v.dtype}")
            else:
                lines.append(f"  {k}: {type(v).__name__}")
        return "\n".join(lines) if lines else "  (无有效字段)"
    except Exception as e:
        return f"  读取失败: {e}"


def _parse_rpm_from_filename(filename):
    """从文件名中猜测 RPM"""
    import re
    name = os.path.basename(filename).replace('.mat', '')
    # 常见 CWRU 文件名格式: 97.mat, 105.mat, OR007@6_0.mat 等
    rpm_map = {
        '97': 1797, '98': 1797, '99': 1797, '100': 1797,
        '105': 1797, '106': 1797, '107': 1797, '108': 1797,
        '109': 1772, '110': 1772, '111': 1772, '112': 1772,
        '118': 1797, '119': 1797, '120': 1797, '121': 1797,
        '122': 1797, '123': 1797, '124': 1797, '125': 1797,
        '130': 1797, '131': 1797, '132': 1797, '133': 1797,
        '144': 1797, '145': 1797, '146': 1797, '147': 1797,
        '169': 1797, '170': 1797, '171': 1797, '172': 1797,
        '174': 1730, '175': 1730, '176': 1730, '177': 1730,
        '189': 1797, '190': 1797, '191': 1797, '192': 1797,
        '197': 1797, '198': 1797, '199': 1797, '200': 1797,
        '201': 1750, '202': 1750, '203': 1750, '204': 1750,
        '209': 1797, '210': 1797, '211': 1797, '212': 1797,
        '213': 1730, '214': 1730, '215': 1730, '216': 1730,
        '217': 1750, '218': 1750, '219': 1750, '220': 1750,
        '222': 1797, '223': 1797, '224': 1797, '225': 1797,
        '226': 1797, '227': 1797, '228': 1797, '229': 1797,
        '230': 1730, '231': 1730, '232': 1730, '233': 1730,
        '234': 1750, '235': 1750, '236': 1750, '237': 1750,
        '238': 1797, '239': 1797, '240': 1797, '241': 1797,
        '242': 1730, '243': 1730, '244': 1730, '245': 1730,
        '246': 1750, '247': 1750, '248': 1750, '249': 1750,
    }
    # 尝试从文件名提取数字
    nums = re.findall(r'\d+', name)
    for n in nums:
        if n in rpm_map:
            return rpm_map[n]
    # 尝试从文件名直接提取 RPM
    rpm_match = re.search(r'(\d{3,5})rpm', name.lower())
    if rpm_match:
        return int(rpm_match.group(1))
    return 1797  # 默认


def load_all_data(folder_path):
    """
    加载文件夹中所有 .mat 文件，返回 dict: {filename: signal_array}
    """
    folder_path = str(folder_path)
    if not os.path.isdir(folder_path):
        return {}
    result = {}
    for f in sorted(os.listdir(folder_path)):
        if f.lower().endswith('.mat'):
            fp = os.path.join(folder_path, f)
            sig = read_mat_data(fp)
            if sig is not None and len(sig) > 100:
                result[f] = sig
    return result


def fixed_sampling_preprocess(data_dict, signal_len, signal_num, fs=48000):
    """
    固定长度采样预处理
    返回 dict: X_train, y_train, X_val, y_val, X_test, y_test, num_classes, class_names
    """
    from utils.features import extract_features_batch

    file_list = sorted(data_dict.keys())
    n_files = len(file_list)
    if n_files == 0:
        raise ValueError("无有效数据文件")

    all_X, all_y = [], []
    class_names = []

    for i, fname in enumerate(file_list):
        sig = data_dict[fname]
        n_samples = min(signal_num, len(sig) // signal_len)
        if n_samples < 1:
            continue
        # 随机选取起始点
        indices = np.random.choice(len(sig) - signal_len, n_samples, replace=False)
        segments = np.array([sig[idx:idx + signal_len] for idx in sorted(indices)])
        all_X.append(segments)
        all_y.append(np.full(n_samples, i + 1))  # 1-based labels
        class_names.append(fname)

    if not all_X:
        raise ValueError("无法从数据中提取足够样本")

    X = np.vstack(all_X)
    y = np.concatenate(all_y)
    n_total = len(y)

    # 打乱
    perm = np.random.permutation(n_total)
    X, y = X[perm], y[perm]

    # 划分 70/20/10
    n_train = int(round(n_total * 0.7))
    n_val = int(round(n_total * 0.2))

    splits = {
        'X_train': X[:n_train], 'y_train': y[:n_train],
        'X_val': X[n_train:n_train + n_val], 'y_val': y[n_train:n_train + n_val],
        'X_test': X[n_train + n_val:], 'y_test': y[n_train + n_val:],
        'num_classes': n_files,
        'class_names': class_names,
    }
    return splits


def period_sampling_preprocess(data_dict, fs=48000, rate=(0.7, 0.2, 0.1)):
    """
    周期采样预处理 - 对应 MATLAB training_stage_prepro
    按轴承旋转周期切分样本，提取 16 维特征
    """
    from utils.features import extract_features_batch

    file_list = sorted(data_dict.keys())
    n_files = len(file_list)

    all_samples, all_labels = [], []
    class_names = []

    for i, fname in enumerate(file_list):
        sig = data_dict[fname]
        rpm = _parse_rpm_from_filename(fname)

        # 一个周期的采样点数
        period_pts = int(round(fs * 60 / rpm))
        n_periods = len(sig) // period_pts

        if n_periods < 1:
            continue

        # 随机排列周期索引
        perm = np.random.permutation(n_periods)

        segments = []
        for j in range(n_periods):
            start = perm[j] * period_pts
            one_period = sig[start:start + period_pts]
            if len(one_period) == period_pts:
                segments.append(one_period)

        if not segments:
            continue

        segments = np.array(segments)
        # 提取 16 维特征
        feats = extract_features_batch(segments)
        all_samples.append(feats)
        all_labels.append(np.full(len(feats), i + 1))
        class_names.append(fname)

    if not all_samples:
        raise ValueError("无法从数据中提取足够样本")

    X = np.vstack(all_samples)
    y = np.concatenate(all_labels)
    n_total = len(y)

    # 打乱
    perm = np.random.permutation(n_total)
    X, y = X[perm], y[perm]

    # 划分
    n_train = int(round(n_total * rate[0]))
    n_val = int(round(n_total * rate[1]))

    splits = {
        'X_train': X[:n_train], 'y_train': y[:n_train],
        'X_val': X[n_train:n_train + n_val], 'y_val': y[n_train:n_train + n_val],
        'X_test': X[n_train + n_val:], 'y_test': y[n_train + n_val:],
        'num_classes': n_files,
        'class_names': class_names,
    }
    return splits


def order_tracking_preprocess(data_dict, signal_len, signal_num, fs=48000, orders_per_rev=1024):
    """
    阶次分析预处理：时域信号 → 角度域信号
    消除转速变化影响
    """
    file_list = sorted(data_dict.keys())
    n_files = len(file_list)

    all_X, all_y = [], []
    class_names = []

    for i, fname in enumerate(file_list):
        sig = data_dict[fname]
        rpm = _parse_rpm_from_filename(fname)

        # 转换到角度域
        angle_sig = time_to_angle_domain(sig, fs, rpm, orders_per_rev)

        n_samples = min(signal_num, len(angle_sig) // signal_len)
        if n_samples < 1:
            continue

        indices = np.random.choice(len(angle_sig) - signal_len, n_samples, replace=False)
        segments = np.array([angle_sig[idx:idx + signal_len] for idx in sorted(indices)])
        all_X.append(segments)
        all_y.append(np.full(n_samples, i + 1))
        class_names.append(fname)

    if not all_X:
        raise ValueError("无法从数据中提取足够样本")

    X = np.vstack(all_X)
    y = np.concatenate(all_y)
    n_total = len(y)

    perm = np.random.permutation(n_total)
    X, y = X[perm], y[perm]

    n_train = int(round(n_total * 0.7))
    n_val = int(round(n_total * 0.2))

    splits = {
        'X_train': X[:n_train], 'y_train': y[:n_train],
        'X_val': X[n_train:n_train + n_val], 'y_val': y[n_train:n_train + n_val],
        'X_test': X[n_train + n_val:], 'y_test': y[n_train + n_val:],
        'num_classes': n_files,
        'class_names': class_names,
    }
    return splits


def time_to_angle_domain(sig, fs, rpm, orders_per_rev=1024):
    """
    时域信号 → 角度域信号（等角度重采样）
    """
    fr = rpm / 60.0  # 转频 Hz
    n_revs = len(sig) / fs * fr  # 总转数
    n_angle_samples = int(n_revs * orders_per_rev)

    if n_angle_samples < 10:
        return np.zeros(max(n_angle_samples, 10))

    # 构造时间轴和角度轴
    t = np.arange(len(sig)) / fs
    angle = t * fr * 2 * np.pi  # 累积角度 (rad)

    # 等角度间隔采样
    angle_target = np.linspace(0, angle[-1], n_angle_samples)
    angle_sig = np.interp(angle_target, angle, sig)

    return angle_sig


def normalize_splits(splits):
    """对数据集做 Z-score 标准化（基于训练集统计量）"""
    X_train = splits['X_train']
    mu = np.mean(X_train, axis=0)
    sigma = np.std(X_train, axis=0, ddof=1)
    sigma = np.where(sigma == 0, 1e-10, sigma)

    splits = dict(splits)  # shallow copy
    for k in ('X_train', 'X_val', 'X_test'):
        splits[k] = (splits[k] - mu) / sigma
        splits[k] = np.nan_to_num(splits[k], nan=0.0, posinf=1e10, neginf=-1e10)

    splits['_mu'] = mu
    splits['_sigma'] = sigma
    return splits
