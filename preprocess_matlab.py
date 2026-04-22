"""
预处理模块 — 严格对应 MATLAB main.m 前处理流程
================================================
Step 0: 读取 XJTU-SY CSV 数据, 取水平通道
Step 1: 滑动窗口 3σ 离群点检测 (window=32768, overlap=50%)
Step 2: fillmissing('linear') 线性插值修复
Step 3: LR_WDSC 整流 (正/负部分分别线性插值)
"""

import numpy as np
import pandas as pd
from pathlib import Path


# ══════════════════════════════════════════════════════════════════════════════
# Step 0: 读取数据
# ══════════════════════════════════════════════════════════════════════════════
def load_xjtu_sy_data(folder_path):
    """
    读取 XJTU-SY 轴承数据集

    对应 MATLAB:
        csv_acc_path_list = dir(fullfile(file_path,'*.csv'));
        csv_order_name = sort_nat({csv_acc_path_list.name});
        csv_acc = csvread(fullfile(file_path,csv_acc_name{1}),1,0);
        csv_acc_data(:,:,j) = csv_acc;
        csv_acc_data = reshape(csv_acc_data_change, 2, [])';
        data = csv_acc_data(:,1);   % 只要水平通道

    参数:
        folder_path: CSV 文件所在目录

    返回:
        data: 水平通道振动信号 (1D array)
    """
    folder = Path(folder_path)
    csv_files = sorted(folder.glob('*.csv'))

    if len(csv_files) == 0:
        raise FileNotFoundError(f"在 {folder_path} 中未找到 CSV 文件")

    all_chunks = []
    for j, csv_file in enumerate(csv_files):
        df = pd.read_csv(csv_file, header=0)  # skip row 1 header
        # MATLAB: csvacc = csvread(..., 1, 0) → 跳过表头, 读全部数值列
        # XJTU-SY CSV 有 2 列: 水平通道, 竖直通道
        vals = df.values.astype(float)          # (n_rows, 2)
        all_chunks.append(vals)
        print(f'{j+1}/{len(csv_files)}: 读取 {csv_file.name}')

    # MATLAB: csv_acc_data = reshape(permute(csv_acc_data,[2 1 3]), 2, [])'
    # 即把所有 CSV 按行拼接, 保留 2 通道
    csv_acc_data = np.vstack(all_chunks)        # (N_total, 2)

    # 只要水平通道 (第1列, MATLAB 1-indexed → Python 0-indexed)
    data = csv_acc_data[:, 0]

    return data


# ══════════════════════════════════════════════════════════════════════════════
# Step 1: 滑动窗口 3σ 离群点检测
# ══════════════════════════════════════════════════════════════════════════════
def sliding_window_3sigma(data, sample_rate=25600, window_time=1.28,
                          sigma_threshold=3.0):
    """
    滑动窗口内进行 3σ 离群点检测

    严格对应 MATLAB main.m 第 47-72 行:

        window_size  = round(window_time * sample_rate);   % 32768
        overlap      = floor(window_size * 0.5);           % 16384
        num_windows  = floor((length(data)-window_size)/(window_size-overlap)) +1;

        current_start = 1;
        for i = 1:num_windows
            w_start = current_start;
            w_end   = w_start + window_size - 1;
            seg = data(w_start : w_end);
            mu = mean(seg); sigmaV = std(seg);
            upperBound = mu + 3*sigmaV;
            lowerBound = mu - 3*sigmaV;
            mask = (seg < lowerBound) | (seg > upperBound);
            seg(mask) = NaN;
            data(w_start : w_end) = seg;
            current_start = current_start + (window_size - overlap);
        end

    参数:
        data:           原始振动信号 (1D array)
        sample_rate:    采样频率 (Hz), 默认 25600
        window_time:    滑动窗口时间 (s), 默认 1.28
        sigma_threshold: σ 倍数阈值, 默认 3.0

    返回:
        data_nan:       离群点标记为 NaN 的信号
        n_outliers:     检测到的离群点总数
    """
    data = np.asarray(data, dtype=float).copy()
    N = len(data)

    window_size = round(window_time * sample_rate)          # 32768
    overlap     = int(np.floor(window_size * 0.5))          # 16384
    step        = window_size - overlap                      # 16384

    num_windows = (N - window_size) // step + 1

    print(f'data长度={N}, window_size={window_size}, '
          f'overlap={overlap}, total windows={num_windows}')

    n_outliers = 0
    current_start = 0   # 0-indexed (MATLAB 是 1-indexed)

    for i in range(num_windows):
        w_start = current_start
        w_end   = w_start + window_size
        if w_end > N:
            break

        seg = data[w_start:w_end]

        mu     = np.mean(seg)               # MATLAB: mean(seg)
        sigmaV = np.std(seg, ddof=0)        # MATLAB: std(seg) → ddof=0

        upperBound = mu + sigma_threshold * sigmaV
        lowerBound = mu - sigma_threshold * sigmaV

        # -- 判断离群点, 并置 NaN --
        mask = (seg < lowerBound) | (seg > upperBound)
        n_outliers += int(np.sum(mask))
        seg[mask] = np.nan

        # -- 写回 data --
        data[w_start:w_end] = seg

        # -- 窗口向后移动 --
        current_start += step

    return data, n_outliers


# ══════════════════════════════════════════════════════════════════════════════
# Step 2: 线性插值修复 NaN
# ══════════════════════════════════════════════════════════════════════════════
def fillmissing_linear(data):
    """
    线性插值修复 NaN 值

    对应 MATLAB: data_filt = fillmissing(data, 'linear');

    参数:
        data: 含 NaN 的信号

    返回:
        data_filt: 修复后的信号
    """
    data = np.asarray(data, dtype=float).copy()

    nan_mask = np.isnan(data)
    if not np.any(nan_mask):
        return data

    valid_idx = np.where(~nan_mask)[0]
    nan_idx   = np.where(nan_mask)[0]

    if len(valid_idx) == 0:
        return np.zeros_like(data)

    # numpy interp: 对 NaN 位置做线性插值
    data[nan_idx] = np.interp(nan_idx, valid_idx, data[valid_idx])

    return data


# ══════════════════════════════════════════════════════════════════════════════
# Step 3: LR_WDSC 整流
# ══════════════════════════════════════════════════════════════════════════════
def lr_wdsc_rectify(WDSC):
    """
    LR_WDSC 整流 — 正/负部分分别线性插值

    严格对应 MATLAB main.m 第 78-157 行:
        pos_keep = NaN(size(WDSC));
        pos_idx  = find(WDSC > 0);
        ...正数部分: 从第一个正数开始, 遇到比当前基准小的正数就插值...
        neg_keep = NaN(size(WDSC));
        neg_idx  = find(WDSC < 0);
        ...负数部分: 从第一个负数开始, 遇到比当前基准大的负数就插值...
        LR_WDSC = pos_keep;
        LR_WDSC(isnan(LR_WDSC)) = neg_keep(isnan(LR_WDSC));
        LR_WDSC(isnan(LR_WDSC)) = WDSC(isnan(LR_WDSC));

    参数:
        WDSC: 经 fillmissing 修复后的信号

    返回:
        LR_WDSC: 整流后的信号
    """
    WDSC = np.asarray(WDSC, dtype=float)

    # ── 正数部分 ──────────────────────────────────────────────────────
    pos_idx = np.where(WDSC > 0)[0]
    pos_keep = np.full_like(WDSC, np.nan)

    if len(pos_idx) > 0:
        # 以第一个正数为初始基准
        base_ptr = 0
        current_value = WDSC[pos_idx[base_ptr]]
        pos_keep[pos_idx[base_ptr]] = current_value

        i = base_ptr + 1
        while i < len(pos_idx):
            candidate_val = WDSC[pos_idx[i]]

            if candidate_val >= current_value:
                # 幅值 >= 基准, 直接赋值
                pos_keep[pos_idx[i]] = candidate_val
                current_value = candidate_val
                base_ptr = i
                i += 1
            else:
                # 幅值 < 基准, 继续往后找第一个 >= 基准的正数
                seg_start = base_ptr
                while i < len(pos_idx) and WDSC[pos_idx[i]] < current_value:
                    i += 1

                if i < len(pos_idx):
                    # 找到满足条件的候选
                    candidate_val = WDSC[pos_idx[i]]
                    seg_indices = pos_idx[seg_start:i + 1]   # 含首尾
                    N_seg = len(seg_indices) - 1              # 区间数

                    for k, idx in enumerate(seg_indices):
                        interp_val = current_value + (k / max(N_seg, 1)) * \
                                     (candidate_val - current_value)
                        pos_keep[idx] = interp_val

                    current_value = candidate_val
                    base_ptr = i
                    i += 1
                else:
                    # 未找到, 剩余全部赋为当前最大值
                    for r in range(seg_start + 1, len(pos_idx)):
                        pos_keep[pos_idx[r]] = current_value
                    break

    # ── 负数部分 ──────────────────────────────────────────────────────
    neg_idx = np.where(WDSC < 0)[0]
    neg_keep = np.full_like(WDSC, np.nan)

    if len(neg_idx) > 0:
        base_ptr = 0
        current_value = WDSC[neg_idx[base_ptr]]
        neg_keep[neg_idx[base_ptr]] = current_value

        i = base_ptr + 1
        while i < len(neg_idx):
            candidate_val = WDSC[neg_idx[i]]

            if candidate_val <= current_value:
                # 比基准更负, 直接赋值
                neg_keep[neg_idx[i]] = candidate_val
                current_value = candidate_val
                base_ptr = i
                i += 1
            else:
                # 比基准大 (不够负), 往后找第一个 <= 基准的负数
                seg_start = base_ptr
                while i < len(neg_idx) and WDSC[neg_idx[i]] > current_value:
                    i += 1

                if i < len(neg_idx):
                    candidate_val = WDSC[neg_idx[i]]
                    seg_indices = neg_idx[seg_start:i + 1]
                    N_seg = len(seg_indices) - 1

                    for k, idx in enumerate(seg_indices):
                        interp_val = current_value + (k / max(N_seg, 1)) * \
                                     (candidate_val - current_value)
                        neg_keep[idx] = interp_val

                    current_value = candidate_val
                    base_ptr = i
                    i += 1
                else:
                    for r in range(seg_start + 1, len(neg_idx)):
                        neg_keep[neg_idx[r]] = current_value
                    break

    # ── 合并 ──────────────────────────────────────────────────────────
    LR_WDSC = pos_keep.copy()
    LR_WDSC[np.isnan(LR_WDSC)] = neg_keep[np.isnan(LR_WDSC)]
    # 零值位置保留原始值
    LR_WDSC[np.isnan(LR_WDSC)] = WDSC[np.isnan(LR_WDSC)]

    return LR_WDSC


# ══════════════════════════════════════════════════════════════════════════════
# 一键调用: 完整预处理流程
# ══════════════════════════════════════════════════════════════════════════════
def preprocess(data, sample_rate=25600, window_time=1.28, sigma_threshold=3.0):
    """
    完整预处理流程 (对应 MATLAB main.m 前处理部分)

    流程:
        1. 滑动窗口 3σ 离群点检测 → NaN
        2. fillmissing('linear') 线性插值
        3. LR_WDSC 正负分别整流

    参数:
        data:            原始振动信号 (1D array)
        sample_rate:     采样频率 (Hz)
        window_time:     滑动窗口时间 (s)
        sigma_threshold: σ 倍数阈值

    返回:
        LR_WDSC:         预处理后的信号
        data_nan:        3σ 标记后 (含 NaN)
        data_filt:       插值修复后
        n_outliers:      离群点数量
    """
    # Step 1: 3σ 离群点检测
    data_nan, n_outliers = sliding_window_3sigma(
        data, sample_rate, window_time, sigma_threshold
    )

    # Step 2: 线性插值
    data_filt = fillmissing_linear(data_nan)

    # Step 3: LR_WDSC 整流
    LR_WDSC = lr_wdsc_rectify(data_filt)

    return LR_WDSC, data_nan, data_filt, n_outliers


# ══════════════════════════════════════════════════════════════════════════════
# 直接运行示例
# ══════════════════════════════════════════════════════════════════════════════
if __name__ == '__main__':
    import matplotlib.pyplot as plt

    # ── 设置数据路径 ───────────────────────────────────────────────────
    DATA_DIR = './XJTU-SY_Bearing_Datasets/Data/XJTU-SY_Bearing_Datasets/' \
               '35Hz12kN2100rmp/Bearing1_1'

    sample_rate  = 25600
    window_time  = 1.28
    window_size  = round(window_time * sample_rate)   # 32768
    overlap      = int(np.floor(window_size * 0.5))   # 16384

    # ── Step 0: 读取数据 ──────────────────────────────────────────────
    try:
        data = load_xjtu_sy_data(DATA_DIR)
    except FileNotFoundError:
        # 没有真实数据时生成模拟数据演示
        print('未找到数据, 使用模拟数据演示...')
        np.random.seed(42)
        N = 25600 * 100  # 100s
        data = np.random.randn(N) * 0.5
        # 注入一些离群点
        outlier_idx = np.random.choice(N, 200, replace=False)
        data[outlier_idx] *= 20

    data1 = data.copy()
    print(f'原始数据长度: {len(data)}')

    # ── Step 1: 3σ 离群点检测 ─────────────────────────────────────────
    data_nan, n_outliers = sliding_window_3sigma(
        data, sample_rate, window_time, sigma_threshold=3.0
    )
    print(f'检测到离群点: {n_outliers} 个')

    # ── Step 2: 线性插值 ──────────────────────────────────────────────
    data_filt = fillmissing_linear(data_nan)

    # ── Step 3: LR_WDSC 整流 ─────────────────────────────────────────
    LR_WDSC = lr_wdsc_rectify(data_filt)

    # ── 可视化 ────────────────────────────────────────────────────────
    max_plot = min(len(data), 20000)
    t = np.arange(max_plot) / sample_rate

    fig, axes = plt.subplots(4, 1, figsize=(14, 12), sharex=True)

    axes[0].plot(t, data1[:max_plot], linewidth=0.3, color='#2196F3')
    axes[0].set_title('原始信号')
    axes[0].set_ylabel('幅值')
    axes[0].grid(True, alpha=0.3)

    # 3σ 标记后: 用红色标 NaN 位置
    display_nan = data_nan[:max_plot].copy()
    nan_mask = np.isnan(display_nan)
    axes[1].plot(t, np.where(nan_mask, 0, display_nan), linewidth=0.3, color='#FF9800')
    if np.any(nan_mask):
        axes[1].scatter(t[nan_mask], np.zeros(np.sum(nan_mask)),
                        s=2, color='red', alpha=0.5, label='离群点(NaN)')
    axes[1].set_title('3σ 离群点检测后')
    axes[1].set_ylabel('幅值')
    axes[1].legend(fontsize=8)
    axes[1].grid(True, alpha=0.3)

    axes[2].plot(t, data_filt[:max_plot], linewidth=0.3, color='#4CAF50')
    axes[2].set_title('fillmissing linear 插值修复后')
    axes[2].set_ylabel('幅值')
    axes[2].grid(True, alpha=0.3)

    axes[3].plot(t, LR_WDSC[:max_plot], linewidth=0.3, color='#F44336')
    axes[3].set_title('LR_WDSC 整流后')
    axes[3].set_ylabel('幅值')
    axes[3].set_xlabel('时间 (s)')
    axes[3].grid(True, alpha=0.3)

    plt.suptitle('预处理流程 — 对应 MATLAB main.m', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig('preprocess_result.png', dpi=150, bbox_inches='tight')
    plt.show()
    print('✅ 预处理完成, 结果已保存为 preprocess_result.png')
