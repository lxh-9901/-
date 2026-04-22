"""
轴承故障诊断可视化学习平台 - Streamlit 版
============================================
合并版：故障诊断（15+模型 · 14面板 · 交叉验证 · 数据增强 · AI助手）
      + 性能退化评估（数据级融合 · FSC-WD健康指标 · MHMMR阶段划分）
"""
import os, sys, json, time, pickle, zipfile, io, shutil, tempfile, warnings
from pathlib import Path
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold, KFold, LeaveOneOut, RepeatedStratifiedKFold
from scipy.signal import hilbert as _hilbert, find_peaks as _find_peaks
from scipy.signal import stft as _stft

# ── 可选依赖 ──
try:
    import xgboost as xgb; HAS_XGB = True
except ImportError:
    HAS_XGB = False
try:
    import lightgbm as lgb; HAS_LGB = True
except ImportError:
    HAS_LGB = False
try:
    import pywt; HAS_PYWT = True
except ImportError:
    HAS_PYWT = False
try:
    import requests as _requests; HAS_REQUESTS = True
except ImportError:
    HAS_REQUESTS = False

# ── 千问 API 调用函数（DashScope OpenAI 兼容接口） ──
def _call_llm(api_key, messages, model="qwen-turbo", temperature=0.7, max_tokens=2048):
    """调用千问 API（DashScope），返回回复文本"""
    if not HAS_REQUESTS:
        return "❌ 需要安装 requests: pip install requests"
    url = "https://dashscope.aliyuncs.com/compatible-mode/v1/chat/completions"
    headers = {"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"}
    payload = {"model": model, "messages": messages, "temperature": temperature, "max_tokens": max_tokens}
    try:
        resp = _requests.post(url, headers=headers, json=payload, timeout=60)
        resp.raise_for_status()
        data = resp.json()
        return data["choices"][0]["message"]["content"]
    except _requests.exceptions.Timeout:
        return "⏰ 请求超时，请稍后重试"
    except _requests.exceptions.HTTPError as e:
        return f"❌ API 错误: {resp.status_code} - {resp.text[:200]}"
    except Exception as e:
        return f"❌ 调用失败: {e}"


def _build_context_prompt():
    """根据当前平台状态构建上下文提示词"""
    parts = ["你是「轴承故障诊断可视化学习平台」的AI教学助手。你的职责是帮助学生理解轴承故障诊断中的机器学习/深度学习概念、分析模型结果、解答疑问。"]

    if S.get('data_dict') and S.data_dict:
        n_files = len(S.data_dict)
        file_info = []
        for fn, sig in S.data_dict.items():
            file_info.append(f"{fn}: {len(sig):,} 个采样点")
        parts.append(f"\n当前已加载数据 ({n_files} 个文件):\n" + "\n".join(file_info))

    if S.get('trained') and S.trained:
        mname = MODEL_INFO.get(S.model_key, (S.model_key, ''))[0]
        parts.append(f"\n当前已训练模型: {mname}")
        parts.append(f"测试准确率: {S.test_acc*100:.2f}%")
        parts.append(f"类别数: {S.num_classes}")
        if S.class_names:
            parts.append(f"类别: {', '.join(S.class_names)}")
        parts.append(f"训练耗时: {S.elapsed:.1f}s")
        if S.get('early_stop_info'):
            parts.append(f"早停信息: {S.early_stop_info}")

        if S.get('history') and S.history:
            h = S.history
            acc_key = 'accuracy' if 'accuracy' in h else 'acc'
            val_acc_key = 'val_accuracy' if 'val_accuracy' in h else 'val_acc'
            if acc_key in h:
                parts.append(f"最终训练准确率: {h[acc_key][-1]:.4f}, 最终验证准确率: {h.get(val_acc_key, [0])[-1]:.4f}")
            if 'loss' in h:
                parts.append(f"最终训练损失: {h['loss'][-1]:.4f}, 最终验证损失: {h.get('val_loss', [0])[-1]:.4f}")
            parts.append(f"实际训练轮次: {len(h.get('loss', []))}")

        if S.get('y_true') is not None and S.get('y_pred') is not None:
            from sklearn.metrics import confusion_matrix as _cm
            cm = _cm(S.y_true, S.y_pred)
            nc = S.num_classes
            labels = S.class_names if S.class_names else [str(i+1) for i in range(nc)]
            parts.append("\n混淆矩阵:")
            header = "真实\\预测 | " + " | ".join(labels)
            parts.append(header)
            for i in range(nc):
                row = f"{labels[i]} | " + " | ".join(str(cm[i,j]) for j in range(nc))
                parts.append(row)

    if S.get('compare_records') and S.compare_records:
        parts.append(f"\n历史训练记录 ({len(S.compare_records)} 次):")
        for i, r in enumerate(S.compare_records):
            parts.append(f"  {i+1}. {r['name']}: 准确率={r['acc']*100:.2f}%, F1={r['f1']:.4f}, 耗时={r['elapsed']:.1f}s")

    parts.append("\n请根据以上平台状态，用中文回答学生的问题。回答要专业但易懂，适合教学场景。如果学生问的是通用概念问题，不需要依赖以上数据。")
    return "\n".join(parts)

# ── 项目模块 ──
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from utils.data_handler import read_mat_data, load_all_data as _load_all_data_raw, fixed_sampling_preprocess, period_sampling_preprocess, order_tracking_preprocess, time_to_angle_domain, _parse_rpm_from_filename, normalize_splits, inspect_mat
from utils.features import extract_features, extract_features_batch, FEATURE_NAMES
try:
    from utils.health_indicators import (fast_sc, ws_distance,
                                          compute_lr_wdsc, normalize_minmax,
                                          calculate_monotonicity, calculate_segmented_robustness)
    HAS_HI = True
except ImportError:
    HAS_HI = False
try:
    from utils.mhmmr import (learn_mhmmr, select_best_k, divide_stages,
                              design_matrix, map_estimate)
    HAS_MHMMR = True
except ImportError:
    HAS_MHMMR = False
try:
    from utils.feature_level_fusion import (
        feature_level_fusion_pipeline, feature_level_fusion_pipeline_app,
        compare_hi_methods,
        preprocess_signal, extract_multi_domain_features,
        extract_multi_domain_features_batch,
        extract_time_domain_features, extract_freq_domain_features,
        extract_time_freq_features,
        compute_spearman_correlation, select_by_spearman,
        mrmr_selection, compute_rf_importance_weights,
        compute_shap_values,
        build_health_indicator, generate_rul_from_hi,
        calculate_monotonicity as _calc_mon,
        normalize_minmax as _flf_nm,
        XJTU_SY_WORKING_CONDITIONS,
        MULTI_DOMAIN_NAMES, TIME_DOMAIN_NAMES, FREQ_DOMAIN_NAMES, TF_NAMES)
    from utils.preprocess_matlab import (
        preprocess as _preprocess_matlab,
        sliding_window_3sigma,
        fillmissing_linear,
        lr_wdsc_rectify,
    )
    HAS_FLF = True
except ImportError:
    HAS_FLF = False

# ── 特征选择模块 (对照 MATLAB main.m) ──
try:
    from utils.feature_selection import (
        compute_spearman_correlation as _fs_spearman,
        select_by_spearman as _fs_select_spearman,
        mrmr_selection as _fs_mrmr,
        divide_bearing_life_3sigma,
        generate_rul_from_rms_3sigma,
        build_time_stamps,
        run_feature_selection,
    )
    HAS_FS = True
except ImportError:
    HAS_FS = False


def _mat_cache_key(folder_path):
    """生成 .mat 文件夹的缓存 key"""
    import hashlib
    folder_path = Path(folder_path)
    if not folder_path.is_dir():
        return str(folder_path)
    h = hashlib.md5()
    for f in sorted(folder_path.glob('*.mat')):
        h.update(f.name.encode())
        h.update(str(f.stat().st_mtime_ns).encode())
    return f"{folder_path}:{h.hexdigest()}"


@st.cache_data(show_spinner=False)
def load_all_data(cache_key):
    """带缓存的 load_all_data，cache_key 由 _mat_cache_key 生成"""
    folder_path = cache_key.rsplit(':', 1)[0]
    return _load_all_data_raw(folder_path)


@st.cache_data(show_spinner=False)
def _inspect_mat_cached(filepath):
    """带缓存的 inspect_mat"""
    return inspect_mat(filepath)


# ════════════════════════════════════════════════════════════
#  辅助函数
# ════════════════════════════════════════════════════════════
def _predict_classes(model, X, is_dl):
    """统一预测接口，返回 1-based 类别编号"""
    if is_dl:
        return np.argmax(model.predict(X[..., np.newaxis], verbose=0), axis=1) + 1
    return model.predict(X)


def _predict_proba(model, X, is_dl):
    """统一概率预测接口，返回 (n_samples, n_classes) 或 None"""
    if is_dl:
        return model.predict(X[..., np.newaxis], verbose=0)
    if hasattr(model, 'predict_proba'):
        return model.predict_proba(X)
    return None


def _safe_temp_dir(prefix='_tmp_'):
    key = f'_tmpdir_{prefix}'
    if key not in st.session_state or not os.path.isdir(st.session_state[key]):
        st.session_state[key] = tempfile.mkdtemp(prefix=prefix)
    return st.session_state[key]


def _sanitize_features(X):
    return np.nan_to_num(X, nan=0.0, posinf=1e10, neginf=-1e10)


# ── 数据增强函数 ──
def _augment_noise(X, sigma=0.02):
    """添加高斯噪声"""
    return X + np.random.normal(0, sigma, X.shape)


def _augment_shift(X, max_shift=None):
    """时间偏移（循环移位）"""
    if max_shift is None:
        max_shift = max(1, X.shape[1] // 10)
    result = np.empty_like(X)
    for i in range(len(X)):
        s = np.random.randint(-max_shift, max_shift + 1)
        result[i] = np.roll(X[i], s)
    return result


def _augment_scale(X, sigma=0.1):
    """幅值缩放"""
    factors = np.random.normal(1.0, sigma, (len(X), 1))
    return X * factors


def _augment_crop(X, crop_ratio=0.1):
    """随机裁剪后插值回原始长度"""
    T = X.shape[1]
    crop_len = max(1, int(T * crop_ratio))
    start = np.random.randint(0, crop_len)
    end = T - (crop_len - start)
    result = np.empty_like(X)
    for i in range(len(X)):
        cropped = X[i, start:end]
        result[i] = np.interp(np.linspace(0, 1, T), np.linspace(0, 1, len(cropped)), cropped)
    return result


def apply_augmentation(X, y, aug_config):
    """根据配置对训练集做数据增强"""
    aug_X, aug_y = [X.copy()], [y.copy()]
    if aug_config.get('noise'):
        aug_X.append(_augment_noise(X, aug_config['noise_sigma']))
        aug_y.append(y.copy())
    if aug_config.get('shift'):
        aug_X.append(_augment_shift(X))
        aug_y.append(y.copy())
    if aug_config.get('scale'):
        aug_X.append(_augment_scale(X, aug_config['scale_sigma']))
        aug_y.append(y.copy())
    if aug_config.get('crop'):
        aug_X.append(_augment_crop(X, aug_config['crop_ratio']))
        aug_y.append(y.copy())
    return np.concatenate(aug_X), np.concatenate(aug_y)


# ── 特征时间序列转换 ──
def _to_feature_timeseries(splits, seg_len, n_steps, mu=None, std=None):
    """将原始信号段转换为特征时间序列。
    输入 splits['X_train'] shape: (n_samples, signal_len)
    输出 shape: (n_samples, n_steps, 16)
    """
    def _extract_one(signal, seg_len, n_steps):
        total = len(signal)
        n_segs = total // seg_len
        if n_segs < 1:
            return np.zeros((n_steps, 16))
        n_use = min(n_segs, n_steps)
        feats = np.zeros((n_steps, 16))
        for j in range(n_use):
            seg = signal[j * seg_len:(j + 1) * seg_len]
            feats[j] = extract_features(seg)
        # 不足的部分用最后一段特征填充
        if n_use < n_steps:
            feats[n_use:] = feats[n_use - 1]
        return feats

    result = {}
    for split_key in ('X_train', 'X_val', 'X_test'):
        raw = splits[split_key]
        feat_list = [_extract_one(raw[i], seg_len, n_steps) for i in range(len(raw))]
        result[split_key] = np.array(feat_list)  # (n_samples, n_steps, 16)

    # 对训练集计算全局 min/max，统一归一化
    Xf = result['X_train']
    feat_min = Xf.reshape(-1, 16).min(axis=0)
    feat_max = Xf.reshape(-1, 16).max(axis=0)
    feat_range = feat_max - feat_min
    feat_range[feat_range < 1e-10] = 1.0

    for k in ('X_train', 'X_val', 'X_test'):
        result[k] = (result[k] - feat_min) / feat_range
        result[k] = np.nan_to_num(result[k], nan=0.0)

    result['num_classes'] = splits['num_classes']
    result['class_names'] = splits['class_names']
    result['y_train'] = splits['y_train']
    result['y_val'] = splits['y_val']
    result['y_test'] = splits['y_test']
    return result, feat_min, feat_range


def _build_feature_ts_model(n_steps, num_classes):
    """特征时间序列分类模型：输入 (n_steps, 16)"""
    from tensorflow.keras.models import Sequential
    from tensorflow.keras.layers import (Input, Conv1D, BatchNormalization,
                                         ReLU, GlobalAveragePooling1D,
                                         Dense, Softmax, Dropout)
    layers = [
        Input((n_steps, 16)),
        Conv1D(64, 3, padding='same'),
        BatchNormalization(),
        ReLU(),
        Conv1D(128, 3, padding='same'),
        BatchNormalization(),
        ReLU(),
        Dropout(0.3),
        GlobalAveragePooling1D(),
        Dense(64, activation='relu'),
        Dropout(0.3),
        Dense(num_classes),
        Softmax(),
    ]
    return Sequential(layers)


# ── 新模型构建函数（Keras） ──
def _build_resnet_1d(input_shape, num_classes, num_blocks=3):
    from tensorflow import keras
    from tensorflow.keras import layers
    inp = layers.Input(shape=input_shape)
    x = layers.Conv1D(64, 7, padding='same')(inp)
    x = layers.BatchNormalization()(x)
    x = layers.ReLU()(x)
    for i in range(num_blocks):
        shortcut = x
        filters = 64 * (2 ** min(i, 3))
        x = layers.Conv1D(filters, 3, padding='same')(x)
        x = layers.BatchNormalization()(x)
        x = layers.ReLU()(x)
        x = layers.Conv1D(filters, 3, padding='same')(x)
        x = layers.BatchNormalization()(x)
        if shortcut.shape[-1] != filters:
            shortcut = layers.Conv1D(filters, 1, padding='same')(shortcut)
        x = layers.Add()([x, shortcut])
        x = layers.ReLU()(x)
        if i < num_blocks - 1:
            x = layers.MaxPooling1D(2)(x)
    x = layers.GlobalAveragePooling1D()(x)
    x = layers.Dense(100, activation='relu')(x)
    out = layers.Dense(num_classes, activation='softmax')(x)
    return keras.Model(inp, out, name='ResNet1D')


def _build_inception_1d(input_shape, num_classes, num_modules=2):
    from tensorflow import keras
    from tensorflow.keras import layers
    def _inception_module(x, filters=32):
        b1 = layers.Conv1D(filters, 1, padding='same', activation='relu')(x)
        b2 = layers.Conv1D(filters, 3, padding='same', activation='relu')(x)
        b3 = layers.Conv1D(filters, 5, padding='same', activation='relu')(x)
        b4 = layers.MaxPooling1D(3, strides=1, padding='same')(x)
        b4 = layers.Conv1D(filters, 1, padding='same', activation='relu')(b4)
        return layers.Concatenate()([b1, b2, b3, b4])
    inp = layers.Input(shape=input_shape)
    x = inp
    for i in range(num_modules):
        x = _inception_module(x, 32)
        if i < num_modules - 1:
            x = layers.MaxPooling1D(2)(x)
    x = layers.GlobalAveragePooling1D()(x)
    x = layers.Dense(100, activation='relu')(x)
    out = layers.Dense(num_classes, activation='softmax')(x)
    return keras.Model(inp, out, name='Inception1D')


def _build_tcn(input_shape, num_classes, num_levels=4):
    from tensorflow import keras
    from tensorflow.keras import layers
    inp = layers.Input(shape=input_shape)
    x = inp
    for i in range(num_levels):
        dilation = 2 ** i
        filters = 64
        c1 = layers.Conv1D(filters, 3, padding='causal', dilation_rate=dilation, activation='relu')(x)
        c1 = layers.BatchNormalization()(c1)
        c1 = layers.Conv1D(filters, 3, padding='causal', dilation_rate=dilation, activation='relu')(c1)
        c1 = layers.BatchNormalization()(c1)
        if x.shape[-1] != filters:
            x = layers.Conv1D(filters, 1, padding='same')(x)
        x = layers.Add()([x, c1])
        x = layers.ReLU()(x)
    x = layers.GlobalAveragePooling1D()(x)
    x = layers.Dense(100, activation='relu')(x)
    out = layers.Dense(num_classes, activation='softmax')(x)
    return keras.Model(inp, out, name='TCN')


def _build_cnn_lstm(input_shape, num_classes, cnn_filters=64, lstm_units=64):
    from tensorflow import keras
    from tensorflow.keras import layers
    inp = layers.Input(shape=input_shape)
    x = layers.Conv1D(cnn_filters, 5, padding='same', activation='relu')(inp)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling1D(2)(x)
    x = layers.Conv1D(cnn_filters * 2, 3, padding='same', activation='relu')(x)
    x = layers.BatchNormalization()(x)
    x = layers.LSTM(lstm_units)(x)
    x = layers.Dense(100, activation='relu')(x)
    out = layers.Dense(num_classes, activation='softmax')(x)
    return keras.Model(inp, out, name='CNN_LSTM')


# ── 可视化模型搭建器 ──
def _build_custom_model_from_layers(layers_cfg, input_shape, num_classes):
    """从用户配置的层列表构建 Keras 模型"""
    from tensorflow import keras
    model = keras.Sequential(name='CustomModel')
    model.add(keras.layers.Input(shape=input_shape))

    for layer in layers_cfg:
        lt = layer['type']
        if lt == 'Conv1D':
            model.add(keras.layers.Conv1D(
                layer.get('filters', 32), layer.get('kernel_size', 3),
                padding='same', activation='relu'))
        elif lt == 'BatchNormalization':
            model.add(keras.layers.BatchNormalization())
        elif lt == 'MaxPool1D':
            model.add(keras.layers.MaxPool1D(layer.get('pool_size', 2)))
        elif lt == 'LSTM':
            model.add(keras.layers.LSTM(
                layer.get('units', 64),
                return_sequences=layer.get('return_seq', False)))
        elif lt == 'GRU':
            model.add(keras.layers.GRU(
                layer.get('units', 64),
                return_sequences=layer.get('return_seq', False)))
        elif lt == 'Dropout':
            model.add(keras.layers.Dropout(layer.get('rate', 0.3)))
        elif lt == 'Flatten':
            model.add(keras.layers.Flatten())
        elif lt == 'Dense':
            model.add(keras.layers.Dense(
                layer.get('units', 100), activation='relu'))
        elif lt == 'GlobalAveragePooling1D':
            model.add(keras.layers.GlobalAveragePooling1D())

    model.add(keras.layers.Dense(num_classes, activation='softmax'))

    # 显式构建模型，确保所有层的形状已确定
    model.build(input_shape=(None,) + input_shape)

    model.compile(optimizer=keras.optimizers.Adam(1e-3),
                  loss='sparse_categorical_crossentropy', metrics=['accuracy'])

    buf = io.StringIO()
    model.summary(print_fn=lambda x: buf.write(x + '\n'))
    return model, buf.getvalue()


def _generate_fault_signal(fault_type, shaft_rpm, fs, duration, n_elements=9,
                           severity=1.0, resonant_freq=3000, damping=0.05):
    """生成模拟轴承故障信号"""
    n = int(fs * duration)
    if n < 10:
        return np.zeros(max(n, 10))
    t = np.arange(n) / fs
    fr = shaft_rpm / 60.0
    bpfi = 0.5 * n_elements * fr * (1 + 0.3)
    bpfo = 0.5 * n_elements * fr * (1 - 0.3)
    bsf = 0.5 * (1 - 0.3**2) * fr / 0.3 * (fs / (2 * resonant_freq))

    noise = np.random.normal(0, 0.05, n)
    if fault_type == '正常':
        return noise + 0.1 * np.sin(2 * np.pi * fr * t)
    freq_map = {'内圈故障': bpfi, '外圈故障': bpfo, '滚动体故障': bsf}
    freq = freq_map.get(fault_type, bpfi)
    if freq <= 0:
        return noise
    period = max(1, int(fs / freq))
    impulse_len = max(1, int(3 * fs / resonant_freq))
    impulse_t = np.arange(impulse_len) / fs
    impulse = severity * np.exp(-damping * 2 * np.pi * resonant_freq * impulse_t) * \
              np.sin(2 * np.pi * resonant_freq * impulse_t)
    signal = noise.copy()
    il = len(impulse)
    if il > 0 and n > il:
        for i in range(0, n - il, period):
            shift = np.random.randint(-2, 3) if fault_type == '内圈故障' else 0
            start = max(0, min(i + shift, n - il))
            end = min(start + il, n)
            if end > start:
                sl = end - start
                signal[start:end] += impulse[:sl]
    if fault_type == '滚动体故障' and il > 0:
        for i in range(0, n, max(1, 4 * period)):
            if np.random.random() < 0.3 and i + il <= n:
                signal[i:i + il] += 0.5 * severity * impulse
    return signal


# ── 新 DL 模型训练函数 ──
def _train_new_dl(build_fn, X_train, y_train, X_val, y_val, X_test, y_test,
                  num_classes, hp, progress_cb=None):
    """训练新 DL 模型（ResNet/Inception/TCN/CNN-LSTM），返回 (model, history, acc, elapsed)"""
    from tensorflow import keras
    if progress_cb:
        progress_cb(0.2, "构建模型...")

    input_shape = (X_train.shape[1], 1)
    model = build_fn(input_shape, num_classes)

    lr_init = hp.get('lr', 0.001)
    lr_drop = hp.get('lr_drop', 0.5)
    lr_period = hp.get('lr_period', 10)
    patience = hp.get('patience', 10)
    epochs = hp.get('epochs', 20)
    batch_size = hp.get('batch_size', 128)

    # 使用 Adam 优化器 + 梯度裁剪，比 SGD 对新架构更稳定
    optimizer = keras.optimizers.Adam(learning_rate=lr_init, clipnorm=1.0)
    model.compile(optimizer=optimizer, loss='sparse_categorical_crossentropy', metrics=['accuracy'])

    callbacks = [
        keras.callbacks.EarlyStopping(patience=patience, restore_best_weights=True, monitor='val_accuracy'),
        keras.callbacks.LearningRateScheduler(lambda ep: lr_init * (lr_drop ** (ep // lr_period))),
    ]

    if progress_cb:
        progress_cb(0.25, "开始训练...")

    # sparse_categorical_crossentropy 要求 0-based 标签 [0, num_classes)
    # splits 返回的标签是 1-based，需要减 1
    y_train_0 = y_train - 1 if y_train.min() >= 1 else y_train
    y_val_0 = y_val - 1 if y_val.min() >= 1 else y_val
    y_test_0 = y_test - 1 if y_test.min() >= 1 else y_test

    t0 = time.time()
    history = model.fit(
        X_train[..., np.newaxis], y_train_0,
        validation_data=(X_val[..., np.newaxis], y_val_0),
        epochs=epochs, batch_size=batch_size,
        callbacks=callbacks, verbose=0
    )
    elapsed = time.time() - t0

    if progress_cb:
        progress_cb(0.85, "评估模型...")

    test_loss, test_acc = model.evaluate(X_test[..., np.newaxis], y_test_0, verbose=0)

    hist = {k: v for k, v in history.history.items()}
    if 'accuracy' in hist:
        hist['acc'] = hist['accuracy']
    if 'val_accuracy' in hist:
        hist['val_acc'] = hist['val_accuracy']

    return model, hist, test_acc, elapsed


# ════════════════════════════════════════════════════════════
#  性能退化评估 - 辅助函数
# ════════════════════════════════════════════════════════════

def compute_lambda(omega_dsm, omega_var):
    """求解加权融合系数 (对应 MATLAB computeLambda.m)"""
    omega_dsm = np.asarray(omega_dsm, dtype=float)
    omega_var = np.asarray(omega_var, dtype=float)
    A11 = np.dot(omega_dsm, omega_dsm)
    A12 = np.dot(omega_dsm, omega_var)
    A22 = np.dot(omega_var, omega_var)
    A = np.array([[A11, A12], [A12, A22]])
    b = np.array([A11, A22])
    lam = np.linalg.solve(A + 1e-6 * np.eye(2), b)
    return lam


def teager_energy(signal):
    """Teager 能量算子 (TEO): T[n] = x[n]² - x[n-1]·x[n+1]"""
    signal = np.asarray(signal, dtype=float)
    x = signal[1:-1]
    T = x ** 2 - signal[:-2] * signal[2:]
    return T


def teager_energy_kurtosis(signal):
    """脉冲能量峰度 (TEK) - Teager 能量的峰度"""
    T = teager_energy(signal)
    mu = np.mean(T)
    T_centered = T - mu
    n = len(T)
    numerator = (n - 1) * np.sum(T_centered ** 4)
    denominator = np.sum(T_centered ** 2) ** 2
    if denominator < 1e-30:
        return 0.0
    return numerator / denominator


def data_level_fusion(h_data, v_data):
    """数据级加权融合：RMS + 脉冲能量峰度"""
    h_data = np.asarray(h_data, dtype=float)
    v_data = np.asarray(v_data, dtype=float)
    rms_h = np.sqrt(np.mean(h_data ** 2))
    rms_v = np.sqrt(np.mean(v_data ** 2))
    rmss = np.array([rms_h, rms_v])
    tek_h = teager_energy_kurtosis(h_data)
    tek_v = teager_energy_kurtosis(v_data)
    teks = np.array([tek_h, tek_v])
    omega_rms = rmss / (np.sum(rmss) + 1e-30)
    omega_tek = teks / (np.sum(teks) + 1e-30)
    lam = compute_lambda(omega_rms, omega_tek)
    omega_combined = np.abs(lam[0] * omega_rms + lam[1] * omega_tek)
    omega_combined = omega_combined / (np.sum(omega_combined) + 1e-30)
    fused = generate_fused_signal(h_data, v_data, omega_combined)
    return {
        'rms_h': rms_h, 'rms_v': rms_v,
        'tek_h': tek_h, 'tek_v': tek_v,
        'omega_combined': omega_combined,
        'fused_signal': fused
    }


def generate_fused_signal(h_data, v_data, omega):
    """双通道加权融合: fused = ω_h · h + ω_v · v"""
    h_data = np.asarray(h_data, dtype=float)
    v_data = np.asarray(v_data, dtype=float)
    min_len = min(len(h_data), len(v_data))
    return omega[0] * h_data[:min_len] + omega[1] * v_data[:min_len]


@st.cache_data(show_spinner="加载 XJTU-SY 数据中...")
def load_xjtu_sy_data(cache_key):
    """加载 XJTU-SY 轴承退化数据集（带 Streamlit 缓存）"""
    folder_path = cache_key.rsplit(':', 1)[0]
    return _load_xjtu_sy_data_impl(folder_path)


def _cache_key_for_folder(folder_path):
    """生成文件夹的缓存 key（基于文件名+修改时间的哈希）"""
    import hashlib
    folder_path = Path(folder_path)
    if not folder_path.is_dir():
        return str(folder_path)
    csv_files = sorted(folder_path.glob('*.csv'))
    h = hashlib.md5()
    for f in csv_files:
        h.update(f.name.encode())
        h.update(str(f.stat().st_mtime_ns).encode())
    return f"{folder_path}:{h.hexdigest()}"


def _load_xjtu_sy_data_impl(folder_path):
    """加载 XJTU-SY 轴承退化数据集"""
    folder_path = Path(folder_path)
    csv_files = sorted(folder_path.glob('*.csv'),
                       key=lambda f: int(f.stem) if f.stem.isdigit() else 0)
    if not csv_files:
        return None
    all_h, all_v = [], []
    rms_h_list, rms_v_list = [], []
    tek_h_list, tek_v_list = [], []
    omega_list, fused_list = [], []
    for csv_file in csv_files:
        try:
            df = pd.read_csv(csv_file, header=0)
            h_data = df.iloc[:, 0].dropna().values.astype(float)
            v_data = df.iloc[:, 1].dropna().values.astype(float)
        except Exception:
            continue
        all_h.append(h_data)
        all_v.append(v_data)
        result = data_level_fusion(h_data, v_data)
        rms_h_list.append(result['rms_h'])
        rms_v_list.append(result['rms_v'])
        tek_h_list.append(result['tek_h'])
        tek_v_list.append(result['tek_v'])
        omega_list.append(result['omega_combined'])
        fused_list.append(result['fused_signal'])
    if not rms_h_list:
        return None
    rms_fused = [np.sqrt(np.mean(f ** 2)) for f in fused_list]
    mon_fused = calculate_monotonicity(rms_fused) if HAS_HI else 0.0
    return {
        'rms_h': np.array(rms_h_list), 'rms_v': np.array(rms_v_list),
        'tek_h': np.array(tek_h_list), 'tek_v': np.array(tek_v_list),
        'omega_combined': np.array(omega_list),
        'fused_signals': fused_list,
        'raw_h': all_h, 'raw_v': all_v,
        'rms_fused': np.array(rms_fused),
        'mon_fused': mon_fused,
        'n_files': len(rms_h_list),
    }


# ════════════════════════════════════════════════════════════
#  全局配置 & 会话状态
# ════════════════════════════════════════════════════════════
st.set_page_config(page_title="轴承故障诊断学习平台", page_icon="⚙️", layout="wide")

plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

MODEL_INFO = {
    '1D_CNN':          ('1D-CNN',  '通过一维卷积核自动提取振动信号的局部特征模式，适合捕捉冲击类故障的时域特征，训练速度快。'),
    'LSTM':            ('LSTM',    '长短期记忆网络，能学习振动信号的长程时序依赖关系，适合分析周期性故障模式。'),
    'GRU':             ('GRU',     '门控循环单元，LSTM的简化版本，参数更少训练更快，性能与LSTM接近。'),
    'BiLSTM':          ('BiLSTM',  '双向LSTM，同时从正向和反向分析信号，能捕获更完整的上下文信息。'),
    'CNN_LSTM':        ('CNN-LSTM','CNN提取局部特征后送入LSTM学习时序关系，结合两者优势。'),
    'ResNet_1D':       ('ResNet-1D','残差网络，通过跳跃连接解决深层网络训练困难问题，可构建更深的特征提取器。'),
    'Inception_1D':    ('Inception-1D','多尺度并行卷积，同时用不同感受野捕获信号特征，信息更丰富。'),
    'TCN':             ('TCN',     '时序卷积网络，用因果膨胀卷积替代RNN，并行训练快，感受野可调。'),
    'random_forest':   ('随机森林', '集成多棵决策树投票决策，抗过拟合能力强，可输出特征重要性排序。'),
    'SVM':             ('SVM',     '支持向量机，通过核函数将数据映射到高维空间寻找最优分类超平面，小样本表现好。'),
    'KNN':             ('KNN',     'K近邻，根据最近的K个训练样本投票分类，原理简单直观，无需训练过程。'),
    'decision_tree':   ('决策树',   '通过一系列if-else规则进行分类，决策过程完全透明可解释，适合教学演示。'),
    'naive_bayes':     ('朴素贝叶斯','基于贝叶斯定理计算各类别的后验概率，假设特征相互独立，计算效率高。'),
    'gradient_boosting':('梯度提升','通过多轮迭代逐步修正前一轮的错误，集成弱分类器形成强分类器。'),
}
if HAS_XGB:
    MODEL_INFO['XGBoost'] = ('XGBoost', '极端梯度提升，GBDT的高效工程实现，内置正则化防过拟合，工业界广泛使用。')
if HAS_LGB:
    MODEL_INFO['LightGBM'] = ('LightGBM', '微软开发的高效梯度提升框架，基于直方图加速，大数据集上速度优势明显。')

DL_MODELS = {'1D_CNN', 'LSTM', 'GRU', 'BiLSTM', 'CNN_LSTM', 'ResNet_1D', 'Inception_1D', 'TCN'}
NEW_DL_MODELS = {'ResNet_1D', 'Inception_1D', 'TCN', 'CNN_LSTM'}
NEW_ML_MODELS = {'XGBoost', 'LightGBM'}
ML_MODELS = set(MODEL_INFO) - DL_MODELS
COLORS_10 = plt.cm.tab10(np.linspace(0, 1, 10))

# ── CWRU 文件名解析 ──
_CWRU_FAULT_MAP = {
    # 48kHz 外圈故障 - 带缺陷位置 @6（6点钟方向）和 @3（3点钟方向）
    'OR007@6': '外圈故障@6(0.007")',  'OR014@6': '外圈故障@6(0.014")',  'OR021@6': '外圈故障@6(0.021")',
    'OR007@3': '外圈故障@3(0.007")',  'OR014@3': '外圈故障@3(0.014")',  'OR021@3': '外圈故障@3(0.021")',
    'OR007@12': '外圈故障@12(0.007")', 'OR014@12': '外圈故障@12(0.014")', 'OR021@12': '外圈故障@12(0.021")',
    # 通用故障编码（12kHz / 不带位置标注的48kHz）
    'B007': '滚动体故障(0.007")', 'B014': '滚动体故障(0.014")', 'B021': '滚动体故障(0.021")',
    'IR007': '内圈故障(0.007")',  'IR014': '内圈故障(0.014")',  'IR021': '内圈故障(0.021")',
    'OR007': '外圈故障(0.007")',  'OR014': '外圈故障(0.014")',  'OR021': '外圈故障(0.021")',
    # 正常数据 & 旧版数字编号
    '97': '正常', '105': '内圈故障(0.007")', '130': '内圈故障(0.014")',
    '169': '内圈故障(0.021")', '118': '外圈故障(0.007")', '144': '外圈故障(0.014")',
    '197': '外圈故障(0.021")', '122': '滚动体故障(0.007")', '189': '滚动体故障(0.014")',
    '226': '滚动体故障(0.021")',
}


def _parse_cwru_label(filename):
    name = filename.replace('.mat', '').replace('\\', '/').split('/')[-1]
    for code, label in _CWRU_FAULT_MAP.items():
        if code in name:
            return label
    if 'normal' in name.lower() or name.strip().startswith('97'):
        return '正常'
    return name


def _pretty_class_names(raw_names):
    seen = {}
    result = []
    for f in raw_names:
        label = _parse_cwru_label(f)
        if label in seen:
            seen[label] += 1
            label = f"{label}({seen[label]})"
        else:
            seen[label] = 1
        result.append(label)
    return result


def _init_state():
    defaults = dict(
        trained=False, model=None, model_key='', scaler_mean=None, scaler_std=None,
        history=None, test_acc=0, y_true=None, y_pred=None, num_classes=0,
        class_names=[], elapsed=0, compare_records=[], signal_len=2048,
        signal_num=1000, data_dict=None, raw_signals={}, num_layers=1,
        use_period=False, cv_results=None, X_test_feat=None, y_test_labels=None,
        llm_key=None, chat_history=[], preset_config=None,
        custom_layers=[], custom_model_key=None, custom_model_queued=False,
        fault_anim_frame=0,
        # 性能退化评估状态
        deg_data=None,
        fsc_wdsc=None, fsc_lr_wdsc=None, fsc_rms_norm=None,
        fsc_alpha_arr=None, fsc_f_arr=None, fsc_Nw=None,
        fsc_alpha_max=None, fsc_Fs=None, fsc_FCF=None,
        mhmmr_model=None, mhmmr_best_k=None, mhmmr_bic=None,
        mhmmr_all_models=None, mhmmr_hi=None, mhmmr_time=None,
        mhmmr_Xp=None, mhmmr_Xf=None, mhmmr_L_max=None, mhmmr_stages=None,
        # 维护策略状态
        maint_results=None, maint_params=None, maint_hi=None, maint_time=None,
        # Gamma 过程参数（预注册默认值，确保 number_input 始终从 session_state 读取）
        gamma_alpha=5.0, gamma_u=60.0, gamma_L_max=0.41,
        gamma_Xf=None, gamma_Xp=None, gamma_D_target=0.01,
        # 数据加载缓存标记
        _mat_cached_names=(), _deg_cached_names=(),
    )
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


_init_state()
S = st.session_state


# ════════════════════════════════════════════════════════════
#  模式选择
# ════════════════════════════════════════════════════════════
st.sidebar.header("🧭 工作模式")
app_mode = st.sidebar.radio("选择功能模块", ['故障诊断', '性能退化评估'],
                             format_func=lambda x: '⚙️ ' + x if x == '故障诊断' else '📉 ' + x,
                             horizontal=True)
st.sidebar.divider()


# ════════════════════════════════════════════════════════════
#  侧边栏 - 控制面板（故障诊断模式）
# ════════════════════════════════════════════════════════════
if app_mode == '故障诊断':
    with st.sidebar:
        st.header("⚙️ 控制面板")

        # --- 数据上传 ---
        st.subheader("📁 数据上传")
        uploaded = st.file_uploader("选择 .mat 数据文件（可多选）", type=['mat'], accept_multiple_files=True)
        if uploaded:
            # ── 最开头：检测文件变化，完全命中缓存时零开销返回 ──
            current_mat_names = tuple(sorted(f.name for f in uploaded))
            cached_mat_names = S.get('_mat_cached_names', ())

            if current_mat_names == cached_mat_names and S.data_dict is not None:
                # 缓存命中：数据已在 session_state，跳过一切
                st.success(f"✅ 已加载 {len(S.data_dict)} 个文件（缓存）")
            else:
                # 文件变化或首次上传：写盘 + 加载
                tmp_dir = _safe_temp_dir('data_')
                for old_f in os.listdir(tmp_dir):
                    try:
                        os.remove(os.path.join(tmp_dir, old_f))
                    except OSError:
                        pass
                for f in uploaded:
                    with open(os.path.join(tmp_dir, f.name), 'wb') as fp:
                        fp.write(f.getbuffer())
                S.data_dict = load_all_data(_mat_cache_key(tmp_dir))
                S._mat_cached_names = current_mat_names
                if S.data_dict:
                    st.success(f"✅ 已加载 {len(S.data_dict)} 个文件")
                    for fn in S.data_dict:
                        label = _parse_cwru_label(fn)
                        st.caption(f"  📄 {label}  ({len(S.data_dict[fn]):,} 点)")
                else:
                    st.error("未找到有效信号，请检查文件格式")

            # 调试信息：仅在文件变化时重新解析
            if current_mat_names != cached_mat_names:
                with st.expander("🔧 .mat 文件结构（调试）"):
                    for f in uploaded:
                        fpath = os.path.join(_safe_temp_dir('data_'), f.name)
                        if os.path.exists(fpath):
                            st.code(f"📄 {f.name}\n{_inspect_mat_cached(fpath)}")

        st.divider()

        # --- 预设经典实验 ---
        st.subheader("🧪 预设实验")
        PRESET_EXPERIMENTS = {
            '--- 选择预设实验 ---': None,
            '🔬 快速入门：1D-CNN vs 随机森林': {
                'desc': '用最常见的两种方法做对比，理解深度学习和传统ML的区别。适合第一次使用。',
                'models': ['1D_CNN', 'random_forest'],
                'sampling': '固定长度采样', 'signal_len': 2048, 'signal_num': 500,
                'dl_hp': {'epochs': 20, 'batch_size': 128, 'lr': 0.01, 'num_layers': 3,
                           'lr_drop': 0.5, 'lr_period': 10, 'patience': 10},
            },
            '📊 全模型对比（14种）': {
                'desc': '一次跑完所有模型，生成完整的对比报告。需要较长时间（10-30分钟）。',
                'models': 'all',
                'sampling': '固定长度采样', 'signal_len': 2048, 'signal_num': 1000,
                'dl_hp': {'epochs': 30, 'batch_size': 128, 'lr': 0.01, 'num_layers': 3,
                           'lr_drop': 0.5, 'lr_period': 10, 'patience': 10},
            },
            '🏗️ 深度网络深度对比（CNN层数 1→8）': {
                'desc': '固定模型为1D-CNN，从1层到8层逐个训练，观察层数对准确率和训练时间的影响。',
                'models': ['1D_CNN'], 'sweep': 'num_layers', 'sweep_range': (1, 8),
                'sampling': '固定长度采样', 'signal_len': 2048, 'signal_num': 500,
                'dl_hp': {'epochs': 20, 'batch_size': 128, 'lr': 0.01, 'num_layers': 3,
                           'lr_drop': 0.5, 'lr_period': 10, 'patience': 10},
            },
            '🧮 信号长度影响实验（512→4096）': {
                'desc': '固定模型为随机森林，对比不同信号长度对分类效果的影响。',
                'models': ['random_forest'], 'sweep': 'signal_len', 'sweep_range': [512, 1024, 2048, 4096],
                'sampling': '固定长度采样', 'signal_len': 2048, 'signal_num': 1000,
                'dl_hp': {},
            },
        }
        preset_name = st.selectbox("选择预设实验", list(PRESET_EXPERIMENTS.keys()),
                                     help="预设实验包含推荐的模型、参数和对比方案，点击后自动配置。数据仍需自行上传。")
        preset = PRESET_EXPERIMENTS[preset_name]
        if preset:
            st.info(f"📋 {preset['desc']}")
            if st.button("⚡ 应用预设配置", type="secondary", width='stretch'):
                # 把预设参数写入 session state 的对应 key
                if isinstance(preset['models'], list) and len(preset['models']) == 1:
                    S['_sb_model'] = preset['models'][0]
                if preset.get('sampling'):
                    S['_rb_sampling'] = preset['sampling']
                if preset.get('signal_len'):
                    S['_ni_signal_len'] = preset['signal_len']
                if preset.get('signal_num'):
                    S['_ni_signal_num'] = preset['signal_num']
                if preset.get('dl_hp'):
                    hp = preset['dl_hp']
                    if 'epochs' in hp:     S['_ni_epochs'] = hp['epochs']
                    if 'batch_size' in hp:  S['_ni_batch_size'] = hp['batch_size']
                    if 'lr' in hp:          S['_ni_lr'] = hp['lr']
                    if 'lr_drop' in hp:     S['_ni_lr_drop'] = hp['lr_drop']
                    if 'lr_period' in hp:   S['_ni_lr_period'] = hp['lr_period']
                    if 'patience' in hp:    S['_ni_patience'] = hp['patience']
                    if 'num_layers' in hp:  S['_sl_num_layers'] = hp['num_layers']
                S.preset_config = preset
                st.rerun()

        # 预设已应用的提示
        if S.get('preset_config') and S.preset_config:
            p = S.preset_config
            model_str = ', '.join(MODEL_INFO.get(m, (m,))[0] for m in (p['models'] if isinstance(p['models'], list) else list(MODEL_INFO.keys())))
            st.success(f"🧪 预设已应用: {model_str}")

        st.divider()

        # --- 采样方式 ---
        st.subheader("🔬 采样方式")
        sampling = st.radio("选择采样方式", ['固定长度采样', '自动周期采样', '阶次分析采样'], horizontal=True, key='_rb_sampling')
        use_period = (sampling == '自动周期采样')
        use_order = (sampling == '阶次分析采样')

        # 特征时间序列模式
        if not use_period and not use_order:
            use_feat_ts = st.checkbox("🧩 特征时间序列模式",
                                       help="将信号切段后提取16维特征，用特征的演变趋势（而非原始信号）作为模型输入。适合学习特征随时间的变化模式。")
        else:
            use_feat_ts = False

        if not use_period and not use_order:
            c1, c2 = st.columns(2)
            signal_len = c1.number_input("信号长度", 64, 8192, 2048, step=128, key='_ni_signal_len',
                                          help="每个信号片段的采样点数。太短丢失低频信息，太长计算慢且包含冗余。2048 对应约 42ms（48kHz 采样率），推荐 512~4096。")
            signal_num = c2.number_input("样本/类", 50, 5000, 1000, step=50, key='_ni_signal_num',
                                          help="每个故障类别截取的样本数量。太少模型学不充分，太多训练慢。推荐 500~2000，各类别数量均衡即可。")
            S.signal_len, S.signal_num = signal_len, signal_num
        elif use_order:
            st.info("💡 阶次分析将时域信号重采样为角度域信号，消除转速影响。不同转速的同种故障在角度域中特征一致。")
            c1, c2, c3 = st.columns(3)
            signal_len = c1.number_input("角度域信号长度", 64, 8192, 1024, step=64, key='_ni_signal_len',
                                          help="角度域中每个样本的采样点数。1024 约等于 1 转（orders_per_rev=1024 时）。")
            signal_num = c2.number_input("样本/类", 50, 5000, 1000, step=50, key='_ni_signal_num',
                                          help="每个故障类别截取的样本数量。")
            orders_per_rev = c3.number_input("每转采样点数", 128, 4096, 1024, step=128, key='_ni_orders',
                                              help="角度域分辨率，值越大越精细但数据量越大。1024 是常用值。")
            S.signal_len, S.signal_num = signal_len, signal_num
            S.orders_per_rev = orders_per_rev

        st.divider()

        # --- 数据增强 ---
        st.subheader("🔄 数据增强")
        aug_enable = st.checkbox("启用数据增强", value=False, help="对训练集做增强以扩充数据量，提升模型泛化能力")
        aug_config = {'noise': False, 'shift': False, 'scale': False, 'crop': False,
                      'noise_sigma': 0.02, 'scale_sigma': 0.1, 'crop_ratio': 0.1}
        if aug_enable:
            c1, c2 = st.columns(2)
            aug_config['noise'] = c1.checkbox("🔊 添加噪声", help="给信号叠加高斯噪声，模拟传感器噪声环境")
            aug_config['shift'] = c2.checkbox("↔️ 时间偏移", help="随机循环移位信号，模拟采集时间差异")
            aug_config['scale'] = c1.checkbox("📐 幅值缩放", help="随机缩放信号振幅，模拟传感器灵敏度差异")
            aug_config['crop'] = c2.checkbox("✂️ 随机裁剪", help="随机裁剪后插值恢复，增强局部特征鲁棒性")
            if aug_config['noise']:
                aug_config['noise_sigma'] = st.slider("噪声强度 σ", 0.001, 0.2, 0.02, format="%.3f")
            if aug_config['scale']:
                aug_config['scale_sigma'] = st.slider("缩放波动 σ", 0.01, 0.5, 0.1, format="%.2f")
            if aug_config['crop']:
                aug_config['crop_ratio'] = st.slider("裁剪比例", 0.02, 0.3, 0.1, format="%.2f")
            n_aug = 1 + sum([aug_config['noise'], aug_config['shift'], aug_config['scale'], aug_config['crop']])
            st.caption(f"增强后训练集将扩大 {n_aug} 倍")

            # ── 增强效果预览 ──
            if S.get('data_dict') and S.data_dict:
                if st.button("👁️ 预览增强效果", key='aug_preview_btn',
                              help="随机选取一条信号，展示各增强策略的效果"):
                    # 取第一条信号的一段作为样本
                    first_key = list(S.data_dict.keys())[0]
                    raw_sig = S.data_dict[first_key]
                    np.random.seed(123)
                    seg_len = min(2048, len(raw_sig))
                    start = np.random.randint(0, max(1, len(raw_sig) - seg_len))
                    sample = raw_sig[start:start + seg_len].reshape(1, -1).astype(float)

                    # 收集要展示的增强
                    aug_items = []
                    if aug_config['noise']:
                        aug_items.append(('🔊 添加噪声 (σ={})'.format(aug_config['noise_sigma']),
                                          _augment_noise(sample.copy(), aug_config['noise_sigma'])))
                    if aug_config['shift']:
                        aug_items.append(('↔️ 时间偏移', _augment_shift(sample.copy())))
                    if aug_config['scale']:
                        aug_items.append(('📐 幅值缩放 (σ={})'.format(aug_config['scale_sigma']),
                                          _augment_scale(sample.copy(), aug_config['scale_sigma'])))
                    if aug_config['crop']:
                        aug_items.append(('✂️ 随机裁剪 ({:.0%})'.format(aug_config['crop_ratio']),
                                          _augment_crop(sample.copy(), aug_config['crop_ratio'])))

                    if aug_items:
                        n_plots = len(aug_items)
                        fig_aug, axes_aug = plt.subplots(n_plots, 1,
                                                          figsize=(7, max(3, n_plots * 2.2)),
                                                          sharex=True)
                        if n_plots == 1:
                            axes_aug = [axes_aug]
                        t_axis = np.arange(seg_len)
                        for ax, (title, auged) in zip(axes_aug, aug_items):
                            ax.plot(t_axis, sample[0], color='#9E9E9E', linewidth=0.8,
                                    alpha=0.7, label='原始信号')
                            ax.plot(t_axis, auged[0], color='#1565C0', linewidth=0.8,
                                    alpha=0.9, label='增强后')
                            ax.set_title(title, fontsize=10, loc='left')
                            ax.legend(fontsize=7, loc='upper right')
                            ax.grid(alpha=0.2)
                        axes_aug[-1].set_xlabel('采样点')
                        fig_aug.suptitle('数据增强效果对比', fontsize=12, fontweight='bold', y=1.01)
                        plt.tight_layout()
                        st.pyplot(fig_aug)
                        plt.close(fig_aug)
                    else:
                        st.info("请至少勾选一种增强策略")

        st.divider()

        # --- 模型选择 ---
        st.subheader("🧠 模型选择")
        model_key = st.selectbox("选择模型", list(MODEL_INFO.keys()),
                                  format_func=lambda k: MODEL_INFO[k][0], key='_sb_model')
        display_name, desc = MODEL_INFO[model_key]

        # ── 知识卡片 ──
        KNOWLEDGE_CARDS = {
            '1D_CNN': ('视觉皮层启发', '卷积核在信号上滑动提取局部模式', '✅ 训练快，适合初学者\n✅ 自动特征提取\n⚠️ 对长程依赖建模弱', '快速分类、教学演示、资源受限场景'),
            'LSTM': ('记忆门控机制', '通过遗忘门/输入门/输出门选择性记住重要信息', '✅ 擅长长序列建模\n⚠️ 训练慢，参数多\n⚠️ 梯度可能消失', '周期性故障模式、趋势分析'),
            'GRU': ('简化的门控', '合并遗忘门和输入门为更新门，参数更少', '✅ 比LSTM快，效果接近\n⚠️ 表达能力略弱于LSTM', '需要快速迭代的场景'),
            'BiLSTM': ('双向记忆', '正向和反向各跑一遍LSTM，拼接结果', '✅ 上下文信息更完整\n⚠️ 参数量翻倍，更慢', '需要全局上下文的分类任务'),
            'CNN_LSTM': ('先空间后时间', 'CNN提取局部特征 → LSTM学习时序关系', '✅ 结合两者优势\n⚠️ 超参数更多', '复杂振动信号、多尺度特征'),
            'ResNet_1D': ('跳跃连接', '输入直接加到输出，让梯度畅通无阻', '✅ 可以训练很深的网络\n⚠️ 需要更多数据', '深层特征提取、高精度需求'),
            'Inception_1D': ('多尺度并行', '同时用1/3/5三种卷积核，再拼接', '✅ 多感受野信息丰富\n⚠️ 结构复杂', '信号包含多种尺度特征时'),
            'TCN': ('因果膨胀卷积', '用膨胀率控制感受野，可并行训练', '✅ 比RNN快很多\n✅ 感受野可调\n⚠️ 对超参数敏感', '替代RNN的首选、大数据集'),
            'random_forest': ('集体智慧', '训练多棵不同的决策树，投票决定结果', '✅ 不容易过拟合\n✅ 可看特征重要性\n⚠️ 对高维数据效率低', '教学首选、基线模型、小数据'),
            'SVM': ('最大间隔', '找到能最"宽"地分开两类数据的超平面', '✅ 小样本表现好\n⚠️ 大数据训练慢\n⚠️ 多分类需包装', '数据量少、需要高精度'),
            'KNN': ('近朱者赤', '新样本的类别由最近的K个邻居投票决定', '✅ 零训练时间，直观易懂\n⚠️ 预测慢，受维度影响大', '快速原型、教学演示'),
            'decision_tree': ('规则树', '沿着树的分支做一系列if-else判断', '✅ 完全可解释\n⚠️ 容易过拟合', '需要解释决策过程时'),
            'naive_bayes': ('概率推理', '假设特征独立，用贝叶斯公式算概率', '✅ 速度极快\n⚠️ 独立假设常不成立', '快速基线、文本分类'),
            'gradient_boosting': ('知错能改', '每棵树专门修正前面树的错误', '✅ 精度通常很高\n⚠️ 不能并行，慢', '竞赛常用、追求精度'),
        }
        if HAS_XGB:
            KNOWLEDGE_CARDS['XGBoost'] = ('工程优化的GBDT', '在梯度提升基础上加正则化、列采样等工程优化', '✅ 精度高、防过拟合\n✅ 工业级稳定\n⚠️ 需要调参', '工业部署、竞赛')
        if HAS_LGB:
            KNOWLEDGE_CARDS['LightGBM'] = ('直方图加速', '用直方图近似分裂点搜索，大幅提速', '✅ 大数据速度优势明显\n⚠️ 小数据可能过拟合', '大数据集、快速迭代')

        card = KNOWLEDGE_CARDS.get(model_key)
        if card:
            principle, mechanism, pros_cons, scenario = card
            with st.expander(f"📖 知识卡片：{display_name}", expanded=False):
                st.markdown(f"**核心思想：** {principle}")
                st.markdown(f"**工作原理：** {mechanism}")
                st.markdown(f"**优缺点：**\n{pros_cons}")
                st.markdown(f"**适用场景：** {scenario}")
        st.info(f"💡 {desc}")

        is_dl = model_key in DL_MODELS
        is_new_dl = model_key in {'ResNet_1D', 'Inception_1D', 'TCN', 'CNN_LSTM'}

        # --- 深度学习层数 ---
        if is_dl:
            if model_key == '1D_CNN':
                layer_lo, layer_hi, default_nl = 1, 8, 3
            elif model_key == 'ResNet_1D':
                layer_lo, layer_hi, default_nl = 1, 6, 3
            elif model_key == 'Inception_1D':
                layer_lo, layer_hi, default_nl = 1, 4, 2
            elif model_key == 'TCN':
                layer_lo, layer_hi, default_nl = 2, 6, 4
            elif model_key == 'CNN_LSTM':
                layer_lo, layer_hi, default_nl = 1, 3, 1
            else:
                layer_lo, layer_hi, default_nl = 1, 5, 1
            num_layers = st.slider("🏗️ 网络层数/深度", layer_lo, layer_hi, default_nl, step=1,
                                    help=f"{MODEL_INFO[model_key][0]} 的层数/深度参数", key='_sl_num_layers')
        else:
            num_layers = None

        # --- 通用超参数 ---
        st.subheader("🎛️ 参数设置")
        if is_dl:
            c1, c2 = st.columns(2)
            epochs = c1.number_input("训练轮数", 1, 200, 50 if is_new_dl else 20, key='_ni_epochs',
                help="整个训练集被模型完整学习的次数。轮数太少模型学不够（欠拟合），太多则记住了训练数据的噪声（过拟合）。推荐 10~50，配合早停使用。")
            batch_size = c2.number_input("Batch Size", 8, 512, 64 if is_new_dl else 128, step=8, key='_ni_batch_size',
                help="每次参数更新时使用的样本数。越大训练越稳定但越慢，越小更新越频繁但波动大。常用 32~256，数据少可减小。")
            c3, c4 = st.columns(2)
            _rnn_models = {'LSTM', 'GRU', 'BiLSTM'}
            lr_default = 0.001 if (is_new_dl or model_key in _rnn_models) else 0.01
            lr = c3.number_input("学习率", 0.0001, 1.0, lr_default, format="%.4f", key='_ni_lr',
                help="控制每次参数更新的步长。太大→训练发散（损失爆炸），太小→收敛极慢。ResNet/Inception/TCN/CNN-LSTM 推荐 0.001。")
            lr_drop = c4.number_input("衰减率", 0.01, 1.0, 0.5, format="%.2f", key='_ni_lr_drop',
                help="每个衰减周期结束后，学习率乘以这个系数。例如 0.5 表示每轮衰减一半。越小衰减越快，常用 0.5~0.9。")
            c5, c6 = st.columns(2)
            lr_period = c5.number_input("衰减周期", 1, 100, 10, key='_ni_lr_period',
                help="每隔多少轮衰减一次学习率。例如周期=10 表示第 10、20、30…轮时学习率×衰减率。周期太短会过早降低学习率。")
            patience = c6.number_input("Patience", 1, 100, 15 if is_new_dl else 10, key='_ni_patience',
                help="早停（Early Stopping）耐心值。验证集准确率连续 N 轮不提升就停止训练，防止过拟合。推荐 5~20，设太大失去早停意义。")
        else:
            epochs = batch_size = lr = lr_drop = lr_period = patience = None

        # --- ML 特有超参数 ---
        hp_extra = {}
        if not is_dl:
            st.caption("── 机器学习超参数 ──")
            if model_key == 'KNN':
                c1, c2 = st.columns(2)
                hp_extra['knn_K'] = c1.number_input("邻居数 K", 1, 50, 5,
                    help="投票时参考的最近样本数。K 太小对噪声敏感（过拟合），K 太大会模糊边界（欠拟合）。推荐 sqrt(样本数) 左右。")
                hp_extra['knn_dist'] = c2.selectbox("距离度量",
                    ['euclidean','manhattan','minkowski','chebyshev'],
                    help="euclidean=欧氏距离(直线)，manhattan=曼哈顿距离(网格)，minkowski=闵氏距离(通用)，切比雪夫=各维最大差值。高维数据推荐 euclidean。")
                hp_extra['knn_weight'] = st.selectbox("权重", ['uniform', 'distance'],
                    help="uniform=所有邻居平等投票，distance=距离越近权重越大（通常效果更好）")
            elif model_key == 'decision_tree':
                c1, c2 = st.columns(2)
                hp_extra['dt_max_split'] = c1.number_input("最大深度", 1, 200, 30,
                    help="树最多分多少层。太深容易过拟合（记住了噪声），太浅欠拟合。推荐 5~30，数据量少可减小。")
                hp_extra['dt_min_leaf'] = c2.number_input("最小叶节点", 1, 50, 2,
                    help="每个叶子节点至少包含的样本数。增大可防止过拟合，设为 1 表示不限制。推荐 2~10。")
            elif model_key == 'SVM':
                c1, c2 = st.columns(2)
                hp_extra['svm_kernel'] = c1.selectbox("核函数", ['rbf', 'linear', 'poly', 'sigmoid'],
                    help="rbf=高斯核(通用首选，适合非线性)，linear=线性核(快但只分直线)，poly=多项式核，sigmoid=类似神经网络。轴承故障推荐 rbf。")
                hp_extra['svm_C'] = c2.number_input("Box C", 0.1, 1000.0, 10.0,
                    help="正则化强度的倒数。C 大→严格分类（可能过拟合），C 小→允许更多误分（更泛化）。推荐 1~100，默认 10 通常够用。")
            elif model_key == 'random_forest':
                c1, c2, c3 = st.columns(3)
                hp_extra['rf_n_trees'] = c1.number_input("树数量", 10, 500, 50, step=10,
                    help="集成中决策树的棵数。越多越稳定但越慢。50~200 通常足够，再多提升有限。")
                hp_extra['rf_max_split'] = c2.number_input("最大深度", 1, 200, 30,
                    help="每棵树的最大深度。限制深度可防止单棵树过拟合。推荐 10~50，设 None(大值)则不限制。")
                hp_extra['rf_min_leaf'] = c3.number_input("最小叶", 1, 50, 2,
                    help="每个叶子节点最少样本数。增大可以降低过拟合风险。推荐 2~5。")
            elif model_key == 'gradient_boosting':
                c1, c2 = st.columns(2)
                hp_extra['ens_cycles'] = c1.number_input("迭代轮数", 10, 500, 100, step=10,
                    help="串行训练多少棵弱分类器。每轮修正前一轮的错误。太多可能过拟合，推荐 50~200，配合较小的学习率。")
                hp_extra['ens_lr'] = c2.number_input("学习率", 0.01, 1.0, 0.1, format="%.2f",
                    help="每棵弱分类器对最终结果的贡献权重。越小需要越多轮数但效果更好。推荐 0.05~0.3，与迭代轮数反向调节。")
            elif model_key == 'XGBoost':
                c1, c2 = st.columns(2)
                hp_extra['xgb_n'] = c1.number_input("迭代轮数", 10, 1000, 100, step=10,
                    help="提升轮数。每轮新增一棵树来纠正残差。推荐 50~300。")
                hp_extra['xgb_lr'] = c2.number_input("学习率", 0.01, 1.0, 0.1, format="%.2f",
                    help="每棵树的权重缩放。越小越稳健但需要更多轮。推荐 0.05~0.3。")
                c3, c4 = st.columns(2)
                hp_extra['xgb_depth'] = c3.number_input("树深度", 1, 20, 6,
                    help="每棵基础树的最大深度。越深越复杂，容易过拟合。推荐 3~10。")
                hp_extra['xgb_subsample'] = c4.number_input("采样比例", 0.1, 1.0, 0.8, format="%.2f",
                    help="每轮训练使用的样本比例。<1 可减少过拟合。推荐 0.7~1.0。")
            elif model_key == 'LightGBM':
                c1, c2 = st.columns(2)
                hp_extra['lgb_n'] = c1.number_input("迭代轮数", 10, 1000, 100, step=10,
                    help="提升轮数。推荐 50~300。")
                hp_extra['lgb_lr'] = c2.number_input("学习率", 0.01, 1.0, 0.1, format="%.2f",
                    help="每棵树的权重。推荐 0.05~0.3。")
                c3, c4 = st.columns(2)
                hp_extra['lgb_leaves'] = c3.number_input("叶子数", 2, 200, 31,
                    help="每棵树的最大叶子数。越多越复杂。推荐 15~63。")
                hp_extra['lgb_subsample'] = c4.number_input("采样比例", 0.1, 1.0, 0.8, format="%.2f",
                    help="每轮使用的样本比例。推荐 0.7~1.0。")

        st.divider()

        # --- 交叉验证 ---
        st.subheader("🔄 交叉验证")
        cv_enable = st.checkbox("启用交叉验证", value=False,
                                 help="用 K 折交叉验证评估模型的泛化能力，输出均值±标准差")
        cv_folds = 5
        cv_mode = 'stratified'
        if cv_enable:
            cv_mode = st.selectbox("验证模式",
                                    ['stratified', 'kfold', 'repeated_stratified', 'loo'],
                                    format_func=lambda x: {
                                        'stratified': '分层 K 折 (StratifiedKFold)',
                                        'kfold': '普通 K 折 (KFold)',
                                        'repeated_stratified': '重复分层 K 折 (Repeated)',
                                        'loo': '留一法 (Leave-One-Out)',
                                    }[x],
                                    index=0,
                                    help="分层K折保持各类别比例一致，推荐用于分类任务。留一法最精确但最慢。")
            if cv_mode != 'loo':
                cv_folds = st.selectbox("折数 K", [3, 5, 10], index=1,
                                         help="K 折交叉验证的折数。K 越大评估越稳定但越慢。5 折是常用选择。")
                if cv_mode == 'repeated_stratified':
                    cv_repeats = st.selectbox("重复次数", [2, 3, 5], index=0,
                                               help="重复分层K折的重复次数，总 fold 数 = K × 重复次数")
                else:
                    cv_repeats = 1
            else:
                cv_repeats = 1
            if is_dl:
                cv_epochs = st.number_input("CV 训练轮数 (快速)", 1, 50, 5,
                                             help="交叉验证中每个 fold 的训练轮数（可比正式训练少以加速）")
            else:
                cv_epochs = None

        st.divider()

        # --- AI 助手配置 ---
        st.subheader("🤖 AI 助手")
        _default_key = os.environ.get('DASHSCOPE_API_KEY', '')
        llm_key = st.text_input("千问 API Key（DashScope）", type="password",
                                   value=_default_key,
                                   help="在 dashscope.console.aliyun.com 获取 API Key，qwen-turbo 有免费额度。留空则 AI 助手使用离线模式。也可通过环境变量 DASHSCOPE_API_KEY 配置。")
        if llm_key:
            S.llm_key = llm_key
            st.success("✅ API Key 已配置")
        else:
            S.llm_key = None
            st.caption("未配置，AI 助手将使用离线模式")

        st.divider()

        # --- 训练按钮 ---
        train_btn = st.button("🚀 开始训练", type="primary", width='stretch')

        # 预设实验一键运行
        preset_run = False
        if S.get('preset_config') and S.preset_config:
            p = S.preset_config
            if p.get('sweep') or (isinstance(p.get('models'), str) and p['models'] == 'all'):
                if st.button("🧪 一键运行预设实验", type="primary", width='stretch'):
                    preset_run = True


# ════════════════════════════════════════════════════════════
#  性能退化评估 - 侧边栏
# ════════════════════════════════════════════════════════════
elif app_mode == '性能退化评估':
    train_btn = False
    preset_run = False
    with st.sidebar:
        st.header("📉 退化评估控制")
        st.subheader("📁 数据上传")
        deg_data_mode = st.radio("数据来源", ['上传 XJTU-SY 数据', '使用示例数据'], horizontal=True)

        if deg_data_mode == '上传 XJTU-SY 数据':
            deg_uploaded = st.file_uploader(
                "上传 XJTU-SY CSV 文件（同一工况下同一轴承的全部 CSV）",
                type=['csv'], accept_multiple_files=True,
                help="XJTU-SY 数据集每个 CSV 包含 2 列：水平振动、竖直振动。请上传同一轴承的全部 CSV 文件。")
            if deg_uploaded:
                # ── 最开头：检测文件变化，完全命中缓存时零开销返回 ──
                current_names = tuple(sorted(f.name for f in deg_uploaded))
                cached_names = S.get('_deg_cached_names', ())

                if current_names == cached_names and S.deg_data is not None:
                    # 缓存命中：数据已在 session_state，跳过一切
                    st.success(f"✅ 已加载 {S.deg_data['n_files']} 个采样文件（缓存）")
                else:
                    # 文件变化或首次上传：写盘 + 加载
                    os.makedirs('_tmp_deg_data', exist_ok=True)
                    # 清理旧文件
                    for old_f in os.listdir('_tmp_deg_data'):
                        try:
                            os.remove(os.path.join('_tmp_deg_data', old_f))
                        except OSError:
                            pass
                    for f in deg_uploaded:
                        with open(os.path.join('_tmp_deg_data', f.name), 'wb') as fp:
                            fp.write(f.getbuffer())
                    S.deg_data = load_xjtu_sy_data(_cache_key_for_folder('_tmp_deg_data'))
                    S._deg_cached_names = current_names
                    if S.deg_data:
                        st.success(f"✅ 已加载 {S.deg_data['n_files']} 个采样文件")
                    else:
                        st.error("❌ 未找到有效数据")
        else:
            if st.button("📊 加载示例数据", type="primary"):
                st.info("💡 请上传您的 XJTU-SY 数据以体验完整功能")

        st.divider()
        st.subheader("⚙️ 融合参数")
        show_raw = st.checkbox("显示原始信号对比", value=True)
        show_tek = st.checkbox("显示 Teager 能量分析", value=True)
        show_weights = st.checkbox("显示权重变化", value=True)


# ════════════════════════════════════════════════════════════
#  训练逻辑
# ════════════════════════════════════════════════════════════
if train_btn or preset_run:
    if not S.data_dict:
        st.error("❌ 请先上传 .mat 数据文件！")
        st.stop()

    # ── 自定义模型拦截 ──
    is_custom = False
    if S.get('custom_model_queued') and S.custom_model_queued:
        is_custom = True
        model_key = 'custom_CNN'
        is_dl = True
        is_new_dl = True
        display_name = '自定义模型(Custom)'
        S.custom_model_queued = False
        # 确保 DL 超参数有默认值（用户可能选了 ML 模型导致这些值为 None）
        if epochs is None: epochs = 30
        if batch_size is None: batch_size = 128
        if lr is None: lr = 0.001
        if lr_drop is None: lr_drop = 0.5
        if lr_period is None: lr_period = 10
        if patience is None: patience = 10

    if model_key == 'XGBoost' and not HAS_XGB:
        st.error("❌ XGBoost 未安装，请运行: pip install xgboost"); st.stop()
    if model_key == 'LightGBM' and not HAS_LGB:
        st.error("❌ LightGBM 未安装，请运行: pip install lightgbm"); st.stop()

    st.toast("开始训练...", icon="⚙️")
    progress_bar = st.progress(0, "准备中...")
    status_text = st.empty()

    def _progress(p, msg):
        progress_bar.progress(min(p, 1.0), msg)
        status_text.info(msg)

    _progress(0.05, "预处理数据...")

    np.random.seed(42)
    if use_period:
        splits = period_sampling_preprocess(S.data_dict)
        # 在归一化之前保存原始 scaler（用于预测时还原）
        _raw_mu = splits['X_train'].mean(axis=0)
        _raw_std = splits['X_train'].std(axis=0)
        _raw_std = np.where(_raw_std == 0, 1e-10, _raw_std)
        splits = normalize_splits(splits)
    elif use_order:
        _progress(0.06, "阶次分析：时域→角度域转换中...")
        _opr = S.get('orders_per_rev', 1024)
        splits = order_tracking_preprocess(
            S.data_dict, signal_len, signal_num,
            fs=48000, orders_per_rev=_opr)
        _raw_mu = splits['X_train'].mean(axis=0)
        _raw_std = splits['X_train'].std(axis=0)
        _raw_std = np.where(_raw_std == 0, 1e-10, _raw_std)
        splits = normalize_splits(splits)
    else:
        splits = fixed_sampling_preprocess(S.data_dict, signal_len, signal_num)
        if is_dl:
            # DL：对原始信号归一化，先保存 scaler
            _raw_mu = splits['X_train'].mean(axis=0)
            _raw_std = splits['X_train'].std(axis=0)
            _raw_std = np.where(_raw_std == 0, 1e-10, _raw_std)
            splits = normalize_splits(splits)
        else:
            # ML：先提取特征，再归一化特征
            for k in ('X_train', 'X_val', 'X_test'):
                splits[k] = _sanitize_features(extract_features_batch(splits[k]))
            _raw_mu = splits['X_train'].mean(axis=0)
            _raw_std = splits['X_train'].std(axis=0)
            _raw_std = np.where(_raw_std == 0, 1e-10, _raw_std)
            splits = normalize_splits(splits)

    nc = splits['num_classes']
    S.num_classes, S.class_names = nc, _pretty_class_names(splits['class_names'])
    S.use_period = use_period
    S.use_order = use_order

    # ── 特征时间序列模式 ──
    _use_feat_ts = use_feat_ts if (not use_period and not use_order) else False
    if _use_feat_ts and is_dl:
        _progress(0.08, "特征时间序列：提取 16 维特征...")
        n_segments = splits['X_train'].shape[1] // 128  # 每128点一段
        n_segments = max(8, min(n_segments, 100))
        splits, _fts_min, _fts_range = _to_feature_timeseries(
            splits, seg_len=128, n_steps=n_segments)
        S.fts_n_steps = n_segments
        S.fts_feat_min = _fts_min
        S.fts_feat_range = _fts_range
        _progress(0.12, f"特征时间序列: ({n_segments}, 16) × {len(splits['X_train'])} 样本")
        # 跳过数据增强（增强应在原始信号上做）
        aug_enable = False
    else:
        S.fts_n_steps = None

    # 数据增强
    if aug_enable and is_dl:
        _progress(0.10, "数据增强中...")
        orig_n = len(splits['X_train'])
        splits['X_train'], splits['y_train'] = apply_augmentation(
            splits['X_train'], splits['y_train'], aug_config)
        st.toast(f"训练集: {orig_n} → {len(splits['X_train'])} 样本", icon="🔄")

    _progress(0.15, f"数据就绪: {nc} 类, 训练 {len(splits['X_train'])}, "
              f"验证 {len(splits['X_val'])}, 测试 {len(splits['X_test'])}")

    hp = dict(lr=lr, lr_drop=lr_drop, lr_period=lr_period,
              patience=patience, epochs=epochs, batch_size=batch_size, **hp_extra)
    if is_dl:
        hp['num_layers'] = num_layers

    # ── 交叉验证 ──
    if cv_enable and is_custom:
        st.warning("⚠️ 交叉验证暂不支持自定义模型架构，已跳过。")
        cv_enable = False
    if cv_enable:
        _progress(0.18, "构建交叉验证数据...")
        X_all = np.concatenate([splits['X_train'], splits['X_val']])
        y_all = np.concatenate([splits['y_train'], splits['y_val']])

        # 构建 CV 迭代器
        if cv_mode == 'loo':
            cv_total = len(y_all)
            cv_label = f'LOO ({cv_total} folds)'
        elif cv_mode == 'repeated_stratified':
            cv_total = cv_folds * cv_repeats
            cv_label = f'{cv_folds}×{cv_repeats}'
        else:
            cv_total = cv_folds
            cv_label = f'{cv_folds}'

        _progress(0.18, f"开始 {cv_label} 交叉验证...")

        if cv_mode == 'stratified':
            cv_iter = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=42)
        elif cv_mode == 'kfold':
            cv_iter = KFold(n_splits=cv_folds, shuffle=True, random_state=42)
        elif cv_mode == 'repeated_stratified':
            cv_iter = RepeatedStratifiedKFold(n_splits=cv_folds, n_repeats=cv_repeats, random_state=42)
        elif cv_mode == 'loo':
            cv_iter = LeaveOneOut()
            if len(X_all) > 500:
                st.warning(f"⚠️ 留一法将训练 {len(X_all)} 个模型，数据量较大时非常慢。")
        else:
            cv_iter = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=42)

        cv_accs, cv_f1s, cv_times = [], [], []

        for fold_i, (tri, vai) in enumerate(cv_iter.split(X_all, y_all)):
            if cv_mode == 'loo':
                _progress(0.18 + 0.3 * (fold_i / len(X_all)), f"LOO {fold_i+1}/{len(X_all)}...")
            else:
                _progress(0.18 + 0.3 * (fold_i / cv_total), f"CV Fold {fold_i+1}/{cv_total}...")
            X_tr, X_va = X_all[tri], X_all[vai]
            y_tr, y_va = y_all[tri], y_all[vai]

            try:
                if is_dl:
                    cv_hp = {**hp, 'epochs': cv_epochs or epochs, 'patience': max(patience, cv_epochs or epochs)}
                    if model_key in NEW_DL_MODELS:
                        build_fns = {'ResNet_1D': _build_resnet_1d, 'Inception_1D': _build_inception_1d,
                                     'TCN': _build_tcn, 'CNN_LSTM': _build_cnn_lstm}
                        m, _, acc, el = _train_new_dl(
                            build_fns[model_key], X_tr, y_tr, X_va, y_va,
                            splits['X_test'], splits['y_test'], nc, cv_hp)
                    else:
                        from utils.models import train_dl
                        m, _, acc, el = train_dl(
                            model_key, X_tr, y_tr, X_va, y_va,
                            splits['X_test'], splits['y_test'], nc, cv_hp)
                    preds = _predict_classes(m, splits['X_test'], True)
                else:
                    if model_key in NEW_ML_MODELS:
                        if model_key == 'XGBoost':
                            m = xgb.XGBClassifier(
                                n_estimators=hp_extra.get('xgb_n', 100),
                                learning_rate=hp_extra.get('xgb_lr', 0.1),
                                max_depth=hp_extra.get('xgb_depth', 6),
                                subsample=hp_extra.get('xgb_subsample', 0.8),
                                use_label_encoder=False, eval_metric='mlogloss', verbosity=0)
                        else:
                            m = lgb.LGBMClassifier(
                                n_estimators=hp_extra.get('lgb_n', 100),
                                learning_rate=hp_extra.get('lgb_lr', 0.1),
                                num_leaves=hp_extra.get('lgb_leaves', 31),
                                subsample=hp_extra.get('lgb_subsample', 0.8),
                                verbosity=-1)
                        # XGBoost/LightGBM 要求 0-based 标签
                        y_tr_xgb = y_tr - 1 if y_tr.min() >= 1 else y_tr
                        m.fit(X_tr, y_tr_xgb)
                        preds = m.predict(splits['X_test']) + 1  # 转回 1-based
                        acc = accuracy_score(splits['y_test'], preds)
                        el = 0
                    else:
                        from utils.models import train_ml
                        m, _, acc, el = train_ml(
                            model_key, X_tr, y_tr, X_va, y_va,
                            splits['X_test'], splits['y_test'], True, hp)
                        preds = _predict_classes(m, splits['X_test'], False)

                cm = confusion_matrix(splits['y_test'], preds)
                f1_fold = 0
                for c in range(nc):
                    tp = cm[c, c]; fp = cm[:, c].sum() - tp; fn = cm[c, :].sum() - tp
                    pr = tp / (tp + fp + 1e-10); re = tp / (tp + fn + 1e-10)
                    f1_fold += 2 * pr * re / (pr + re + 1e-10)
                f1_fold /= nc
                cv_accs.append(acc); cv_f1s.append(f1_fold); cv_times.append(el)
            except Exception as e:
                st.warning(f"Fold {fold_i+1} 失败: {e}")

        if cv_accs:
            S.cv_results = dict(accs=cv_accs, f1s=cv_f1s, times=cv_times,
                                folds=cv_total, model=display_name, cv_mode=cv_mode)
            _progress(0.48, f"CV 完成: Acc={np.mean(cv_accs)*100:.2f}% ± {np.std(cv_accs)*100:.2f}%")

    # ── 正式训练 ──
    try:
        if is_dl:
            if _use_feat_ts and S.fts_n_steps is not None:
                # ── 特征时间序列模式 ──
                from tensorflow import keras
                _progress(0.2, "构建特征时间序列模型...")
                model = _build_feature_ts_model(S.fts_n_steps, nc)
                model.compile(
                    optimizer=keras.optimizers.Adam(learning_rate=hp['lr']),
                    loss='sparse_categorical_crossentropy',
                    metrics=['accuracy'])
                _progress(0.25, "训练中...")
                t0 = time.time()
                cb = [keras.callbacks.EarlyStopping(
                    monitor='val_accuracy', patience=hp['patience'],
                    restore_best_weights=True)]
                _label_off = 1 if splits['y_train'].min() >= 1 else 0
                y_tr_0 = splits['y_train'] - _label_off
                y_va_0 = splits['y_val'] - _label_off
                history_obj = model.fit(
                    splits['X_train'], y_tr_0,
                    validation_data=(splits['X_val'], y_va_0),
                    epochs=hp['epochs'], batch_size=hp['batch_size'],
                    callbacks=cb, verbose=0)
                elapsed = time.time() - t0
                history = dict(history_obj.history)
                # 评估
                y_te_0 = splits['y_test'] - _label_off
                test_loss, test_acc = model.evaluate(
                    splits['X_test'], y_te_0, verbose=0)
                preds = np.argmax(model.predict(splits['X_test'], verbose=0), axis=1) + _label_off
                acc = accuracy_score(splits['y_test'], preds)
                _progress(0.9, f"特征时间序列训练完成 ({S.fts_n_steps}步×16特征)")
            elif is_custom:
                # 自定义模型搭建器训练
                from tensorflow import keras
                _progress(0.2, "构建自定义模型架构...")
                custom_cfg = S.get('custom_layers', [])
                if not custom_cfg:
                    st.error("❌ 自定义模型为空，请先在「模型搭建」标签页添加层！"); st.stop()
                input_shape = (splits['X_train'].shape[1], 1)
                model, summary_str = _build_custom_model_from_layers(custom_cfg, input_shape, nc)
                _progress(0.25, f"自定义模型已构建，开始训练...")
                t0 = time.time()
                cb = [keras.callbacks.EarlyStopping(
                    monitor='val_accuracy', patience=hp['patience'], restore_best_weights=True)]
                X_tr_dl = splits['X_train'][..., np.newaxis]
                X_va_dl = splits['X_val'][..., np.newaxis]
                # 标签从 1-based 转为 0-based（sparse_categorical_crossentropy 要求）
                _label_off = 1 if splits['y_train'].min() >= 1 else 0
                y_tr_0 = splits['y_train'] - _label_off
                y_va_0 = splits['y_val'] - _label_off
                y_te_0 = splits['y_test'] - _label_off
                history_obj = model.fit(
                    X_tr_dl, y_tr_0,
                    validation_data=(X_va_dl, y_va_0),
                    epochs=hp['epochs'], batch_size=hp['batch_size'],
                    callbacks=cb, verbose=0)
                elapsed = time.time() - t0
                history = dict(history_obj.history)
                preds = np.argmax(model.predict(splits['X_test'][..., np.newaxis], verbose=0), axis=1) + _label_off
                acc = accuracy_score(splits['y_test'], preds)
                _progress(0.9, "自定义模型训练完成")
            elif model_key in NEW_DL_MODELS:
                build_fns = {'ResNet_1D': _build_resnet_1d, 'Inception_1D': _build_inception_1d,
                             'TCN': _build_tcn, 'CNN_LSTM': _build_cnn_lstm}
                model, history, acc, elapsed = _train_new_dl(
                    build_fns[model_key], splits['X_train'], splits['y_train'],
                    splits['X_val'], splits['y_val'], splits['X_test'], splits['y_test'],
                    nc, hp, progress_cb=_progress)
            else:
                from utils.models import train_dl
                model, history, acc, elapsed = train_dl(
                    model_key, splits['X_train'], splits['y_train'],
                    splits['X_val'], splits['y_val'], splits['X_test'], splits['y_test'],
                    nc, hp, progress_cb=_progress)
        elif model_key in NEW_ML_MODELS:
            _progress(0.5, f"训练 {display_name}...")
            t0 = time.time()
            if model_key == 'XGBoost':
                model = xgb.XGBClassifier(
                    n_estimators=hp_extra.get('xgb_n', 100),
                    learning_rate=hp_extra.get('xgb_lr', 0.1),
                    max_depth=hp_extra.get('xgb_depth', 6),
                    subsample=hp_extra.get('xgb_subsample', 0.8),
                    use_label_encoder=False, eval_metric='mlogloss', verbosity=0)
            else:
                model = lgb.LGBMClassifier(
                    n_estimators=hp_extra.get('lgb_n', 100),
                    learning_rate=hp_extra.get('lgb_lr', 0.1),
                    num_leaves=hp_extra.get('lgb_leaves', 31),
                    subsample=hp_extra.get('lgb_subsample', 0.8),
                    verbosity=-1)
            # XGBoost/LightGBM 要求 0-based 标签
            y_tr_xgb = splits['y_train'] - 1 if splits['y_train'].min() >= 1 else splits['y_train']
            y_te_xgb = splits['y_test'] - 1 if splits['y_test'].min() >= 1 else splits['y_test']
            model.fit(splits['X_train'], y_tr_xgb)
            elapsed = time.time() - t0
            preds = model.predict(splits['X_test']) + 1  # 转回 1-based
            acc = accuracy_score(splits['y_test'], preds)
            history = None
            _progress(0.9, "训练完成")
        else:
            from utils.models import train_ml
            model, history, acc, elapsed = train_ml(
                model_key, splits['X_train'], splits['y_train'],
                splits['X_val'], splits['y_val'], splits['X_test'], splits['y_test'],
                True, hp, progress_cb=_progress)

        # 评估
        _progress(0.92, "生成评估结果...")
        X_te = splits['X_test']
        y_te = splits['y_test']
        preds = _predict_classes(model, X_te, is_dl)

        # 存储结果
        S.trained, S.model, S.model_key = True, model, model_key
        S.history, S.test_acc, S.elapsed = history, acc, elapsed
        S.y_true, S.y_pred = y_te, preds

        # 保存在 normalize_splits 之前计算的全局 scaler
        # 用于预测时对新数据做与训练一致的归一化
        S.scaler_mean = _raw_mu
        S.scaler_std = _raw_std

        S.scaler_dim = X_te.shape[1]
        S.num_layers = num_layers if is_dl else 1

        # 保存测试集特征（用于 t-SNE）
        if is_dl:
            # 对 DL 模型，取最后一层之前的输出作为"特征"
            try:
                from tensorflow import keras
                feat_model = keras.Model(model.input, model.layers[-2].output)
                X_te_feat = feat_model.predict(X_te[..., np.newaxis], verbose=0)
                S.X_test_feat = X_te_feat
            except Exception:
                S.X_test_feat = X_te
        else:
            S.X_test_feat = X_te
        S.y_test_labels = y_te

        # 早停信息
        if is_dl and history:
            actual_epochs = len(history.get('loss', []))
            if actual_epochs < hp['epochs']:
                S.early_stop_info = f"早停触发: 第 {actual_epochs}/{hp['epochs']} 轮 (patience={hp['patience']})"
            else:
                S.early_stop_info = None
        else:
            S.early_stop_info = None

        # 模型对比记录
        cm = confusion_matrix(y_te, preds)
        macro_f1 = 0
        for c in range(nc):
            tp = cm[c, c]; fp = cm[:, c].sum() - tp; fn = cm[c, :].sum() - tp
            prec = tp / (tp + fp + 1e-10); rec = tp / (tp + fn + 1e-10)
            macro_f1 += 2 * prec * rec / (prec + rec + 1e-10)
        macro_f1 /= nc

        S.compare_records.append(dict(
            name=display_name, key=model_key, acc=acc, f1=macro_f1,
            elapsed=elapsed, params=str(hp)[:80], time=time.strftime("%H:%M:%S"),
            nc=nc, y_true=y_te.copy(), y_pred=preds.copy(),
        ))

        _progress(1.0, f"✅ 训练完成！准确率: {acc*100:.2f}%  耗时: {elapsed:.1f}s")
        st.balloons()

    except Exception as e:
        st.error(f"❌ 训练失败: {e}")
        import traceback; st.code(traceback.format_exc())

# ── 预设实验自动运行 ──
if preset_run and S.get('preset_config') and S.preset_config:
    p = S.preset_config
    # 构建待训练队列
    queue = []
    if p.get('sweep') == 'num_layers':
        for nl in range(p['sweep_range'][0], p['sweep_range'][1] + 1):
            for m in (p['models'] if isinstance(p['models'], list) else list(MODEL_INFO.keys())):
                queue.append({'model': m, 'num_layers': nl, 'label': f'{MODEL_INFO[m][0]} (层数={nl})'})
    elif p.get('sweep') == 'signal_len':
        for sl in p['sweep_range']:
            for m in (p['models'] if isinstance(p['models'], list) else list(MODEL_INFO.keys())):
                queue.append({'model': m, 'signal_len': sl, 'label': f'{MODEL_INFO[m][0]} (信号长度={sl})'})
    elif isinstance(p.get('models'), str) and p['models'] == 'all':
        for m in MODEL_INFO:
            queue.append({'model': m, 'label': MODEL_INFO[m][0]})
    else:
        for m in (p['models'] if isinstance(p['models'], list) else [p['models']]):
            queue.append({'model': m, 'label': MODEL_INFO[m][0]})

    S._preset_queue = queue
    S._preset_done = []
    st.info(f"🧪 预设实验已启动，共 {len(queue)} 个任务。页面将自动刷新逐个训练...")
    st.rerun()

# 预设队列中：训练下一个
if S.get('_preset_queue') and len(S._preset_queue) > 0 and not train_btn:
    task = S._preset_queue[0]
    S._preset_queue = S._preset_queue[1:]

    _model_key = task['model']
    _display_name = MODEL_INFO.get(_model_key, (_model_key, ''))[0]
    _is_dl = _model_key in DL_MODELS
    _is_new_dl = _model_key in {'ResNet_1D', 'Inception_1D', 'TCN', 'CNN_LSTM'}

    st.markdown(f"### 🧪 预设实验进度: {_display_name}")
    done_count = len(S.get('_preset_done', []))
    total = done_count + 1 + len(S._preset_queue)
    st.progress(done_count / total, f"训练 {done_count + 1}/{total}: {_display_name}")

    if not S.data_dict:
        st.error("❌ 请先上传数据文件！")
        S._preset_queue = []
    else:
        try:
            _sl = task.get('signal_len', S.signal_len)
            _sn = S.signal_num
            _nl = task.get('num_layers', 3 if _is_dl else None)

            # 超参数
            if p.get('dl_hp'):
                _hp = p['dl_hp'].copy()
            elif _is_dl:
                _hp = dict(lr=0.001 if (_is_new_dl or _model_key in {'LSTM','GRU','BiLSTM'}) else 0.01, lr_drop=0.5, lr_period=10,
                            patience=10, epochs=20 if not _is_new_dl else 50,
                            batch_size=128 if _is_new_dl else 64, num_layers=_nl)
            else:
                _hp = {}

            np.random.seed(42)
            use_p = S.get('use_period', False)
            if use_p:
                splits = period_sampling_preprocess(S.data_dict)
            else:
                splits = fixed_sampling_preprocess(S.data_dict, _sl, _sn)
            nc = splits['num_classes']
            if _is_dl:
                splits = normalize_splits(splits)
            else:
                for k in ('X_train', 'X_val', 'X_test'):
                    splits[k] = _sanitize_features(extract_features_batch(splits[k]))
                splits = normalize_splits(splits)

            _hp_full = {**_hp, 'num_layers': _nl} if _is_dl else _hp

            if _is_dl:
                if _model_key in NEW_DL_MODELS:
                    build_fns = {'ResNet_1D': _build_resnet_1d, 'Inception_1D': _build_inception_1d,
                                 'TCN': _build_tcn, 'CNN_LSTM': _build_cnn_lstm}
                    model, history, acc, elapsed = _train_new_dl(
                        build_fns[_model_key], splits['X_train'], splits['y_train'],
                        splits['X_val'], splits['y_val'], splits['X_test'], splits['y_test'],
                        nc, _hp_full)
                else:
                    from utils.models import train_dl
                    model, history, acc, elapsed = train_dl(
                        _model_key, splits['X_train'], splits['y_train'],
                        splits['X_val'], splits['y_val'], splits['X_test'], splits['y_test'],
                        nc, _hp_full)
                preds = _predict_classes(model, splits['X_test'], True)
            else:
                from utils.models import train_ml
                model, history, acc, elapsed = train_ml(
                    _model_key, splits['X_train'], splits['y_train'],
                    splits['X_val'], splits['y_val'], splits['X_test'], splits['y_test'],
                    True, _hp_full)
                preds = _predict_classes(model, splits['X_test'], False)

            cm = confusion_matrix(splits['y_test'], preds)
            macro_f1 = 0
            for c in range(nc):
                tp = cm[c, c]; fp = cm[:, c].sum() - tp; fn = cm[c, :].sum() - tp
                pr = tp / (tp + fp + 1e-10); re = tp / (tp + fn + 1e-10)
                macro_f1 += 2 * pr * re / (pr + re + 1e-10)
            macro_f1 /= nc

            S.compare_records.append(dict(
                name=_display_name, key=_model_key, acc=acc, f1=macro_f1,
                elapsed=elapsed, params=str(_hp_full)[:80], time=time.strftime("%H:%M:%S"),
                nc=nc, y_true=splits['y_test'].copy(), y_pred=preds.copy(),
            ))
            S._preset_done.append(task['label'])
            st.success(f"✅ {_display_name}: 准确率 {acc*100:.2f}%  F1={macro_f1:.4f}  耗时 {elapsed:.1f}s")

        except Exception as e:
            st.error(f"❌ {_display_name} 训练失败: {e}")
            S._preset_done.append(f"{task['label']} (失败)")

    if len(S._preset_queue) > 0:
        st.rerun()
    else:
        st.balloons()
        st.success(f"🎉 预设实验全部完成！共 {len(S._preset_done)} 个模型。请查看「📊 模型对比」标签页。")
        S._preset_queue = None


# ════════════════════════════════════════════════════════════
#  主区域
# ════════════════════════════════════════════════════════════

if app_mode == '故障诊断':
    st.title("⚙️ 轴承故障诊断可视化学习平台")

    # ── 学习路径引导 ──
    _DIAG_PATHS = [
        ("第一阶段 · 信号感知", "🔧📈🕐",
         [("🔧 故障模拟",   "模拟不同故障信号，理解故障机理与特征频率"),
          ("📈 信号波形",   "观察真实振动信号的时域波形特征"),
          ("🕐 时频分析",   "用 FFT / STFT / 小波变换从频域视角看故障")]),
        ("第二阶段 · 特征工程", "🔍🔬",
         [("🔍 特征分析",   "提取时域/频域统计特征，理解每个特征的物理含义"),
          ("🔬 t-SNE/PCA", "降维可视化，观察特征空间中各类别的可分性")]),
        ("第三阶段 · 模型训练", "🏗️📉",
         [("🏗️ 模型搭建",   "选择算法、配置超参数、设计网络结构"),
          ("📉 训练曲线",   "监控 loss/accuracy，判断是否过拟合或欠拟合")]),
        ("第四阶段 · 结果分析", "🎯⚠️🔮",
         [("🎯 评估结果",   "混淆矩阵、分类报告、特征重要性、多指标综合评价"),
          ("⚠️ 错误分析",  "分析模型判错的样本，找到模型弱点"),
          ("🔮 模型预测",   "用训练好的模型对新数据做预测")]),
        ("第五阶段 · 对比与进阶", "📊📡📦🤖",
         [("📊 模型对比",   "多模型同台 PK，理解不同算法的适用场景"),
          ("📡 故障频率",   "从频谱中定位特征频率，验证故障类型"),
          ("📦 批量预测",   "批量导入数据，高效完成大批量诊断"),
          ("🤖 AI 助手",   "结合上下文的智能问答，解答学习疑惑")]),
    ]

    with st.expander("🎓 学习路径（点击展开/收起）", expanded=True):
        for phase_name, _, steps in _DIAG_PATHS:
            st.markdown(f"**{phase_name}**")
            cols = st.columns(len(steps))
            for col, (tab_name, desc) in zip(cols, steps):
                with col:
                    st.markdown(f"`{tab_name}`")
                    st.caption(desc)
        st.markdown("---")
        st.caption("💡 建议按阶段顺序学习。每个 Tab 的顶部都有「学习目标」和「思考题」，先思考再动手效果更好。")

    tab_names = ['🔧 故障模拟', '📈 信号波形', '🕐 时频分析', '🔍 特征分析',
                 '🔬 t-SNE/PCA', '🏗️ 模型搭建', '📉 训练曲线', '🎯 评估结果',
                 '⚠️ 错误分析', '🔮 模型预测', '📊 模型对比', '📡 故障频率',
                 '📦 批量预测', '🤖 AI 助手']
    tabs = st.tabs(tab_names)

    # ─── Tab 1: 故障模拟器 ──────────────────────────────────────
    with tabs[0]:
        st.markdown("""
        > 🎓 **学习目标：** 理解不同故障类型的信号特征，掌握故障特征频率的物理含义。
        >
        > 🔍 **思考题：** 内圈故障和外圈故障的信号有什么区别？为什么滚动体故障的信号更随机？故障尺寸增大时信号会怎样变化？
        """)

        col_sim_ctrl, col_sim_plot = st.columns([1, 3])

        with col_sim_ctrl:
            st.markdown("#### ⚙️ 参数设置")
            shaft_rpm = st.slider("轴转速 (RPM)", 500, 5000, 1797, 50, key='_sim_rpm')
            sim_fs = st.select_slider("采样率 (Hz)", options=[12000, 24000, 48000], value=48000, key='_sim_fs')
            sim_dur = st.slider("信号时长 (s)", 0.5, 5.0, 1.0, 0.5, key='_sim_dur')
            st.divider()
            fault_type = st.selectbox("故障类型", ['正常', '内圈故障', '外圈故障', '滚动体故障'], key='_sim_ftype')
            n_elements = st.slider("滚动体数量", 6, 16, 9, key='_sim_nelem')
            severity = st.slider("故障严重程度", 0.1, 3.0, 1.0, 0.1, key='_sim_sev')
            resonant_f = st.slider("共振频率 (Hz)", 1000, 8000, 3000, 500, key='_sim_resf')

            # 计算故障频率
            fr = shaft_rpm / 60.0
            bpfi = 0.5 * n_elements * fr * (1 + 0.3)
            bpfo = 0.5 * n_elements * fr * (1 - 0.3)
            bsf = 0.5 * (1 - 0.3**2) * fr / 0.3 * (sim_fs / (2 * resonant_f))

            st.divider()
            st.markdown("#### 📐 故障频率")
            freq_info = [
                ("BPFI (内圈)", f"{bpfi:.1f} Hz"),
                ("BPFO (外圈)", f"{bpfo:.1f} Hz"),
                ("BSF (滚动体)", f"{bsf:.1f} Hz"),
                ("转频", f"{fr:.1f} Hz"),
            ]
            for label, val in freq_info:
                st.metric(label, val)

        with col_sim_plot:
            sim_signal = _generate_fault_signal(
                fault_type, shaft_rpm, sim_fs, sim_dur, n_elements, severity, resonant_f)

            # 动态播放
            st.markdown("#### 🎬 实时信号播放")
            play_col1, play_col2 = st.columns([3, 1])
            with play_col1:
                window_ms = st.slider("显示窗口 (ms)", 10, 200, 50, 10, key='_sim_win')
            with play_col2:
                auto_play = st.checkbox("▶️ 播放", value=True, key='_sim_play')

            if auto_play:
                S.fault_anim_frame = (S.fault_anim_frame + 1) % 100
            frame = S.fault_anim_frame

            window_pts = int(sim_fs * window_ms / 1000)
            total_pts = len(sim_signal)
            max_start = max(0, total_pts - window_pts)
            start_pt = int(frame / 100 * max_start)
            end_pt = min(start_pt + window_pts, total_pts)

            fig_anim, (ax_a1, ax_a2) = plt.subplots(2, 1, figsize=(10, 4.5), gridspec_kw={'height_ratios': [2, 1]})
            colors_fault = {'正常': '#2196F3', '内圈故障': '#F44336', '外圈故障': '#FF9800', '滚动体故障': '#9C27B0'}
            fcolor = colors_fault.get(fault_type, '#2196F3')

            t_seg = np.arange(start_pt, end_pt) / sim_fs * 1000
            ax_a1.plot(t_seg, sim_signal[start_pt:end_pt], color=fcolor, linewidth=0.8)
            ax_a1.set_title(f"{'▶ ' if auto_play else '⏸ '}{fault_type} - 窗口 [{start_pt/sim_fs*1000:.1f}-{end_pt/sim_fs*1000:.1f}] ms",
                            fontsize=12, fontweight='bold')
            ax_a1.set_ylabel("幅值")
            ax_a1.grid(True, alpha=0.3)
            ax_a1.set_facecolor('#fafafa')

            # 包络谱
            analytic = _hilbert(sim_signal[start_pt:end_pt])
            envelope = np.abs(analytic)
            n_fft = len(envelope)
            freqs_fft = np.fft.rfftfreq(n_fft, 1.0 / sim_fs)
            env_spec = np.abs(np.fft.rfft(envelope - envelope.mean()))
            ax_a2.plot(freqs_fft[1:], env_spec[1:], color=fcolor, linewidth=0.8)
            ax_a2.set_xlabel("频率 (Hz)")
            ax_a2.set_ylabel("包络幅值")
            ax_a2.set_xlim(0, min(2000, sim_fs / 4))
            ax_a2.grid(True, alpha=0.3)
            ax_a2.set_facecolor('#fafafa')

            # 标注故障频率
            fault_freqs = {'内圈故障': bpfi, '外圈故障': bpfo, '滚动体故障': bsf}
            if fault_type in fault_freqs:
                ff = fault_freqs[fault_type]
                for harmonic in range(1, 5):
                    hf = ff * harmonic
                    if hf < min(2000, sim_fs / 4):
                        ax_a2.axvline(x=hf, color='red', linestyle='--', alpha=0.5, linewidth=0.8)
                        if harmonic == 1:
                            ax_a2.annotate(f'{fault_type[:2]}F={hf:.0f}Hz',
                                           xy=(hf, ax_a2.get_ylim()[1] * 0.85),
                                           fontsize=8, color='red', ha='center')

            plt.tight_layout()
            st.pyplot(fig_anim)
            plt.close(fig_anim)

            # 对比图
            st.markdown("#### 📊 四种状态对比")
            fig_comp, axes = plt.subplots(4, 1, figsize=(10, 8), sharex=True)
            comp_pts = min(4000, total_pts)
            comp_colors = ['#2196F3', '#F44336', '#FF9800', '#9C27B0']
            for idx, ft in enumerate(['正常', '内圈故障', '外圈故障', '滚动体故障']):
                sig = _generate_fault_signal(ft, shaft_rpm, sim_fs, sim_dur, n_elements, severity, resonant_f)
                axes[idx].plot(np.arange(comp_pts) / sim_fs * 1000, sig[:comp_pts],
                               color=comp_colors[idx], linewidth=0.5)
                axes[idx].set_ylabel(ft, fontsize=10, fontweight='bold')
                axes[idx].grid(True, alpha=0.3)
                axes[idx].set_facecolor('#fafafa')
            axes[-1].set_xlabel("时间 (ms)")
            fig_comp.suptitle("四种轴承状态信号对比", fontsize=13, fontweight='bold', y=1.01)
            plt.tight_layout()
            st.pyplot(fig_comp)
            plt.close(fig_comp)

        # 教学说明
        st.markdown("---")
        with st.expander("📖 故障机理详解", expanded=False):
            st.markdown(r"""
    ### 轴承故障特征频率

    当轴承的某个部件出现缺陷时，每次缺陷与其他部件接触都会产生一个冲击脉冲。这个脉冲的重复频率就是**故障特征频率**。

    | 故障位置 | 缩写 | 计算公式 | 特点 |
    |---------|------|---------|------|
    | 内圈 | BPFI | $\frac{n}{2}f_r(1+\frac{d}{D}\cos\alpha)$ | 内圈旋转，信号幅值受载荷方向调制 |
    | 外圈 | BPFO | $\frac{n}{2}f_r(1-\frac{d}{D}\cos\alpha)$ | 外圈固定，信号幅值稳定 |
    | 滚动体 | BSF | $\frac{D}{2d}f_r[1-(\frac{d}{D}\cos\alpha)^2]$ | 缺陷在滚动+自转，偶发性冲击 |

    > **n** = 滚动体数量, **f_r** = 轴转频, **d** = 滚动体直径, **D** = 节径, **α** = 接触角

    **包络谱分析**：对信号做希尔伯特变换取包络，再做 FFT，就能清晰看到故障特征频率及其谐波。
    """)


    # ─── Tab 2: 信号波形 ──────────────────────────────────────
    with tabs[1]:
        st.markdown("""
        > 🎓 **学习目标：** 通过观察原始振动信号，理解正常轴承与故障轴承信号的区别。
        >
        > 🔍 **思考题：** 正常信号和故障信号在波形上有什么不同？故障信号中的"冲击"是什么引起的？
        """)
        if S.data_dict:
            col_sel, col_plot = st.columns([1, 3])
            with col_sel:
                chosen = st.selectbox("选择文件", list(S.data_dict.keys()),
                                      format_func=lambda k: _parse_cwru_label(k))
                sig_len_total = len(S.data_dict[chosen])
                slider_max = sig_len_total
                slider_val = min(5000, sig_len_total)
                if sig_len_total >= 500:
                    show_pts = st.slider("显示点数", 500, slider_max, slider_val, step=500)
                else:
                    show_pts = sig_len_total
                    st.info(f"信号较短，显示全部 {sig_len_total} 点")
            with col_plot:
                fig, ax = plt.subplots(figsize=(10, 3))
                ax.plot(S.data_dict[chosen][:show_pts], color='#2196F3', linewidth=0.7)
                ax.set_title(f"振动信号 - {chosen}", fontsize=13)
                ax.set_xlabel("采样点"); ax.set_ylabel("幅值"); ax.grid(True, alpha=0.3)
                st.pyplot(fig); plt.close(fig)
            st.caption(f"信号总长度: {len(S.data_dict[chosen]):,} 点  |  采样率: 48,000 Hz")
        else:
            st.warning("⬅️ 请先在左侧上传 .mat 数据文件")


    # ─── Tab 3: 时频分析 ──────────────────────────────────────
    with tabs[2]:
        st.markdown("""
        > 🎓 **学习目标：** 理解时频分析如何同时展示信号的时间和频率信息。
        >
        > 🔍 **思考题：** STFT 的声谱图中，颜色深浅代表什么？CWT 和 STFT 在时频分辨率上有什么权衡？故障冲击在时频图中是什么样的？
        """)
        if S.data_dict:
            col_sel, col_ctrl = st.columns([1, 2])
            with col_sel:
                tf_file = st.selectbox("选择信号", list(S.data_dict.keys()), key='tf_sel',
                                        format_func=lambda k: _parse_cwru_label(k))
            with col_ctrl:
                c1, c2, c3 = st.columns(3)
                tf_method = c1.selectbox("分析方法", ['STFT', 'CWT (小波)'] if HAS_PYWT else ['STFT'])
                tf_max_pts = c2.slider("分析点数", 1000, 20000, 8000, step=1000,
                                        help="用于时频分析的信号长度。太长计算慢，太短频率分辨率低。")
                tf_max_freq = c3.slider("显示频率上限 (Hz)", 500, 24000, 5000, step=500)

            if st.button("🔬 开始时频分析", type="primary", key='tf_btn'):
                sig = S.data_dict[tf_file][:tf_max_pts]
                fs_tf = 48000

                if tf_method == 'STFT':
                    nperseg = min(256, len(sig) // 8)
                    f_stft, t_stft, Zxx = _stft(sig, fs=fs_tf, nperseg=nperseg, noverlap=nperseg * 3 // 4)
                    freq_mask = f_stft <= tf_max_freq

                    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 7))

                    # 上：原始信号
                    t_sig = np.arange(len(sig)) / fs_tf
                    ax1.plot(t_sig, sig, color='#2196F3', linewidth=0.5)
                    ax1.set_title(f"原始信号 - {_parse_cwru_label(tf_file)}", fontsize=12)
                    ax1.set_xlabel("时间 (s)"); ax1.set_ylabel("幅值"); ax1.grid(True, alpha=0.3)

                    # 下：声谱图
                    spec_db = 20 * np.log10(np.abs(Zxx[freq_mask, :]) + 1e-10)
                    im = ax2.pcolormesh(t_stft, f_stft[freq_mask], spec_db,
                                         shading='gouraud', cmap='inferno')
                    ax2.set_title("STFT 声谱图", fontsize=12)
                    ax2.set_xlabel("时间 (s)"); ax2.set_ylabel("频率 (Hz)")
                    plt.colorbar(im, ax=ax2, label='幅值 (dB)', shrink=0.8)

                    plt.tight_layout()
                    st.pyplot(fig); plt.close(fig)

                    # 3D 时频图
                    with st.expander("🎨 3D 时频图"):
                        from mpl_toolkits.mplot3d import Axes3D
                        T_grid, F_grid = np.meshgrid(t_stft, f_stft[freq_mask])
                        fig3d = plt.figure(figsize=(12, 6))
                        ax3d = fig3d.add_subplot(111, projection='3d')
                        # 降采样以加速渲染
                        step_t = max(1, len(t_stft) // 100)
                        step_f = max(1, int(freq_mask.sum()) // 100)
                        ax3d.plot_surface(T_grid[::step_f, ::step_t], F_grid[::step_f, ::step_t],
                                           spec_db[::step_f, ::step_t], cmap='inferno', alpha=0.9)
                        ax3d.set_xlabel("时间 (s)"); ax3d.set_ylabel("频率 (Hz)"); ax3d.set_zlabel("幅值 (dB)")
                        ax3d.set_title("3D 时频表示")
                        plt.tight_layout(); st.pyplot(fig3d); plt.close(fig3d)

                elif tf_method == 'CWT (小波)' and HAS_PYWT:
                    scales = np.arange(1, 256)
                    wavelet = 'morl'
                    with st.spinner("计算小波变换..."):
                        coeffs, freqs_cwt = pywt.cwt(sig, scales, wavelet, 1.0 / fs_tf)

                    freq_mask = freqs_cwt <= tf_max_freq
                    t_cwt = np.arange(len(sig)) / fs_tf

                    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 7),
                                                     gridspec_kw={'height_ratios': [1, 3]})
                    t_sig = np.arange(len(sig)) / fs_tf
                    ax1.plot(t_sig, sig, color='#2196F3', linewidth=0.5)
                    ax1.set_title(f"原始信号 - {_parse_cwru_label(tf_file)}", fontsize=12)
                    ax1.set_xlabel("时间 (s)"); ax1.set_ylabel("幅值"); ax1.grid(True, alpha=0.3)

                    cwt_abs = np.abs(coeffs[freq_mask, :])
                    im = ax2.pcolormesh(t_cwt, freqs_cwt[freq_mask], cwt_abs,
                                         shading='gouraud', cmap='magma')
                    ax2.set_title("CWT 小波尺度图 (Morlet)", fontsize=12)
                    ax2.set_xlabel("时间 (s)"); ax2.set_ylabel("频率 (Hz)")
                    plt.colorbar(im, ax=ax2, label='幅值', shrink=0.8)
                    plt.tight_layout(); st.pyplot(fig); plt.close(fig)
                else:
                    st.warning("CWT 需要安装 pywt: pip install PyWavelets")
        else:
            st.warning("⬅️ 请先上传数据文件")


    # ─── Tab 4: 特征分析 ──────────────────────────────────────
    with tabs[3]:
        st.markdown("""
        > 🎓 **学习目标：** 理解16维特征的物理含义，学会通过特征区分不同故障类型。
        >
        > 🔍 **思考题：** 哪些特征在不同故障类型之间差异最大？峭度和信息熵分别反映了信号的什么特性？为什么频谱重心能区分故障位置？
        """)
        if S.data_dict:
            tab_single, tab_compare = st.tabs(["📄 单文件分析", "📊 跨类别对比"])

            with tab_single:
                col_ctrl, col_info = st.columns([3, 2])
                with col_ctrl:
                    feat_file = st.selectbox("选择信号文件", list(S.data_dict.keys()), key='feat_sel',
                                              format_func=lambda k: _parse_cwru_label(k))
                    do_norm = st.checkbox("标准化显示", value=True)
                with col_info:
                    extract_btn = st.button("🔍 提取特征", type="primary")

                if extract_btn:
                    sig = S.data_dict[feat_file]
                    sl = S.signal_len
                    n_seg = max(1, len(sig) // sl)
                    segments = np.array([sig[i*sl:(i+1)*sl] for i in range(n_seg)])
                    feats = _sanitize_features(extract_features_batch(segments))
                    avg = feats.mean(0); std = feats.std(0)

                    st.success(f"✅ 已提取: {n_seg} 段 × 16 维特征")
                    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 7))
                    colors = plt.cm.Set3(np.linspace(0, 1, 16))
                    ax1.bar(FEATURE_NAMES, avg, yerr=std, color=colors, capsize=3, edgecolor='none')
                    ax1.set_xticklabels(FEATURE_NAMES, rotation=45, ha='right')
                    ax1.set_title(f"特征均值 ({n_seg} 段)"); ax1.set_ylabel("值")
                    ax1.grid(axis='y', alpha=0.3)

                    plot_data = (feats - avg) / (std + 1e-10) if do_norm else feats
                    ylabel = '标准化值 (z-score)' if do_norm else '特征值'
                    for k in range(16):
                        ax2.plot(range(1, n_seg+1), plot_data[:, k], '-',
                                 color=colors[k], linewidth=1.2, label=FEATURE_NAMES[k], alpha=0.8)
                    ax2.set_xlabel("信号段序号"); ax2.set_ylabel(ylabel)
                    ax2.set_title(f"特征波形 ({n_seg} 段 × 16 维)")
                    ax2.legend(fontsize=6, ncol=4, loc='upper right')
                    ax2.grid(True, alpha=0.3)
                    plt.tight_layout()
                    st.pyplot(fig); plt.close(fig)

                    with st.expander("📊 特征统计详情"):
                        df_feat = pd.DataFrame({
                            '特征': FEATURE_NAMES, '均值': avg, '标准差': std,
                            '最小值': feats.min(0), '最大值': feats.max(0),
                            '变异系数CV%': std / (np.abs(avg) + 1e-10) * 100
                        })
                        st.dataframe(df_feat.style.format({
                            '均值': '{:.4f}', '标准差': '{:.4f}', '最小值': '{:.4f}',
                            '最大值': '{:.4f}', '变异系数CV%': '{:.1f}'
                        }), width='stretch', hide_index=True)

            with tab_compare:
                all_files = list(S.data_dict.keys())
                selected = st.multiselect(
                    "选择要对比的故障类型（至少2个）", all_files,
                    default=all_files[:min(4, len(all_files))],
                    format_func=lambda k: _parse_cwru_label(k), key='feat_compare_sel')
                compare_btn = st.button("📊 开始对比", type="primary", key='feat_compare_btn')

                if compare_btn and len(selected) >= 2:
                    class_feats = {}
                    for fname in selected:
                        sig = S.data_dict[fname]; sl = S.signal_len
                        n_seg = max(1, len(sig) // sl)
                        segments = np.array([sig[i*sl:(i+1)*sl] for i in range(n_seg)])
                        feats = _sanitize_features(extract_features_batch(segments))
                        class_feats[_parse_cwru_label(fname)] = feats.mean(0)

                    n_classes = len(class_feats)
                    labels = list(class_feats.keys())
                    feat_matrix = np.array([class_feats[l] for l in labels])
                    cmp_colors = plt.cm.tab10(np.linspace(0, 1, n_classes))

                    # 分组柱状图
                    st.markdown("#### 📈 特征均值对比（分组柱状图）")
                    fig, ax = plt.subplots(figsize=(14, 5))
                    x = np.arange(16); bar_width = 0.8 / n_classes
                    for i, (label, color) in enumerate(zip(labels, cmp_colors)):
                        offset = (i - n_classes / 2 + 0.5) * bar_width
                        ax.bar(x + offset, feat_matrix[i], bar_width, label=label, color=color, edgecolor='none')
                    ax.set_xticks(x); ax.set_xticklabels(FEATURE_NAMES, rotation=45, ha='right', fontsize=9)
                    ax.set_ylabel("特征值"); ax.set_title("16维特征均值对比")
                    ax.legend(fontsize=8, ncol=min(n_classes, 4)); ax.grid(axis='y', alpha=0.3)
                    plt.tight_layout(); st.pyplot(fig); plt.close(fig)

                    # 雷达图
                    st.markdown("#### 🕸️ 特征雷达图（标准化后）")
                    feat_mean = feat_matrix.mean(axis=0); feat_std = feat_matrix.std(axis=0)
                    feat_std = np.where(feat_std == 0, 1.0, feat_std)
                    feat_norm = (feat_matrix - feat_mean) / feat_std
                    fig, ax = plt.subplots(figsize=(8, 8), subplot_kw=dict(polar=True))
                    angles = np.linspace(0, 2 * np.pi, 16, endpoint=False).tolist() + [0]
                    for i, (label, color) in enumerate(zip(labels, cmp_colors)):
                        values = feat_norm[i].tolist() + [feat_norm[i, 0]]
                        ax.plot(angles, values, 'o-', linewidth=1.5, label=label, color=color, markersize=3)
                        ax.fill(angles, values, alpha=0.08, color=color)
                    ax.set_xticks(angles[:-1]); ax.set_xticklabels(FEATURE_NAMES, fontsize=8)
                    ax.set_title("特征雷达图（z-score 标准化）", pad=20)
                    ax.legend(loc='upper right', bbox_to_anchor=(1.3, 1.1), fontsize=8)
                    plt.tight_layout(); st.pyplot(fig); plt.close(fig)

                    # 热力图
                    st.markdown("#### 🔥 特征热力图")
                    fig, ax = plt.subplots(figsize=(14, max(3, n_classes * 0.6 + 1)))
                    im = ax.imshow(feat_norm, cmap='RdYlBu_r', aspect='auto')
                    ax.set_yticks(range(n_classes)); ax.set_yticklabels(labels, fontsize=9)
                    ax.set_xticks(range(16)); ax.set_xticklabels(FEATURE_NAMES, rotation=45, ha='right', fontsize=9)
                    ax.set_title("特征热力图（z-score 标准化）")
                    plt.colorbar(im, ax=ax, shrink=0.8, label='z-score')
                    for i in range(n_classes):
                        for j in range(16):
                            val = feat_norm[i, j]
                            color = 'white' if abs(val) > 1.5 else 'black'
                            ax.text(j, i, f"{val:.1f}", ha='center', va='center', fontsize=7, color=color)
                    plt.tight_layout(); st.pyplot(fig); plt.close(fig)
                elif compare_btn and len(selected) < 2:
                    st.warning("请至少选择 2 个文件进行对比")
        else:
            st.warning("⬅️ 请先上传数据文件")


    # ─── Tab 5: t-SNE / PCA ────────────────────────────────────
    with tabs[4]:
        st.markdown("""
        > 🎓 **学习目标：** 通过降维可视化，直观理解特征空间中各类别的可分性。
        >
        > 🔍 **思考题：** 降维图中哪些类别形成了清晰的聚类？哪些类别有重叠？PCA 和 t-SNE 的可视化结果有何不同，为什么？
        """)
        if S.trained and S.X_test_feat is not None:
            col_ctrl, col_plot = st.columns([1, 3])
            with col_ctrl:
                method = st.selectbox("降维方法", ['PCA', 't-SNE'], help="PCA 速度快适合快速查看，t-SNE 更擅长揭示局部结构")
                perplexity = 30
                if method == 't-SNE':
                    perplexity = st.slider("困惑度 (perplexity)", 5, 50, 30,
                                            help="控制局部/全局结构的平衡。推荐 5~50，数据量少时减小。")
                tsne_btn = st.button("🔬 开始降维", type="primary")

            if tsne_btn:
                from sklearn.decomposition import PCA as _PCA
                X_feat = S.X_test_feat
                y_labels = S.y_test_labels
                class_names = S.class_names if S.class_names else [str(i) for i in range(1, S.num_classes + 1)]

                with st.spinner(f"正在执行 {method} 降维..."):
                    if method == 'PCA':
                        reducer = _PCA(n_components=2, random_state=42)
                        X_2d = reducer.fit_transform(X_feat)
                        explained = reducer.explained_variance_ratio_
                        title = f"PCA (解释方差: {explained[0]*100:.1f}% + {explained[1]*100:.1f}% = {sum(explained)*100:.1f}%)"
                    else:
                        from sklearn.manifold import TSNE
                        reducer = TSNE(n_components=2, perplexity=perplexity, random_state=42, max_iter=1000)
                        X_2d = reducer.fit_transform(X_feat)
                        title = f"t-SNE (perplexity={perplexity})"

                fig, ax = plt.subplots(figsize=(10, 8))
                unique_labels = np.unique(y_labels)
                cmap = plt.cm.tab10(np.linspace(0, 1, len(unique_labels)))
                for i, lbl in enumerate(unique_labels):
                    mask = y_labels == lbl
                    cn = class_names[i] if i < len(class_names) else f"Class {lbl}"
                    ax.scatter(X_2d[mask, 0], X_2d[mask, 1], c=[cmap[i]], label=cn,
                               alpha=0.6, s=15, edgecolors='none')
                ax.set_title(title, fontsize=14); ax.set_xlabel("维度 1"); ax.set_ylabel("维度 2")
                ax.legend(fontsize=9, markerscale=3, loc='best')
                ax.grid(True, alpha=0.2)
                plt.tight_layout()
                st.pyplot(fig); plt.close(fig)

                # 解释
                if method == 'PCA':
                    st.markdown(f"**前两个主成分共解释 {sum(explained)*100:.1f}% 的方差**")
                    # 也显示碎石图
                    pca_full = _PCA(random_state=42).fit(X_feat)
                    cumvar = np.cumsum(pca_full.explained_variance_ratio_)
                    fig2, ax2 = plt.subplots(figsize=(10, 3))
                    ax2.bar(range(1, len(cumvar)+1), pca_full.explained_variance_ratio_, color='#2196F3', alpha=0.7, label='单个方差')
                    ax2.plot(range(1, len(cumvar)+1), cumvar, 'ro-', markersize=4, label='累积方差')
                    ax2.axhline(0.95, color='gray', linestyle='--', alpha=0.5, label='95%')
                    ax2.set_xlabel("主成分"); ax2.set_ylabel("方差比例")
                    ax2.set_title("PCA 碎石图"); ax2.legend(fontsize=8); ax2.grid(True, alpha=0.3)
                    plt.tight_layout(); st.pyplot(fig2); plt.close(fig2)
                else:
                    st.caption("t-SNE 注意: 每次运行结果可能不同；簇间距离无定量意义，关注簇的分离度即可。")
        elif S.trained:
            st.warning("⚠️ 当前模型不支持特征提取，请尝试其他模型")
        else:
            st.warning("⬅️ 请先训练一个模型")


    # ─── Tab 6: 模型搭建器 ──────────────────────────────────────
    with tabs[5]:
        st.markdown("""
        > 🎓 **学习目标：** 像搭积木一样构建深度学习模型，理解每层的作用和参数含义。
        >
        > 🔍 **动手试：** 添加/删除卷积层，改变滤波器数量，观察模型复杂度变化。试着回答：为什么最后一定要接 Dense + Softmax？
        """)

        LAYER_PALETTE = {
            'Conv1D': '🔲 卷积层',
            'BatchNormalization': '📊 批归一化',
            'MaxPool1D': '⬇️ 最大池化',
            'LSTM': '🔄 LSTM',
            'GRU': '🔄 GRU',
            'Dropout': '🎲 Dropout',
            'Dense': '🔗 全连接层',
            'GlobalAveragePooling1D': '🌍 全局平均池化',
            'Flatten': '📏 展平层',
        }

        if 'custom_layers' not in S or not S.custom_layers:
            S.custom_layers = [
                {'type': 'Conv1D', 'filters': 32, 'kernel_size': 3},
                {'type': 'BatchNormalization'},
                {'type': 'MaxPool1D', 'pool_size': 2},
                {'type': 'Conv1D', 'filters': 64, 'kernel_size': 3},
                {'type': 'BatchNormalization'},
                {'type': 'GlobalAveragePooling1D'},
                {'type': 'Dense', 'units': 100},
                {'type': 'Dropout', 'rate': 0.3},
            ]

        st.markdown("#### 🧩 添加新层")
        add_col1, add_col2 = st.columns([3, 1])
        with add_col1:
            new_layer_type = st.selectbox("选择层类型", list(LAYER_PALETTE.keys()),
                                           format_func=lambda k: LAYER_PALETTE[k],
                                           key='_add_layer_type')
        with add_col2:
            st.write("")
            st.write("")
            if st.button("➕ 添加到网络", type="primary", use_container_width=True):
                defaults = {
                    'Conv1D': {'type': 'Conv1D', 'filters': 32, 'kernel_size': 3},
                    'BatchNormalization': {'type': 'BatchNormalization'},
                    'MaxPool1D': {'type': 'MaxPool1D', 'pool_size': 2},
                    'LSTM': {'type': 'LSTM', 'units': 64, 'return_seq': False},
                    'GRU': {'type': 'GRU', 'units': 64, 'return_seq': False},
                    'Dropout': {'type': 'Dropout', 'rate': 0.3},
                    'Dense': {'type': 'Dense', 'units': 100},
                    'GlobalAveragePooling1D': {'type': 'GlobalAveragePooling1D'},
                    'Flatten': {'type': 'Flatten'},
                }
                S.custom_layers.append(defaults.get(new_layer_type, {'type': new_layer_type}))
                st.rerun()

        st.markdown("#### 🏗️ 当前网络结构")

        if S.custom_layers:
            for i, layer in enumerate(S.custom_layers):
                ltype = layer['type']
                c1, c2, c3 = st.columns([0.5, 4, 1])

                with c1:
                    st.markdown(f"**#{i+1}**")
                with c2:
                    if ltype == 'Conv1D':
                        col_f, col_k = st.columns(2)
                        with col_f:
                            layer['filters'] = st.number_input("滤波器数", 8, 512,
                                layer.get('filters', 32), 8, key=f'cf_{i}')
                        with col_k:
                            layer['kernel_size'] = st.selectbox("卷积核", [3, 5, 7, 9, 11],
                                index=[3,5,7,9,11].index(layer.get('kernel_size', 3)), key=f'ck_{i}')
                        st.caption(f"🔲 Conv1D(filters={layer['filters']}, kernel={layer['kernel_size']})")
                    elif ltype == 'LSTM':
                        c1u, c1r = st.columns(2)
                        with c1u:
                            layer['units'] = st.number_input("单元数", 8, 512,
                                layer.get('units', 64), 8, key=f'lu_{i}')
                        with c1r:
                            layer['return_seq'] = st.checkbox("返回序列",
                                value=layer.get('return_seq', False), key=f'lr_{i}')
                        st.caption(f"🔄 LSTM(units={layer['units']}, return_seq={layer['return_seq']})")
                    elif ltype == 'GRU':
                        c1u, c1r = st.columns(2)
                        with c1u:
                            layer['units'] = st.number_input("单元数", 8, 512,
                                layer.get('units', 64), 8, key=f'gu_{i}')
                        with c1r:
                            layer['return_seq'] = st.checkbox("返回序列",
                                value=layer.get('return_seq', False), key=f'gr_{i}')
                        st.caption(f"🔄 GRU(units={layer['units']}, return_seq={layer['return_seq']})")
                    elif ltype == 'MaxPool1D':
                        layer['pool_size'] = st.selectbox("池化大小", [2, 3, 4],
                            index=[2,3,4].index(layer.get('pool_size', 2)), key=f'mp_{i}')
                        st.caption(f"⬇️ MaxPool1D(pool_size={layer['pool_size']})")
                    elif ltype == 'Dropout':
                        layer['rate'] = st.slider("丢弃比例", 0.0, 0.8,
                            layer.get('rate', 0.3), 0.05, key=f'dr_{i}')
                        st.caption(f"🎲 Dropout(rate={layer['rate']})")
                    elif ltype == 'Dense':
                        layer['units'] = st.number_input("神经元数", 8, 1024,
                            layer.get('units', 100), 8, key=f'du_{i}')
                        st.caption(f"🔗 Dense(units={layer['units']}, activation=relu)")
                    elif ltype == 'BatchNormalization':
                        st.caption("📊 BatchNormalization")
                    elif ltype == 'GlobalAveragePooling1D':
                        st.caption("🌍 GlobalAveragePooling1D")
                    elif ltype == 'Flatten':
                        st.caption("📏 Flatten")
                    else:
                        st.caption(f"📦 {ltype}")
                with c3:
                    if st.button("🗑️", key=f'del_{i}', help="删除此层"):
                        S.custom_layers.pop(i)
                        st.rerun()

            st.markdown("---")
            # 可视化架构图
            st.markdown("#### 🎨 架构可视化")
            vis_layers = ['输入(信号)'] + [l['type'] for l in S.custom_layers] + ['Softmax(输出)']
            vis_html = '<div style="display:flex;align-items:center;gap:6px;flex-wrap:wrap;padding:10px 0">'
            for j, name in enumerate(vis_layers):
                c_hex = matplotlib.colors.to_hex(COLORS_10[j % 10])
                vis_html += (f'<div style="text-align:center;padding:8px 12px;'
                             f'background:linear-gradient(135deg,{c_hex}cc,{c_hex});color:white;'
                             f'border-radius:8px;font-weight:bold;font-size:13px">{name}</div>')
                if j < len(vis_layers) - 1:
                    vis_html += '<span style="font-size:20px;color:#888">→</span>'
            vis_html += '</div>'
            st.markdown(vis_html, unsafe_allow_html=True)

            # Keras 摘要
            if S.data_dict:
                try:
                    any_file = next(iter(S.data_dict.values()))
                    sl = S.signal_len
                    nc_demo = max(2, S.num_classes or 2)
                    _, summary_str = _build_custom_model_from_layers(
                        S.custom_layers, (sl, 1), nc_demo)
                    with st.expander("📐 模型摘要 (Keras)", expanded=False):
                        st.code(summary_str)
                except Exception:
                    pass

            # 训练按钮
            st.markdown("---")
            train_custom_col1, train_custom_col2 = st.columns([2, 3])
            with train_custom_col1:
                if st.button("🚀 使用此架构训练", type="primary", use_container_width=True):
                    if not S.data_dict:
                        st.error("❌ 请先在左侧上传数据！")
                    else:
                        S.custom_model_queued = True
                        S.custom_model_key = 'custom_CNN'
                        st.toast("🏗️ 自定义模型已加入训练队列！", icon="⚙️")
                        st.rerun()
            with train_custom_col2:
                if S.custom_model_queued:
                    st.info("⏳ 自定义模型等待训练中... 点击上方按钮或左侧「开始训练」执行。")
        else:
            st.info("👆 从上方选择层类型，点击「添加到网络」开始搭建你的模型！")


    # ─── Tab 7: 训练曲线 ──────────────────────────────────────
    with tabs[6]:
        st.markdown("""
        > 🎓 **学习目标：** 通过训练曲线判断模型是否收敛、是否过拟合。
        >
        > 🔍 **思考题：** 训练准确率和验证准确率之间的"差距"说明了什么？如果验证损失在某个 epoch 后开始上升，意味着什么？早停是怎么防止过拟合的？
        """)
        if S.trained and S.history:
            h = S.history
            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
            acc_key = 'accuracy' if 'accuracy' in h else 'acc'
            val_acc_key = 'val_accuracy' if 'val_accuracy' in h else 'val_acc'
            x = range(1, len(h.get(acc_key, [])) + 1)

            best_epoch = int(np.argmax(h[val_acc_key])) + 1 if val_acc_key in h else len(x)

            if acc_key in h:
                ax1.plot(x, h[acc_key], 'b-o', markersize=3, label='训练集')
            if val_acc_key in h:
                ax1.plot(x, h[val_acc_key], 'r-s', markersize=3, label='验证集')
            ax1.axvline(best_epoch, color='#4CAF50', linestyle='--', linewidth=1.5, alpha=0.8,
                         label=f'最佳 epoch={best_epoch}')
            ax1.set_title("正确率曲线"); ax1.set_xlabel("Epoch"); ax1.set_ylabel("准确率")
            ax1.legend(fontsize=8); ax1.grid(True, alpha=0.3)

            if 'loss' in h:
                ax2.plot(x, h['loss'], 'b-o', markersize=3, label='训练集')
            if 'val_loss' in h:
                ax2.plot(x, h['val_loss'], 'r-s', markersize=3, label='验证集')
            ax2.axvline(best_epoch, color='#4CAF50', linestyle='--', linewidth=1.5, alpha=0.8,
                         label=f'最佳 epoch={best_epoch}')
            ax2.set_title("损失曲线"); ax2.set_xlabel("Epoch"); ax2.set_ylabel("损失")
            ax2.legend(fontsize=8); ax2.grid(True, alpha=0.3)
            st.pyplot(fig); plt.close(fig)

            # LR 曲线
            if is_dl or S.model_key in DL_MODELS:
                actual_epochs = len(h.get(acc_key, []))
                lr_schedule = [lr * (lr_drop ** (e // lr_period)) for e in range(actual_epochs)]
                fig3, ax3 = plt.subplots(figsize=(10, 2.5))
                ax3.plot(range(1, actual_epochs + 1), lr_schedule, 'g-o', markersize=3)
                ax3.set_xlabel("Epoch"); ax3.set_ylabel("学习率")
                ax3.set_title("学习率调度 (Step Decay)"); ax3.grid(True, alpha=0.3)
                plt.tight_layout(); st.pyplot(fig3); plt.close(fig3)

            if S.get('early_stop_info'):
                st.warning(f"⏹️ {S.early_stop_info}")

            # 交叉验证结果
            if S.cv_results:
                cv = S.cv_results
                st.markdown("---")
                cv_mode_label = {'stratified': '分层K折', 'kfold': '普通K折',
                                 'repeated_stratified': '重复分层K折', 'loo': '留一法'}.get(
                                    cv.get('cv_mode', 'stratified'), '交叉验证')
                st.markdown(f"#### 🔄 交叉验证结果 ({cv_mode_label}，{cv['folds']} 次)")
                col_cv1, col_cv2 = st.columns(2)
                col_cv1.metric("准确率", f"{np.mean(cv['accs'])*100:.2f}% ± {np.std(cv['accs'])*100:.2f}%")
                col_cv2.metric("F1 (宏平均)", f"{np.mean(cv['f1s']):.4f} ± {np.std(cv['f1s']):.4f}")

                fig4, (ax_cv1, ax_cv2) = plt.subplots(1, 2, figsize=(10, 3.5))
                folds = range(1, len(cv['accs']) + 1)
                ax_cv1.bar(folds, [a * 100 for a in cv['accs']], color='#2196F3', alpha=0.8)
                ax_cv1.axhline(np.mean(cv['accs']) * 100, color='red', linestyle='--', label='均值')
                ax_cv1.set_xlabel("Fold"); ax_cv1.set_ylabel("准确率 (%)"); ax_cv1.set_title("各折准确率")
                ax_cv1.legend(fontsize=8); ax_cv1.grid(axis='y', alpha=0.3)

                ax_cv2.bar(folds, cv['f1s'], color='#FF9800', alpha=0.8)
                ax_cv2.axhline(np.mean(cv['f1s']), color='red', linestyle='--', label='均值')
                ax_cv2.set_xlabel("Fold"); ax_cv2.set_ylabel("F1"); ax_cv2.set_title("各折 F1 分数")
                ax_cv2.legend(fontsize=8); ax_cv2.grid(axis='y', alpha=0.3)
                plt.tight_layout(); st.pyplot(fig4); plt.close(fig4)

            with st.expander("📋 训练日志"):
                lines = [f"模型: {MODEL_INFO.get(S.model_key, (S.model_key, ''))[0]}",
                         f"最终训练准确率: {h.get(acc_key, [0])[-1]:.4f}",
                         f"最终验证准确率: {h.get(val_acc_key, [0])[-1]:.4f}",
                         f"最终训练损失: {h['loss'][-1]:.4f}",
                         f"最终验证损失: {h['val_loss'][-1]:.4f}",
                         f"总训练轮次: {len(h['loss'])}"]
                if S.get('early_stop_info'):
                    lines.append(f"早停: ✅ {S.early_stop_info}")
                st.code("\n".join(lines))
        elif S.trained:
            st.warning("当前模型是机器学习模型，无训练曲线。请查看「评估结果」标签页。")
        else:
            st.warning("⬅️ 请先训练一个模型")


    # ─── Tab 8: 评估结果 ──────────────────────────────────────
    with tabs[7]:
        st.markdown("""
        > 🎓 **学习目标：** 学会从混淆矩阵中读出模型的分类能力，识别模型的弱点。
        >
        > 🔍 **思考题：** 混淆矩阵的对角线代表什么？非对角线上的高值说明哪两类故障容易混淆？为什么会出现这种混淆？（提示：从信号特征的角度思考）
        """)
        if S.trained:
            y_t, y_p, nc = S.y_true, S.y_pred, S.num_classes
            if y_t is None:
                st.warning("⚠️ 从文件导入的模型不包含评估数据。请使用「模型预测」标签页对新数据做预测。")
            else:
                cm = confusion_matrix(y_t, y_p)
                cm_norm = cm.astype(float) / (cm.sum(axis=1, keepdims=True) + 1e-10)

                cell_size = max(1.2, 2.5 - nc * 0.1)
                fig, ax = plt.subplots(figsize=(max(8, nc * cell_size + 3), max(6, nc * cell_size + 1)))
                cmap = LinearSegmentedColormap.from_list('wb', ['#e3f2fd', '#1565c0'])
                im = ax.imshow(cm_norm, cmap=cmap, aspect='auto')
                fs = max(9, 16 - nc * 0.4)
                for i in range(nc):
                    for j in range(nc):
                        txt = f"{cm_norm[i,j]:.2f}\n({cm[i,j]})"
                        color = 'white' if cm_norm[i, j] > 0.5 else 'black'
                        ax.text(j, i, txt, ha='center', va='center', fontsize=fs, color=color)
                labels = S.class_names if S.class_names else [str(i+1) for i in range(nc)]
                ax.set_xticks(range(nc)); ax.set_yticks(range(nc))
                ax.set_xticklabels(labels, fontsize=11, rotation=40, ha='right')
                ax.set_yticklabels(labels, fontsize=11)
                ax.set_xlabel("预测类别"); ax.set_ylabel("真实类别")
                ax.set_title(f"{MODEL_INFO.get(S.model_key, (S.model_key, ''))[0]}  混淆矩阵（行归一化）")
                plt.colorbar(im, ax=ax, shrink=0.8)
                plt.tight_layout(); st.pyplot(fig); plt.close(fig)

                # 每类准确率
                st.subheader("📊 各类别详细指标")
                report = classification_report(y_t, y_p, target_names=labels, output_dict=True)
                df = pd.DataFrame(report).T
                st.dataframe(df.style.format("{:.4f}").highlight_max(axis=0, subset=pd.IndexSlice[labels, :]),
                              width='stretch')

                # 每类准确率柱状图
                per_class_acc = cm.diagonal() / (cm.sum(axis=1) + 1e-10)
                fig2, ax2 = plt.subplots(figsize=(max(6, nc * 1.2), 4))
                bars = ax2.bar(labels, per_class_acc * 100,
                               color=[COLORS_10[i % 10] for i in range(nc)])
                ax2.set_ylabel("准确率 (%)"); ax2.set_title("各类别分类准确率")
                ax2.set_xticklabels(labels, rotation=30, ha='right')
                for b, v in zip(bars, per_class_acc):
                    ax2.text(b.get_x() + b.get_width()/2, v * 100 + 1, f"{v*100:.1f}%",
                             ha='center', fontsize=9, fontweight='bold')
                ax2.axhline(S.test_acc * 100, color='red', linestyle='--', alpha=0.5, label=f'整体 {S.test_acc*100:.1f}%')
                ax2.legend(fontsize=8); ax2.grid(axis='y', alpha=0.3)
                plt.tight_layout(); st.pyplot(fig2); plt.close(fig2)

                # 交叉验证结果
                if S.cv_results:
                    cv = S.cv_results
                    st.markdown("---")
                    cv_mode_label = {'stratified': '分层K折', 'kfold': '普通K折',
                                     'repeated_stratified': '重复分层K折', 'loo': '留一法'}.get(
                                        cv.get('cv_mode', 'stratified'), '交叉验证')
                    st.markdown(f"#### 🔄 交叉验证结果 ({cv_mode_label}，{cv['folds']} 次)")
                    col_cv1, col_cv2 = st.columns(2)
                    col_cv1.metric("准确率", f"{np.mean(cv['accs'])*100:.2f}% ± {np.std(cv['accs'])*100:.2f}%")
                    col_cv2.metric("F1 (宏平均)", f"{np.mean(cv['f1s']):.4f} ± {np.std(cv['f1s']):.4f}")

                # ── 特征重要性 ──
                st.markdown("---")
                st.markdown("#### 🔑 特征重要性")
                model_obj = S.model
                model_name = S.model_key
                importances = None
                importance_source = ''

                if model_name == 'random_forest' and hasattr(model_obj, 'feature_importances_'):
                    importances = model_obj.feature_importances_
                    importance_source = '基尼不纯度下降量 (Gini Importance)'
                elif model_name == 'XGBoost' and hasattr(model_obj, 'feature_importances_'):
                    importances = model_obj.feature_importances_
                    importance_source = '增益 (Gain)'
                elif model_name == 'LightGBM' and hasattr(model_obj, 'feature_importances_'):
                    importances = model_obj.feature_importances_
                    importance_source = '分裂增益 (Split Gain)'
                elif model_name in ML_MODELS and hasattr(model_obj, 'coef_'):
                    # 线性模型 (SVM linear, LogisticRegression 等)
                    imp_raw = np.mean(np.abs(model_obj.coef_), axis=0)
                    importances = imp_raw / (imp_raw.sum() + 1e-10)
                    importance_source = '系数绝对值均值 (|coef|)'

                if importances is not None:
                    st.caption(f"评估指标: {importance_source}")
                    n_feat = len(importances)
                    feat_names = FEATURE_NAMES if len(FEATURE_NAMES) == n_feat else [f"F{i}" for i in range(n_feat)]

                    # 排序
                    idx_sorted = np.argsort(importances)[::-1]
                    top_k = min(16, n_feat)
                    top_idx = idx_sorted[:top_k]

                    fig_imp, (ax_bar, ax_pie) = plt.subplots(1, 2, figsize=(14, max(4, top_k * 0.35)),
                                                              gridspec_kw={'width_ratios': [3, 2]})

                    # 横向柱状图
                    y_pos = range(top_k)
                    colors_imp = plt.cm.RdYlGn_r(np.linspace(0.2, 0.8, top_k))
                    ax_bar.barh(y_pos, importances[top_idx][::-1], color=colors_imp)
                    ax_bar.set_yticks(y_pos)
                    ax_bar.set_yticklabels([feat_names[i] for i in top_idx[::-1]], fontsize=9)
                    ax_bar.set_xlabel('重要性')
                    ax_bar.set_title(f'Top-{top_k} 特征重要性', fontsize=11)
                    ax_bar.grid(axis='x', alpha=0.3)

                    # 累积贡献饼图
                    top_imp = importances[top_idx]
                    rest = max(1.0 - top_imp.sum(), 0)
                    pie_labels = [feat_names[i][:8] for i in top_idx] + ['其他']
                    pie_values = list(top_imp) + [rest]
                    # 过滤零值
                    pie_pairs = [(l, v) for l, v in zip(pie_labels, pie_values) if v > 1e-6]
                    if pie_pairs:
                        pie_labels_f, pie_values_f = zip(*pie_pairs)
                        ax_pie.pie(pie_values_f, labels=pie_labels_f, autopct='%1.1f%%',
                                   startangle=90, textprops={'fontsize': 8})
                    ax_pie.set_title('特征贡献占比', fontsize=11)

                    plt.tight_layout()
                    st.pyplot(fig_imp)
                    plt.close(fig_imp)

                    # 完整排名表
                    with st.expander("📋 查看全部特征排名"):
                        df_imp = pd.DataFrame({
                            '排名': range(1, n_feat + 1),
                            '特征': [feat_names[i] for i in idx_sorted],
                            '重要性': importances[idx_sorted],
                            '累积占比': np.cumsum(importances[idx_sorted])
                        })
                        st.dataframe(df_imp.style.format({'重要性': '{:.4f}', '累积占比': '{:.2%}'}),
                                      width='stretch', hide_index=True)
                elif model_name in DL_MODELS:
                    st.info("🧠 深度学习模型不直接提供特征重要性。可在「模型搭建」Tab 中使用 Grad-CAM 等可视化方法。")
                else:
                    st.info("ℹ️ 当前模型不支持直接提取特征重要性。")
        else:
            st.warning("⬅️ 请先训练一个模型")


    # ─── Tab 9: 错误分析 ──────────────────────────────────────
    with tabs[8]:
        st.markdown("""
        > 🎓 **学习目标：** 分析模型犯错的规律，找到改进方向。
        >
        > 🔍 **思考题：** 最常见的误分类对是哪些？置信度高的错误和置信度低的错误有什么区别？如何利用这些信息改进模型？
        """)
        if S.trained and S.y_true is not None:
            y_t, y_p, nc = S.y_true, S.y_pred, S.num_classes
            labels = S.class_names if S.class_names else [str(i+1) for i in range(nc)]
            cm = confusion_matrix(y_t, y_p)
            cm_norm = cm.astype(float) / (cm.sum(axis=1, keepdims=True) + 1e-10)

            # ── 最常见误分类对 ──
            st.markdown("#### 🔍 最常见误分类对")
            errors = []
            for i in range(nc):
                for j in range(nc):
                    if i != j and cm[i, j] > 0:
                        errors.append({
                            '真实类别': labels[i], '预测类别': labels[j],
                            '误分数量': cm[i, j],
                            '占真实类别的比例': f"{cm_norm[i, j]*100:.1f}%"
                        })
            if errors:
                df_errors = pd.DataFrame(errors).sort_values('误分数量', ascending=False).head(10)
                st.dataframe(df_errors, width='stretch', hide_index=True)

                # 可视化误分类
                fig, ax = plt.subplots(figsize=(max(8, len(df_errors) * 0.8), 4))
                err_labels = [f"{r['真实类别']}→{r['预测类别']}" for _, r in df_errors.head(8).iterrows()]
                err_counts = df_errors.head(8)['误分数量'].values
                bars = ax.barh(range(len(err_labels)), err_counts, color='#FF5722', alpha=0.8)
                ax.set_yticks(range(len(err_labels)))
                ax.set_yticklabels(err_labels, fontsize=9)
                ax.set_xlabel("误分数量"); ax.set_title("Top 误分类对")
                ax.invert_yaxis()
                for b, v in zip(bars, err_counts):
                    ax.text(v + 0.5, b.get_y() + b.get_height()/2, str(v), va='center', fontsize=9)
                ax.grid(axis='x', alpha=0.3)
                plt.tight_layout(); st.pyplot(fig); plt.close(fig)
            else:
                st.success("🎉 完美分类！没有误分样本。")

            # ── 各类别混淆度排名 ──
            st.markdown("#### 📊 各类别最容易被误分为哪些类别？")
            for i in range(nc):
                off_diag = [(j, cm_norm[i, j]) for j in range(nc) if j != i and cm[i, j] > 0]
                off_diag.sort(key=lambda x: -x[1])
                if off_diag:
                    confusions = ", ".join([f"{labels[j]} ({v*100:.1f}%)" for j, v in off_diag[:3]])
                    st.write(f"**{labels[i]}** → 最常误分为: {confusions}")
                else:
                    st.write(f"**{labels[i]}** → ✅ 零误分")

            # ── 置信度分析（如果有概率） ──
            st.markdown("#### 🎯 分类置信度分布")
            if S.model is not None:
                try:
                    proba = _predict_proba(S.model, S.y_true.reshape(-1, S.y_true.shape[-1]) if S.y_true.ndim > 1 else S.y_true, S.model_key in DL_MODELS)
                    if proba is None and S.model_key not in DL_MODELS:
                        # 对 ML 模型重新获取
                        X_te = S.X_test_feat if S.X_test_feat is not None else None
                        if X_te is not None:
                            proba = _predict_proba(S.model, X_te, False)
                    if proba is not None:
                        max_conf = proba.max(axis=1)
                        correct_mask = y_t == y_p
                        fig, ax = plt.subplots(figsize=(10, 3.5))
                        ax.hist(max_conf[correct_mask], bins=30, alpha=0.7, color='#4CAF50', label='正确', density=True)
                        ax.hist(max_conf[~correct_mask], bins=30, alpha=0.7, color='#F44336', label='错误', density=True)
                        ax.set_xlabel("最大预测概率"); ax.set_ylabel("密度")
                        ax.set_title("正确 vs 错误分类的置信度分布")
                        ax.legend(fontsize=9); ax.grid(True, alpha=0.3)
                        plt.tight_layout(); st.pyplot(fig); plt.close(fig)
                        st.caption(f"正确分类平均置信度: {max_conf[correct_mask].mean()*100:.1f}%  |  "
                                   f"错误分类平均置信度: {max_conf[~correct_mask].mean()*100:.1f}%"
                                   if (~correct_mask).any() else
                                   f"全部正确，平均置信度: {max_conf.mean()*100:.1f}%")
                except Exception:
                    st.caption("该模型不支持概率输出，跳过置信度分析")
        else:
            st.warning("⬅️ 请先训练一个模型")


    # ─── Tab 10: 模型预测 ──────────────────────────────────────
    with tabs[9]:
        st.markdown("""
        > 🎓 **学习目标：** 体验完整的 AI 推理流程：输入未知数据 → 模型预测 → 频率验证。
        >
        > 🔍 **思考题：** 模型预测结果和包络谱分析结果一致吗？如果不一致，可能的原因是什么？投票机制是怎么工作的？
        """)

        if not S.trained:
            st.markdown("#### 📦 导入已训练的模型")
            col_m, col_c = st.columns(2)
            with col_m:
                model_file_up = st.file_uploader("模型文件 (.keras / .pkl)", type=['keras', 'pkl'], key='load_model')
            with col_c:
                config_file_up = st.file_uploader("配置文件 (_config.json)", type=['json'], key='load_config')

            if model_file_up and config_file_up:
                try:
                    cfg = json.loads(config_file_up.getvalue().decode('utf-8'))
                    model_key = cfg['model_name']
                    is_dl = model_key in DL_MODELS
                    if is_dl:
                        import tempfile as _tf
                        with _tf.NamedTemporaryFile(suffix='.keras', delete=False) as tmp:
                            tmp.write(model_file_up.getbuffer()); tmp_path = tmp.name
                        from tensorflow import keras
                        loaded_model = keras.models.load_model(tmp_path)
                        os.unlink(tmp_path)
                    else:
                        loaded_model = pickle.loads(model_file_up.getbuffer())
                    S.trained = True; S.model = loaded_model; S.model_key = model_key
                    S.num_classes = cfg.get('num_classes', 0)
                    S.class_names = cfg.get('class_names', [])
                    S.signal_len = cfg.get('signal_length', 2048)
                    S.test_acc = cfg.get('accuracy', 0)
                    mu = cfg.get('scaler_mean'); sigma = cfg.get('scaler_std')
                    S.scaler_mean = np.array(mu) if mu is not None else None
                    S.scaler_std = np.array(sigma) if sigma is not None else None
                    S.use_period = cfg.get('use_period', False)
                    S.scaler_dim = len(mu) if mu is not None else 0
                    # 特征时间序列参数
                    _fts_ns = cfg.get('fts_n_steps')
                    S.fts_n_steps = _fts_ns
                    _fts_min = cfg.get('fts_feat_min')
                    _fts_range = cfg.get('fts_feat_range')
                    S.fts_feat_min = np.array(_fts_min) if _fts_min is not None else None
                    S.fts_feat_range = np.array(_fts_range) if _fts_range is not None else None
                    display_name = MODEL_INFO.get(model_key, (model_key, ''))[0]

                    # Scaler 健康检查
                    if S.scaler_mean is not None and S.scaler_std is not None:
                        _m, _s = S.scaler_mean, S.scaler_std
                        if abs(_m.mean()) < 0.01 and abs(_s.mean() - 1.0) < 0.1:
                            st.error("❌ 导入的模型 scaler 异常（mu≈0, std≈1）。该模型是用旧版代码训练的，请重新训练。")
                            S.trained = False; S.model = None
                        else:
                            st.success(f"✅ 模型已加载: {display_name}  |  准确率: {S.test_acc*100:.2f}%")
                            if S.class_names:
                                st.caption("类别: " + "、".join(S.class_names))
                    else:
                        st.warning("⚠️ 该模型无 scaler 信息，DL 模型预测可能不准确")
                        st.success(f"✅ 模型已加载: {display_name}  |  准确率: {S.test_acc*100:.2f}%")
                except Exception as e:
                    st.error(f"❌ 加载失败: {e}")
        else:
            mname = MODEL_INFO.get(S.model_key, (S.model_key, ''))[0]
            st.success(f"✅ 当前模型: {mname}  |  准确率: {S.test_acc*100:.2f}%  |  {S.num_classes} 类")
            if st.button("🔄 重新导入模型"):
                S.trained = False; S.model = None; st.rerun()

        st.divider()

        if S.trained:
            st.markdown("#### 🔮 故障预测")
            pred_file = st.file_uploader("上传未知信号 (.mat)", type=['mat'], key='pred')
            if pred_file:
                tmp_pred = _safe_temp_dir('pred_')
                ppath = os.path.join(tmp_pred, pred_file.name)
                with open(ppath, 'wb') as f:
                    f.write(pred_file.getbuffer())
                sig = read_mat_data(ppath)
                if sig is not None:
                    col_a, col_b = st.columns([1, 1])
                    with col_a:
                        fig, ax = plt.subplots(figsize=(8, 3))
                        ax.plot(sig[:5000], color='#FF9800', linewidth=0.7)
                        ax.set_title(f"信号: {pred_file.name} ({len(sig):,} 点)")
                        ax.set_xlabel("采样点"); ax.set_ylabel("幅值"); ax.grid(True, alpha=0.3)
                        st.pyplot(fig); plt.close(fig)

                    if st.button("🔮 开始预测", type="primary"):
                        try:
                            model, key = S.model, S.model_key
                            mu, sigma = S.scaler_mean, S.scaler_std
                            is_dl = key in DL_MODELS
                            sl = S.signal_len
                            n_seg = len(sig) // sl
                            if n_seg < 1:
                                st.error("信号太短，无法分割"); st.stop()
                            segments = np.array([sig[i*sl:(i+1)*sl] for i in range(n_seg)])
                            trained_with_period = S.get('use_period', False)
                            trained_with_order = S.get('use_order', False)

                            # ── Scaler 健康检查 ──
                            if mu is not None and sigma is not None:
                                # 如果 mu ≈ 0 且 std ≈ 1，说明 scaler 是归一化后的数据算的（旧bug）
                                if abs(mu.mean()) < 0.01 and abs(sigma.mean() - 1.0) < 0.1:
                                    st.error("❌ Scaler 异常（mu≈0, std≈1）-- 模型是用旧版代码训练的，请用当前版本重新训练！")
                                    st.stop()

                            # ── 调试：Scaler 信息 ──
                            with st.expander("🔧 调试信息", expanded=False):
                                mode_str = '阶次分析' if trained_with_order else ('周期采样' if trained_with_period else '固定长度采样')
                                st.write(f"**模型**: {key} | 信号长度: {sl} | 段数: {n_seg}")
                                st.write(f"**训练采样**: {mode_str}")
                                st.write(f"**is_dl**: {is_dl}")
                                if mu is not None:
                                    st.write(f"**Scaler mu** shape={mu.shape}, min={mu.min():.4f}, max={mu.max():.4f}, mean={mu.mean():.6f}")
                                    st.write(f"**Scaler std** shape={sigma.shape}, min={sigma.min():.4f}, max={sigma.max():.4f}, mean={sigma.mean():.6f}")
                                else:
                                    st.write("**Scaler**: None (无归一化参数)")
                                st.write(f"**原始信号** min={sig.min():.4f}, max={sig.max():.4f}, mean={sig.mean():.6f}, std={sig.std():.6f}")
                                st.write(f"**分段数据** min={segments.min():.4f}, max={segments.max():.4f}, mean={segments.mean():.6f}")

                            if S.get('fts_n_steps') is not None and is_dl:
                                # ── 特征时间序列预测 ──
                                n_steps = S.fts_n_steps
                                seg_len_fts = len(sig) // n_steps
                                if seg_len_fts < 16:
                                    st.error("信号太短，无法提取特征时间序列"); st.stop()
                                fts_min = S.fts_feat_min
                                fts_range = S.fts_feat_range
                                feat_seq = np.zeros((1, n_steps, 16))
                                for j in range(n_steps):
                                    seg = sig[j * seg_len_fts:(j + 1) * seg_len_fts]
                                    feat_seq[0, j] = extract_features(seg)
                                feat_seq = (feat_seq - fts_min) / fts_range
                                feat_seq = np.nan_to_num(feat_seq, nan=0.0)
                                raw_preds = np.argmax(model.predict(feat_seq, verbose=0), axis=1) + 1
                                all_scores = model.predict(feat_seq, verbose=0)
                            elif trained_with_order:
                                _opr = S.get('orders_per_rev', 1024)
                                # 需要知道预测信号的 RPM
                                pred_rpm = _parse_rpm_from_filename(pred_file.name)
                                st.info(f"🔧 阶次分析：检测到 RPM={pred_rpm}，正在转换到角度域...")
                                angle_sig = time_to_angle_domain(sig, 48000, pred_rpm, _opr)
                                sl_angle = sl  # 角度域信号长度
                                n_seg = len(angle_sig) // sl_angle
                                if n_seg < 1:
                                    st.error(f"角度域信号太短 ({len(angle_sig)} 点 < {sl_angle} 点)，无法分割"); st.stop()
                                segments = np.array([angle_sig[i*sl_angle:(i+1)*sl_angle] for i in range(n_seg)])
                                st.write(f"角度域信号长度: {len(angle_sig)}, 分段数: {n_seg}")

                            if trained_with_period:
                                # 周期采样训练时内部提取了16维特征，预测也必须提取特征
                                feats = _sanitize_features(extract_features_batch(segments))
                                if mu is not None and len(mu) == feats.shape[1]:
                                    feats_n = (feats - mu) / (sigma + 1e-10)
                                elif mu is not None:
                                    st.warning(f"⚠️ Scaler 维度不匹配: 训练={len(mu)}, 特征={feats.shape[1]}")
                                    feats_n = feats
                                else:
                                    feats_n = feats
                                if is_dl:
                                    raw_preds = _predict_classes(model, feats_n, True)
                                    all_scores = _predict_proba(model, feats_n, True)
                                else:
                                    raw_preds = _predict_classes(model, feats_n, False)
                                    all_scores = _predict_proba(model, feats_n, False)
                            elif trained_with_order:
                                # 阶次分析模式：角度域信号做 DL 直接输入 / ML 提取特征
                                if is_dl:
                                    if mu is not None and len(mu) == sl:
                                        segments_n = (segments - mu) / (sigma + 1e-10)
                                    else:
                                        dim_info = f"训练维度={len(mu)}" if mu is not None else "无scaler"
                                        st.error(f"⚠️ 归一化参数不匹配 ({dim_info}, 角度域长度={sl})。请重新训练模型。")
                                        st.stop()
                                    raw_preds = _predict_classes(model, segments_n, True)
                                    all_scores = _predict_proba(model, segments_n, True)
                                else:
                                    feats = _sanitize_features(extract_features_batch(segments))
                                    if mu is not None and len(mu) == feats.shape[1]:
                                        feats = (feats - mu) / (sigma + 1e-10)
                                    elif mu is not None:
                                        st.warning(f"⚠️ Scaler 维度不匹配: 训练={len(mu)}, 特征={feats.shape[1]}")
                                    raw_preds = _predict_classes(model, feats, False)
                                    all_scores = _predict_proba(model, feats, False)
                            elif is_dl:
                                if mu is not None and sigma is not None and len(mu) == sl:
                                    segments_n = (segments - mu) / (sigma + 1e-10)
                                else:
                                    dim_info = f"训练维度={len(mu)}" if mu is not None else "无scaler"
                                    st.error(f"⚠️ 归一化参数不匹配 ({dim_info}, 信号长度={sl})。请重新训练模型以生成正确的 scaler。")
                                    st.stop()
                                raw_preds = _predict_classes(model, segments_n, True)
                                all_scores = _predict_proba(model, segments_n, True)
                            else:
                                feats = _sanitize_features(extract_features_batch(segments))
                                if mu is not None and len(mu) == feats.shape[1]:
                                    feats = (feats - mu) / (sigma + 1e-10)
                                elif mu is not None:
                                    st.warning(f"⚠️ Scaler 维度不匹配: 训练={len(mu)}, 特征={feats.shape[1]}")
                                raw_preds = _predict_classes(model, feats, False)
                                all_scores = _predict_proba(model, feats, False)

                            pred_class = int(pd.Series(raw_preds).mode()[0])
                            conf_scores = all_scores.mean(axis=0) if all_scores is not None else None
                            label = S.class_names[pred_class - 1] if S.class_names and pred_class <= len(S.class_names) else f"类别 {pred_class}"

                            # ── 调试：预测详情 ──
                            with st.expander("🔧 预测详情", expanded=False):
                                st.write(f"**原始预测值范围**: {raw_preds.min()} ~ {raw_preds.max()}")
                                vote_dist = pd.Series(raw_preds).value_counts().sort_index()
                                st.write("**投票分布**:")
                                st.dataframe(vote_dist)
                                if conf_scores is not None:
                                    st.write("**平均置信度**:")
                                    for ci, cs in enumerate(conf_scores):
                                        cn = S.class_names[ci] if ci < len(S.class_names) else f"类别{ci+1}"
                                        st.write(f"  {cn}: {cs*100:.1f}%")
                                # 显示归一化后的数据统计
                                if trained_with_period:
                                    st.write(f"**归一化后特征** mean={feats_n.mean():.4f}, std={feats_n.std():.4f}")
                                elif trained_with_order:
                                    if is_dl:
                                        st.write(f"**归一化后角度域信号** mean={segments_n.mean():.4f}, std={segments_n.std():.4f}")
                                    else:
                                        st.write(f"**归一化后特征** mean={feats.mean():.4f}, std={feats.std():.4f}")
                                elif is_dl:
                                    st.write(f"**归一化后信号** mean={segments_n.mean():.4f}, std={segments_n.std():.4f}")
                                else:
                                    st.write(f"**归一化后特征** mean={feats.mean():.4f}, std={feats.std():.4f}")

                            with col_b:
                                st.markdown(f"### 🏷️ 预测结果: {label}")
                                st.metric("置信度", f"{(conf_scores.max()*100 if conf_scores is not None else 100):.1f}%")
                                st.write(f"信号段数: {n_seg}（投票表决）")

                            if conf_scores is not None:
                                fig, ax = plt.subplots(figsize=(8, 3))
                                nc_plot = len(conf_scores)
                                x_labels = S.class_names if S.class_names and len(S.class_names) == nc_plot else [str(i+1) for i in range(nc_plot)]
                                colors = ['#4CAF50' if i+1 == pred_class else '#90CAF9' for i in range(nc_plot)]
                                ax.bar(range(1, nc_plot+1), conf_scores*100, color=colors)
                                ax.set_xticks(range(1, nc_plot+1))
                                ax.set_xticklabels(x_labels, rotation=30, ha='right', fontsize=8)
                                ax.set_xlabel("类别"); ax.set_ylabel("置信度 (%)")
                                ax.set_title(f"预测: {label}")
                                for i, v in enumerate(conf_scores):
                                    ax.text(i+1, v*100+2, f"{v*100:.1f}%", ha='center', fontsize=9)
                                ax.grid(axis='y', alpha=0.3)
                                st.pyplot(fig); plt.close(fig)

                            vote_df = pd.Series(raw_preds).value_counts().sort_index()
                            st.write("各段投票分布:")
                            st.bar_chart(vote_df)

                            # ── 📡 频率验证 ──
                            st.divider()
                            st.markdown("#### 📡 频率验证 - 模型预测 × 包络谱分析")
                            _FAULT_FREQ_MAP = {
                                '外圈': ('BPFO', '外圈故障'), '内圈': ('BPFI', '内圈故障'),
                                '滚动体': ('BSF', '滚动体故障'),
                            }
                            pred_freq_key = None; pred_fault_cn = None
                            for kw, (fk, cn) in _FAULT_FREQ_MAP.items():
                                if kw in label:
                                    pred_freq_key = fk; pred_fault_cn = cn; break

                            if pred_freq_key and pred_freq_key in ('BPFO', 'BPFI', 'BSF'):
                                _n, _d, _D = 9, 0.3126, 1.537; _theta = 0; _r = _d / _D; fs = 48000
                                N = len(sig)
                                fft_full = np.fft.rfft(sig)
                                freqs_full = np.fft.rfftfreq(N, 1.0 / fs)
                                mag_full = np.abs(fft_full)
                                mask_range = (freqs_full >= 10) & (freqs_full <= 60)
                                detected_hz = freqs_full[np.argmax(mag_full * mask_range)] if mask_range.any() else 1797 / 60.0
                                rpm = detected_hz * 60

                                _theo = {
                                    'BPFO': (_n / 2) * (1 - _r * np.cos(_theta)) * detected_hz,
                                    'BPFI': (_n / 2) * (1 + _r * np.cos(_theta)) * detected_hz,
                                    'BSF':  (_D / (2 * _d)) * (1 - (_r * np.cos(_theta))**2) * detected_hz,
                                }

                                analytic = _hilbert(sig)
                                envelope = np.abs(analytic) - np.abs(analytic).mean()
                                fft_env = np.fft.rfft(envelope)
                                freqs_env = np.fft.rfftfreq(N, 1.0 / fs)
                                mag_env = 2.0 / N * np.abs(fft_env); mag_env[0] /= 2
                                max_freq = 2000; mask_plot = freqs_env <= max_freq

                                pred_f0 = _theo[pred_freq_key]
                                verify_results = []
                                for k in range(1, 4):
                                    f_mark = pred_f0 * k
                                    if f_mark > max_freq: break
                                    idx = np.argmin(np.abs(freqs_env - f_mark))
                                    local_mag = mag_env[idx]
                                    lo = max(0, idx - 10); hi = min(len(mag_env), idx + 10)
                                    bg = np.mean(mag_env[max(0, idx-5):idx+5])
                                    ratio = local_mag / (bg + 1e-10)
                                    status = '✅ 检测到' if ratio > 2.0 else '⚠️ 不明显'
                                    verify_results.append({
                                        '倍频': f'×{k}', '理论频率': f'{f_mark:.1f} Hz',
                                        '包络谱幅值': f'{local_mag:.6f}', '信噪比': f'{ratio:.1f}x',
                                        '验证': status
                                    })

                                col_v, col_p = st.columns([1, 2])
                                with col_v:
                                    st.markdown(f"**预测故障**：{pred_fault_cn}")
                                    st.markdown(f"**理论基频 {pred_freq_key}**：{pred_f0:.1f} Hz")
                                    st.markdown(f"**检测转速**：{rpm:.0f} RPM ({detected_hz:.1f} Hz)")
                                    st.markdown("---")
                                    st.markdown("**倍频验证：**")
                                    for vr in verify_results:
                                        st.write(f"{vr['倍频']} {vr['理论频率']} → {vr['验证']}")
                                    st.caption("信噪比 > 2x 视为检测到特征频率")

                                with col_p:
                                    fig, ax = plt.subplots(figsize=(10, 3.5))
                                    ax.plot(freqs_env[mask_plot], mag_env[mask_plot], color='#FF5722', linewidth=0.7, label='包络谱')
                                    colors_freq = {'BPFO': '#E91E63', 'BPFI': '#FF9800', 'BSF': '#4CAF50'}
                                    c = colors_freq.get(pred_freq_key, 'gray')
                                    for k in range(1, 4):
                                        f_mark = pred_f0 * k
                                        if f_mark <= max_freq:
                                            ax.axvline(f_mark, color=c, linestyle='--', linewidth=1.5, alpha=0.8)
                                            ax.text(f_mark, ax.get_ylim()[1] * 0.92, f'{pred_freq_key}×{k}',
                                                    fontsize=7, color=c, ha='center', rotation=90)
                                    for fk, fv in _theo.items():
                                        if fk != pred_freq_key and fv <= max_freq:
                                            ax.axvline(fv, color='gray', linestyle=':', linewidth=0.8, alpha=0.4)
                                    ax.set_xlabel('频率 (Hz)'); ax.set_ylabel('幅值')
                                    ax.set_title(f'包络谱验证 - {pred_fault_cn}')
                                    ax.legend(fontsize=8); ax.grid(True, alpha=0.3)
                                    plt.tight_layout(); st.pyplot(fig); plt.close(fig)
                            else:
                                st.info("🔎 预测为正常状态，无需进行故障频率验证。")

                        except Exception as e:
                            st.error(f"预测失败: {e}")
                else:
                    st.error("文件中未找到 DE 信号")
        else:
            st.warning("⬅️ 请先训练一个模型，或从文件导入已保存的模型")


    # ─── Tab 11: 模型对比 ──────────────────────────────────────
    with tabs[10]:
        st.markdown("""
        > 🎓 **学习目标：** 学会用多维度指标综合评价模型，建立"没有最好，只有最合适"的模型选择观。
        >
        > 🔍 **思考题：** 准确率最高的模型一定是最好的吗？训练时间在实际应用中重要吗？F1 分数和准确率有什么区别？
        """)
        recs = S.compare_records
        if recs:
            col_btn1, col_btn2, col_btn3, _ = st.columns([1, 1, 1, 3])
            with col_btn1:
                if st.button("🗑️ 清除记录"):
                    S.compare_records = []; st.rerun()
            with col_btn2:
                csv_buf = io.StringIO()
                pd.DataFrame(recs)[['name','acc','f1','elapsed','params','time']].to_csv(csv_buf, index=False)
                st.download_button("📥 导出CSV", csv_buf.getvalue(), "model_comparison.csv", "text/csv")
            with col_btn3:
                export_data = [{k: v for k, v in r.items() if k not in ('y_true', 'y_pred')} for r in recs]
                st.download_button("💾 导出记录", json.dumps(export_data, ensure_ascii=False),
                                   "comparison_records.json", "application/json")

            df_cmp = pd.DataFrame([{
                '#': i+1, '模型': r['name'], '准确率%': f"{r['acc']*100:.2f}",
                'F1': f"{r['f1']:.4f}", '耗时(s)': f"{r['elapsed']:.1f}",
                '参数': r['params'][:40], '时间': r['time']
            } for i, r in enumerate(recs)])
            st.dataframe(df_cmp, width='stretch', hide_index=True)

            names = [f"{i+1}.{r['name']}" for i, r in enumerate(recs)]
            accs = [r['acc']*100 for r in recs]
            f1s = [r['f1'] for r in recs]
            times = [r['elapsed'] for r in recs]

            fig, axes = plt.subplots(1, 3, figsize=(15, 4))
            for ax, vals, title, ylabel in [
                (axes[0], accs, '准确率对比', '准确率 (%)'),
                (axes[1], f1s, 'F1 对比', '宏平均 F1'),
                (axes[2], times, '耗时对比', '时间 (秒)')]:
                bars = ax.bar(names, vals, color=COLORS_10[:len(vals)])
                ax.set_title(title); ax.set_ylabel(ylabel)
                ax.set_xticklabels(names, rotation=30, ha='right', fontsize=8)
                ax.grid(axis='y', alpha=0.3)
                for b, v in zip(bars, vals):
                    ax.text(b.get_x()+b.get_width()/2, v + max(vals)*0.02,
                            f"{v:.1f}" if title != 'F1 对比' else f"{v:.3f}",
                            ha='center', fontsize=8, fontweight='bold')
            plt.tight_layout(); st.pyplot(fig); plt.close(fig)

            if len(recs) >= 2:
                st.markdown("#### 🕸️ 多维综合对比（雷达图）")
                accs_arr = np.array(accs); f1s_arr = np.array(f1s)
                inv_times = 1 / (np.array(times) + 1e-10)
                metrics = {
                    '准确率': accs_arr / (accs_arr.max() + 1e-10),
                    'F1分数': f1s_arr / (f1s_arr.max() + 1e-10),
                    '速度': inv_times / (inv_times.max() + 1e-10),
                }
                metric_names = list(metrics.keys()); n_metrics = len(metric_names)
                fig, ax = plt.subplots(figsize=(7, 7), subplot_kw=dict(polar=True))
                angles = np.linspace(0, 2 * np.pi, n_metrics, endpoint=False).tolist() + [0]
                for i, (name, color) in enumerate(zip(names, COLORS_10[:len(recs)])):
                    values = [metrics[m][i] for m in metric_names] + [metrics[metric_names[0]][i]]
                    ax.plot(angles, values, 'o-', linewidth=1.5, label=name, color=color, markersize=5)
                    ax.fill(angles, values, alpha=0.06, color=color)
                ax.set_xticks(angles[:-1]); ax.set_xticklabels(metric_names, fontsize=11)
                ax.set_ylim(0, 1.1); ax.set_title("模型综合对比", pad=20, fontsize=13)
                ax.legend(loc='upper right', bbox_to_anchor=(1.35, 1.1), fontsize=8)
                plt.tight_layout(); st.pyplot(fig); plt.close(fig)

                # 交叉验证对比
                if S.cv_results:
                    cv = S.cv_results
                    st.markdown(f"#### 🔄 交叉验证 ({cv['folds']} 折)")
                    col_cv1, col_cv2 = st.columns(2)
                    col_cv1.metric("CV 准确率", f"{np.mean(cv['accs'])*100:.2f}% ± {np.std(cv['accs'])*100:.2f}%")
                    col_cv2.metric("CV F1", f"{np.mean(cv['f1s']):.4f} ± {np.std(cv['f1s']):.4f}")
        else:
            st.warning("⬅️ 暂无训练记录，训练模型后自动记录到这里")

        import_file = st.file_uploader("📂 导入历史记录 (.json)", type=['json'], key='import_cmp')
        if import_file:
            try:
                imported = json.loads(import_file.getvalue().decode('utf-8'))
                for r in imported:
                    r.setdefault('y_true', None); r.setdefault('y_pred', None)
                S.compare_records.extend(imported)
                st.success(f"✅ 已导入 {len(imported)} 条记录"); st.rerun()
            except Exception as e:
                st.error(f"导入失败: {e}")


    # ─── Tab 12: 故障频率分析 ───────────────────────────────────
    with tabs[11]:
        st.markdown("""
        > 🎓 **学习目标：** 掌握轴承故障特征频率的计算方法，理解"模型预测 + 物理验证"的双重确认思路。
        >
        > 🔍 **思考题：** BPFO、BPFI、BSF 分别对应什么物理现象？包络谱分析为什么能提取故障特征频率？理论计算值和实测值为什么会有偏差？
        """)

        freq_sig = None; freq_sig_name = None
        col_up, col_or = st.columns([2, 1])
        with col_up:
            freq_upload = st.file_uploader("📤 上传未知信号 (.mat)", type=['mat'], key='freq_upload')
        with col_or:
            if S.data_dict:
                st.caption("或从已上传数据中选择 ↓")

        if freq_upload:
            tmp_freq = _safe_temp_dir('freq_')
            fpath = os.path.join(tmp_freq, freq_upload.name)
            with open(fpath, 'wb') as f: f.write(freq_upload.getbuffer())
            freq_sig = read_mat_data(fpath); freq_sig_name = freq_upload.name
            if freq_sig is not None:
                st.success(f"✅ 已加载: {freq_upload.name} ({len(freq_sig):,} 点)")
            else:
                st.error("文件中未找到 DE 信号"); freq_sig = None
        elif S.data_dict:
            freq_file = st.selectbox("从已上传数据中选择", list(S.data_dict.keys()),
                                      key='freq_file', format_func=lambda k: _parse_cwru_label(k))
            freq_sig = S.data_dict[freq_file]; freq_sig_name = freq_file

        if freq_sig is None:
            st.warning("⬅️ 请先上传 .mat 数据文件")
        else:
            st.markdown("#### ⚙️ 轴承参数 & 转速")
            col_bear, col_speed = st.columns([2, 1])
            with col_bear:
                preset = st.selectbox("预设轴承型号", ['自定义', '6205 (CWRU 默认)', '6203', '6206'])
                if preset == '6205 (CWRU 默认)':
                    default_n, default_d, default_D, default_theta = 9, 0.3126, 1.537, 0
                elif preset == '6203':
                    default_n, default_d, default_D, default_theta = 8, 0.2656, 1.319, 0
                elif preset == '6206':
                    default_n, default_d, default_D, default_theta = 9, 0.3750, 1.811, 0
                else:
                    default_n, default_d, default_D, default_theta = 9, 0.3126, 1.537, 0
                bc1, bc2, bc3, bc4 = st.columns(4)
                n_balls = bc1.number_input("滚珠数 n", 3, 30, default_n)
                d = bc2.number_input("滚珠直径 d (in)", 0.01, 5.0, default_d, format="%.4f")
                D = bc3.number_input("节圆直径 D (in)", 0.01, 10.0, default_D, format="%.4f")
                theta_deg = bc4.number_input("接触角 θ (°)", 0.0, 90.0, float(default_theta), format="%.1f")

            with col_speed:
                fs = st.number_input("采样率 (Hz)", 1000, 200000, 48000, step=1000)
                speed_mode = st.radio("转速输入", ['手动输入', '自动检测 (FFT)'], horizontal=True)
                if speed_mode == '手动输入':
                    rpm = st.number_input("转速 (RPM)", 100, 30000, 1797, step=1)
                else:
                    rpm = None

            st.divider()
            theta = np.radians(theta_deg); r = d / D
            shaft_hz = (rpm if rpm else 1797) / 60.0
            BPFO = (n_balls / 2.0) * (1 - r * np.cos(theta)) * shaft_hz
            BPFI = (n_balls / 2.0) * (1 + r * np.cos(theta)) * shaft_hz
            BSF  = (D / (2.0 * d)) * (1 - (r * np.cos(theta))**2) * shaft_hz

            st.markdown("#### 📐 理论故障特征频率")
            col1, col2, col3 = st.columns(3)
            col1.metric("BPFO (外圈)", f"{BPFO:.2f} Hz")
            col2.metric("BPFI (内圈)", f"{BPFI:.2f} Hz")
            col3.metric("BSF (滚动体)", f"{BSF:.2f} Hz")
            st.caption(f"轴频 = {shaft_hz:.2f} Hz  |  转速 = {rpm if rpm else 1797} RPM  |  n={n_balls}, d={d:.4f}\", D={D:.4f}\", θ={theta_deg}°")

            st.divider()
            st.markdown("#### 🔬 包络谱分析")
            col_set, _ = st.columns([1, 3])
            with col_set:
                max_freq = st.slider("显示频率上限 (Hz)", 100, 5000, 2000, step=100, key='env_max')
                hilbert_on = st.checkbox("Hilbert 包络", value=True, key='env_hilbert')

            if st.button("📊 分析频率", type="primary", key='freq_analyze_btn'):
                sig = freq_sig; N = len(sig)
                if speed_mode == '自动检测 (FFT)':
                    fft_full = np.fft.rfft(sig)
                    freqs_full = np.fft.rfftfreq(N, 1.0 / fs)
                    mag_full = np.abs(fft_full)
                    mask_range = (freqs_full >= 10) & (freqs_full <= 60)
                    if mask_range.any():
                        masked_mag = mag_full.copy(); masked_mag[~mask_range] = 0
                        detected_shaft_hz = freqs_full[np.argmax(masked_mag)]
                        rpm = detected_shaft_hz * 60
                        shaft_hz = detected_shaft_hz
                        BPFO = (n_balls / 2.0) * (1 - r * np.cos(theta)) * shaft_hz
                        BPFI = (n_balls / 2.0) * (1 + r * np.cos(theta)) * shaft_hz
                        BSF  = (D / (2.0 * d)) * (1 - (r * np.cos(theta))**2) * shaft_hz
                        st.info(f"🔍 自动检测轴频: {detected_shaft_hz:.2f} Hz ({rpm:.0f} RPM)")

                if hilbert_on:
                    analytic = _hilbert(sig)
                    envelope = np.abs(analytic) - np.abs(analytic).mean()
                else:
                    envelope = sig - sig.mean()

                fft_vals = np.fft.rfft(envelope)
                freqs = np.fft.rfftfreq(N, 1.0 / fs)
                mag = 2.0 / N * np.abs(fft_vals); mag[0] /= 2
                freq_mask = freqs <= max_freq
                freqs_plot = freqs[freq_mask]; mag_plot = mag[freq_mask]

                min_height = mag_plot.max() * 0.05
                min_distance = max(3, int(len(freqs_plot) / 200))
                peak_indices, peak_props = _find_peaks(mag_plot, height=min_height, distance=min_distance)
                peak_freqs = freqs_plot[peak_indices]; peak_mags = peak_props['peak_heights']
                top_k = min(20, len(peak_freqs))
                top_idx = np.argsort(peak_mags)[::-1][:top_k]
                top_peak_freqs = peak_freqs[top_idx]; top_peak_mags = peak_mags[top_idx]

                theo_freqs = {'BPFO (外圈)': BPFO, 'BPFI (内圈)': BPFI, 'BSF (滚动体)': BSF}
                theo_multi = {}
                for name, f0 in theo_freqs.items():
                    for k in range(1, 5):
                        theo_multi[f"{name} ×{k}"] = f0 * k

                tolerance_hz = max(5.0, shaft_hz * 0.5)
                matches = []
                for tname, tfreq in theo_multi.items():
                    if tfreq > max_freq: continue
                    dists = np.abs(top_peak_freqs - tfreq)
                    if len(dists) > 0:
                        best_idx = np.argmin(dists)
                        if dists[best_idx] <= tolerance_hz:
                            matches.append({'理论频率名': tname, '理论值 (Hz)': f"{tfreq:.2f}",
                                '实测峰值 (Hz)': f"{top_peak_freqs[best_idx]:.2f}",
                                '误差 (Hz)': f"{dists[best_idx]:.2f}",
                                '幅值': f"{top_peak_mags[best_idx]:.6f}", '匹配': '✅'})
                        else:
                            matches.append({'理论频率名': tname, '理论值 (Hz)': f"{tfreq:.2f}",
                                '实测峰值 (Hz)': '-', '误差 (Hz)': '-', '幅值': '-', '匹配': '❌'})

                col_plot, col_table = st.columns([3, 2])
                with col_plot:
                    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8))
                    fft_raw = np.fft.rfft(sig)
                    freqs_raw = np.fft.rfftfreq(N, 1.0 / fs)
                    mag_raw = 2.0 / N * np.abs(fft_raw); mag_raw[0] /= 2
                    raw_mask = freqs_raw <= max_freq
                    ax1.plot(freqs_raw[raw_mask], mag_raw[raw_mask], color='#2196F3', linewidth=0.7)
                    ax1.set_title(f"原始频谱 - {freq_sig_name}", fontsize=13)
                    ax1.set_ylabel("幅值"); ax1.grid(True, alpha=0.3)
                    colors_theo = {'BPFO': '#E91E63', 'BPFI': '#FF9800', 'BSF': '#4CAF50'}
                    for tname, tfreq in theo_freqs.items():
                        short = tname.split('(')[0].strip(); c = colors_theo.get(short, 'gray')
                        for k in range(1, 4):
                            f_mark = tfreq * k
                            if f_mark <= max_freq:
                                ax1.axvline(f_mark, color=c, linestyle='--', alpha=0.6, linewidth=1)
                                if k == 1: ax1.annotate(short, (f_mark, ax1.get_ylim()[1]*0.9), fontsize=7, color=c, ha='center', rotation=90)

                    ax2.plot(freqs_plot, mag_plot, color='#FF5722', linewidth=0.8)
                    ax2.set_title("包络谱" + (" (Hilbert)" if hilbert_on else ""), fontsize=13)
                    ax2.set_xlabel("频率 (Hz)"); ax2.set_ylabel("幅值"); ax2.grid(True, alpha=0.3)
                    for tname, tfreq in theo_freqs.items():
                        short = tname.split('(')[0].strip(); c = colors_theo.get(short, 'gray')
                        for k in range(1, 4):
                            f_mark = tfreq * k
                            if f_mark <= max_freq:
                                ax2.axvline(f_mark, color=c, linestyle='--', alpha=0.6, linewidth=1)
                                if k == 1: ax2.annotate(short, (f_mark, ax2.get_ylim()[1]*0.9), fontsize=7, color=c, ha='center', rotation=90)
                    plot_peaks = top_peak_freqs[top_peak_freqs <= max_freq]
                    plot_mags = top_peak_mags[top_peak_freqs <= max_freq]
                    ax2.scatter(plot_peaks, plot_mags, color='red', s=20, zorder=5)
                    for pf, pm in zip(plot_peaks[:10], plot_mags):
                        ax2.annotate(f"{pf:.1f}", (pf, pm), fontsize=6, ha='center', va='bottom', color='red')
                    plt.tight_layout(); st.pyplot(fig); plt.close(fig)

                with col_table:
                    st.markdown("**🔍 理论 vs 实测对比**")
                    if matches:
                        st.dataframe(pd.DataFrame(matches), width='stretch', hide_index=True)
                    else:
                        st.warning("未检测到显著峰值")
                    with st.expander("📋 所有检测到的峰值 (Top 20)"):
                        if len(top_peak_freqs) > 0:
                            st.dataframe(pd.DataFrame({
                                '序号': range(1, len(top_peak_freqs) + 1),
                                '频率 (Hz)': top_peak_freqs.round(2),
                                '幅值': top_peak_mags.round(6),
                            }), width='stretch', hide_index=True)

                st.markdown("---"); st.markdown("#### 🩺 故障诊断建议")
                fault_scores = {}
                for fname, prefix in [('外圈故障', 'BPFO'), ('内圈故障', 'BPFI'), ('滚动体故障', 'BSF')]:
                    fault_scores[fname] = sum(1 for m in matches if prefix in m['理论频率名'] and m['匹配'] == '✅')

                if any(v > 0 for v in fault_scores.values()):
                    best_fault = max(fault_scores, key=fault_scores.get)
                    best_score = fault_scores[best_fault]
                    cols = st.columns(3)
                    for i, (fname, score) in enumerate(fault_scores.items()):
                        bar = '█' * score + '░' * (4 - score)
                        cols[i].metric(fname, f"{score}/4 匹配")
                    if best_score >= 2:
                        st.success(f"🔎 **最可能的故障类型: {best_fault}**（{best_score} 个基频/倍频匹配）")
                    else:
                        st.warning("🔎 匹配度较低，可能是多种故障复合或信号噪声较大")
                else:
                    st.info("🔎 未找到与理论频率匹配的峰值，请检查轴承参数和转速设置")


    # ─── Tab 13: 批量预测 ──────────────────────────────────────
    with tabs[12]:
        st.markdown("""
        > 🎓 **学习目标：** 体验工业级批量检测流程，理解 AI 如何从"实验室"走向"产线"。
        >
        > 🔍 **思考题：** 批量预测中有没有出现不确定的样本？置信度低的样本应该怎么处理？在实际工厂中，你会设置什么样的报警阈值？
        """)
        if S.trained:
            st.markdown("#### 📦 批量预测")
            batch_files = st.file_uploader("上传多个 .mat 文件", type=['mat'], accept_multiple_files=True, key='batch_pred')

            if batch_files and st.button("🚀 开始批量预测", type="primary"):
                results = []
                model, key = S.model, S.model_key
                mu, sigma = S.scaler_mean, S.scaler_std
                is_dl = key in DL_MODELS
                sl = S.signal_len
                trained_with_period = S.get('use_period', False)
                trained_with_order = S.get('use_order', False)

                progress = st.progress(0, "批量预测中...")
                for idx, bf in enumerate(batch_files):
                    progress.progress((idx + 1) / len(batch_files), f"预测 {bf.name} ({idx+1}/{len(batch_files)})")
                    try:
                        tmp_b = _safe_temp_dir('batch_')
                        bpath = os.path.join(tmp_b, bf.name)
                        with open(bpath, 'wb') as f:
                            f.write(bf.getbuffer())
                        sig = read_mat_data(bpath)
                        if sig is None:
                            results.append({'文件': bf.name, '预测结果': '无法读取', '置信度': '-'})
                            continue

                        # 阶次分析：先转到角度域
                        if trained_with_order:
                            _opr = S.get('orders_per_rev', 1024)
                            pred_rpm = _parse_rpm_from_filename(bf.name)
                            angle_sig = time_to_angle_domain(sig, 48000, pred_rpm, _opr)
                            sig = angle_sig

                        n_seg = len(sig) // sl
                        if n_seg < 1:
                            results.append({'文件': bf.name, '预测结果': '信号太短', '置信度': '-'})
                            continue

                        segments = np.array([sig[i*sl:(i+1)*sl] for i in range(n_seg)])

                        if S.get('fts_n_steps') is not None and is_dl:
                            # ── 特征时间序列批量预测 ──
                            n_steps = S.fts_n_steps
                            seg_len_fts = len(sig) // n_steps
                            if seg_len_fts < 16:
                                results.append({'文件': bf.name, '预测结果': '信号太短', '置信度': '-'})
                                continue
                            feat_seq = np.zeros((1, n_steps, 16))
                            for j in range(n_steps):
                                seg = sig[j * seg_len_fts:(j + 1) * seg_len_fts]
                                feat_seq[0, j] = extract_features(seg)
                            feat_seq = (feat_seq - S.fts_feat_min) / S.fts_feat_range
                            feat_seq = np.nan_to_num(feat_seq, nan=0.0)
                            preds = np.argmax(model.predict(feat_seq, verbose=0), axis=1) + 1
                            scores = model.predict(feat_seq, verbose=0)
                        elif trained_with_period:
                            feats = _sanitize_features(extract_features_batch(segments))
                            if mu is not None and len(mu) == feats.shape[1]:
                                feats = (feats - mu) / (sigma + 1e-10)
                            if is_dl:
                                preds = _predict_classes(model, feats, True)
                                scores = _predict_proba(model, feats, True)
                            else:
                                preds = _predict_classes(model, feats, False)
                                scores = _predict_proba(model, feats, False)
                        elif is_dl:
                            if mu is not None and len(mu) == sl:
                                segments = (segments - mu) / (sigma + 1e-10)
                            else:
                                results.append({'文件': bf.name, '预测结果': 'Scaler不匹配', '置信度': '-'})
                                continue
                            preds = _predict_classes(model, segments, True)
                            scores = _predict_proba(model, segments, True)
                        else:
                            feats = _sanitize_features(extract_features_batch(segments))
                            if mu is not None and len(mu) == feats.shape[1]:
                                feats = (feats - mu) / (sigma + 1e-10)
                            preds = _predict_classes(model, feats, False)
                            scores = _predict_proba(model, feats, False)

                        pred_class = int(pd.Series(preds).mode()[0])
                        conf = scores.mean(axis=0).max() if scores is not None else 1.0
                        label = S.class_names[pred_class - 1] if S.class_names and pred_class <= len(S.class_names) else f"类别 {pred_class}"
                        results.append({'文件': bf.name, '预测结果': label, '置信度': f"{conf*100:.1f}%",
                                        '段数': n_seg, '信号长度': len(sig)})
                    except Exception as e:
                        results.append({'文件': bf.name, '预测结果': f'错误: {e}', '置信度': '-'})

                progress.progress(1.0, "✅ 批量预测完成!")

                if results:
                    df_results = pd.DataFrame(results)
                    st.dataframe(df_results, width='stretch', hide_index=True)

                    # 统计
                    st.markdown("#### 📊 预测统计")
                    pred_counts = df_results['预测结果'].value_counts()
                    fig, ax = plt.subplots(figsize=(8, 4))
                    ax.bar(pred_counts.index, pred_counts.values, color=COLORS_10[:len(pred_counts)])
                    ax.set_ylabel("文件数"); ax.set_title("批量预测结果分布")
                    ax.set_xticklabels(pred_counts.index, rotation=30, ha='right')
                    ax.grid(axis='y', alpha=0.3)
                    plt.tight_layout(); st.pyplot(fig); plt.close(fig)

                    # 导出
                    csv_out = df_results.to_csv(index=False).encode('utf-8-sig')
                    st.download_button("📥 导出预测结果 (CSV)", csv_out, "batch_predictions.csv", "text/csv")
        else:
            st.warning("⬅️ 请先训练一个模型，或从文件导入已保存的模型")


    # ════════════════════════════════════════════════════════════
    #  底部 - 保存模型 & 导出报告
    # ════════════════════════════════════════════════════════════
    if S.trained:
        st.divider()
        col_save, col_report, col_zip = st.columns(3)

        with col_save:
            if S.model_key in DL_MODELS:
                with tempfile.NamedTemporaryFile(suffix='.keras', delete=False) as tf:
                    tmp_path = tf.name
                S.model.save(tmp_path)
                with open(tmp_path, 'rb') as f:
                    model_bytes = f.read()
                os.unlink(tmp_path)
                mime, ext = 'application/octet-stream', 'keras'
            else:
                model_bytes = pickle.dumps(S.model)
                mime, ext = 'application/octet-stream', 'pkl'

            config = dict(model_name=S.model_key, accuracy=float(S.test_acc),
                          num_classes=S.num_classes, class_names=S.class_names,
                          signal_length=S.signal_len,
                          scaler_mean=S.scaler_mean.tolist() if S.scaler_mean is not None else None,
                          scaler_std=S.scaler_std.tolist() if S.scaler_std is not None else None,
                          use_period=S.get('use_period', False),
                          use_order=S.get('use_order', False),
                          orders_per_rev=S.get('orders_per_rev', 1024),
                          fts_n_steps=S.get('fts_n_steps'),
                          fts_feat_min=S.fts_feat_min.tolist() if S.get('fts_feat_min') is not None else None,
                          fts_feat_range=S.fts_feat_range.tolist() if S.get('fts_feat_range') is not None else None)
            config_json = json.dumps(config, ensure_ascii=False, indent=2)

            st.download_button("💾 保存模型", model_bytes, f"{S.model_key}.{ext}", mime)
            st.download_button("📄 保存配置", config_json, f"{S.model_key}_config.json", "application/json")

        with col_report:
            if S.y_true is not None:
                lines = [
                    "=" * 50, "  轴承故障诊断实验报告", "=" * 50,
                    f"  模型: {MODEL_INFO.get(S.model_key, (S.model_key, ''))[0]}",
                    f"  准确率: {S.test_acc*100:.2f}%",
                    f"  耗时: {S.elapsed:.2f} 秒",
                    f"  测试样本: {len(S.y_true)}",
                    f"  类别数: {S.num_classes}",
                    "-" * 50, classification_report(S.y_true, S.y_pred),
                ]
            else:
                lines = [
                    "=" * 50, "  轴承故障诊断实验报告", "=" * 50,
                    f"  模型: {MODEL_INFO.get(S.model_key, (S.model_key, ''))[0]}",
                    f"  准确率: {S.test_acc*100:.2f}%",
                    f"  类别数: {S.num_classes}", "-" * 50,
                    "  （从文件导入，无测试集评估数据）",
                ]
            report_txt = "\n".join(lines)
            st.download_button("📋 导出报告", report_txt, "diagnosis_report.txt", "text/plain")

        with col_zip:
            zip_buf = io.BytesIO()
            with zipfile.ZipFile(zip_buf, 'w', zipfile.ZIP_DEFLATED) as zf:
                zf.writestr("model_config.json", config_json)
                zf.writestr("report.txt", report_txt)
            st.download_button("📦 导出全部", zip_buf.getvalue(), "bearing_diagnosis_package.zip", "application/zip")


    # ─── Tab 14: AI 助手 ──────────────────────────────────────
    with tabs[13]:
        st.markdown("""
        > 🎓 **学习目标：** 借助 AI 助手深入理解实验结果，学会提出好的技术问题。
        >
        > 🔍 **思考题：** 尝试问 AI "我的模型过拟合了怎么办"，看它的建议和你自己分析的结果是否一致？AI 的分析有没有遗漏什么？
        """)

        # 初始化聊天历史
        if 'chat_history' not in S:
            S.chat_history = []

        # ── 快捷提问按钮 ──
        st.markdown("#### ⚡ 快捷提问")
        col_q1, col_q2, col_q3, col_q4 = st.columns(4)
        quick_questions = []
        with col_q1:
            if st.button("📖 什么是过拟合？", use_container_width=True):
                quick_questions.append("请用通俗的语言解释什么是过拟合，以及如何判断和避免过拟合。")
        with col_q2:
            if S.trained and st.button("🔍 分析当前结果", use_container_width=True):
                quick_questions.append("请根据当前模型的训练结果，分析模型表现如何，有哪些可以改进的地方。")
        with col_q3:
            if S.trained and S.get('compare_records') and len(S.compare_records) >= 2 and st.button("📊 对比模型优劣", use_container_width=True):
                quick_questions.append("请对比我训练过的所有模型，分析它们各自的优缺点和适用场景。")
        with col_q4:
            if st.button("📝 生成实验报告", use_container_width=True):
                quick_questions.append("请根据当前平台状态，帮我生成一份实验报告的核心内容，包括实验目的、方法、结果分析和结论。")

        # 更多快捷问题
        col_q5, col_q6, col_q7, col_q8 = st.columns(4)
        with col_q5:
            if st.button("🧠 解释当前模型", use_container_width=True) and S.trained:
                quick_questions.append(f"请详细解释 {S.model_key} 模型的工作原理，适合什么样的任务。")
        with col_q6:
            if st.button("💡 如何提升准确率", use_container_width=True) and S.trained:
                quick_questions.append("根据当前训练结果，我应该如何调整超参数或选择其他模型来提升准确率？")
        with col_q7:
            if st.button("🔧 特征工程建议", use_container_width=True):
                quick_questions.append("对于轴承振动信号，有哪些常用的特征工程方法？我当前使用的16维特征合理吗？")
        with col_q8:
            if st.button("🎓 学习路径推荐", use_container_width=True):
                quick_questions.append("我想深入学习轴承故障诊断，推荐一条从入门到精通的学习路径。")

        # 处理快捷提问
        for q in quick_questions:
            S.chat_history.append({"role": "user", "content": q})

            if S.llm_key:
                context = _build_context_prompt()
                messages = [{"role": "system", "content": context}]
                for msg in S.chat_history:
                    messages.append({"role": msg["role"], "content": msg["content"]})

                with st.spinner("🤔 AI 正在思考..."):
                    reply = _call_llm(S.llm_key, messages)
                S.chat_history.append({"role": "assistant", "content": reply})
            else:
                # 离线模式：预置回答
                offline_replies = {
                    "过拟合": "过拟合是指模型在训练集上表现很好，但在测试集上表现较差。判断方法：观察训练曲线，如果训练准确率远高于验证准确率，且验证损失开始上升，说明过拟合。避免方法：1) 使用早停(Early Stopping) 2) 增加数据量或数据增强 3) 使用正则化(Dropout/L2) 4) 降低模型复杂度。",
                    "实验报告": "实验报告框架：\n1. 实验目的：对比不同机器学习算法在轴承故障诊断中的表现\n2. 数据集：CWRU 轴承数据集\n3. 特征提取：16维时域+频域+统计特征\n4. 模型选择：（填入你训练的模型）\n5. 实验结果：准确率=XX%, F1=XX\n6. 结论与讨论：（分析哪种模型最适合）",
                    "学习路径": "轴承故障诊断学习路径：\n1. 基础：振动信号分析原理、FFT频谱分析\n2. 特征：时域/频域/时频域特征提取\n3. 传统ML：SVM、随机森林、决策树\n4. 深度学习：CNN、LSTM、ResNet\n5. 进阶：迁移学习、域适应、小样本学习\n6. 实践：CWRU数据集 → 真实工业数据",
                }
                reply = "⚠️ 未配置 API Key，使用离线模式。\n\n"
                matched = False
                for kw, ans in offline_replies.items():
                    if kw in q:
                        reply += ans
                        matched = True
                        break
                if not matched:
                    reply += "请在左侧控制面板配置千问 API Key 后，即可获得完整的 AI 对话能力。配置后，我可以：\n- 分析你的训练结果\n- 解释模型原理\n- 生成实验报告\n- 推荐优化策略"
                S.chat_history.append({"role": "assistant", "content": reply})

        st.divider()

        # ── 对话区域 ──
        st.markdown("#### 💬 智能对话")

        # 显示历史消息
        for msg in S.chat_history:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])

        # 用户输入
        user_input = st.chat_input("输入你的问题... 比如：为什么CNN比SVM准确率高？")
        if user_input:
            S.chat_history.append({"role": "user", "content": user_input})

            with st.chat_message("user"):
                st.markdown(user_input)

            with st.chat_message("assistant"):
                if S.llm_key:
                    context = _build_context_prompt()
                    messages = [{"role": "system", "content": context}]
                    # 限制最近10轮对话以控制 token
                    recent = S.chat_history[-20:]
                    for msg in recent:
                        messages.append({"role": msg["role"], "content": msg["content"]})

                    with st.spinner("🤔 AI 正在思考..."):
                        reply = _call_llm(S.llm_key, messages)
                    st.markdown(reply)
                    S.chat_history.append({"role": "assistant", "content": reply})
                else:
                    reply = "⚠️ 请在左侧「🤖 AI 助手」区域配置千问 API Key 后使用完整对话功能。\n\nAPI Key 获取方式：访问 [阿里云百炼](https://dashscope.console.aliyun.com) 注册并创建 Key，qwen-turbo 有免费额度。"
                    st.markdown(reply)
                    S.chat_history.append({"role": "assistant", "content": reply})

        # ── 清空对话 ──
        if S.chat_history:
            if st.button("🗑️ 清空对话历史"):
                S.chat_history = []
                st.rerun()

        # ── 系统提示词预览（可折叠） ──
        with st.expander("🔧 调试：查看发送给 AI 的上下文"):
            if S.llm_key:
                st.code(_build_context_prompt(), language="text")
            else:
                st.caption("配置 API Key 后可查看上下文")


# ════════════════════════════════════════════════════════════
#  性能退化评估 — 主区域
# ════════════════════════════════════════════════════════════
elif app_mode == '性能退化评估':
    st.title("📉 轴承性能退化评估与维护策略")

    # ── 学习路径引导 ──
    _DEG_PATHS = [
        ("第一步 · 数据感知", "📊 数据概览",
         "查看 XJTU-SY 退化数据全貌，理解振动信号随时间的演变规律"),
        ("第二步 · 特征融合", "🧬 特征级融合",
         "34维多域特征 → Spearman+mRMR筛选 → RF加权融合 → HI构建"),
        ("第三步 · 信号融合", "🔗 数据级融合",
         "水平+垂直方向加权融合，用 Teager 能量峰度增强冲击特征，构建 FSC-WD 健康指标"),
        ("第四步 · 健康指标", "📈 健康指标",
         "构建 FSC-WD 综合健康指标，量化轴承的\"健康程度\""),
        ("第五步 · 阶段划分", "🔀 阶段划分",
         "MHMMR 模型自动划分 2-4 个退化阶段，提取关键阈值"),
        ("第六步 · 维护决策", "🔧 维护策略",
         "Gamma 过程建模 + 三种策略对比，找到最优检测/维修方案"),
    ]

    with st.expander("🎓 学习路径（点击展开/收起）", expanded=True):
        for i, (step_name, tab_label, desc) in enumerate(_DEG_PATHS, 1):
            col_num, col_body = st.columns([1, 8])
            with col_num:
                st.markdown(f"**{i}**")
            with col_body:
                st.markdown(f"`{tab_label}` — {desc}")
        st.markdown("---")
        st.caption("💡 退化评估是故障诊断的进阶：从\"有没有故障\"到\"退化了多少\"再到\"什么时候该修\"再到\"还能撑多久\"。请按顺序逐步完成。")

    deg_tabs = st.tabs(['📊 数据概览', '🧬 特征级融合', '🔗 数据级融合', '📈 健康指标', '🔀 阶段划分', '🔧 维护策略'])

    # ─── 退化 Tab 1: 数据概览 ─────────────────────────────
    with deg_tabs[0]:
        st.info("💡 查看上传的 XJTU-SY 轴承退化数据整体情况，包括振动信号时域波形和基本统计量。")
        if S.deg_data:
            d = S.deg_data
            col1, col2, col3, col4 = st.columns(4)
            col1.metric("采样文件数", d['n_files'])
            col2.metric("融合信号单调性", f"{d['mon_fused']:.3f}")
            col3.metric("RMS 最大值", f"{np.max(d['rms_h']):.4f}")
            col4.metric("RMS 均值", f"{np.mean(d['rms_h']):.4f}")

            st.subheader("单文件振动信号时域波形")
            file_idx = st.slider("选择采样文件序号", 1, d['n_files'], 1, key='deg_overview_slider')
            idx = file_idx - 1
            fig, axes = plt.subplots(2, 1, figsize=(12, 5), sharex=True)
            t = np.arange(len(d['raw_h'][idx])) / 12000.0
            axes[0].plot(t, d['raw_h'][idx], linewidth=0.3, color='#2196F3')
            axes[0].set_ylabel('水平振动 (g)')
            axes[0].set_title(f'采样 #{file_idx} — 水平通道')
            axes[1].plot(t, d['raw_v'][idx], linewidth=0.3, color='#FF5722')
            axes[1].set_ylabel('竖直振动 (g)')
            axes[1].set_xlabel('时间 (s)')
            axes[1].set_title(f'采样 #{file_idx} — 竖直通道')
            plt.tight_layout()
            st.pyplot(fig)
            plt.close(fig)

            # ── 完整时域波形（全寿命拼接） ──
            st.subheader("完整时域波形（全寿命拼接）")
            concat_h = np.concatenate(d['raw_h'])
            concat_v = np.concatenate(d['raw_v'])
            N_total = len(concat_h)
            samples_per_file = [len(s) for s in d['raw_h']]

            col_t1, col_t2, col_t3 = st.columns(3)
            col_t1.metric("总采样点数", f"{N_total:,}")
            col_t2.metric("水平通道范围", f"[{concat_h.min():.3f}, {concat_h.max():.3f}] g")
            col_t3.metric("竖直通道范围", f"[{concat_v.min():.3f}, {concat_v.max():.3f}] g")

            # 全寿命波形
            fig_full, axes_full = plt.subplots(2, 1, figsize=(16, 7), sharex=True)

            axes_full[0].plot(concat_h, linewidth=0.15, color='#2196F3', alpha=0.8)
            axes_full[0].set_ylabel('水平振动 (g)')
            axes_full[0].set_title(f'全寿命水平通道波形  ({N_total:,} 点, {d["n_files"]} 个文件)', fontsize=12)
            axes_full[0].grid(True, alpha=0.2)

            axes_full[1].plot(concat_v, linewidth=0.15, color='#FF5722', alpha=0.8)
            axes_full[1].set_ylabel('竖直振动 (g)')
            axes_full[1].set_xlabel('采样点序号')
            axes_full[1].set_title(f'全寿命竖直通道波形', fontsize=12)
            axes_full[1].grid(True, alpha=0.2)

            # 标注文件分界线
            cum = 0
            for i, n in enumerate(samples_per_file):
                cum += n
                if i < len(samples_per_file) - 1:
                    for ax in axes_full:
                        ax.axvline(cum, color='gray', linewidth=0.4, alpha=0.4, linestyle='--')

            plt.suptitle('完整时域波形 — 全寿命拼接视图', fontsize=14, fontweight='bold', y=1.01)
            plt.tight_layout()
            st.pyplot(fig_full)
            plt.close(fig_full)

            # ── 局部放大视图 ──
            with st.expander("🔍 局部放大视图", expanded=False):
                col_z1, col_z2 = st.columns(2)
                zoom_start = col_z1.number_input("起始文件", 1, d['n_files'], 1, key='zoom_start')
                zoom_end = col_z2.number_input("结束文件", 1, d['n_files'],
                                                 min(d['n_files'], 5), key='zoom_end')
                if zoom_start > zoom_end:
                    zoom_start, zoom_end = zoom_end, zoom_start

                start_pt = sum(samples_per_file[:zoom_start - 1])
                end_pt = sum(samples_per_file[:zoom_end])

                fig_zoom, axes_zoom = plt.subplots(2, 1, figsize=(16, 6), sharex=True)
                t_zoom = np.arange(start_pt, end_pt)

                axes_zoom[0].plot(t_zoom, concat_h[start_pt:end_pt], linewidth=0.3, color='#2196F3')
                axes_zoom[0].set_ylabel('水平 (g)')
                axes_zoom[0].set_title(f'文件 #{zoom_start} ~ #{zoom_end} 局部波形')
                axes_zoom[0].grid(True, alpha=0.3)

                axes_zoom[1].plot(t_zoom, concat_v[start_pt:end_pt], linewidth=0.3, color='#FF5722')
                axes_zoom[1].set_ylabel('竖直 (g)')
                axes_zoom[1].set_xlabel('采样点序号')
                axes_zoom[1].grid(True, alpha=0.3)

                plt.tight_layout()
                st.pyplot(fig_zoom)
                plt.close(fig_zoom)

            st.subheader("RMS 全寿命退化趋势")
            fig2, ax2 = plt.subplots(figsize=(12, 4))
            ax2.plot(d['rms_h'], label='水平 RMS', color='#2196F3', linewidth=1.2)
            ax2.plot(d['rms_v'], label='竖直 RMS', color='#FF5722', linewidth=1.2)
            ax2.set_xlabel('采样序号')
            ax2.set_ylabel('RMS (g)')
            ax2.set_title('双通道 RMS 全寿命退化趋势')
            ax2.legend()
            ax2.grid(True, alpha=0.3)
            st.pyplot(fig2)
            plt.close(fig2)
        else:
            st.warning("⚠️ 请先在左侧上传 XJTU-SY 数据文件")

    # ─── 退化 Tab 3: 数据级融合 ───────────────────────────
    with deg_tabs[2]:
        st.info("💡 基于 RMS + 脉冲能量峰度（TEK）的加权融合策略，综合考虑信号的退化特性和冲击特征。")

        # ── 名词解释 ──
        with st.expander("📖 核心概念解释", expanded=False):
            st.markdown("""
### 📐 RMS（均方根值）
**Root Mean Square**，信号幅值的二次均值。

$$RMS = \\sqrt{\\frac{1}{N}\\sum_{i=1}^{N} x_i^2}$$

- **物理含义**：反映振动信号的平均能量大小
- **退化关联**：轴承磨损加剧 → 振动能量增大 → RMS 上升
- **优点**：对幅值变化敏感，是工程中最常用的退化指标

---

### ⚡ Teager 能量算子（TEO）
**Teager Energy Operator**，由 Kaiser 提出，能同时捕捉信号的幅值和频率变化。

$$T[n] = x[n]^2 - x[n-1] \\cdot x[n+1]$$

- **物理含义**：近似瞬时能量 = 振幅² × 频率²
- **独特优势**：对冲击类信号（故障脉冲）特别敏感
- **与 FFT 区别**：TEO 是时域算子，不需要变换到频域，时间分辨率极高

---

### 📊 脉冲能量峰度（TEK）
**Teager Energy Kurtosis**，Teager 能量序列的峰度（Kurtosis）。

$$TEK = \\frac{(N-1)\\sum T[n]^4}{\\left(\\sum T[n]^2\\right)^2}$$

- **峰度含义**：衡量分布的"尖锐程度"，正态分布峰度 = 3
- **退化信号**：出现冲击脉冲时，TEK 显著增大
- **与普通峰度区别**：TEK 先提取能量再算峰度，对频率变化也敏感

---

### 🔗 加权数据级融合
将水平 (H) 和竖直 (V) 两个方向的振动信号加权合并为一条融合信号。

$$fused = \\omega_H \\cdot H + \\omega_V \\cdot V$$

**权重计算流程**：
1. 分别计算两通道的 RMS → 归一化得 ω_RMS
2. 分别计算两通道的 TEK → 归一化得 ω_TEK
3. 求解最优融合系数 λ，使 ω = |λ₁·ω_RMS + λ₂·ω_TEK|

**目的**：RMS 反映能量退化，TEK 反映冲击特征，两者互补，融合后得到更全面的健康描述。
""")

        if S.deg_data:
            d = S.deg_data

            st.subheader("脉冲能量峰度（TEK）全寿命趋势")
            fig3, (ax3a, ax3b) = plt.subplots(2, 1, figsize=(12, 6), sharex=True)
            ax3a.plot(d['tek_h'], label='水平 TEK', color='#2196F3', linewidth=1.2)
            ax3a.plot(d['tek_v'], label='竖直 TEK', color='#FF5722', linewidth=1.2)
            ax3a.set_ylabel('TEK 值')
            ax3a.set_title('脉冲能量峰度（TEK）变化趋势')
            ax3a.legend()
            ax3a.grid(True, alpha=0.3)

            ax3b.plot(d['rms_h'], label='水平 RMS', color='#2196F3', linewidth=1.2, linestyle='--')
            ax3b.plot(d['rms_v'], label='竖直 RMS', color='#FF5722', linewidth=1.2, linestyle='--')
            ax3b.set_xlabel('采样序号')
            ax3b.set_ylabel('RMS (g)')
            ax3b.set_title('RMS 变化趋势（对比）')
            ax3b.legend()
            ax3b.grid(True, alpha=0.3)
            plt.tight_layout()
            st.pyplot(fig3)
            plt.close(fig3)

            if show_weights:
                st.subheader("融合权重 ω 随时间变化")
                fig4, ax4 = plt.subplots(figsize=(12, 4))
                ax4.plot(d['omega_combined'][:, 0], label='ω_水平', color='#2196F3', linewidth=1.2)
                ax4.plot(d['omega_combined'][:, 1], label='ω_竖直', color='#FF5722', linewidth=1.2)
                ax4.set_xlabel('采样序号')
                ax4.set_ylabel('权重')
                ax4.set_title('双通道融合权重变化')
                ax4.legend()
                ax4.grid(True, alpha=0.3)
                ax4.set_ylim(0, 1)
                st.pyplot(fig4)
                plt.close(fig4)

            st.subheader("单次采样融合详情")
            fuse_idx = st.slider("选择采样文件序号", 1, d['n_files'], 1, key='deg_fusion_slider')
            idx = fuse_idx - 1
            f_result = data_level_fusion(d['raw_h'][idx], d['raw_v'][idx])

            col_f1, col_f2 = st.columns(2)
            col_f1.metric("水平 RMS", f"{f_result['rms_h']:.4f}")
            col_f1.metric("水平 TEK", f"{f_result['tek_h']:.2f}")
            col_f2.metric("竖直 RMS", f"{f_result['rms_v']:.4f}")
            col_f2.metric("竖直 TEK", f"{f_result['tek_v']:.2f}")
            st.info(f"**最优权重** — ω_水平 = {f_result['omega_combined'][0]:.4f}, "
                    f"ω_竖直 = {f_result['omega_combined'][1]:.4f}")

            if show_raw:
                fig5, axes5 = plt.subplots(3, 1, figsize=(12, 8), sharex=True)
                min_len = min(len(d['raw_h'][idx]), len(d['raw_v'][idx]))
                t5 = np.arange(min_len) / 12000.0
                axes5[0].plot(t5, d['raw_h'][idx][:min_len], linewidth=0.3, color='#2196F3')
                axes5[0].set_ylabel('水平 (g)')
                axes5[0].set_title(f'采样 #{fuse_idx} — 水平通道')
                axes5[1].plot(t5, d['raw_v'][idx][:min_len], linewidth=0.3, color='#FF5722')
                axes5[1].set_ylabel('竖直 (g)')
                axes5[1].set_title(f'采样 #{fuse_idx} — 竖直通道')
                axes5[2].plot(t5, f_result['fused_signal'][:min_len], linewidth=0.3, color='#4CAF50')
                axes5[2].set_ylabel('融合 (g)')
                axes5[2].set_xlabel('时间 (s)')
                axes5[2].set_title(f'采样 #{fuse_idx} — 加权融合信号')
                plt.tight_layout()
                st.pyplot(fig5)
                plt.close(fig5)

            st.subheader("融合信号 RMS 全寿命趋势")
            fig6, ax6 = plt.subplots(figsize=(12, 4))
            ax6.plot(d['rms_fused'], label='融合 RMS', color='#4CAF50', linewidth=1.5)
            ax6.plot(d['rms_h'], label='水平 RMS', color='#2196F3', linewidth=0.8, alpha=0.6)
            ax6.plot(d['rms_v'], label='竖直 RMS', color='#FF5722', linewidth=0.8, alpha=0.6)
            ax6.set_xlabel('采样序号')
            ax6.set_ylabel('RMS (g)')
            ax6.set_title(f'融合信号退化趋势 (单调性 = {d["mon_fused"]:.3f})')
            ax6.legend()
            ax6.grid(True, alpha=0.3)
            st.pyplot(fig6)
            plt.close(fig6)

            # ── FSC-Wasserstein 健康指标构建 ──
            st.divider()

            with st.expander("📖 FSC-Wasserstein 健康指标原理", expanded=False):
                st.markdown("""
### 🔬 快速谱相关（FSC, Fast Spectral Correlation）
将振动信号的频谱能量沿**循环频率**轴展开，形成二维谱相关函数 S(α, f)。

- **α（循环频率）**：与轴承故障特征频率（BPFO/BPFI/BSF）对应
- **f（频率）**：常规频率轴
- **意义**：不同退化阶段，S(α, f) 的形态会发生变化

### 📏 Wasserstein 距离（WD1）
衡量两个概率分布之间"移动质量"的最小代价。

$$W_1(P, Q) = \\int |F_P(x) - F_Q(x)| \\, dx$$

- **与 KL 散度的区别**：WD1 对分布的位置变化更敏感，能量漂移时增长明显
- **退化关联**：退化加剧 → 频谱形态偏离健康基准 → WD1 增大

### 🔧 LR 整流（Linear Rectification）
对原始 WDSC 序列做线性回归 + 绝对值整流，消除波动、突出趋势。

$$LR\\_WDSC = |WDSC - \\text{linear\\_fit}(WDSC)| + \\text{linear\\_fit}(WDSC)$$

**完整流程**：融合信号 → FSC 谱相关 → Wasserstein 距离 → LR 整流 → 归一化 → **健康指标**
""")

            st.subheader("🔬 FSC-Wasserstein 健康指标构建")
            col_fsc1, col_fsc2 = st.columns(2)
            Fs_input_dl = col_fsc1.number_input("采样频率 Fs (Hz)", 1000, 100000, 25600,
                                                  help="XJTU-SY 数据集采样频率", key='fsc_fs_dl')
            Nw_input_dl = col_fsc2.number_input("窗口长度 Nw", 64, 4096, 256, step=64,
                                                  help="FSC 分析窗口，2^N 推荐", key='fsc_nw_dl')
            col_fsc3, col_fsc4 = st.columns(2)
            FCF_input_dl = col_fsc3.number_input("特征循环频率 FCF (Hz)", 1.0, 5000.0, 108.0,
                                                   help="如 BPFO 对应的循环频率", key='fsc_fcf_dl')
            alpha_mult_dl = col_fsc4.number_input("最大循环频率倍数", 1, 20, 10,
                                                    help="alpha_max = 倍数 × FCF", key='fsc_amul_dl')

            fused_signals = d['fused_signals']

            if st.button("🚀 构建 FSC-WD 健康指标", type="primary", key='fsc_build_btn_dl'):
                st.toast("开始计算 FSC-WD...", icon="🔬")
                alpha_max = alpha_mult_dl * FCF_input_dl
                num_segments = len(fused_signals)
                progress_fsc = st.progress(0, "计算 FSC-WD...")

                # 参考段（第 1 段，健康基准）
                x_ref = fused_signals[0]
                rms_y_is = [float(np.sqrt(np.mean(x_ref ** 2)))]
                WDSCs = []
                S_x, alpha_arr, f_arr = fast_sc(x_ref, Nw_input_dl, alpha_max,
                                                  Fs_input_dl, FCF_input_dl)
                S_x = np.abs(S_x)

                # 逐步构建过程 — 实时展示
                fsc_process_container = st.container()
                fsc_chart_placeholder = fsc_process_container.empty()

                for M in range(2, num_segments + 1):
                    progress_fsc.progress(M / num_segments, f"FSC-WD: {M}/{num_segments}")
                    y_i = fused_signals[M - 1]
                    rms_y_is.append(float(np.sqrt(np.mean(y_i ** 2))))
                    S_yi, _, _ = fast_sc(y_i, Nw_input_dl, alpha_max,
                                          Fs_input_dl, FCF_input_dl)
                    S_yi = np.abs(S_yi)
                    WDSC = 0.0
                    for j in range(int(np.floor(alpha_max / FCF_input_dl)) + 1):
                        idx = min(int(np.round(j * FCF_input_dl)), S_x.shape[1] - 1)
                        WDSC = WDSC + ws_distance(S_x[:, idx], S_yi[:, idx])
                    WDSCs.append(WDSC)

                    # 每 10 步或最后一步更新实时图表
                    if M % 10 == 0 or M == num_segments:
                        wdsc_tmp = np.array([0.0] + WDSCs)
                        lr_tmp = compute_lr_wdsc(wdsc_tmp)
                        lr_norm_tmp = normalize_minmax(lr_tmp)
                        rms_norm_tmp = normalize_minmax(np.array(rms_y_is))

                        fig_live, ax_live = plt.subplots(figsize=(10, 3.5))
                        ax_live.plot(rms_norm_tmp, color='#2196F3', lw=1, alpha=0.7, label='融合 RMS')
                        ax_live.plot(lr_norm_tmp, color='#F44336', lw=1.2, label='LR-FSCW')
                        ax_live.set_xlim(0, num_segments)
                        ax_live.set_ylim(-0.05, 1.05)
                        ax_live.set_xlabel('采样序号')
                        ax_live.set_ylabel('归一化值')
                        ax_live.set_title(f'⏳ 构建进度: {M}/{num_segments} 段')
                        ax_live.legend(loc='upper left')
                        ax_live.grid(True, alpha=0.3)
                        plt.tight_layout()
                        fsc_chart_placeholder.pyplot(fig_live)
                        plt.close(fig_live)

                wdsc_arr = np.array([0.0] + WDSCs)
                rms_fused_arr = np.array(rms_y_is)
                lr_wdsc = compute_lr_wdsc(wdsc_arr)
                lr_wdsc_norm = normalize_minmax(lr_wdsc)
                rms_fused_norm = normalize_minmax(rms_fused_arr)

                S.fsc_wdsc = wdsc_arr
                S.fsc_lr_wdsc = lr_wdsc_norm
                S.fsc_rms_norm = rms_fused_norm
                S.fsc_alpha_arr = alpha_arr
                S.fsc_f_arr = f_arr
                S.fsc_Nw = Nw_input_dl
                S.fsc_alpha_max = alpha_max
                S.fsc_Fs = Fs_input_dl
                S.fsc_FCF = FCF_input_dl

                progress_fsc.progress(1.0, "✅ FSC-WD 计算完成")

            if S.fsc_wdsc is not None:
                st.subheader("FSC-WD 健康指标对比")
                fig8, ax8 = plt.subplots(figsize=(12, 5))
                ax8.plot(S.fsc_rms_norm, label='融合 RMS (归一化)', color='#2196F3',
                         linewidth=1.2, marker='o', markersize=2)
                ax8.plot(S.fsc_lr_wdsc, label='LR-FSCW (归一化)', color='#F44336',
                         linewidth=1.5, marker='s', markersize=2)
                ax8.set_xlabel('采样序号')
                ax8.set_ylabel('归一化健康指标')
                ax8.set_title('FSC-Wasserstein 健康指标 vs 融合 RMS')
                ax8.legend(fontsize=12)
                ax8.grid(True, alpha=0.3)
                st.pyplot(fig8)
                plt.close(fig8)

                col_q1, col_q2, col_q3 = st.columns(3)
                col_q1.metric("LR-FSCW 单调性", f"{calculate_monotonicity(S.fsc_lr_wdsc):.3f}")
                col_q2.metric("融合 RMS 单调性", f"{calculate_monotonicity(S.fsc_rms_norm):.3f}")
                col_q3.metric("原始 WDSC 单调性", f"{calculate_monotonicity(S.fsc_wdsc):.3f}")

                with st.expander("📊 FSC 谱相关函数可视化"):
                    show_seg = st.slider("选择分段查看 FSC", 1, len(fused_signals), 1, key='fsc_vis_slider_dl')
                    S_vis, _, _ = fast_sc(fused_signals[show_seg - 1],
                                           S.fsc_Nw, S.fsc_alpha_max, S.fsc_Fs, S.fsc_FCF)
                    fig9, ax9 = plt.subplots(figsize=(10, 5))
                    im = ax9.pcolormesh(S.fsc_alpha_arr, S.fsc_f_arr / 1000, np.abs(S_vis),
                                         shading='auto', cmap='jet')
                    ax9.set_xlabel('循环频率 α (Hz)')
                    ax9.set_ylabel('频率 f (kHz)')
                    ax9.set_title(f'分段 #{show_seg} — FSC 谱相关函数')
                    plt.colorbar(im, ax=ax9, label='|S(α,f)|')
                    st.pyplot(fig9)
                    plt.close(fig9)

        else:
            st.warning("⚠️ 请先在左侧上传 XJTU-SY 数据文件")

    # ─── 退化 Tab 2: 特征级加权融合 (逐步执行) ──────────────────
    with deg_tabs[1]:
        st.info("💡 基于特征级融合方法，每一步单独执行，查看结果后再进入下一步。")
        if S.deg_data and HAS_FLF:
            d = S.deg_data

            # ── 全局参数 ────────────────────────────────────────────
            with st.expander("⚙️ 全局参数设置", expanded=True):
                col_p1, col_p2 = st.columns(2)
                flf_fs = col_p1.number_input("采样频率 Fs (Hz)", 1000, 100000, 25600,
                                                help="XJTU-SY 采样频率 (MATLAB: 25600)", key='flf_fs')
                flf_csv_interval = col_p2.number_input("CSV 间隔 (秒)", 0, 600, 60,
                                                         help="相邻CSV文件间的时间间隔 (MATLAB: 60s)", key='flf_csv_interval')

            signals = d['raw_h']

            # ══════════════════════════════════════════════════════════
            # Step 1: 数据预处理
            # 严格对照 MATLAB main.m: 将所有CSV数据拼接为一条长信号后统一处理
            # ══════════════════════════════════════════════════════════
            with st.expander("🔧 Step 1 — 数据预处理", expanded=True):
                st.caption("滑动窗口 3σ 离群点检测 → fillmissing linear 插值 → 线性整流")

                with st.expander("📖 什么是 3σ 离群点检测？", expanded=False):
                    st.markdown("""
                    **3σ（三西格玛）准则** 是一种基于统计学的异常检测方法。

                    - **原理**：假设正常数据服从正态分布，99.7% 的数据落在均值 ± 3倍标准差范围内
                    - **步骤**：
                      1. 计算滑动窗口内数据的均值 (μ) 和标准差 (σ)
                      2. 若某点超出 [μ - 3σ, μ + 3σ]，标记为离群点
                      3. 将离群点替换为 NaN，再通过线性插值填补
                    - **目的**：消除突发的冲击噪声，使信号更平滑，突出退化趋势
                    """)

                with st.expander("📖 什么是滑动窗口？", expanded=False):
                    st.markdown("""
                    **滑动窗口** 是信号处理中的基本方法，将长信号分成连续的短片段进行分析。

                    - **窗口大小**：每个片段包含的采样点数（本实验为 32768 点 = 1.28秒）
                    - **滑动方式**：
                      - **无重叠**：窗口依次排列，用于特征提取
                      - **有重叠**：窗口部分重叠，用于提高时间分辨率
                    - **作用**：将非平稳信号近似为局部平稳信号，便于统计分析
                    """)

                col_s1a, col_s1b = st.columns(2)
                flf_window = col_s1a.number_input("滑动窗口大小 (点)", 32, 65536, 32768, step=128,
                                                    help="MATLAB: round(1.28×25600)=32768", key='flf_window')
                flf_sigma = col_s1b.number_input("σ 倍数阈值", 1.0, 5.0, 3.0, step=0.5,
                                                   help="MATLAB: 3.0", key='flf_sigma')

                if st.button("▶ 执行 Step 1: 数据预处理", type="primary", key='flf_s1_btn'):
                    with st.spinner("正在执行 3σ 离群点检测 + 线性整流..."):
                        # ── MATLAB 方式: 所有CSV水平通道拼接为一条长信号 ──
                        # MATLAB: csv_acc_data = reshape(permute(...), 2, [])';
                        #         data = csv_acc_data(:,1);
                        raw_list = [np.asarray(s, dtype=float).flatten() for s in signals]
                        samples_per_csv = [len(r) for r in raw_list]
                        data_all = np.concatenate(raw_list)
                        raw_all = data_all.copy()

                        # 3σ 离群点检测 → fillmissing → 线性整流 (整条信号统一处理)
                        LR_WDSC, data_nan, data_filt, n_outliers = _preprocess_matlab(
                            data_all, sample_rate=flf_fs,
                            window_time=1.28, sigma_threshold=flf_sigma)

                        S.flf_s1 = {
                            'raw_all': raw_all,               # 原始拼接信号
                            'data_nan': data_nan,              # 3σ 标记后
                            'data_filt': data_filt,            # fillmissing 后
                            'LR_WDSC': LR_WDSC,                # 最终整流后信号
                            'n_outliers': n_outliers,
                            'samples_per_csv': samples_per_csv, # 各CSV样本数
                        }
                    st.toast("✅ Step 1 完成", icon="🔧")

                # ── Step 1 结果展示: 全信号四联图 ──
                if S.get('flf_s1') is not None:
                    s1 = S.flf_s1
                    raw_all  = s1['raw_all']
                    data_nan = s1['data_nan']
                    data_filt = s1['data_filt']
                    LR_WDSC  = s1['LR_WDSC']
                    n_out    = s1['n_outliers']
                    N = len(raw_all)
                    n_csv = len(signals)

                    col_m1, col_m2, col_m3, col_m4 = st.columns(4)
                    col_m1.metric("总点数", f"{N:,}")
                    col_m2.metric("CSV文件数", n_csv)
                    col_m3.metric("离群点", n_out)
                    col_m4.metric("窗口/σ", f"{flf_window}/{flf_sigma}")

                    # ── 四联图: 全部采样点 ──
                    fig_s1, axes = plt.subplots(4, 1, figsize=(16, 13), sharex=True)

                    axes[0].plot(raw_all, lw=0.2, color='#2196F3')
                    axes[0].set_title('原始信号 (所有CSV水平通道拼接)', fontsize=11)
                    axes[0].set_ylabel('幅值'); axes[0].grid(True, alpha=0.3)

                    nm = np.isnan(data_nan)
                    display_y = np.where(nm, 0, data_nan)
                    axes[1].plot(display_y, lw=0.2, color='#FF9800')
                    if nm.any():
                        axes[1].scatter(np.where(nm)[0], np.zeros(nm.sum()),
                                        s=1, color='red', alpha=0.4,
                                        label=f'离群点 {n_out} 个')
                        axes[1].legend(fontsize=9)
                    axes[1].set_title('Step1: 3σ 离群点检测 (NaN 标记)', fontsize=11)
                    axes[1].set_ylabel('幅值'); axes[1].grid(True, alpha=0.3)

                    axes[2].plot(data_filt, lw=0.2, color='#4CAF50')
                    axes[2].set_title('Step2: fillmissing linear 插值修复', fontsize=11)
                    axes[2].set_ylabel('幅值'); axes[2].grid(True, alpha=0.3)

                    axes[3].plot(LR_WDSC, lw=0.2, color='#F44336')
                    axes[3].set_title('Step3: 线性整流', fontsize=11)
                    axes[3].set_ylabel('幅值'); axes[3].set_xlabel('采样点序号')
                    axes[3].grid(True, alpha=0.3)

                    plt.suptitle('预处理 3 步流程 — 全部采样点',
                                 fontsize=14, fontweight='bold')
                    plt.tight_layout()
                    st.pyplot(fig_s1)
                    plt.close(fig_s1)

                    # ── 叠加对比 ──
                    fig_ov, ax_ov = plt.subplots(figsize=(16, 4))
                    ax_ov.plot(raw_all, lw=0.3, color='#2196F3', alpha=0.5, label='原始')
                    ax_ov.plot(LR_WDSC, lw=0.3, color='#F44336', alpha=0.7, label='线性整流后')
                    ax_ov.set_xlabel('采样点序号'); ax_ov.set_ylabel('幅值')
                    ax_ov.set_title('原始信号 vs 线性整流后')
                    ax_ov.legend(); ax_ov.grid(True, alpha=0.3)
                    plt.tight_layout()
                    st.pyplot(fig_ov)
                    plt.close(fig_ov)

                    # ── RMS 滑动窗口对比 ──
                    st.markdown("**预处理前后 RMS 滑动窗口对比**")
                    win = round(1.28 * flf_fs)
                    n_win = N // win
                    rms_raw = np.array([np.sqrt(np.mean(raw_all[i*win:(i+1)*win]**2))
                                        for i in range(n_win)])
                    rms_proc = np.array([np.sqrt(np.mean(LR_WDSC[i*win:(i+1)*win]**2))
                                         for i in range(n_win)])
                    fig_rms, ax_rms = plt.subplots(figsize=(16, 3))
                    ax_rms.plot(rms_raw, color='#2196F3', lw=1, label='原始 RMS', alpha=0.7)
                    ax_rms.plot(rms_proc, color='#FF9800', lw=1.2, label='整流信号 RMS')
                    ax_rms.set_xlabel('窗口序号'); ax_rms.set_ylabel('RMS (g)')
                    ax_rms.set_title('预处理前后 RMS 对比'); ax_rms.legend()
                    ax_rms.grid(True, alpha=0.3)
                    plt.tight_layout()
                    st.pyplot(fig_rms)
                    plt.close(fig_rms)

            # ══════════════════════════════════════════════════════════
            # Step 2: 多域特征提取
            # 严格对照 MATLAB: 对 LR_WDSC 长信号按 window_size=32768, overlap=0 切窗
            # ══════════════════════════════════════════════════════════
            with st.expander("📊 Step 2 — 多域特征提取", expanded=True):
                st.caption("时域 16 维 + 频域 12 维 + 时频域 6 维，各域分别归一化")

                with st.expander("📖 多域特征的含义", expanded=False):
                    st.markdown("""
                    **多域特征提取** 从三个不同角度描述振动信号的特性：

                    **⏱️ 时域特征 (16维)** — 直接在时间轴上分析信号
                    - 基本统计量：均值、方差、最大值、最小值、峰峰值
                    - 幅值特征：均方根(RMS)、方根幅值、绝对平均值
                    - 波形指标：波形指标、峰值指标、脉冲指标、裕度指标
                    - 分布特征：偏斜度、峭度（描述信号分布形态）

                    **📡 频域特征 (12维)** — 在频率轴上分析信号频谱
                    - 频率中心、均方根频率（频域能量分布）
                    - 各阶中心矩（频谱形状描述）
                    - 谱的统计特性

                    **🌊 时频域特征 (6维)** — 同时考虑时间和频率
                    - 谱熵 (SE)：频谱能量分布的均匀程度
                    - 谱质心 (SC)：频谱的"重心"频率
                    - 频带宽度 (SBW)：频谱能量的频率展宽
                    - 频谱平坦度 (SF)：频谱接近白噪声的程度
                    """)

                if S.get('flf_s1') is None:
                    st.warning("⚠️ 请先执行 Step 1")
                else:
                    if st.button("▶ 执行 Step 2: 多域特征提取", type="primary", key='flf_s2_btn'):
                        with st.spinner("正在提取 34 维多域特征..."):
                            # MATLAB: data_filt = LR_WDSC (整条拼接信号)
                            LR_WDSC = S.flf_s1['LR_WDSC']
                            matlab_win = round(1.28 * flf_fs)  # 32768
                            n = len(LR_WDSC)

                            # MATLAB: num_windows = floor((size(data_filt,1)-window_size)/(window_size-overlap))+1
                            # overlap=0 for feature extraction
                            n_windows = n // matlab_win

                            SY_list, PY_list, TF_list = [], [], []
                            rms_list = []

                            for w in range(n_windows):
                                seg = LR_WDSC[w*matlab_win : (w+1)*matlab_win]

                                # 时域 (tdf.m)
                                SY_list.append(extract_time_domain_features(seg))

                                # 频域 (fdc.m) — MATLAB: spectrum=abs(fft(window)), frequencies=linspace(0,fs/2,N)
                                sp = np.abs(np.fft.fft(seg))
                                fr = np.linspace(0, flf_fs/2, len(sp))
                                PY_list.append(extract_freq_domain_features(fr, sp))

                                # 时频域 (spectrogram)
                                TF_list.append(extract_time_freq_features(seg, flf_fs, matlab_win))

                                rms_list.append(np.sqrt(np.mean(seg**2)))

                            SY_all = np.array(SY_list) if SY_list else np.zeros((0,16))
                            PY_all = np.array(PY_list) if PY_list else np.zeros((0,12))
                            TF_all = np.array(TF_list) if TF_list else np.zeros((0,6))
                            rms_all = np.array(rms_list)

                            # 各域分别归一化 (MATLAB: normalize(...,'range',[0,1]))
                            SY_norm = _flf_nm(SY_all) if SY_all.size else SY_all
                            PY_norm = _flf_nm(PY_all) if PY_all.size else PY_all
                            TF_norm = _flf_nm(TF_all) if TF_all.size else TF_all
                            all_features = np.concatenate([SY_norm, PY_norm, TF_norm], axis=1)

                            S.flf_s2 = {
                                'SY_features': SY_norm, 'PY_features': PY_norm, 'TF_features': TF_norm,
                                'SY_raw': SY_all, 'PY_raw': PY_all, 'TF_raw': TF_all,
                                'all_features': all_features, 'rms': rms_all,
                                'n_windows': n_windows,
                            }
                        st.toast("✅ Step 2 完成", icon="📊")

                    # ── Step 2 结果展示 ──
                    if S.get('flf_s2') is not None:
                        s2 = S.flf_s2
                        af = s2['all_features']
                        st.info(f"📊 特征矩阵: {af.shape[0]} 段 × {af.shape[1]} 维")

                        TD_NAMES = ['Mean','RMS','RAV','AM','S','K','Var','Max','Min','P-P','SH','IP','CF','Ce','K_3','K_4']
                        FD_NAMES = ['P_1','P_2','P_3','P_4','P_5','P_6','P_7','P_8','P_9','P_10','P_11','P_13']
                        TF_NAMES_ = ['SE','SC','SBW','SF','TSE','SFx']

                        for dname, names, ddata, dlabel in [
                            ('⏱️ 时域 (16维)', TD_NAMES, s2['SY_features'], '时域特征 (16维)'),
                            ('📡 频域 (12维)', FD_NAMES, s2['PY_features'], '频域特征 (12维)'),
                            ('🌊 时频域 (6维)', TF_NAMES_, s2['TF_features'], '时频域特征 (6维)'),
                        ]:
                            if ddata.size > 0:
                                st.markdown(f"**{dname}**")
                                nf = ddata.shape[1]
                                nc = min(4, nf); nr = (nf+nc-1)//nc
                                fig_d, axd = plt.subplots(nr, nc, figsize=(3.5*nc, 2.5*nr))
                                axd = np.atleast_2d(axd)
                                for fi in range(nf):
                                    r, c = divmod(fi, nc)
                                    axd[r,c].plot(ddata[:,fi], lw=0.8, color=plt.cm.Set2(fi/max(nf,1)))
                                    axd[r,c].set_title(names[fi] if fi<len(names) else f'F{fi}', fontsize=9)
                                    axd[r,c].grid(True, alpha=0.3)
                                for fi in range(nf, nr*nc):
                                    r, c = divmod(fi, nc)
                                    axd[r,c].set_visible(False)
                                plt.suptitle(dlabel, fontweight='bold')
                                plt.tight_layout(); st.pyplot(fig_d); plt.close(fig_d)

                        # 热力图
                        fig_h, ax_h = plt.subplots(figsize=(14, max(4, af.shape[1]*0.25)))
                        im = ax_h.imshow(af.T, aspect='auto', cmap='YlOrRd')
                        all_names = TD_NAMES+FD_NAMES+TF_NAMES_
                        ax_h.set_yticks(range(len(all_names)))
                        ax_h.set_yticklabels(all_names, fontsize=7)
                        ax_h.axhline(15.5, color='white', lw=1.5, ls='--')
                        ax_h.axhline(27.5, color='white', lw=1.5, ls='--')
                        ax_h.set_xlabel('采样序号'); ax_h.set_title(f'特征矩阵 ({af.shape[0]}×{af.shape[1]})')
                        plt.colorbar(im, shrink=0.8)
                        plt.tight_layout(); st.pyplot(fig_h); plt.close(fig_h)

            # ══════════════════════════════════════════════════════════
            # Step 3: 特征选择
            # ══════════════════════════════════════════════════════════
            with st.expander("🔬 Step 3 — 特征选择", expanded=True):
                st.caption("Spearman 相关系数过滤 → mRMR 特征选择")

                with st.expander("📖 什么是 Spearman 相关系数？", expanded=False):
                    st.markdown("""
                    **Spearman 秩相关系数** 衡量两个变量之间的单调关系强度。

                    - **与皮尔逊相关系数的区别**：皮尔逊只能衡量线性关系，Spearman 可以衡量非线性单调关系
                    - **取值范围**：-1 到 1，正值表示正相关（一个增大另一个也增大）
                    - **本文用法**：计算每个特征与时间戳的 Spearman 系数，选择正相关（随时间递增）的特征
                    - **阈值**：取所有正相关系数的均值作为筛选阈值
                    """)

                with st.expander("📖 什么是 mRMR 特征选择？", expanded=False):
                    st.markdown("""
                    **mRMR（最小冗余最大相关）** 是一种经典的特征选择方法。

                    - **最大相关**：选择与目标变量（RUL）相关性最高的特征
                    - **最小冗余**：被选特征之间尽量不重复，减少信息冗余
                    - **目标函数**：`max [相关性 - 冗余度]`
                    - **互信息**：衡量两个变量之间的统计依赖程度，比相关系数更通用
                    - **效果**：用最少的特征表达最多的信息，降低模型复杂度
                    """)

                if S.get('flf_s2') is None:
                    st.warning("⚠️ 请先执行 Step 2")
                else:
                    col_s3a, col_s3b = st.columns(2)
                    flf_n_select = col_s3a.slider("mRMR 选择特征数", 3, 20, 10, key='flf_n_select')

                    if st.button("▶ 执行 Step 3: 特征选择", type="primary", key='flf_s3_btn'):
                        with st.spinner("正在执行 Spearman + mRMR..."):
                            s2 = S.flf_s2
                            all_features = s2['all_features']
                            rms_raw = s2['rms']
                            n_samples = len(all_features)

                            # ── 时间戳 (MATLAB main.m) ──
                            # 每次采样持续 1.28s, CSV 间隔 = 60s
                            # MATLAB: time_stamps(csv_start) + w * 1.28
                            matlab_win = round(1.28 * flf_fs)
                            samples_per_csv = S.flf_s1.get('samples_per_csv', [len(S.flf_s1['raw_all'])])

                            time_stamps = np.zeros(n_samples)
                            row_idx = 0
                            for csv_i, spc in enumerate(samples_per_csv):
                                csv_start = csv_i * flf_csv_interval
                                n_win = spc // matlab_win
                                for w in range(n_win):
                                    if row_idx >= n_samples:
                                        break
                                    time_stamps[row_idx] = csv_start + w * 1.28
                                    row_idx += 1

                            # ── A. Spearman 相关系数 (MATLAB corr(..., 'Spearman')) ──
                            correlations = _fs_spearman(all_features, time_stamps)

                            # ── B. 筛选正相关特征 (MATLAB: find(time_corr > 0)) ──
                            # 阈值 = mean(正相关系数)
                            threshold, high_corr_mask = _fs_select_spearman(correlations)
                            high_corr_features = all_features[:, high_corr_mask]

                            # ── C. RUL 生成: 3σ 准则 (MATLAB divide_bearing_life) ──
                            # RMS 归一化到 [0,1], 前 20% 作为健康基准
                            # 健康阶段 RUL=1, 退化阶段线性递减
                            rms_norm = _flf_nm(rms_raw)
                            rul = generate_rul_from_rms_3sigma(rms_norm)

                            # ── D. mRMR 特征选择 (MATLAB fscmrmr) ──
                            # discretize(RUL, 2) → 离散化为 2 个 bin
                            ml = min(len(high_corr_features), len(rul))
                            if ml > 0 and high_corr_features.shape[1] > 0:
                                rul_disc = np.digitize(rul[:ml], bins=[0.5])  # discretize(RUL, 2)
                                sel_idx = _fs_mrmr(
                                    high_corr_features[:ml], rul_disc,
                                    n_selected=min(flf_n_select, high_corr_features.shape[1]))
                            else:
                                sel_idx = np.array([], dtype=int)

                            # ── E. 映射回原始特征索引 ──
                            ALL34 = ['Mean','RMS','RAV','AM','S','K','Var','Max','Min','P-P',
                                     'SH','IP','CF','Ce','K_3','K_4',
                                     'P_1','P_2','P_3','P_4','P_5','P_6','P_7','P_8','P_9','P_10','P_11','P_13',
                                     'SE','SC','SBW','SF','TSE','SFx']
                            if len(sel_idx) > 0:
                                orig_idx = np.where(high_corr_mask)[0][sel_idx]
                                optimal_features = all_features[:, orig_idx]
                            else:
                                orig_idx = np.array([], dtype=int)
                                optimal_features = np.array([]).reshape(len(all_features), 0)
                            sel_names = [ALL34[i] if i < len(ALL34) else f'F{i}' for i in orig_idx]

                            S.flf_s3 = {
                                'correlations': correlations, 'threshold': threshold,
                                'high_corr_mask': high_corr_mask,
                                'selected_indices': orig_idx, 'selected_names': sel_names,
                                'optimal_features': optimal_features, 'rul': rul,
                            }
                        st.toast("✅ Step 3 完成", icon="🔬")

                    # ── Step 3 结果展示 ──
                    if S.get('flf_s3') is not None:
                        s3 = S.flf_s3

                        # Spearman 图
                        corr = s3['correlations']
                        thr = s3['threshold']
                        ALL34 = ['Mean','RMS','RAV','AM','S','K','Var','Max','Min','P-P',
                                 'SH','IP','CF','Ce','K_3','K_4',
                                 'P_1','P_2','P_3','P_4','P_5','P_6','P_7','P_8','P_9','P_10','P_11','P_13',
                                 'SE','SC','SBW','SF','TSE','SFx']
                        sp_names = [ALL34[i] if i<len(ALL34) else f'F{i}' for i in range(len(corr))]
                        sp_colors = ['#4CAF50' if v>=thr else '#F44336' for v in corr]

                        fig_sp, ax_sp = plt.subplots(figsize=(14, max(4, len(corr)*0.3)))
                        ax_sp.barh(range(len(corr)), corr, color=sp_colors)
                        ax_sp.axvline(thr, color='black', ls='--', lw=1.2, label=f'阈值={thr:.4f}')
                        ax_sp.set_yticks(range(len(sp_names)))
                        ax_sp.set_yticklabels(sp_names, fontsize=8)
                        ax_sp.set_xlabel('Spearman 相关系数')
                        ax_sp.set_title('各特征与时间戳的 Spearman 相关系数')
                        ax_sp.legend(); ax_sp.grid(axis='x', alpha=0.3)
                        plt.tight_layout(); st.pyplot(fig_sp); plt.close(fig_sp)

                        n_pos = int((corr > 0).sum())
                        n_sel = int((corr >= thr).sum())
                        c1,c2,c3 = st.columns(3)
                        c1.metric("正相关", n_pos)
                        c2.metric("Spearman 筛选后", n_sel)
                        c3.metric("阈值", f"{thr:.4f}")

                        # mRMR 结果
                        sn = s3['selected_names']
                        if sn:
                            st.success(f"**mRMR 优选 ({len(sn)} 个):** {', '.join(sn)}")

                            # ── mRMR 优选特征可视化 ──
                            opt_feat = s3['optimal_features']
                            if opt_feat.size > 0:
                                st.markdown("**📈 优选特征子集变化趋势**")
                                n_row, n_col = opt_feat.shape
                                cmap = plt.cm.get_cmap('tab10', max(n_col, 1))

                                # 2D 子图 — 每个特征单独一行，更直观
                                fig_sub, axes_sub = plt.subplots(
                                    n_col, 1, figsize=(12, max(3, n_col * 1.8)),
                                    sharex=True)
                                if n_col == 1:
                                    axes_sub = [axes_sub]
                                for i in range(n_col):
                                    axes_sub[i].plot(opt_feat[:, i], lw=0.9, color=cmap(i))
                                    axes_sub[i].set_ylabel(sn[i], fontsize=9, rotation=0, labelpad=40)
                                    axes_sub[i].grid(True, alpha=0.3)
                                    axes_sub[i].yaxis.set_label_position('left')
                                axes_sub[-1].set_xlabel('采样序号')
                                fig_sub.suptitle('mRMR 优选特征子集变化趋势', fontweight='bold', y=1.01)
                                plt.tight_layout()
                                st.pyplot(fig_sub)
                                plt.close(fig_sub)

                                # 2D 叠加折线 (归一化后叠加对比)
                                fig_comb, ax_comb = plt.subplots(figsize=(12, max(3, n_col * 0.45)))
                                for i in range(n_col):
                                    col = opt_feat[:, i]
                                    col_min, col_max = col.min(), col.max()
                                    if col_max - col_min > 1e-10:
                                        col_norm = (col - col_min) / (col_max - col_min)
                                    else:
                                        col_norm = col * 0
                                    ax_comb.plot(col_norm, lw=0.9, label=sn[i], color=cmap(i))
                                ax_comb.set_xlabel('采样序号')
                                ax_comb.set_ylabel('归一化值 [0,1]')
                                ax_comb.set_title('优选特征叠加对比 (各自归一化)')
                                ax_comb.legend(loc='upper left', fontsize=8, ncol=min(5, n_col))
                                ax_comb.grid(True, alpha=0.3)
                                plt.tight_layout()
                                st.pyplot(fig_comb)
                                plt.close(fig_comb)
                        else:
                            st.warning("无优选特征")

            # ══════════════════════════════════════════════════════════
            # Step 4: 特征融合
            # ══════════════════════════════════════════════════════════
            with st.expander("⚡ Step 4 — 特征融合 (RF → HI)", expanded=True):
                st.caption("随机森林 (RF) 计算特征重要性得分 → 归一化为权重 → 加权求和构建健康指标 (HI)")

                if S.get('flf_s3') is None:
                    st.warning("⚠️ 请先执行 Step 3")
                else:
                    col_s4a, col_s4b = st.columns(2)
                    flf_n_trees = col_s4a.number_input("RF 树数量", 10, 500, 100, step=10, key='flf_n_trees')
                    flf_max_depth = col_s4b.number_input("RF 最大深度", 2, 50, 10, key='flf_max_depth')

                    if st.button("▶ 执行 Step 4: 特征融合", type="primary", key='flf_s4_btn'):
                        with st.spinner("正在执行 RF 加权融合 + SHAP 分析..."):
                            s3 = S.flf_s3
                            opt_feat = s3['optimal_features']
                            rul = s3['rul']
                            sn = s3['selected_names']

                            if opt_feat.size > 0:
                                ml = min(len(opt_feat), len(rul))

                                # ── RF 特征重要性 (MATLAB: fitrensemble(..., 'Method', 'Bag')) ──
                                weights = compute_rf_importance_weights(
                                    opt_feat[:ml], rul[:ml],
                                    n_estimators=flf_n_trees,
                                    max_depth=flf_max_depth)

                                # ── 加权求和构建 HI (MATLAB: HI = optimalFeatures * feature_weights') ──
                                HI = build_health_indicator(opt_feat, weights)

                                # ── SHAP 分析 (MATLAB: shapley(..., 'NumObservationsToSample', 'all')) ──
                                shap_result = compute_shap_values(
                                    opt_feat[:ml], rul[:ml],
                                    feature_names=sn,
                                    n_estimators=flf_n_trees,
                                    max_depth=flf_max_depth)
                            else:
                                weights = np.array([])
                                HI = _flf_nm(S.flf_s2['rms'])
                                shap_result = None

                            # ── 单调性评估 (MATLAB: calculateMonotonicity) ──
                            mon_HI = _calc_mon(HI) if len(HI) > 1 else 0.0
                            rms_n = _flf_nm(S.flf_s2['rms'])
                            mon_rms = _calc_mon(rms_n) if len(rms_n) > 1 else 0.0

                            S.flf_s4 = {
                                'hi': HI, 'hi_rms': rms_n,
                                'feature_weights': weights,
                                'monotonicity_fusion': mon_HI,
                                'monotonicity_rms': mon_rms,
                                'shap_result': shap_result,
                            }
                        st.toast("✅ Step 4 完成", icon="⚡")

                    # ── Step 4 结果展示 ──
                    if S.get('flf_s4') is not None:
                        s4 = S.flf_s4
                        sn = S.flf_s3['selected_names']
                        fw = s4['feature_weights']

                        # 权重
                        if len(sn) > 0 and len(fw) > 0:
                            st.markdown("**⚖️ RF 特征重要性权重分布**")
                            col_w1, col_w2 = st.columns([2,1])
                            with col_w1:
                                si = np.argsort(fw)[::-1]
                                wn = [sn[i] for i in si]; wv = fw[si]
                                fig_w, ax_w = plt.subplots(figsize=(10, max(3,len(wn)*0.4)))
                                colors_w = plt.cm.RdYlGn_r(np.linspace(0.2,0.8,len(wv)))
                                ax_w.barh(range(len(wn)), wv, color=colors_w)
                                ax_w.set_yticks(range(len(wn)))
                                ax_w.set_yticklabels(wn, fontsize=9)
                                ax_w.set_xlabel('归一化权重'); ax_w.set_title('RF 特征重要性权重')
                                ax_w.grid(axis='x', alpha=0.3)
                                plt.tight_layout(); st.pyplot(fig_w); plt.close(fig_w)
                            with col_w2:
                                for name, w in zip(sn, fw):
                                    st.write(f"{name}: {w*100:.1f}%")

                        # HI 对比
                        hi_f = s4['hi']; hi_r = s4['hi_rms']
                        fig_hi, (ax1, ax2) = plt.subplots(2,1, figsize=(12,8), sharex=True)
                        ax1.plot(hi_r, color='#2196F3', lw=1.2, label='预处理信号 RMS')
                        ax1.plot(hi_f, color='#F44336', lw=1.5, label='特征级融合 HI')
                        ax1.set_ylabel('健康指标')
                        ax1.set_title(f'健康指标 (HI) 对比 — 融合HI单调性={s4["monotonicity_fusion"]:.4f}, 预处理RMS单调性={s4["monotonicity_rms"]:.4f}')
                        ax1.legend(); ax1.grid(True, alpha=0.3)

                        diff = hi_f - hi_r
                        ax2.fill_between(range(len(diff)), 0, diff, color='#9C27B0', alpha=0.4)
                        ax2.axhline(0, color='gray', lw=0.8)
                        ax2.set_xlabel('采样序号'); ax2.set_ylabel('差值')
                        ax2.set_title('特征级融合HI - 预处理RMS 差值'); ax2.grid(True, alpha=0.3)
                        plt.tight_layout(); st.pyplot(fig_hi); plt.close(fig_hi)

                        # ── 单调性对比 (MATLAB: calculateMonotonicity) ──
                        # 对比三者:
                        #   1. 原始信号 RMS (raw_all 窗口 RMS)
                        #   2. 原始信号 HI  (raw_all 提特征 → 同权重融合)
                        #   3. 预处理信号 HI (LR_WDSC 提特征 → 融合 HI, 即 s4['hi'])
                        matlab_win = round(1.28 * flf_fs)
                        raw_all = S.flf_s1['raw_all']
                        LR_WDSC = S.flf_s1['LR_WDSC']
                        n_w_raw = len(raw_all) // matlab_win
                        n_w_proc = len(LR_WDSC) // matlab_win

                        # 1) 原始信号 RMS
                        rms_raw_signal = np.array([
                            np.sqrt(np.mean(raw_all[i*matlab_win:(i+1)*matlab_win]**2))
                            for i in range(n_w_raw)])
                        rms_raw_norm = _flf_nm(rms_raw_signal)
                        mon_raw_rms = _calc_mon(rms_raw_norm) if len(rms_raw_norm) > 1 else 0.0

                        # 2) 原始信号 HI (raw_all 窗口提特征 → 用同组最优特征 + 同权重融合)
                        sel_idx = s3['selected_indices']
                        sn = s3['selected_names']
                        weights = s4['feature_weights']
                        if len(sel_idx) > 0 and len(weights) > 0:
                            raw_feat_list = []
                            for i in range(n_w_raw):
                                seg = raw_all[i*matlab_win:(i+1)*matlab_win]
                                # 时域
                                td = extract_time_domain_features(seg)
                                # 频域
                                sp = np.abs(np.fft.fft(seg))
                                fr = np.linspace(0, flf_fs/2, len(sp))
                                fd = extract_freq_domain_features(fr, sp)
                                # 时频域
                                tf = extract_time_freq_features(seg, flf_fs, matlab_win)
                                raw_feat_list.append(np.concatenate([td, fd, tf]))
                            raw_all_features = np.array(raw_feat_list)
                            raw_all_norm = _flf_nm(raw_all_features)
                            raw_optimal = raw_all_norm[:, sel_idx]
                            HI_raw = build_health_indicator(raw_optimal, weights)
                        else:
                            HI_raw = rms_raw_norm
                        mon_raw_hi = _calc_mon(HI_raw) if len(HI_raw) > 1 else 0.0

                        # 3) 预处理信号 HI (当前融合结果)
                        mon_proc_hi = s4['monotonicity_fusion']

                        methods = ['原始信号 RMS', '原始信号 HI', '预处理信号 HI']
                        mon_vals = [mon_raw_rms, mon_raw_hi, mon_proc_hi]
                        fig_m, ax_m = plt.subplots(figsize=(8, 4))
                        bars = ax_m.bar(methods, mon_vals, color=['#2196F3', '#FF9800', '#F44336'])
                        for b, v in zip(bars, mon_vals):
                            ax_m.text(b.get_x()+b.get_width()/2, v+0.01, f'{v:.4f}',
                                      ha='center', fontweight='bold')
                        ax_m.set_ylabel('单调性'); ax_m.set_title('单调性对比')
                        ax_m.grid(axis='y', alpha=0.3)
                        plt.tight_layout(); st.pyplot(fig_m); plt.close(fig_m)

                        best = methods[np.argmax(mon_vals)]
                        st.success(f"🏆 最高单调性: {best} = {max(mon_vals):.4f}")

                        # ── SHAP 分析 (对应 MATLAB: plot/boxchart/swarmchart/summary) ──
                        shap_res = s4.get('shap_result')
                        if shap_res is not None:
                            st.markdown("---")
                            st.markdown("### 🔍 SHAP 分析")

                            sv = shap_res['shap_values']       # (n_samples, n_features)
                            sn_shap = shap_res['feature_names']
                            mean_abs = shap_res['mean_abs_shap']
                            base = shap_res['base_value']

                            # (a) 全局 SHAP 汇总 — 对应 MATLAB summary(s)
                            st.markdown("**📊 全局特征重要性 (mean |SHAP|)**")
                            fig_shap_global, ax_sg = plt.subplots(figsize=(10, max(3, len(sn_shap)*0.4)))
                            si = np.argsort(mean_abs)
                            ax_sg.barh(range(len(si)), mean_abs[si], color='#2196F3')
                            ax_sg.set_yticks(range(len(si)))
                            ax_sg.set_yticklabels([sn_shap[i] for i in si], fontsize=9)
                            ax_sg.set_xlabel('mean(|SHAP value|)')
                            ax_sg.set_title('SHAP 全局特征重要性')
                            ax_sg.grid(axis='x', alpha=0.3)
                            plt.tight_layout()
                            st.pyplot(fig_shap_global)
                            plt.close(fig_shap_global)

                            col_sh1, col_sh2 = st.columns(2)

                            # (b) 样本 #1 SHAP 条形图 — 对应 MATLAB plot(explainer)
                            with col_sh1:
                                st.markdown("**📈 样本 #1 SHAP 值 (plot)**")
                                sv0 = sv[0]
                                si0 = np.argsort(np.abs(sv0))
                                fig_sp, ax_sp = plt.subplots(figsize=(8, max(3, len(sn_shap)*0.4)))
                                colors_sp = ['#F44336' if v > 0 else '#2196F3' for v in sv0[si0]]
                                ax_sp.barh(range(len(si0)), sv0[si0], color=colors_sp)
                                ax_sp.set_yticks(range(len(si0)))
                                ax_sp.set_yticklabels([sn_shap[i] for i in si0], fontsize=9)
                                ax_sp.set_xlabel('SHAP value')
                                ax_sp.set_title(f'样本 #1 (base={base:.3f})')
                                ax_sp.axvline(0, color='gray', lw=0.8)
                                ax_sp.grid(axis='x', alpha=0.3)
                                plt.tight_layout()
                                st.pyplot(fig_sp)
                                plt.close(fig_sp)

                            # (c) Box chart — 对应 MATLAB boxchart(explainer)
                            with col_sh2:
                                st.markdown("**📦 SHAP 值分布 (boxchart)**")
                                fig_box, ax_box = plt.subplots(figsize=(8, max(3, len(sn_shap)*0.4)))
                                # 按 mean |SHAP| 排序
                                si_abs = np.argsort(mean_abs)
                                box_data = [sv[:, i] for i in si_abs]
                                bp = ax_box.boxplot(box_data, vert=False, patch_artist=True,
                                                    labels=[sn_shap[i] for i in si_abs],
                                                    boxprops=dict(facecolor='#E3F2FD'),
                                                    medianprops=dict(color='#F44336', lw=1.5))
                                ax_box.set_xlabel('SHAP value')
                                ax_box.set_title('SHAP 值分布')
                                ax_box.axvline(0, color='gray', lw=0.8)
                                ax_box.grid(axis='x', alpha=0.3)
                                plt.tight_layout()
                                st.pyplot(fig_box)
                                plt.close(fig_box)

                            # (d) Scatter/Swarm — 对应 MATLAB swarmchart(explainer)
                            st.markdown("**🐝 SHAP 值散点分布 (swarmchart)**")
                            fig_sw, ax_sw = plt.subplots(figsize=(12, max(3, len(sn_shap)*0.45)))
                            for fi in range(sv.shape[1]):
                                jitter = np.random.normal(0, 0.15, size=len(sv))
                                ax_sw.scatter(sv[:, fi], np.full(len(sv), fi) + jitter,
                                              s=4, alpha=0.4, color=plt.cm.Set2(fi / max(sv.shape[1], 1)))
                            ax_sw.set_yticks(range(len(sn_shap)))
                            ax_sw.set_yticklabels(sn_shap, fontsize=9)
                            ax_sw.set_xlabel('SHAP value')
                            ax_sw.set_title('SHAP 值散点分布')
                            ax_sw.axvline(0, color='gray', lw=0.8)
                            ax_sw.grid(axis='x', alpha=0.3)
                            plt.tight_layout()
                            st.pyplot(fig_sw)
                            plt.close(fig_sw)

                            # 数值汇总
                            st.markdown("**📋 SHAP 全局汇总 (各特征平均绝对 SHAP 值)**")
                            for name, val in zip(sn_shap, mean_abs):
                                st.write(f"  {name}: {val:.6f}")

        elif S.deg_data and not HAS_FLF:
            st.error("❌ feature_level_fusion 模块未找到")
        else:
            st.warning("⚠️ 请先在左侧上传 XJTU-SY 数据文件")

    # ─── 退化 Tab 4: 健康指标 ─────────────────────────────
    with deg_tabs[3]:
        st.info("💡 基于快速谱相关（FSC）、Wasserstein 距离（WD1）和 LR 整流技术构建健康指标")
        if S.deg_data and HAS_HI:
            d = S.deg_data

            st.subheader("当前可用指标：融合信号 RMS")
            fig7, ax7 = plt.subplots(figsize=(12, 4))
            ax7.plot(d['rms_fused'], color='#4CAF50', linewidth=1.5, label='融合 RMS')
            ax7.fill_between(range(len(d['rms_fused'])),
                             d['rms_fused'] * 0.95, d['rms_fused'] * 1.05,
                             alpha=0.1, color='#4CAF50')
            ax7.set_xlabel('采样序号')
            ax7.set_ylabel('RMS (g)')
            ax7.set_title('融合信号 RMS（数据级融合后的健康指标）')
            ax7.legend()
            ax7.grid(True, alpha=0.3)
            st.pyplot(fig7)
            plt.close(fig7)

            col_m1, col_m2, col_m3 = st.columns(3)
            col_m1.metric("融合 RMS 单调性", f"{d['mon_fused']:.3f}")
            col_m2.metric("水平 RMS 单调性", f"{calculate_monotonicity(d['rms_h']):.3f}")
            col_m3.metric("竖直 RMS 单调性", f"{calculate_monotonicity(d['rms_v']):.3f}")

            st.divider()

            st.subheader("🔬 FSC-Wasserstein 健康指标")
            st.info("💡 FSC-WD 健康指标的构建和实时展示已移至「🔗 数据级融合」Tab。如需构建，请前往该 Tab 操作。")

            if S.fsc_lr_wdsc is not None:
                fig8, ax8 = plt.subplots(figsize=(12, 5))
                ax8.plot(S.fsc_rms_norm, label='融合 RMS (归一化)', color='#2196F3',
                         linewidth=1.2, marker='o', markersize=2)
                ax8.plot(S.fsc_lr_wdsc, label='LR-FSCW (归一化)', color='#F44336',
                         linewidth=1.5, marker='s', markersize=2)
                ax8.set_xlabel('采样序号')
                ax8.set_ylabel('归一化健康指标')
                ax8.set_title('FSC-Wasserstein 健康指标 vs 融合 RMS')
                ax8.legend(fontsize=12)
                ax8.grid(True, alpha=0.3)
                st.pyplot(fig8)
                plt.close(fig8)

                col_q1, col_q2, col_q3 = st.columns(3)
                col_q1.metric("LR-FSCW 单调性", f"{calculate_monotonicity(S.fsc_lr_wdsc):.3f}")
                col_q2.metric("融合 RMS 单调性", f"{calculate_monotonicity(S.fsc_rms_norm):.3f}")
                col_q3.metric("原始 WDSC 单调性", f"{calculate_monotonicity(S.fsc_wdsc):.3f}")
            else:
                st.warning("⚠️ 尚未构建 FSC-WD 指标，请先在「🔗 数据级融合」Tab 中点击构建")
        elif S.deg_data and not HAS_HI:
            st.error("❌ health_indicators 模块未找到，请确保 utils/health_indicators.py 存在")
        else:
            st.warning("⚠️ 请先上传数据")

    # ─── 退化 Tab 5: 阶段划分 ─────────────────────────────
    with deg_tabs[4]:
        st.info("💡 基于马尔科夫回归（MHMMR）+ BIC + 拐点检测的健康阶段自适应划分")
        if S.deg_data and HAS_MHMMR:
            d = S.deg_data

            hi_source = st.radio("健康指标来源",
                                  ['融合 RMS', 'FSC-WD (如已构建)', '原始 WDSC'],
                                  horizontal=True, key='hi_source_radio')

            if hi_source == '融合 RMS':
                hi = normalize_minmax(d['rms_fused'])
            elif hi_source == 'FSC-WD (如已构建)' and S.fsc_lr_wdsc is not None:
                hi = S.fsc_lr_wdsc
            elif hi_source == '原始 WDSC' and S.fsc_wdsc is not None:
                hi = normalize_minmax(S.fsc_wdsc)
            else:
                st.warning("⚠️ 请先在「🔗 数据级融合」Tab 构建 FSC-WD 指标")
                hi = normalize_minmax(d['rms_fused'])

            # XJTU-SY: 每个采样间隔 = 1 分钟
            time_axis = np.arange(len(hi)) / 60.0  # 小时

            st.subheader("MHMMR 参数设置")
            col_mm1, col_mm2, col_mm3 = st.columns(3)
            k_max = col_mm1.slider("最大状态数 K_max", 2, 8, 6)
            poly_deg = col_mm2.slider("多项式阶数 p", 0, 3, 1, help="0=常数, 1=线性, 2=二次")
            n_em = col_mm3.slider("EM 尝试次数", 1, 20, 5, help="多次尝试取最优，越多越稳定但越慢")

            if st.button("🚀 执行 MHMMR 阶段划分", type="primary", key='mhmmr_btn'):
                st.toast("开始 MHMMR 建模...", icon="🧠")
                progress_mh = st.progress(0, "BIC 模型选择...")

                def mhmmr_progress(p, msg):
                    progress_mh.progress(min(p, 1.0), msg)

                best_k, all_models, bic_values = select_best_k(
                    time_axis, hi,
                    k_range=range(1, k_max + 1),
                    p=poly_deg, total_em_tries=n_em,
                    homoskedastic=True, verbose=False,
                    progress_cb=mhmmr_progress)
                if best_k > 4:
                    best_k = 4
                progress_mh.progress(1.0, f"✅ 最优 K={best_k}")

                S.mhmmr_model = all_models.get(best_k)
                S.mhmmr_best_k = best_k
                S.mhmmr_bic = bic_values
                S.mhmmr_all_models = all_models
                S.mhmmr_hi = hi
                S.mhmmr_time = time_axis

                # ── 从阶段划分中自动提取 Xp, Xf, L_max ──
                _mhmmr = all_models.get(best_k)
                _stages = divide_stages(hi, _mhmmr['stats']['klas'], time_axis)
                if len(_stages) >= 2:
                    # 健康阶段 = 均值最小的阶段（divide_stages 已按均值排序，第0个）
                    _healthy = _stages[0]
                    _non_healthy = _stages[1:]

                    # L_max = 非健康阶段中最长阶段的持续时间
                    _max_duration = max(s['duration_h'] for s in _non_healthy)
                    S.mhmmr_L_max = _max_duration

                    # Xp = 健康阶段结束时的退化量（用平滑值插值）
                    _t_boundary_1 = _healthy['end_time']
                    S.mhmmr_Xp = float(np.interp(_t_boundary_1, time_axis, hi))

                    # Xf = 第二阶段结束时的退化量（退化阶段→失效阶段的分界）
                    if len(_stages) >= 3:
                        _t_boundary_2 = _stages[1]['end_time']
                    else:
                        _t_boundary_2 = _non_healthy[-1]['end_time']
                    S.mhmmr_Xf = float(np.interp(_t_boundary_2, time_axis, hi))

                    S.mhmmr_stages = _stages
                    st.toast(f"已提取: Xp={S.mhmmr_Xp:.4f}, Xf={S.mhmmr_Xf:.4f}, L_max={S.mhmmr_L_max:.4f}h", icon="📐")

            if S.mhmmr_model is not None:
                model = S.mhmmr_model
                K = S.mhmmr_best_k

                st.subheader("BIC 模型选择")
                fig10, ax10 = plt.subplots(figsize=(10, 4))
                k_vals = list(range(1, len(S.mhmmr_bic) + 1))
                ax10.plot(k_vals, S.mhmmr_bic, 'o-', color='#2196F3', linewidth=2)
                ax10.axvline(K, color='#F44336', linestyle='--', linewidth=1.5, label=f'最优 K={K}')
                ax10.set_xlabel('状态数 K')
                ax10.set_ylabel('BIC')
                ax10.set_title('BIC 选择最优状态数')
                ax10.legend()
                ax10.grid(True, alpha=0.3)
                st.pyplot(fig10)
                plt.close(fig10)

                st.subheader(f"MHMMR 阶段划分结果 (K={K})")
                stats = model['stats']
                klas = stats['klas']
                tau_tk = stats['tau_tk']
                t = S.mhmmr_time
                y = S.mhmmr_hi

                stage_colors = ['#00BCD4', '#FFC107', '#F44336', '#9C27B0', '#4CAF50', '#FF5722', '#3F51B5']

                fig11, (ax11a, ax11b) = plt.subplots(2, 1, figsize=(12, 8), sharex=True,
                                                       gridspec_kw={'height_ratios': [3, 1]})
                ax11a.plot(t, y, color='#9E9E9E', linewidth=1.5, label='健康指标')
                transition_pts = np.where(np.diff(klas) != 0)[0]
                for tp in transition_pts:
                    ax11a.axvline(t[tp], color='black', linestyle='--', linewidth=1, alpha=0.6)

                all_bounds = [0] + list(transition_pts) + [len(t) - 1]
                for seg_i in range(len(all_bounds) - 1):
                    s0, s1 = all_bounds[seg_i], all_bounds[seg_i + 1]
                    color = stage_colors[seg_i % len(stage_colors)]
                    ax11a.fill_between(t[s0:s1 + 1], 0, 1, alpha=0.08, color=color, label=f'阶段 {seg_i + 1}')
                    if stats['regressors'] is not None:
                        ax11a.plot(t[s0:s1 + 1], stats['regressors'][s0:s1 + 1, 0], color=color, linewidth=2.5)

                ax11a.set_ylabel('归一化健康指标')
                ax11a.set_title(f'MHMMR 健康阶段划分 (K={K})')
                ax11a.legend(loc='upper left', fontsize=9)
                ax11a.grid(True, alpha=0.3)
                ax11a.set_ylim(-0.05, 1.1)

                for k in range(K):
                    ax11b.fill_between(t, 0, tau_tk[:, k], alpha=0.5,
                                        color=stage_colors[k % len(stage_colors)], label=f'状态 {k + 1}')
                ax11b.set_xlabel('时间 (小时)')
                ax11b.set_ylabel('状态概率')
                ax11b.set_title('平滑后验概率')
                ax11b.legend(loc='upper right', fontsize=9)
                ax11b.grid(True, alpha=0.3)
                ax11b.set_ylim(0, 1)
                plt.tight_layout()
                st.pyplot(fig11)
                plt.close(fig11)

                st.subheader("状态转移概率矩阵")
                fig12, ax12 = plt.subplots(figsize=(6, 5))
                im12 = ax12.imshow(model['trans_mat'], cmap='Blues', vmin=0, vmax=1)
                for i in range(K):
                    for j in range(K):
                        ax12.text(j, i, f'{model["trans_mat"][i, j]:.3f}',
                                   ha='center', va='center', fontsize=11,
                                   color='white' if model['trans_mat'][i, j] > 0.5 else 'black')
                ax12.set_xlabel('目标状态')
                ax12.set_ylabel('起始状态')
                ax12.set_title('转移概率矩阵 A')
                ax12.set_xticks(range(K))
                ax12.set_yticks(range(K))
                ax12.set_xticklabels([f'S{k + 1}' for k in range(K)])
                ax12.set_yticklabels([f'S{k + 1}' for k in range(K)])
                plt.colorbar(im12, ax=ax12)
                st.pyplot(fig12)
                plt.close(fig12)

                st.subheader("阶段统计")
                # 使用 divide_stages 获取标准化的阶段信息
                if S.get('mhmmr_stages') is not None:
                    _stages_display = S.mhmmr_stages
                    for s in _stages_display:
                        st.markdown(
                            f"**{s['name']}** (状态 {s['state_id']}): "
                            f"{s['n_points']} 个采样点, "
                            f"持续约 {s['duration_h']:.1f} 小时, "
                            f"指标范围 [{s['mean_hi'] - s['std_hi']:.3f}, {s['mean_hi'] + s['std_hi']:.3f}], "
                            f"均值={s['mean_hi']:.3f}")
                else:
                    for k in range(K):
                        mask = klas == (k + 1)
                        n_pts = np.sum(mask)
                        if n_pts > 0:
                            duration = t[mask][-1] - t[mask][0] if n_pts > 1 else 0
                            st.markdown(
                                f"**阶段 {k + 1}**: {n_pts} 个采样点, "
                                f"持续约 {duration:.1f} 小时, "
                                f"指标范围 [{y[mask].min():.3f}, {y[mask].max():.3f}]")

                # ── 从阶段划分自动提取的维护参数 ──
                if S.get('mhmmr_Xp') is not None:
                    st.divider()
                    st.subheader("📐 自动提取的维护参数")
                    col_px, col_fx, col_lmax = st.columns(3)
                    col_px.metric("退化预警阈值 Xp", f"{S.mhmmr_Xp:.4f}",
                                  help="健康阶段结束时的退化量，到达此值触发预防性维修")
                    col_fx.metric("失效阈值 Xf", f"{S.mhmmr_Xf:.4f}",
                                  help="退化阶段结束时的退化量，到达此值系统失效")
                    col_lmax.metric("最大阶段持续时间 L_max", f"{S.mhmmr_L_max:.4f} h",
                                    help="非健康阶段中最长阶段的持续时间")

                    st.caption(
                        f"定义：Xp 为阶段划分中第一阶段（健康阶段）结束时的 y 值；"
                        f"Xf 为下一阶段结束时的 y 值；"
                        f"L_max 为非健康阶段中最长阶段的持续时间。")

                    if st.button("📥 自动填入维护策略参数", type="primary", key='fill_maint_params',
                                  help="将 Xp、Xf、L_max 自动填入「维护策略」Tab 的维护阈值参数"):
                        S._fill_Xp = float(S.mhmmr_Xp)
                        S._fill_Xf = float(S.mhmmr_Xf)
                        S._fill_L_max = float(S.mhmmr_L_max)
                        S._fill_pending_thresholds = True
                        st.success(
                            f"✅ 已填入: Xp={S.mhmmr_Xp:.4f}, "
                            f"Xf={S.mhmmr_Xf:.4f}, "
                            f"L_max={S.mhmmr_L_max:.4f}h。"
                            f"请切换到「🔧 维护策略」Tab 查看。")
                        st.rerun()
        elif S.deg_data and not HAS_MHMMR:
            st.error("❌ mhmmr 模块未找到，请确保 utils/mhmmr.py 存在")
        else:
            st.warning("⚠️ 请先上传数据")

    # ─── 退化 Tab 6: 维护策略 ─────────────────────────────
    with deg_tabs[5]:
        st.info("💡 基于 Gamma 过程描述退化过程，以单位时间维修费用为优化目标确定最优维护策略")

        # 导入维护策略模块
        try:
            from utils.maintenance import (
                GammaProcessParams, estimate_gamma_params,
                strategy_risk_based, strategy_reliability_drop,
                strategy_equal_interval, compare_strategies,
                reliability_curve, failure_prob
            )
            HAS_MAINT = True
        except ImportError:
            HAS_MAINT = False

        if S.deg_data and HAS_MAINT:
            d = S.deg_data

            # ── 延迟填充：在 widget 创建前执行待处理的参数填入 ──
            if S.get('_fill_pending_thresholds'):
                S.gamma_Xp = S._fill_Xp
                S.gamma_Xf = S._fill_Xf
                S.gamma_L_max = S._fill_L_max
                # 同步更新 number_input 的 widget key，否则 widget 缓存的旧值会覆盖
                S.gamma_xp_input = S._fill_Xp
                S.gamma_xf_input = S._fill_Xf
                S.gamma_lmax_input = S._fill_L_max
                S._fill_pending_thresholds = False
            if S.get('_fill_pending_gamma'):
                S.gamma_alpha = max(S._fill_alpha, 0.1)
                S.gamma_u = max(S._fill_u, 0.01)
                # 同步更新 number_input 的 widget key
                S.gamma_alpha_input = S.gamma_alpha
                S.gamma_u_input = S.gamma_u
                S._fill_pending_gamma = False

            # ── 健康指标选择 ──
            hi_src_mt = st.radio("退化指标来源",
                                  ['融合 RMS', 'FSC-WD (如已构建)', 'MHMMR 平滑'],
                                  horizontal=True, key='hi_src_mt')
            if hi_src_mt == '融合 RMS':
                from utils.health_indicators import normalize_minmax
                mt_hi = normalize_minmax(d['rms_fused'])
            elif hi_src_mt == 'FSC-WD (如已构建)' and S.fsc_lr_wdsc is not None:
                from utils.health_indicators import normalize_minmax
                mt_hi = S.fsc_lr_wdsc
            elif hi_src_mt == 'MHMMR 平滑' and S.mhmmr_model is not None:
                mt_hi = S.mhmmr_model['stats']['smoothed']
            else:
                from utils.health_indicators import normalize_minmax
                mt_hi = normalize_minmax(d['rms_fused'])

            mt_time = np.arange(len(mt_hi)) / 60.0  # XJTU-SY: 1min/点 → 小时

            # ── XJTU-SY 工况预设 ──
            from utils.maintenance import XJTU_SY_PRESETS
            st.subheader("📌 XJTU-SY 工况预设")
            preset_options = ['手动输入'] + sorted(XJTU_SY_PRESETS.keys())
            selected_preset = st.selectbox("选择工况（自动填入参数）",
                                            preset_options, key='preset_sel')

            if selected_preset != '手动输入':
                p = XJTU_SY_PRESETS[selected_preset]
                S._fill_alpha = float(p['alpha'])
                S._fill_u = float(p['u'])
                S._fill_Xf = float(p['Xf'])
                S._fill_Xp = float(p['Xp'])
                S._fill_L_max = float(p['E_Lp'])  # 外部模块仍用 E_Lp
                S.gamma_D_target = float(p['D_target'])
                S.gamma_d_target_input = S.gamma_D_target  # 同步 widget key
                S._fill_pending_thresholds = True
                S._fill_pending_gamma = True
                st.info(f"已载入 **{selected_preset}** ({p['label']}): "
                        f"α={p['alpha']}, u={p['u']}, "
                        f"Xf={p['Xf']:.4f}, Xp={p['Xp']:.4f}, L_max={p['E_Lp']:.4f}")
                st.rerun()

            # ── 首次加载时，用健康指标百分位数初始化 Xf/Xp 默认值 ──
            if S.gamma_Xf is None:
                st.session_state.gamma_Xf = float(np.percentile(mt_hi, 90))
            if S.gamma_Xp is None:
                st.session_state.gamma_Xp = float(np.percentile(mt_hi, 60))

            # ── MHMMR 阶段划分结果（展示 + 一键填入）──
            if S.get('mhmmr_Xp') is not None:
                st.subheader("📐 MHMMR 阶段划分提取的参数")
                col_mp, col_mf, col_ml = st.columns(3)
                col_mp.metric("Xp（退化预警阈值）", f"{S.mhmmr_Xp:.4f}")
                col_mf.metric("Xf（失效阈值）", f"{S.mhmmr_Xf:.4f}")
                col_ml.metric("L_max（最大阶段持续时间）", f"{S.mhmmr_L_max:.4f} h")
                if st.button("📥 应用 MHMMR 参数到维护策略", key='apply_mhmmr_to_gamma',
                              help="将 MHMMR 阶段划分提取的阈值填入下方维护阈值参数输入框"):
                    # 设置标记位，下次脚本执行时在 widget 创建前填入
                    S._fill_Xp = float(S.mhmmr_Xp)
                    S._fill_Xf = float(S.mhmmr_Xf)
                    S._fill_L_max = float(S.mhmmr_L_max)
                    S._fill_pending_thresholds = True
                    st.toast(
                        f"✅ 维护阈值已填入: Xp={S.mhmmr_Xp:.4f}, "
                        f"Xf={S.mhmmr_Xf:.4f}, L_max={S.mhmmr_L_max:.4f}h", icon="✅")
                    st.rerun()

            # ── 自动估计 Gamma 过程参数 (α, u) ──
            if st.button("🔍 重新估计 Gamma 参数 (α, u)", key='auto_gamma_btn',
                          help="基于当前健康指标数据，用最大似然估计(MLE)重新估计"):
                alpha_est, u_est = estimate_gamma_params(mt_time, mt_hi)
                # 设置标记位，下次脚本执行时在 widget 创建前填入
                S._fill_alpha = alpha_est
                S._fill_u = u_est
                S._fill_pending_gamma = True
                st.toast(f"✅ 估计完成: α={alpha_est:.2f}, u={u_est:.2f}", icon="✅")
                st.rerun()

            # ═══ Gamma 过程参数（仅 α 和 u）═══
            st.subheader("⚙️ Gamma 过程参数")
            col_g1, col_g2 = st.columns(2)
            alpha_in = col_g1.number_input(
                "形状参数 α", 0.01, 500.0,
                value=st.session_state.gamma_alpha,
                step=0.5, key='gamma_alpha_input',
                help="Gamma 过程形状参数，控制退化增量分布的偏度")
            # widget 值变化时回写 session_state
            st.session_state.gamma_alpha = alpha_in

            u_in = col_g2.number_input(
                "尺度参数 u", 0.01, 500.0,
                value=st.session_state.gamma_u,
                step=1.0, key='gamma_u_input',
                help="Gamma 过程尺度参数，控制单位时间退化增量的期望值")
            st.session_state.gamma_u = u_in

            # ═══ 维护阈值参数 ═══
            st.subheader("📏 维护阈值参数")
            col_t1, col_t2, col_t3 = st.columns(3)
            L_max_in = col_t1.number_input(
                "最大阶段持续时间 L_max (h)", 0.01, 100.0,
                value=st.session_state.gamma_L_max,
                step=0.01, key='gamma_lmax_input',
                help="非健康阶段中最长阶段的持续时间，用于设定检测/维修的时间窗口")
            st.session_state.gamma_L_max = L_max_in

            Xf_in = col_t2.number_input(
                "失效阈值 Xf", 0.01, 1.0,
                value=st.session_state.gamma_Xf,
                step=0.01, key='gamma_xf_input',
                help="默认取健康指标 90 分位数")
            st.session_state.gamma_Xf = Xf_in

            Xp_in = col_t3.number_input(
                "退化预警阈值 Xp", 0.01, 1.0,
                value=st.session_state.gamma_Xp,
                step=0.01, key='gamma_xp_input',
                help="默认取健康指标 60 分位数")
            st.session_state.gamma_Xp = Xp_in

            st.subheader("💰 维修成本参数 (CNY)")
            col_c1, col_c2, col_c3 = st.columns(3)
            C_c_in = col_c1.number_input("单次检测成本 C_c", 0, 100000, 1300, step=100)
            C_p_in = col_c2.number_input("预防性维修成本 C_p", 0, 500000, 28000, step=1000)
            C_f_in = col_c3.number_input("故障后维修成本 C_f", 0, 1000000, 60000, step=1000)

            D_target_in = st.number_input(
                "目标故障概率下降量 D_target", 0.001, 0.1,
                value=float(st.session_state.get('gamma_D_target', 0.01) or 0.01),
                step=0.001, format="%.3f", key='gamma_d_target_input',
                help="每次检测时允许的故障概率增量，范围 0.001 ~ 0.1")
            st.session_state.gamma_D_target = D_target_in

            # ── 执行按钮 ──
            if st.button("🚀 执行维护策略优化", type="primary", key='maint_btn'):
                st.toast("正在计算三种维护策略...", icon="🔧")

                params = GammaProcessParams(
                    alpha=alpha_in, u=u_in, Xf=Xf_in, Xp=Xp_in, E_Lp=L_max_in,
                    C_c=C_c_in, C_p=C_p_in, C_f=C_f_in
                )

                results = compare_strategies(params, mt_time, mt_hi, D_target_in)
                S.maint_results = results
                S.maint_params = params
                S.maint_hi = mt_hi
                S.maint_time = mt_time

            # ── 结果展示 ──
            if S.get('maint_results') is not None:
                results = S.maint_results
                params = S.maint_params
                t = S.maint_time
                y = S.maint_hi

                # ── 可靠度曲线 ──
                st.subheader("📊 可靠度曲线")
                fig_rc, ax_rc = plt.subplots(figsize=(10, 4))
                t_curve, R_curve = reliability_curve(params.alpha, params.u, params.Xf, t[-1])
                ax_rc.plot(t_curve, R_curve, 'b-', linewidth=2)
                ax_rc.axhline(1 - D_target_in, color='orange', linestyle='--', alpha=0.7,
                              label=f'R = {1-D_target_in:.3f}')
                ax_rc.axvline(params.E_Lp, color='green', linestyle='--', alpha=0.7,
                              label=f'L_max = {params.E_Lp:.2f}h')
                ax_rc.set_xlabel('时间 (h)')
                ax_rc.set_ylabel('可靠度 R(t)')
                ax_rc.set_title(f'Gamma 退化过程可靠度 (α={params.alpha:.1f}, u={params.u:.1f})')
                ax_rc.legend()
                ax_rc.grid(True, alpha=0.3)
                st.pyplot(fig_rc)
                plt.close(fig_rc)

                # ── 三策略对比卡片 ──
                st.subheader("🔧 三种维护策略对比")
                col_s1, col_s2, col_s3 = st.columns(3)

                for col, (key, res) in zip([col_s1, col_s2, col_s3], results.items()):
                    with col:
                        st.markdown(f"**{res.strategy_name}**")
                        st.metric("单位时间费用 C_u", f"{res.unit_cost:,.0f} CNY/h")
                        st.metric("检测次数 N", res.N)
                        if res.maintenance_type == 'preventive':
                            st.success(f"✅ 预防性维修 (Xp={params.Xp:.3f})")
                        elif res.maintenance_type == 'failure':
                            st.error(f"⚠️ 故障后维修 (Xf={params.Xf:.3f})")
                        else:
                            st.info("—")
                        st.caption(f"总费用: {res.total_cost:,.0f} CNY | "
                                   f"运行: {res.T:.2f}h | "
                                   f"退化: {res.final_degradation:.3f}")

                # ── 最优策略标注 ──
                best_key = min(results, key=lambda k: results[k].unit_cost)
                best = results[best_key]
                st.success(f"🏆 **最优策略**: {best.strategy_name}，"
                           f"单位时间费用 C_u = **{best.unit_cost:,.0f} CNY/h**")

                # ── 退化轨迹 + 检测点图 ──
                st.subheader("📈 退化轨迹与检测点")
                fig_mt, axes_mt = plt.subplots(1, 3, figsize=(16, 5), sharey=True)

                colors = ['#2196F3', '#FF9800', '#4CAF50']
                for ax, (key, res), color in zip(axes_mt, results.items(), colors):
                    ax.plot(t, y, color='#9E9E9E', linewidth=1.2, label='退化轨迹')
                    ax.axhline(params.Xf, color='red', linestyle='-', linewidth=1, alpha=0.7, label='Xf')
                    ax.axhline(params.Xp, color='orange', linestyle='--', linewidth=1, alpha=0.7, label='Xp')

                    if res.inspections:
                        insp_t = [ins.time for ins in res.inspections]
                        insp_d = [ins.degradation for ins in res.inspections]
                        ax.plot(insp_t, insp_d, 'o-', color=color, linewidth=2,
                                markersize=6, label='检测点')

                    ax.set_xlabel('时间 (h)')
                    ax.set_title(res.strategy_name, fontsize=11)
                    ax.legend(fontsize=8)
                    ax.grid(True, alpha=0.3)

                axes_mt[0].set_ylabel('退化量')
                plt.tight_layout()
                st.pyplot(fig_mt)
                plt.close(fig_mt)

                # ── 详细检测记录 ──
                st.subheader("📋 详细检测记录")
                for key, res in results.items():
                    with st.expander(f"{res.strategy_name} — {res.N} 次检测"):
                        if res.inspections:
                            import pandas as pd
                            df_ins = pd.DataFrame([
                                {
                                    '序号': i + 1,
                                    '检测时间 (h)': f'{ins.time:.4f}',
                                    '检测间隔 (h)': f'{ins.interval:.4f}',
                                    '累计退化量': f'{ins.degradation:.4f}',
                                    '状态': ('⚠️ 超Xf' if ins.degradation >= params.Xf
                                            else ('🔧 超Xp' if ins.degradation >= params.Xp
                                                  else '✅ 正常'))
                                }
                                for i, ins in enumerate(res.inspections)
                            ])
                            st.dataframe(df_ins, use_container_width=True, hide_index=True)

                # ── 费用构成对比 ──
                st.subheader("💰 费用构成对比")
                fig_cost, ax_cost = plt.subplots(figsize=(8, 4))
                strategies = [r.strategy_name for r in results.values()]
                cost_detect = [r.N * params.C_c for r in results.values()]
                cost_prevent = [r.P_p * params.C_p for r in results.values()]
                cost_failure = [r.P_f * params.C_f for r in results.values()]
                unit_costs = [r.unit_cost for r in results.values()]

                x_pos = np.arange(len(strategies))
                w = 0.25
                ax_cost.bar(x_pos - w, cost_detect, w, label='检测费用', color='#2196F3')
                ax_cost.bar(x_pos, cost_prevent, w, label='预防维修', color='#FF9800')
                ax_cost.bar(x_pos + w, cost_failure, w, label='故障维修', color='#F44336')

                ax_cost2 = ax_cost.twinx()
                ax_cost2.plot(x_pos, unit_costs, 'kD-', markersize=8, linewidth=2, label='C_u')
                for i, cu in enumerate(unit_costs):
                    ax_cost2.annotate(f'{cu:,.0f}', (x_pos[i], cu),
                                      textcoords="offset points", xytext=(0, 10),
                                      ha='center', fontsize=10)

                ax_cost.set_xticks(x_pos)
                ax_cost.set_xticklabels([s[:6] for s in strategies], fontsize=9)
                ax_cost.set_ylabel('费用 (CNY)')
                ax_cost2.set_ylabel('C_u (CNY/h)')
                ax_cost.set_title('三种策略费用构成')
                ax_cost.legend(loc='upper left', fontsize=9)
                ax_cost2.legend(loc='upper right', fontsize=9)
                ax_cost.grid(True, alpha=0.3, axis='y')
                st.pyplot(fig_cost)
                plt.close(fig_cost)

        elif S.deg_data and not HAS_MAINT:
            st.error("❌ maintenance 模块未找到，请确保 utils/maintenance.py 存在")
        else:
            st.warning("⚠️ 请先上传数据")


# ── 页脚 ──
st.divider()
if app_mode == '故障诊断':
    st.caption("轴承故障诊断可视化学习平台 · Streamlit 增强版 · 支持 15+ 种模型 · 14 个可视化面板 · AI 智能助手 · 适配 CWRU 数据集")
else:
    st.caption("轴承性能退化评估平台 · 数据级融合 · 健康指标 · 阶段划分 · 维护策略 · 适配 XJTU-SY 数据集")
