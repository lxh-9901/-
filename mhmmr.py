"""
MHMMR (Multivariate Hidden Markov Model Regression) — Python 实现
=================================================================
完整翻译自 Faicel Chamroukhi 的 MATLAB 版本，并增加：
  - BIC 拐点检测（下降率 + 曲率 + 角度差 三法投票）
  - 退化起始点精确定位（二阶导数拐点 + 多项式精修 + 统计验证）
  - 健康阶段自适应划分

对应 MATLAB 文件：
  - learn_mhmmr.m      → learn_mhmmr()
  - init_mhmmr.m        → _init_mhmmr()
  - forwards_backwards.m→ _forwards_backwards()
  - designmatrix.m      → design_matrix()
  - MAP.m               → map_estimate()
  - normalise.m         → _normalise()
  - mk_stochastic.m     → _mk_stochastic()
  - hmm_process.m       → _hmm_process()

请引用：
  Chamroukhi & Nguyen, "Model-Based Clustering and Classification of
  Functional Data", WIREs DMKD, 2018. DOI: 10.1002/widm.1298
  Trabelsi et al., "An unsupervised approach for automatic activity
  recognition based on Hidden Markov Model Regression", IEEE TASE, 2013.
"""
import numpy as np
from copy import deepcopy


# ════════════════════════════════════════════════════════════
#  基础工具函数
# ════════════════════════════════════════════════════════════

def _normalise(M):
    """归一化，使元素和为 1（对应 normalise.m）"""
    M = np.asarray(M, dtype=float)
    c = M.sum()
    d = c if c != 0 else 1.0
    return M / d, c


def _mk_stochastic(T):
    """使矩阵成为随机矩阵（行和为 1，对应 mk_stochastic.m）"""
    T = np.asarray(T, dtype=float).copy()
    if T.ndim == 1:
        return _normalise(T)[0]
    S = T.sum(axis=1, keepdims=True)
    S[S == 0] = 1.0
    return T / S


def design_matrix(x, p):
    """构建多项式回归设计矩阵（对应 designmatrix.m）

    Parameters
    ----------
    x : 1-D array, 时间轴
    p : int, 多项式阶数

    Returns
    -------
    X : (n, p+1) array, 设计矩阵 X = [1, x, x^2, ..., x^p]
    """
    x = np.asarray(x, dtype=float).ravel()
    n = len(x)
    X = np.zeros((n, p + 1))
    for i in range(p + 1):
        X[:, i] = x ** i
    return X


def map_estimate(post_probs):
    """MAP 估计（对应 MAP.m）

    Parameters
    ----------
    post_probs : (n, K) array, 后验概率

    Returns
    -------
    klas : (n,) int array, 类别标签 (1-based)
    Z : (n, K) binary array, 硬分配矩阵
    """
    post_probs = np.asarray(post_probs, dtype=float)
    n, K = post_probs.shape
    klas = np.argmax(post_probs, axis=1) + 1  # 1-based
    Z = np.zeros((n, K))
    Z[np.arange(n), klas - 1] = 1.0
    return klas, Z


# ════════════════════════════════════════════════════════════
#  前向-后向算法
# ════════════════════════════════════════════════════════════

def _forwards_backwards(prior, trans_mat, f_tk):
    """前向-后向算法（对应 forwards_backwards.m）

    Parameters
    ----------
    prior : (K,) array, 初始概率
    trans_mat : (K, K) array, 转移矩阵 trans_mat[l,k] = P(z_t=k|z_{t-1}=l)
    f_tk : (T, K) array, 观测密度 f(y_t|z_t=k)

    Returns
    -------
    tau_tk : (T, K) array, 平滑后验概率
    xi_tkl : (T-1, K, K) array, 联合后验概率
    alpha_tk : (T, K) array, 前向概率
    beta_tk : (T, K) array, 后向概率
    loglik : float, 对数似然
    """
    T, K = f_tk.shape
    prior = np.asarray(prior, dtype=float).ravel()

    scale = np.ones(T)
    tau_tk = np.zeros((T, K))
    xi_tkl = np.zeros((T - 1, K, K))
    alpha_tk = np.zeros((T, K))
    beta_tk = np.zeros((T, K))

    # 前向
    alpha_tk[0, :] = prior * f_tk[0, :]
    alpha_tk[0, :], scale[0] = _normalise(alpha_tk[0, :])

    for t in range(1, T):
        alpha_tk[t, :], scale[t] = _normalise(
            (alpha_tk[t - 1, :] @ trans_mat) * f_tk[t, :]
        )

    loglik = np.sum(np.log(scale + 1e-300))

    # 后向
    beta_tk[T - 1, :] = 1.0
    tau_tk[T - 1, :] = _normalise(alpha_tk[T - 1, :] * beta_tk[T - 1, :])[0]

    for t in range(T - 2, -1, -1):
        beta_tk[t, :] = _normalise(
            trans_mat @ (beta_tk[t + 1, :] * f_tk[t + 1, :])
        )[0]
        tau_tk[t, :] = _normalise(alpha_tk[t, :] * beta_tk[t, :])[0]
        xi_tkl[t, :, :] = _normalise(
            trans_mat * np.outer(alpha_tk[t, :], beta_tk[t + 1, :] * f_tk[t + 1, :])
        )[0]

    return tau_tk, xi_tkl, alpha_tk, beta_tk, loglik


def _hmm_process(prior, trans_mat, n):
    """马尔可夫链状态序列分布（对应 hmm_process.m）"""
    K = len(prior)
    state_probs = np.zeros((n, K))
    state_probs[0, :] = prior
    for t in range(1, n):
        state_probs[t, :] = trans_mat.T @ state_probs[t - 1, :]
    return state_probs


# ════════════════════════════════════════════════════════════
#  MHMMR 初始化
# ════════════════════════════════════════════════════════════

def _init_mhmmr(X, y, K, homoskedastic, em_try):
    """初始化 MHMMR 参数（对应 init_mhmmr.m）"""
    m, P = X.shape
    d = 1 if y.ndim == 1 else y.shape[1]
    y = y.reshape(-1, d)

    # 转移矩阵掩码（一阶马尔可夫约束）
    Mask = 0.1 * np.eye(K)
    for k in range(K - 1):
        Mask[k, k + 1] = 0.5

    prior = np.zeros(K)
    prior[0] = 1.0

    # 回归参数初始化
    reg_param = _init_regressors(X, y, K, P, d, homoskedastic, em_try)

    mhmmr = {
        'prior': prior,
        'trans_mat': Mask.copy(),
        'reg_param': reg_param,
        'stats': {'Mask': Mask},
    }
    return mhmmr


def _init_regressors(X, y, K, P, d, homoskedastic, em_try):
    """初始化回归系数（对应 init_mhmmr_regressors.m）"""
    m = len(y)
    betak = np.zeros((P, d, K))
    if homoskedastic:
        sigmak = np.zeros((d, d))
    else:
        sigmak = np.zeros((d, d, K))

    lam = 1e-4 * np.eye(P)

    if em_try == 0:
        # 均匀分段
        zi = max(1, m // K)
        s = np.zeros((d, d))
        for k in range(K):
            i0 = k * zi
            i1 = min((k + 1) * zi, m)
            yk = y[i0:i1]
            Xk = X[i0:i1]
            if len(yk) < P:
                yk = y[i0:i0 + P]
                Xk = X[i0:i0 + P]
            betak[:, :, k] = np.linalg.solve(Xk.T @ Xk + lam, Xk.T @ yk)
            muk = Xk @ betak[:, :, k]
            sk = (yk - muk).T @ (yk - muk)
            if homoskedastic:
                s += sk
                sigmak = s / m
            else:
                sigmak[:, :, k] = sk / max(len(yk), 1)
    else:
        # 随机分段
        Lmin = P + 1
        tk_init = [0]
        K_rem = K
        for k in range(1, K):
            K_rem -= 1
            lo = tk_init[-1] + Lmin
            hi = m - K_rem * Lmin
            if hi <= lo:
                hi = lo + 1
            tk_init.append(np.random.randint(lo, hi))
        tk_init.append(m)

        s = np.zeros((d, d))
        for k in range(K):
            i0 = tk_init[k]
            i1 = min(tk_init[k + 1], m)
            yk = y[i0:i1]
            Xk = X[i0:i1]
            if len(yk) < P:
                yk = y[i0:i0 + P]
                Xk = X[i0:i0 + P]
            betak[:, :, k] = np.linalg.solve(Xk.T @ Xk + lam, Xk.T @ yk)
            muk = Xk @ betak[:, :, k]
            sk = (yk - muk).T @ (yk - muk)
            if homoskedastic:
                s += sk
                sigmak = s / m
            else:
                sigmak[:, :, k] = sk / max(len(yk), 1)

    return {'betak': betak, 'sigmak': sigmak}


# ════════════════════════════════════════════════════════════
#  MHMMR 核心学习 (EM / Baum-Welch)
# ════════════════════════════════════════════════════════════

def learn_mhmmr(x, y, K, p, total_em_tries=10, homoskedastic=True, verbose=True,
                max_iter=1500, threshold=1e-6):
    """学习 MHMMR 模型（对应 learn_mhmmr.m）

    Parameters
    ----------
    x : 1-D array, 时间轴
    y : 1-D array, 观测序列（健康指标）
    K : int, 状态数
    p : int, 多项式阶数
    total_em_tries : int, EM 重复次数
    homoskedastic : bool, 是否同方差
    verbose : bool, 是否输出日志
    max_iter : int, EM 最大迭代次数
    threshold : float, 收敛阈值

    Returns
    -------
    mhmmr : dict, 训练好的 MHMMR 模型
    """
    x = np.asarray(x, dtype=float).ravel()
    y = np.asarray(y, dtype=float).ravel()
    m = len(y)
    d = 1

    X = design_matrix(x, p)
    P = X.shape[1]

    best_loglik = -np.inf
    best_mhmmr = None
    nb_good_try = 0
    total_nb_try = 0

    while nb_good_try < total_em_tries:
        if total_em_tries > 1 and verbose:
            print(f"  EM try #{nb_good_try + 1}")

        total_nb_try += 1

        # 初始化
        mhmmr = _init_mhmmr(X, y, K, homoskedastic, nb_good_try)
        prior = mhmmr['prior'].copy()
        trans_mat = mhmmr['trans_mat'].copy()
        Mask = mhmmr['stats']['Mask'].copy()
        betak = mhmmr['reg_param']['betak'].copy()
        sigmak = mhmmr['reg_param']['sigmak'].copy()

        iter_num = 0
        prev_loglik = -np.inf
        converged = False
        top = 0
        stored_loglik = []
        log_f_tk = np.zeros((m, K))

        # EM 迭代
        while iter_num <= max_iter and not converged:
            # ── E 步：计算观测密度 ──
            for k in range(K):
                mk = X @ betak[:, :, k]
                if homoskedastic:
                    sk = sigmak
                else:
                    sk = sigmak[:, :, k]
                diff = (y.reshape(-1, d) - mk)
                if d == 1:
                    sk_val = sk.ravel()[0] if sk.size == 1 else sk[0, 0]
                    sk_val = max(sk_val, 1e-10)
                    z = (diff ** 2) / sk_val
                    mahalanobis = z.ravel()
                    denom = np.sqrt(2 * np.pi * sk_val)
                else:
                    sk_inv = np.linalg.pinv(sk)
                    z = diff @ sk_inv * diff
                    mahalanobis = z.sum(axis=1)
                    denom = (2 * np.pi) ** (d / 2) * np.sqrt(max(np.linalg.det(sk), 1e-30))
                log_f_tk[:, k] = -np.log(max(denom, 1e-300)) - 0.5 * mahalanobis

            log_f_tk = np.clip(log_f_tk, np.log(1e-300), np.log(1e300))
            f_tk = np.exp(log_f_tk)

            # 前向-后向
            tau_tk, xi_tkl, alpha_tk, beta_tk, loglik = _forwards_backwards(
                prior, trans_mat, f_tk
            )

            # ── M 步：更新参数 ──
            prior = _normalise(tau_tk[0, :])[0]
            trans_mat = _mk_stochastic(np.sum(xi_tkl, axis=0))
            trans_mat = _mk_stochastic(Mask * trans_mat)

            if homoskedastic:
                s = np.zeros((d, d))

            for k in range(K):
                weights = tau_tk[:, k]
                nk = weights.sum()
                if nk < 1e-10:
                    nk = 1e-10

                Xk = X * np.sqrt(weights)[:, np.newaxis]
                yk = y.reshape(-1, d) * np.sqrt(weights)[:, np.newaxis]

                lam = 1e-5
                bk = np.linalg.solve(Xk.T @ Xk + lam * np.eye(P), Xk.T @ yk)
                betak[:, :, k] = bk

                resid = (y.reshape(-1, d) - X @ bk) * np.sqrt(weights)[:, np.newaxis]
                sk = resid.T @ resid

                if homoskedastic:
                    s += sk
                    sigmak = s / m
                else:
                    sigmak[:, :, k] = sk / nk + lam * np.eye(d)

            iter_num += 1
            loglik += np.log(1e-5)

            if verbose and iter_num % 100 == 0:
                print(f"    Iter {iter_num:4d}  LogLik = {loglik:.4f}")

            # 下降检测
            if prev_loglik - loglik > 1e-4:
                top += 1
                if top >= 10:
                    break

            if np.isfinite(prev_loglik) and np.isfinite(loglik):
                denom_prev = abs(prev_loglik) + 1e-300
                converged = (abs(loglik - prev_loglik) / denom_prev) < threshold
            else:
                converged = False
            stored_loglik.append(loglik)
            prev_loglik = loglik

        # 成功检查
        if betak.size > 0:
            nb_good_try += 1
            total_nb_try = 0
            if loglik > best_loglik:
                mhmmr['prior'] = prior
                mhmmr['trans_mat'] = trans_mat
                mhmmr['reg_param']['betak'] = betak
                mhmmr['reg_param']['sigmak'] = sigmak
                best_mhmmr = deepcopy(mhmmr)
                best_loglik = loglik
        else:
            if total_nb_try > 500:
                print("  Cannot obtain requested number of classes.")
                return None

    mhmmr = best_mhmmr
    if mhmmr is None:
        return None

    # ── 后处理：统计量 ──
    X = design_matrix(x, p)
    tau_tk, xi_tkl, alpha_tk, beta_tk, loglik = _forwards_backwards(
        mhmmr['prior'], mhmmr['trans_mat'],
        _compute_f_tk(X, y, K, d, mhmmr, homoskedastic)
    )

    klas, Zik = map_estimate(tau_tk)

    # 参数向量
    mask = mhmmr['stats']['Mask']
    param_vec = np.concatenate([
        mhmmr['prior'].ravel(),
        mhmmr['trans_mat'][mask != 0].ravel(),
        mhmmr['reg_param']['betak'].ravel(),
        mhmmr['reg_param']['sigmak'].ravel(),
    ])
    nu = len(param_vec)

    # BIC / AIC
    bic = -loglik + nu * np.log(m) / 2
    aic = loglik - nu

    # 状态序列概率
    state_probs = _hmm_process(mhmmr['prior'], mhmmr['trans_mat'], m)

    # 回归器
    regressors = np.zeros((m, d, K))
    for k in range(K):
        regressors[:, :, k] = X @ mhmmr['reg_param']['betak'][:, :, k]

    # 预测概率
    predict_prob = np.zeros((m, K))
    predict_prob[0, :] = mhmmr['prior']
    predict_prob[1:, :] = _mk_stochastic(
        alpha_tk[:-1, :] @ mhmmr['trans_mat']
    )

    predicted = np.zeros((m, d))
    for k in range(K):
        predicted += predict_prob[:, k:k+1] * regressors[:, :, k]

    # 滤波概率
    filter_prob = np.zeros((m, K))
    row_sums = alpha_tk.sum(axis=1, keepdims=True)
    row_sums[row_sums == 0] = 1.0
    filter_prob = alpha_tk / row_sums

    filtered = np.zeros((m, d))
    for k in range(K):
        filtered += filter_prob[:, k:k+1] * regressors[:, :, k]

    # 平滑
    smoothed = np.zeros((m, d))
    for k in range(K):
        smoothed += tau_tk[:, k:k+1] * regressors[:, :, k]

    mhmmr['stats'] = {
        'tau_tk': tau_tk,
        'alpha_tk': alpha_tk,
        'beta_tk': beta_tk,
        'xi_ikl': xi_tkl,
        'f_tk': _compute_f_tk(X, y, K, d, mhmmr, homoskedastic),
        'loglik': loglik,
        'stored_loglik': np.array(stored_loglik),
        'X': X,
        'nu': nu,
        'parameter_vector': param_vec,
        'klas': klas,
        'Zik': Zik,
        'state_probs': state_probs,
        'BIC': bic,
        'AIC': aic,
        'regressors': regressors.squeeze(axis=1) if d == 1 else regressors,
        'predict_prob': predict_prob,
        'predicted': predicted.ravel() if d == 1 else predicted,
        'filter_prob': filter_prob,
        'filtered': filtered.ravel() if d == 1 else filtered,
        'smoothed': smoothed.ravel() if d == 1 else smoothed,
        'Mask': mask,
    }

    if verbose:
        print(f"  K={K}: BIC={bic:.2f}, AIC={aic:.2f}, LogLik={loglik:.2f}")

    return mhmmr


def _compute_f_tk(X, y, K, d, mhmmr, homoskedastic):
    """计算观测密度矩阵 f_tk"""
    m = len(y)
    betak = mhmmr['reg_param']['betak']
    sigmak = mhmmr['reg_param']['sigmak']
    log_f_tk = np.zeros((m, K))

    for k in range(K):
        mk = X @ betak[:, :, k]
        sk = sigmak if homoskedastic else sigmak[:, :, k]
        diff = y.reshape(-1, d) - mk
        if d == 1:
            sk_val = sk.ravel()[0] if sk.size == 1 else sk[0, 0]
            sk_val = max(sk_val, 1e-10)
            mahalanobis = (diff.ravel() ** 2) / sk_val
            denom = np.sqrt(2 * np.pi * sk_val)
        else:
            sk_inv = np.linalg.pinv(sk)
            mahalanobis = np.sum(diff @ sk_inv * diff, axis=1)
            denom = (2 * np.pi) ** (d / 2) * np.sqrt(max(np.linalg.det(sk), 1e-30))
        log_f_tk[:, k] = -np.log(max(denom, 1e-300)) - 0.5 * mahalanobis

    log_f_tk = np.clip(log_f_tk, np.log(1e-300), np.log(1e300))
    return np.exp(log_f_tk)


# ════════════════════════════════════════════════════════════
#  BIC 模型选择 + 拐点检测
# ════════════════════════════════════════════════════════════

def select_best_k(x, y, k_range=None, p=1, total_em_tries=10, homoskedastic=True,
                  verbose=True, progress_cb=None):
    """BIC 模型选择 + 拐点检测确定最优 K（三法投票）

    Parameters
    ----------
    x : 1-D array, 时间轴
    y : 1-D array, 健康指标
    k_range : range 或 list, 搜索范围
    p : int, 多项式阶数
    total_em_tries : int, EM 尝试次数
    homoskedastic : bool, 同方差
    verbose : bool, 输出日志
    progress_cb : callable, 进度回调 f(progress_float, message_str)

    Returns
    -------
    best_k : int, 最优状态数
    all_models : dict, {K: model_dict}
    bic_values : list, 各 K 的 BIC 值
    """
    if k_range is None:
        k_range = range(1, 8)

    k_list = list(k_range)
    n_K = len(k_list)

    all_models = {}
    bic_values = [None] * max(k_list)

    for idx, K in enumerate(k_list):
        if progress_cb:
            progress_cb(idx / n_K, f"BIC: K={K}/{k_list[-1]}")

        model = learn_mhmmr(x, y, K, p, total_em_tries, homoskedastic, verbose)
        if model is not None:
            all_models[K] = model
            bic_values[K - 1] = model['stats']['BIC']

    if progress_cb:
        progress_cb(0.9, "拐点检测中...")

    # 填充缺失值
    bic_arr = []
    valid_k = []
    for K in k_list:
        if bic_values[K - 1] is not None:
            bic_arr.append(bic_values[K - 1])
            valid_k.append(K)

    bic_arr = np.array(bic_arr)
    K_arr = np.array(valid_k)

    if len(bic_arr) < 2:
        return valid_k[0], all_models, bic_values

    # ── 方法 1: BIC 下降率法 ──
    drops = -np.diff(bic_arr)
    with np.errstate(divide='ignore', invalid='ignore'):
        drop_ratios = drops / np.abs(bic_arr[:-1])
        drop_ratios = np.nan_to_num(drop_ratios, nan=0.0)

    elbow_rate_idx = np.where(drop_ratios < 0.05)[0]
    if len(elbow_rate_idx) > 0:
        K_elbow_rate = K_arr[elbow_rate_idx[0] + 1]
    else:
        K_elbow_rate = K_arr[-1]

    # ── 方法 2: 二阶曲率法 ──
    if len(bic_arr) >= 3:
        d1 = np.diff(bic_arr)
        d2 = np.diff(d1)
        peak_idx = np.argmax(np.abs(d2))
        K_elbow_curv = K_arr[peak_idx + 2]  # +1 for diff, +1 for 1-based
    else:
        K_elbow_curv = K_arr[-1]

    # ── 方法 3: 角度差法（归一化斜率跳变）──
    bic_min, bic_max = bic_arr.min(), bic_arr.max()
    bic_range = bic_max - bic_min if bic_max != bic_min else 1.0
    bic_norm = (bic_arr - bic_min) / bic_range

    if len(bic_norm) >= 3:
        slopes = np.diff(bic_norm) / np.diff(K_arr.astype(float))
        angles = np.degrees(np.arctan(slopes))
        angle_diff = np.abs(np.diff(angles))
        angle_diff[angle_diff > 180] = -np.inf
        max_diff_idx = np.argmax(angle_diff)
        K_elbow_angle = K_arr[max_diff_idx + 2]
    else:
        K_elbow_angle = K_arr[-1]

    # 综合决策：取中位数
    candidates = [K_elbow_rate, K_elbow_curv, K_elbow_angle]
    best_k = int(np.round(np.median(candidates)))
    best_k = max(k_list[0], min(best_k, k_list[-1]))

    # 确保 best_k 在 all_models 中
    if best_k not in all_models:
        # 找最近的可用 K
        available = sorted(all_models.keys())
        best_k = min(available, key=lambda k: abs(k - best_k))

    if verbose:
        print(f"  拐点检测: 下降率法 K={K_elbow_rate}, 曲率法 K={K_elbow_curv}, "
              f"角度法 K={K_elbow_angle} → 综合 K*={best_k}")

    if progress_cb:
        progress_cb(1.0, f"✅ 最优 K={best_k}")

    return best_k, all_models, bic_values


# ════════════════════════════════════════════════════════════
#  退化起始点检测
# ════════════════════════════════════════════════════════════

def detect_degradation_onset(y, x, mhmmr, win_ratio=0.05, n_sigma=2.5,
                             smooth_span=5, search_margin_ratio=0.1):
    """基于 MHMMR 状态序列 + 二阶导数拐点 + 统计检验的退化起始点检测

    Parameters
    ----------
    y : 1-D array, 健康指标
    x : 1-D array, 时间轴（小时）
    mhmmr : dict, 训练好的 MHMMR 模型
    win_ratio : float, 滑动窗口比例
    n_sigma : float, 统计检验阈值
    smooth_span : int, 平滑窗口
    search_margin_ratio : float, 搜索范围扩展比例

    Returns
    -------
    onset_idx : int, 退化起始点索引
    onset_time : float, 退化起始时间
    confidence : float, 检测置信度 [0, 1]
    """
    y = np.asarray(y, dtype=float).ravel()
    x = np.asarray(x, dtype=float).ravel()
    L = len(y)
    klas = mhmmr['stats']['klas']
    K = mhmmr['stats']['tau_tk'].shape[1]

    # 找到最健康态（均值最小）的结束点
    state_means = []
    for k in range(1, K + 1):
        state_means.append(np.mean(y[klas == k]))
    health_state = np.argmin(state_means) + 1  # 1-based

    state1_end_arr = np.where(klas != health_state)[0]
    if len(state1_end_arr) == 0:
        return L, x[-1], 0.0

    state1_end = state1_end_arr[0]
    search_margin = max(1, int(search_margin_ratio * L))
    search_lo = max(0, state1_end - search_margin)
    search_hi = min(L, state1_end + search_margin)

    y_seg = y[search_lo:search_hi]
    x_seg = x[search_lo:search_hi]

    # 移动平均平滑
    if smooth_span > 1 and len(y_seg) > smooth_span:
        kernel = np.ones(smooth_span) / smooth_span
        y_smooth = np.convolve(y_seg, kernel, mode='same')
    else:
        y_smooth = y_seg

    # 二阶导数拐点
    onset_idx = state1_end
    confidence = 0.5

    if len(y_smooth) >= 3:
        dx = np.diff(x_seg)
        dy = np.diff(y_smooth) / dx
        d2y = np.diff(dy) / dx[:-1]

        # 符号变化点
        sign_changes = np.where(np.diff(np.sign(d2y)) != 0)[0]

        if len(sign_changes) > 0:
            candidate_idx = sign_changes + search_lo + 1

            dist_to_trans = np.abs(candidate_idx - state1_end)
            dist_norm = dist_to_trans / max(dist_to_trans.max(), 1)

            d2y_mag = np.abs(d2y[sign_changes])
            mag_norm = d2y_mag / max(d2y_mag.max(), 1e-10)

            scores = 0.4 * (1 - dist_norm) + 0.6 * mag_norm
            best_score_idx = np.argmax(scores)

            onset_idx = candidate_idx[best_score_idx]
            confidence = scores[best_score_idx]

    # 统计验证
    mu_healthy = np.mean(y[:max(onset_idx, 1)])
    std_healthy = np.std(y[:max(onset_idx, 1)])
    win_size = max(5, int(win_ratio * L))

    post_start = min(onset_idx, L - 1)
    post_end = min(onset_idx + win_size, L)
    post_mean = np.mean(y[post_start:post_end])
    z_score = (post_mean - mu_healthy) / (std_healthy + 1e-10)

    if z_score > n_sigma:
        confidence = min(1.0, confidence + 0.2)
    else:
        confidence = max(0.3, confidence - 0.1)

    # 多项式精修
    refine_margin = min(20, max(3, int(0.05 * L)))
    refine_lo = max(0, onset_idx - refine_margin)
    refine_hi = min(L, onset_idx + refine_margin)

    y_local = y[refine_lo:refine_hi]
    x_local = x[refine_lo:refine_hi]

    if len(y_local) >= 5:
        try:
            coeffs = np.polyfit(x_local, y_local, 3)
            p2 = np.polyder(np.polyder(coeffs))
            x_fine = np.linspace(x_local[0], x_local[-1], 500)
            d2_fine = np.polyval(p2, x_fine)
            max_curv_idx = np.argmax(np.abs(d2_fine))
            refined_time = x_fine[max_curv_idx]
            refined_idx = np.argmin(np.abs(x - refined_time))

            if abs(refined_idx - onset_idx) < refine_margin:
                onset_idx = refined_idx
        except Exception:
            pass

    onset_time = x[onset_idx]
    return onset_idx, onset_time, confidence


# ════════════════════════════════════════════════════════════
#  健康阶段划分
# ════════════════════════════════════════════════════════════

def divide_stages(y, klas, time_axis=None):
    """基于 MHMMR 状态标签的健康阶段划分

    Parameters
    ----------
    y : 1-D array, 健康指标
    klas : 1-D int array, 状态标签 (1-based)
    time_axis : 1-D array 或 None, 时间轴（小时）。None 时用采样序号。

    Returns
    -------
    stages : list[dict], 各阶段信息
    """
    y = np.asarray(y, dtype=float).ravel()
    klas = np.asarray(klas, dtype=int).ravel()

    if time_axis is None:
        time_axis = np.arange(len(y), dtype=float)
    else:
        time_axis = np.asarray(time_axis, dtype=float).ravel()

    unique_states = np.unique(klas)
    K = len(unique_states)

    # 按均值排序（小→大 = 健康→退化）
    state_means = {}
    for s in unique_states:
        state_means[s] = np.mean(y[klas == s])
    sorted_states = sorted(unique_states, key=lambda s: state_means[s])

    stage_names = [
        '健康阶段', '早期退化', '中期退化', '加速退化',
        '严重退化', '临近失效', '失效预警', '极限状态'
    ]

    stages = []
    for rank, s in enumerate(sorted_states):
        mask = klas == s
        idx = np.where(mask)[0]

        name = stage_names[rank] if rank < len(stage_names) else f'阶段{rank+1}'

        stages.append({
            'name': name,
            'state_id': int(s),
            'start_idx': int(idx[0]),
            'end_idx': int(idx[-1]),
            'start_time': float(time_axis[idx[0]]),
            'end_time': float(time_axis[idx[-1]]),
            'duration_h': float(time_axis[idx[-1]] - time_axis[idx[0]]),
            'mean_hi': float(state_means[s]),
            'std_hi': float(np.std(y[mask])),
            'n_points': int(mask.sum()),
        })

    return stages


# ════════════════════════════════════════════════════════════
#  一步式封装
# ════════════════════════════════════════════════════════════

def adaptive_stage_division(y, x=None, K_max=8, p=1, n_em=10,
                            homoskedastic=True, verbose=False, progress_cb=None):
    """一步式健康阶段自适应划分

    Parameters
    ----------
    y : 1-D array, 健康指标
    x : 1-D array 或 None, 时间轴（小时）
    K_max : int, 最大状态数
    p : int, 多项式阶数
    n_em : int, EM 尝试次数
    homoskedastic : bool, 同方差
    verbose : bool, 输出日志
    progress_cb : callable, 进度回调

    Returns
    -------
    result : dict, 包含 stages, mhmmr, best_k, onset_idx, onset_time, confidence
    """
    y = np.asarray(y, dtype=float).ravel()
    L = len(y)

    if x is None:
        x = np.arange(L, dtype=float)
    else:
        x = np.asarray(x, dtype=float).ravel()

    # BIC 模型选择
    best_k, all_models, bic_values = select_best_k(
        x, y,
        k_range=range(2, K_max + 1),
        p=p, total_em_tries=n_em,
        homoskedastic=homoskedastic,
        verbose=verbose,
        progress_cb=progress_cb,
    )

    mhmmr = all_models[best_k]

    # 退化起始点检测
    onset_idx, onset_time, confidence = detect_degradation_onset(y, x, mhmmr)

    # 阶段划分
    stages = divide_stages(y, mhmmr['stats']['klas'], x)

    return {
        'stages': stages,
        'mhmmr': mhmmr,
        'best_k': best_k,
        'onset_idx': onset_idx,
        'onset_time': onset_time,
        'confidence': confidence,
        'bic_values': bic_values,
        'all_models': all_models,
    }
