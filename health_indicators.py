"""
健康指标构建工具集 — Python 实现
=================================
严格对照 MATLAB 版本，逐行翻译，不添加任何额外逻辑。
对应 MATLAB 版本：
  - Fast_SC.m                    → fast_sc()
  - ws_distance.m                → ws_distance()
  - compute_LR_WDSC.m            → compute_lr_wdsc()
  - calculateMonotonicity.m      → calculate_monotonicity()
  - calculateSegmentedRobustness.m → calculate_segmented_robustness()

参考文献：
  J. Antoni, G. Xin, N. Hamzaoui, "Fast Computation of the Spectral Correlation",
  Mechanical Systems and Signal Processing, Elsevier, 2017.
"""
import numpy as np


def _hann(N):
    """Hann 窗口 (对应 MATLAB hanning.m)"""
    return 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(N) / N)


# ════════════════════════════════════════════════════════════
#  1. Fast_SC — 快速谱相关 (对应 Fast_SC.m)
# ════════════════════════════════════════════════════════════

def fast_sc(x, Nw, alpha_max, Fs, FCF, opt_coh=False):
    """快速谱相关 (对应 MATLAB: [S,alpha,f,STFT,t,Nv] = Fast_SC(x,Nw,alpha_max,Fs,opt,FCF))"""
    x = np.asarray(x, dtype=float).ravel()

    # MATLAB: error checks
    if alpha_max > Fs / 2:
        raise ValueError("'alpha_max' must be smaller than Fs/2!")
    if alpha_max < 0:
        raise ValueError("'alpha_max' must be non-negative!")

    # MATLAB: [Nv,dt] = param_Fast_SC(length(x),Nw,alpha_max,Fs);
    Nv, dt = _param_fast_sc(len(x), Nw, alpha_max, Fs)

    # MATLAB: [STFT,f,t] = LiteSpectrogram(x,Nw,Nv,Nw,Fs);
    STFT, f, t = _lite_spectrogram(x, Nw, Nv, Nw, Fs)

    # MATLAB: [S,alpha] = Fast_SC_STFT(STFT,dt,Nw,Fs,[],opt);
    S, alpha = _fast_sc_stft(STFT, dt, Nw, Fs, None, opt_coh)

    # MATLAB: I = find(alpha <= alpha_max); alpha = alpha(I); S = S(:,I);
    I = np.where(alpha <= alpha_max)[0]
    alpha = alpha[I]
    S = S[:, I]

    return S, alpha, f


# ── 子函数 1: param_Fast_SC ─────────────────────────────

def _param_fast_sc(L, Nw, alpha_max, Fs):
    """对应 MATLAB: function [Nv,dt,da,df] = param_Fast_SC(L,Nw,alpha_max,Fs)"""
    # MATLAB: R = fix(Fs/2/alpha_max);
    R = int(Fs / 2 / alpha_max)
    # MATLAB: R = max(1,min(R,fix(.25*Nw)));
    R = max(1, min(R, int(0.25 * Nw)))
    # MATLAB: Nv = Nw - R;
    Nv = Nw - R
    # MATLAB: dt = R/Fs;
    dt = R / Fs
    return Nv, dt


# ── 子函数 2: LiteSpectrogram ───────────────────────────

def _lite_spectrogram(x, Window, Noverlap, Nfft, Fs=1.0):
    """对应 MATLAB: function [X,f,t] = LiteSpectrogram(x,Window,Noverlap,Nfft,Fs)"""
    # MATLAB: if length(Window)==1  Window = hanning(Window); end
    if np.isscalar(Window):
        win = _hann(int(Window))
    else:
        win = np.asarray(Window, dtype=float).ravel()

    # MATLAB: n = length(x); nwind = length(Window); R = nwind - Noverlap;
    n = len(x)
    nwind = len(win)
    R = nwind - Noverlap

    # MATLAB: K = fix((n-Noverlap)/(nwind-Noverlap));
    K = int((n - Noverlap) / (nwind - Noverlap))

    # MATLAB: X = zeros(Nfft/2+1, K);
    NF = Nfft // 2 + 1
    X = np.zeros((NF, K), dtype=complex)

    # MATLAB: index(1)=1; index(2)=nwind;
    # MATLAB: for k=1:K
    # MATLAB:     Xw = fft(Window.*x(index(1):index(2)),Nfft);
    # MATLAB:     X(:,k) = Xw(1:Nfft/2+1);
    # MATLAB:     index = index + R;
    # MATLAB: end
    idx_start = 0
    for k in range(K):
        xw = np.fft.fft(win * x[idx_start:idx_start + nwind], Nfft)
        X[:, k] = xw[:NF]
        idx_start += R

    # MATLAB: f = (0:Nfft/2)/Nfft*Fs;
    f_out = np.arange(NF) / Nfft * Fs
    # MATLAB: t = (nwind/2:R:nwind/2+(K-1)*R)/Fs;
    t_out = (nwind / 2 + np.arange(K) * R) / Fs

    return X, f_out, t_out


# ── 子函数 3: Fast_SC_STFT ──────────────────────────────

def _fast_sc_stft(STFT, Dt, Wind, Fs, Nfft, opt_coh=False):
    """对应 MATLAB: function [S,alpha,W,Winv] = Fast_SC_STFT(STFT,Dt,Wind,Fs,Nfft,opt)"""
    NF, NT = STFT.shape
    Nw = 2 * (NF - 1)

    # MATLAB: if length(Wind)==1  Wind = hanning(Wind); end
    if np.isscalar(Wind):
        window = _hann(int(Wind))
    else:
        window = np.asarray(Wind, dtype=float).ravel()

    # MATLAB: if nargin < 5  Nfft = size(STFT,2); end
    if Nfft is None:
        Nfft = NT

    # MATLAB: opt defaults
    # (opt.abs=0, opt.calib=1, opt.coh=0 — 对应 opt_coh 参数)

    # ── MATLAB: if opt.coh == 1 ──
    if opt_coh:
        Sx = np.mean(np.abs(STFT) ** 2, axis=1, keepdims=True)
        STFT = STFT / np.sqrt(Sx)

    # ── MATLAB: [S,alpha] = CPS_STFT_zoom(0,STFT,Dt,Wind,Fs,Nfft,flag); ──
    S, alpha, _, _, Fa = _cps_stft_zoom(0, STFT, Dt, window, Fs, Nfft)

    # ── MATLAB: W0 = Window_STFT_zoom(alpha,0,Dt,Wind,Nfft,Fs,'full'); ──
    W0 = _window_stft_zoom(alpha, 0, Dt, window, Nfft, Fs, 'full')

    # MATLAB: W = W0;  ← 关键！MATLAB 用独立变量 W 做累积，W0 保持不变
    W = W0.copy()

    # MATLAB: W(ceil(Nfft/2)+1:Nfft) = 0;
    half = int(np.ceil(Nfft / 2))
    W[half:] = 0

    # ── MATLAB: K = fix(Nw/2*Fa/Fs); ──
    K_scan = int(Nw // 2 * Fa / Fs)

    # ── MATLAB: for k = 1:K ──
    for k in range(1, K_scan + 1):
        # MATLAB: [Stemp,alpha,alpha0] = CPS_STFT_zoom(k/Nw*Fs,STFT,Dt,Wind,Fs,Nfft,flag);
        Stemp, _, alpha0_pos, _, _ = _cps_stft_zoom(k / Nw * Fs, STFT, Dt, window, Fs, Nfft)
        # MATLAB: Wtemp = Shift_Window_STFT_zoom(W0,alpha0/Fa*Nfft,'trunc');
        Wtemp = _shift_window_stft_zoom(W0, alpha0_pos / Fa * Nfft, 'trunc')

        # MATLAB: S(:,2:Nfft) = S(:,2:Nfft) + Stemp(:,2:Nfft);
        S[:, 1:] += Stemp[:, 1:]
        # MATLAB: W(2:Nfft) = W(2:Nfft) + Wtemp(2:Nfft);
        W[1:] += Wtemp[1:]

        # MATLAB: [Stemp,alpha,alpha0] = CPS_STFT_zoom(-k/Nw*Fs,STFT,Dt,Wind,Fs,Nfft,flag);
        Stemp, _, alpha0_neg, _, _ = _cps_stft_zoom(-k / Nw * Fs, STFT, Dt, window, Fs, Nfft)
        # MATLAB: Wtemp = Shift_Window_STFT_zoom(W0,alpha0/Fa*Nfft,'trunc');
        Wtemp = _shift_window_stft_zoom(W0, alpha0_neg / Fa * Nfft, 'trunc')

        # MATLAB: S(:,2:Nfft) = S(:,2:Nfft) + Stemp(:,2:Nfft);
        S[:, 1:] += Stemp[:, 1:]
        # MATLAB: W(2:Nfft) = W(2:Nfft) + Wtemp(2:Nfft);
        W[1:] += Wtemp[1:]

    # ── MATLAB: if opt.calib == 1 (校准) ──
    # MATLAB:
    #   Winv = ones(Nfft,1);
    #   I = find(W < .5*W(1));
    #   Winv(1:I(1)) = 1./W(1:I(1));
    #   Winv(I(1)+1:Nfft) = 1/W(I(1)+1);
    #   S = S.*repmat(Winv.',NF,1)*sum(Wind(:).^2);
    Winv = np.ones(Nfft)
    I = np.where(W < 0.5 * W[0])[0]
    if len(I) > 0:
        Winv[:I[0] + 1] = 1.0 / W[:I[0] + 1]
        Winv[I[0] + 1:] = 1.0 / W[I[0] + 1]
    # MATLAB: S = S.*repmat(Winv.',NF,1)*sum(Wind(:).^2);
    S = S * Winv[np.newaxis, :] * np.sum(window ** 2)

    # ── MATLAB: if opt.coh == 1 ──
    if opt_coh:
        # MATLAB: S = S/mean(S(:,1));
        S = S / np.mean(S[:, 0])

    return S, alpha


# ── 子函数 4: CPS_STFT_zoom ────────────────────────────

def _cps_stft_zoom(alpha0, STFT, Dt, Window, Fs, Nfft):
    """对应 MATLAB: function [S,alpha,alpha0,fk,Fa] = CPS_STFT_zoom(alpha0,STFT,Dt,Window,Fs,Nfft,flag)"""
    NF, NT = STFT.shape
    Nw = 2 * (NF - 1)
    Fa = 1.0 / Dt

    # ── MATLAB: alpha = (0:Nfft-1)/Nfft*Fa; ──
    alpha = np.arange(Nfft) / Nfft * Fa

    # ── MATLAB: fk = round(alpha0/Fs*Nw); ──
    fk = int(np.round(alpha0 / Fs * Nw))
    # ── MATLAB: alpha0 = fk/Nw*Fs; ──
    alpha0_actual = fk / Nw * Fs

    # ── MATLAB: if N3 == 1 (单通道 STFT) ──
    # MATLAB:
    #   if fk >= 0
    #       S = [STFT(1+fk:NF,:);zeros(fk,NT)].*conj(STFT);
    #   else
    #       S = [conj(STFT(1-fk:NF,:));zeros(-fk,NT)].*STFT;
    #   end
    S = np.zeros((NF, NT), dtype=complex)
    if fk >= 0:
        # STFT(1+fk:NF,:) 对应 Python: STFT[fk:, :]
        # zeros(fk,NT) 对应 Python: 已由 zeros 初始化
        # .*conj(STFT) 对应逐元素乘 conj(STFT)
        if fk < NF:
            S[:NF - fk, :] = STFT[fk:, :] * np.conj(STFT[:NF - fk, :])
    else:
        fk_abs = -fk
        if fk_abs < NF:
            S[:NF - fk_abs, :] = np.conj(STFT[fk_abs:, :]) * STFT[:NF - fk_abs, :]

    # ── MATLAB: S = fft(S,Nfft,2)/NT; ──
    S = np.fft.fft(S, n=Nfft, axis=1) / NT

    # ── MATLAB: S = S/sum(Window(:).^2)/Fs; ──
    S = S / np.sum(Window ** 2) / Fs

    # ── MATLAB: ak = round(alpha0/Fa*Nfft);
    #             S(:,ceil(Nfft/2)+1+ak:Nfft) = 0; ──
    ak = int(np.round(alpha0_actual / Fa * Nfft))
    half = int(np.ceil(Nfft / 2))
    end_idx = half + 1 + ak  # MATLAB ceil(Nfft/2)+1+ak 对应 Python half+ak (0-based)
    if end_idx < Nfft:
        S[:, end_idx:] = 0

    # ── MATLAB: [~,Iw] = max(Window);
    #             S = S.*repmat(exp(-2i*pi*Iw*(alpha-alpha0)/Fs),NF,1); ──
    Iw = np.argmax(Window)
    phase = np.exp(-2j * np.pi * Iw * (alpha - alpha0_actual) / Fs)
    S = S * phase[np.newaxis, :]

    return S, alpha, alpha0_actual, fk, Fa


# ── 子函数 5: Window_STFT_zoom ─────────────────────────

def _window_stft_zoom(alpha, alpha0, Dt, Window, Nfft, Fs, mode='full'):
    """对应 MATLAB: function [W,W1,W2] = Window_STFT_zoom(alpha,alpha0,Dt,Window,Nfft,Fs,opt)"""
    # MATLAB: Fa = 1/Dt;
    Fa = 1.0 / Dt

    # MATLAB: WSquared = Window(:).^2;
    win_sq = Window ** 2
    # MATLAB: [~,Iw] = max(Window);
    Iw = np.argmax(Window)

    # MATLAB: W1 = zeros(Nfft,1); W2 = zeros(Nfft,1);
    W1 = np.zeros(Nfft)
    W2 = np.zeros(Nfft)

    # MATLAB: n = (1:Iw-1)'/Fs;
    n = np.arange(1, Iw) / Fs  # MATLAB 1:Iw-1 → Python 1..Iw-1 (共 Iw-1 个点)

    # MATLAB: for k = 1:Nfft
    for k in range(Nfft):
        # MATLAB: W1(k) = WSquared(Iw) + 2*sum(WSquared(Iw-1:-1:1).*cos(2*pi*n*(alpha(k)-alpha0)));
        cos_arg1 = 2 * np.pi * n * (alpha[k] - alpha0)
        # WSquared(Iw-1:-1:1) 对应 Python: win_sq[Iw-1:0:-1] (MATLAB 1-based → Python 0-based)
        W1[k] = win_sq[Iw] + 2 * np.sum(win_sq[Iw - 1:0:-1] * np.cos(cos_arg1))

        # MATLAB: W2(k) = WSquared(Iw) + 2*sum(WSquared(Iw-1:-1:1).*cos(2*pi*n*(alpha(k)-alpha0-Fa)));
        cos_arg2 = 2 * np.pi * n * (alpha[k] - alpha0 - Fa)
        W2[k] = win_sq[Iw] + 2 * np.sum(win_sq[Iw - 1:0:-1] * np.cos(cos_arg2))

    # MATLAB: W = W1 + W2;
    W = W1 + W2

    # MATLAB: if strcmp(opt,'trunc')
    #             ak = round(alpha0/Fa*Nfft);
    #             W(ceil(Nfft/2)+1+ak:Nfft) = 0;
    #         end
    if mode == 'trunc':
        ak = int(np.round(alpha0 / Fa * Nfft))
        half = int(np.ceil(Nfft / 2))
        end_idx = half + 1 + ak  # MATLAB ceil(Nfft/2)+1+ak → Python half+ak (0-based)
        if end_idx < Nfft:
            W[end_idx:] = 0

    return W


# ── 子函数 6: Shift_Window_STFT_zoom ───────────────────

def _shift_window_stft_zoom(W0, a0, mode='trunc'):
    """对应 MATLAB: function W = Shift_Window_STFT_zoom(W0,a0,opt)"""
    # MATLAB: Nfft = length(W0);
    Nfft = len(W0)

    # MATLAB: a1 = floor(a0); a2 = ceil(a0);
    a1 = int(np.floor(a0))
    a2 = int(np.ceil(a0))

    # MATLAB: if a1 == a2
    #             W = circshift(W0,a0);
    #         else
    #             W = circshift(W0,a1)*(1-(a0-a1)) + circshift(W0,a2)*(a0-a1);
    #         end
    if a1 == a2:
        W = np.roll(W0, a0)
    else:
        W = np.roll(W0, a1) * (1 - (a0 - a1)) + np.roll(W0, a2) * (a0 - a1)

    # MATLAB: if strcmp(opt,'trunc')
    #             W(ceil(Nfft/2)+1+round(a0):Nfft) = 0;
    #         end
    if mode == 'trunc':
        half = int(np.ceil(Nfft / 2))
        ak = int(np.round(a0))
        end_idx = half + 1 + ak  # MATLAB ceil(Nfft/2)+1+round(a0) → Python half+ak (0-based)
        if end_idx < Nfft:
            W[end_idx:] = 0

    return W


# ════════════════════════════════════════════════════════════
#  2. ws_distance — Wasserstein 距离 (对应 ws_distance.m)
# ════════════════════════════════════════════════════════════

def _find_interval(bounds, vals):
    """对应 MATLAB: function idx = find_interval(bounds, vals)"""
    # MATLAB: m = 0; bounds = [bounds(:); inf]; idx = zeros(numel(vals), 1);
    m = 0
    bounds = np.append(bounds, np.inf)
    idx = np.zeros(len(vals), dtype=int)

    # MATLAB: for i = 1:numel(vals)
    #             while bounds(m+1) <= vals(i)
    #                 m = m + 1;
    #             end
    #             idx(i) = m;
    #         end
    for i in range(len(vals)):
        while bounds[m + 1] <= vals[i]:
            m += 1
        idx[i] = m

    return idx


def ws_distance(u_samples, v_samples, p=1):
    """对应 MATLAB: function wsd = ws_distance(u_samples, v_samples, p)"""
    # MATLAB: u_samples_sorted = sort(u_samples(:));
    # MATLAB: v_samples_sorted = sort(v_samples(:));
    u_sorted = np.sort(np.asarray(u_samples, dtype=float).ravel())
    v_sorted = np.sort(np.asarray(v_samples, dtype=float).ravel())

    if p == 1:
        # MATLAB: all_samples = unique([u_samples_sorted; v_samples_sorted], 'sorted');
        all_samples = np.unique(np.concatenate([u_sorted, v_sorted]))

        # MATLAB: u_cdf = find_interval(u_samples_sorted, all_samples(1:end-1)) / numel(u_samples);
        u_cdf = _find_interval(u_sorted, all_samples[:-1]) / len(u_sorted)
        # MATLAB: v_cdf = find_interval(v_samples_sorted, all_samples(1:end-1)) / numel(v_samples);
        v_cdf = _find_interval(v_sorted, all_samples[:-1]) / len(v_sorted)

        # MATLAB: wsd = sum(abs(u_cdf - v_cdf) .* diff(all_samples));
        wsd = np.sum(np.abs(u_cdf - v_cdf) * np.diff(all_samples))

    elif p == 2:
        # MATLAB: u_N = numel(u_samples); v_N = numel(v_samples);
        u_N = len(u_sorted)
        v_N = len(v_sorted)

        # MATLAB: all_prob = unique([(0:u_N) / u_N, (0:v_N) / v_N], 'sorted').';
        all_prob = np.unique(np.concatenate([
            np.arange(u_N + 1) / u_N,
            np.arange(v_N + 1) / v_N
        ]))

        # MATLAB: u_icdf = u_samples_sorted(fix(all_prob(1:end-1) * u_N) + 1);
        # MATLAB 1-based: fix(...)+1 → Python 0-based: int(...)
        # MATLAB fix = toward zero, Python int = toward zero (对正数等价)
        u_idx = np.minimum((all_prob[:-1] * u_N).astype(int), u_N - 1)
        v_idx = np.minimum((all_prob[:-1] * v_N).astype(int), v_N - 1)
        u_icdf = u_sorted[u_idx]
        v_icdf = v_sorted[v_idx]

        # MATLAB: wsd = sqrt(sum((u_icdf-v_icdf).^2 .* diff(all_prob)));
        wsd = np.sqrt(np.sum((u_icdf - v_icdf) ** 2 * np.diff(all_prob)))

    else:
        # MATLAB: error('Only p=1 or p=2 allowed.')
        raise ValueError('Only p=1 or p=2 allowed.')

    return float(wsd)


# ════════════════════════════════════════════════════════════
#  3. compute_LR_WDSC — 线性整流 (对应 compute_LR_WDSC.m)
# ════════════════════════════════════════════════════════════

def compute_lr_wdsc(WDSC):
    """对应 MATLAB: function LR_WDSC = compute_LR_WDSC(WDSC)"""
    WDSC = np.asarray(WDSC, dtype=float).ravel().copy()
    N = len(WDSC)

    # MATLAB: LR_WDSC = [];
    LR_WDSC = []

    # MATLAB: for i = 2:N-1
    for i in range(1, N - 1):  # MATLAB 2:N-1 → Python 1..N-2 (0-based)
        # MATLAB: if WDSC(i-1) <= WDSC(i) && WDSC(i) <= WDSC(i+1)
        if WDSC[i - 1] <= WDSC[i] and WDSC[i] <= WDSC[i + 1]:
            # MATLAB: LR_WDSC(i) = WDSC(i);
            LR_WDSC.append(WDSC[i])
        else:
            # MATLAB: for j = i+1:N
            #             if WDSC(j) > WDSC(i)
            #                 N_i = j - i;
            #                 rate = (WDSC(j) - WDSC(i)) / N_i;
            #                 break;
            #             else
            #                 rate = 0;
            #             end
            #         end
            rate = 0.0
            for j in range(i + 1, N):
                if WDSC[j] > WDSC[i]:
                    N_i = j - i
                    rate = (WDSC[j] - WDSC[i]) / N_i
                    break
                else:
                    rate = 0.0

            # MATLAB: LR_WDSC(i) = WDSC(i-1) + rate;
            LR_WDSC.append(WDSC[i - 1] + rate)
            # MATLAB: WDSC(i) = LR_WDSC(i);
            WDSC[i] = WDSC[i - 1] + rate

    # MATLAB: 循环对空数组赋值 LR_WDSC(i)，自动补 LR_WDSC(1)=0 → N-1 个元素
    # MATLAB: LR_WDSC = [0 LR_WDSC]; → N 个元素
    # Python: list 只有 N-2 个值，需要补两个 0
    LR_WDSC = np.array([0.0, 0.0] + LR_WDSC)

    return LR_WDSC


# ════════════════════════════════════════════════════════════
#  4. normalize_minmax — Min-Max 归一化
#    (MATLAB Demo_Fast_SC.m 中用 normalize(..., "range", [0,1]))
# ════════════════════════════════════════════════════════════

def normalize_minmax(arr):
    """对应 MATLAB: normalize(X, "range", [0, 1])"""
    arr = np.asarray(arr, dtype=float)
    mn, mx = arr.min(), arr.max()
    if mx - mn < 1e-30:
        return np.zeros_like(arr)
    return (arr - mn) / (mx - mn)


# ════════════════════════════════════════════════════════════
#  5. calculate_monotonicity — 单调性 (对应 calculateMonotonicity.m)
# ════════════════════════════════════════════════════════════

def calculate_monotonicity(HI):
    """对应 MATLAB: function Mon_HI = calculateMonotonicity(HI)"""
    HI = np.asarray(HI, dtype=float).ravel()
    L = len(HI)

    # MATLAB: if L <= 1  error('健康指标序列长度必须大于1'); end
    if L <= 1:
        raise ValueError('健康指标序列长度必须大于1')

    # MATLAB: differences = diff(HI);
    differences = np.diff(HI)

    # MATLAB: NO_PD = nnz(differences > 0);
    NO_PD = np.count_nonzero(differences > 0)
    # MATLAB: NO_ND = nnz(differences < 0);
    NO_ND = np.count_nonzero(differences < 0)

    # MATLAB: Mon_HI = (1 / (L - 1)) * abs(NO_PD - NO_ND);
    Mon_HI = (1.0 / (L - 1)) * abs(NO_PD - NO_ND)

    return float(Mon_HI)


# ════════════════════════════════════════════════════════════
#  6. calculate_segmented_robustness — 分段稳健性
#     (对应 calculateSegmentedRobustness.m)
# ════════════════════════════════════════════════════════════

def _calculate_robustness(segment):
    """对应 MATLAB: function robustness = calculateRobustness(segment)"""
    # MATLAB: mean_val = mean(segment);
    mean_val = np.mean(segment)
    # MATLAB: MAD = mean(abs(segment - mean_val));
    MAD = np.mean(np.abs(segment - mean_val))
    # MATLAB: M = max(segment); m = min(segment);
    M = np.max(segment)
    m = np.min(segment)

    # MATLAB: if (M - m) ~= 0
    #             robustness = (2 * MAD) / (M - m);
    #         else
    #             robustness = Inf;
    #         end
    if (M - m) != 0:
        robustness = (2 * MAD) / (M - m)
    else:
        robustness = float('inf')

    return robustness


def calculate_segmented_robustness(LR_WDSC, segment_length):
    """对应 MATLAB: function robustness_vals = calculateSegmentedRobustness(LR_WDSC, segment_length)"""
    # MATLAB: signal_length = length(LR_WDSC);
    signal_length = len(LR_WDSC)

    # MATLAB: num_segments = floor(signal_length / segment_length);
    num_segments = int(np.floor(signal_length / segment_length))

    # MATLAB: robustness_vals = zeros(1, num_segments);
    robustness_vals = np.zeros(num_segments)

    # MATLAB: robustness_valss = [];
    robustness_valss = []

    # MATLAB: for i = 1:num_segments
    for i in range(1, num_segments + 1):
        # MATLAB: start_idx = (i - 1) * segment_length + 1;
        start_idx = (i - 1) * segment_length
        # MATLAB: end_idx = i * segment_length;
        end_idx = i * segment_length

        # MATLAB: segment = LR_WDSC(start_idx:end_idx);
        segment = LR_WDSC[start_idx:end_idx]

        # MATLAB: robustness_vals(i) = calculateRobustness(segment);
        robustness_vals[i - 1] = _calculate_robustness(segment)

    # MATLAB: robustness_valss = [robustness_valss robustness_vals];
    robustness_valss = np.concatenate([robustness_valss, robustness_vals]) if len(robustness_valss) > 0 else robustness_vals

    # MATLAB: robustness_vals = sum(robustness_valss)/length(robustness_valss);
    result = np.sum(robustness_valss) / len(robustness_valss)

    return float(result)
