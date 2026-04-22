"""
Gamma 过程退化建模与最优维护策略
================================
基于 Gamma 随机过程描述退化轨迹，以单位时间维修费用最小化
确定最优检测间隔期和维护策略。

对应 MATLAB 文件：Amian.m

核心模型：
  - 退化过程：X(t) ~ Gamma(shape=α·t, scale=1/u)
  - 失效概率：F(t) = P(X(t) ≥ Xf) = 1 - gamcdf(Xf, α·t, 1/u)
  - 可靠度：  R(t) = 1 - F(t)
  - 目标函数：min C_u = (C_c·N + C_p·P_p + C_f·P_f) / T

三种策略：
  1. 基于故障风险的状态检测（Risk-based）
  2. 基于可靠度下降的检测（Reliability-drop）
  3. 等周期检测（Equal-interval）

XJTU-SY 数据集参数预设（15 组工况）：
  工况1: 35Hz 12kN   (1-1 ~ 1-5)
  工况2: 37.5Hz 11kN (2-1 ~ 2-5)
  工况3: 40Hz 10kN   (3-1 ~ 3-5)

参考文献：
  基于实时退化量的数控机床状态维修检测间隔期决策，振动与冲击学报
"""
import numpy as np
from scipy import stats
from scipy.optimize import brentq, minimize
from scipy.special import gammaln
from dataclasses import dataclass, field
from typing import Optional, List, Tuple


# ════════════════════════════════════════════════════════════
#  XJTU-SY 数据集参数预设
# ════════════════════════════════════════════════════════════

# D_target = 0.01 下的参数（来自 Amian.m）
# 格式: (alpha, u, Xf, Xp, E_Lp)
XJTU_SY_PRESETS = {
    '1-1': {'alpha': 18,  'u': 75,  'Xf': 0.389882, 'Xp': 0.0788805, 'E_Lp': 0.74898,
            'label': '工况1 (35Hz 12kN)', 'D_target': 0.01},
    '1-2': {'alpha': 40,  'u': 70,  'Xf': 1.0,       'Xp': 0.168524,  'E_Lp': 1.17454,
            'label': '工况1 (35Hz 12kN)', 'D_target': 0.01},
    '1-3': {'alpha': 20,  'u': 105, 'Xf': 0.242305, 'Xp': 0.0352291, 'E_Lp': 0.83409,
            'label': '工况1 (35Hz 12kN)', 'D_target': 0.01},
    '1-4': {'alpha': 20,  'u': 100, 'Xf': 0.250677, 'Xp': 0.0738906, 'E_Lp': 0.23831,
            'label': '工况1 (35Hz 12kN)', 'D_target': 0.01},
    '1-5': {'alpha': 20,  'u': 25,  'Xf': 0.503716, 'Xp': 0.0187626, 'E_Lp': 0.221289,
            'label': '工况1 (35Hz 12kN)', 'D_target': 0.01},
    '2-1': {'alpha': 5,   'u': 60,  'Xf': 0.396758, 'Xp': 0.0564299, 'E_Lp': 0.40853,
            'label': '工况2 (37.5Hz 11kN)', 'D_target': 0.01},
    '2-2': {'alpha': 20,  'u': 120, 'Xf': 0.323699, 'Xp': 0.0518381, 'E_Lp': 1.15751,
            'label': '工况2 (37.5Hz 11kN)', 'D_target': 0.01},
    '2-3': {'alpha': 11,  'u': 70,  'Xf': 1.0,       'Xp': 0.117095,  'E_Lp': 2.99591,
            'label': '工况2 (37.5Hz 11kN)', 'D_target': 0.01},
    '2-4': {'alpha': 100, 'u': 50,  'Xf': 1.0,       'Xp': 0.101521,  'E_Lp': 0.170222,
            'label': '工况2 (37.5Hz 11kN)', 'D_target': 0.01},
    '2-5': {'alpha': 20,  'u': 142, 'Xf': 0.530136, 'Xp': 0.0505078, 'E_Lp': 1.90649,
            'label': '工况2 (37.5Hz 11kN)', 'D_target': 0.01},
    '3-1': {'alpha': 1,   'u': 60,  'Xf': 0.296025, 'Xp': 0.0616204, 'E_Lp': 1.4298,
            'label': '工况3 (40Hz 10kN)', 'D_target': 0.01},
    '3-2': {'alpha': 7,   'u': 200, 'Xf': 1.0,       'Xp': 0.417369,  'E_Lp': 4.9024,
            'label': '工况3 (40Hz 10kN)', 'D_target': 0.01},
    '3-3': {'alpha': 20,  'u': 60,  'Xf': 0.569085, 'Xp': 0.0887795, 'E_Lp': 0.28938,
            'label': '工况3 (40Hz 10kN)', 'D_target': 0.01},
    '3-4': {'alpha': 2,   'u': 10,  'Xf': 1.0,       'Xp': 0.104938,  'E_Lp': 1.1064,
            'label': '工况3 (40Hz 10kN)', 'D_target': 0.01},
    '3-5': {'alpha': 50,  'u': 60,  'Xf': 1.0,       'Xp': 0.224949,  'E_Lp': 0.71493,
            'label': '工况3 (40Hz 10kN)', 'D_target': 0.01},
}

# D_target = 0.001 的特殊覆盖（MATLAB 中标注的）
XJTU_SY_PRESETS['2-1']['D_target'] = 0.01   # 注释: alpha=5, 0.01
XJTU_SY_PRESETS['3-4']['D_target'] = 0.01   # 注释: alpha=2;u=10;0.01


# ════════════════════════════════════════════════════════════
#  数据结构
# ════════════════════════════════════════════════════════════

@dataclass
class GammaProcessParams:
    """Gamma 过程参数"""
    alpha: float          # 形状参数 (退化速率)
    u: float              # 尺度参数 (1/u 为 Gamma 分布的 scale)
    Xf: float             # 失效阈值
    Xp: float             # 缺陷阈值 (预防性维修阈值)
    E_Lp: float           # 期望剩余寿命

    # 成本参数
    C_c: float = 1300     # 单次检测成本
    C_p: float = 28000    # 预防性维修成本
    C_f: float = 60000    # 故障后维修成本


@dataclass
class InspectionResult:
    """单次检测结果"""
    time: float           # 检测时刻
    degradation: float    # 累计退化量
    interval: float       # 检测间隔期


@dataclass
class MaintenanceResult:
    """维护策略完整结果"""
    strategy_name: str
    inspections: List[InspectionResult]
    N: int                # 检测次数
    P_p: int              # 预防性维修次数
    P_f: int              # 故障后维修次数
    T: float              # 总运行时间
    total_cost: float     # 总维修费用
    unit_cost: float      # 单位时间维修费用 C_u
    final_degradation: float
    maintenance_type: str  # 'preventive' / 'failure' / 'none'

    def summary(self):
        """打印摘要"""
        lines = [
            f"策略: {self.strategy_name}",
            f"检测次数 N = {self.N}",
            f"预防性维修 P_p = {self.P_p}",
            f"故障后维修 P_f = {self.P_f}",
            f"总运行时间 T = {self.T:.2f} h",
            f"总维修费用 C = {self.total_cost:.0f} CNY",
            f"单位时间费用 C_u = {self.unit_cost:.2f} CNY/h",
            f"最终退化量 = {self.final_degradation:.4f}",
            f"维修类型: {self.maintenance_type}",
        ]
        return "\n".join(lines)


# ════════════════════════════════════════════════════════════
#  Gamma 过程核心函数
# ════════════════════════════════════════════════════════════

def reliability(t, alpha, u, Xf):
    """可靠度 R(t) = P(X(t) < Xf)

    Gamma 过程: X(t) ~ Gamma(shape=α·t, scale=1/u)
    P(X(t) < Xf) = gamcdf(Xf, α·t, 1/u)
    """
    shape = alpha * t
    if shape <= 0:
        return 1.0
    return stats.gamma.cdf(Xf, a=shape, scale=1.0 / u)


def failure_prob(t, alpha, u, Xf):
    """失效概率 F(t) = P(X(t) ≥ Xf) = 1 - R(t)"""
    return 1.0 - reliability(t, alpha, u, Xf)


def reliability_conditional(t, alpha, u, Xf, x_current):
    """条件可靠度 R(t | x_current)

    给定当前退化量 x_current，设备在时刻 t 仍未失效的概率。
    等价于：剩余容量 (Xf - x_current) 在时间 t 内不被消耗完。
    """
    remaining = Xf - x_current
    if remaining <= 0:
        return 0.0
    shape = alpha * t
    if shape <= 0:
        return 1.0
    return stats.gamma.cdf(remaining, a=shape, scale=1.0 / u)


def failure_prob_conditional(t, alpha, u, Xf, x_current):
    """条件失效概率"""
    return 1.0 - reliability_conditional(t, alpha, u, Xf, x_current)


# ════════════════════════════════════════════════════════════
#  退化数据插值
# ════════════════════════════════════════════════════════════

def _interp_degradation(time_arr, degr_arr, t_target):
    """安全的一维线性插值"""
    t_target = np.clip(t_target, time_arr[0], time_arr[-1])
    return float(np.interp(t_target, time_arr, degr_arr))


# ════════════════════════════════════════════════════════════
#  策略 1: 基于故障风险的状态检测
# ════════════════════════════════════════════════════════════

def strategy_risk_based(params: GammaProcessParams,
                        time_arr: np.ndarray,
                        degr_arr: np.ndarray,
                        D_target: float = 0.01,
                        max_inspect: int = 30) -> MaintenanceResult:
    """基于故障风险的状态检测策略

    每次检测间隔期 = 使条件失效概率达到 D_target 的时间。
    实际检测时刻 = max(期望剩余寿命, 计算间隔期)。

    Parameters
    ----------
    params : GammaProcessParams
    time_arr : 退化时间轴 (小时)
    degr_arr : 退化量序列
    D_target : 目标故障概率下降量
    max_inspect : 最大检测次数

    Returns
    -------
    MaintenanceResult
    """
    inspections = []
    cumul_time = 0.0
    current_degr = 0.0
    N = 0
    P_p = 0
    P_f = 0
    maintenance_type = 'none'

    for i in range(max_inspect):
        # MATLAB: 循环开头检查上次累计退化量（第2次迭代起）
        # if state_detection_degradation >= Xp, P_p++, break
        # if state_detection_degradation >= Xf, P_f++, break
        if i > 0:
            if current_degr >= params.Xp:
                P_p += 1
                maintenance_type = 'preventive'
                break
            if current_degr >= params.Xf:
                P_f += 1
                maintenance_type = 'failure'
                break

        # 构造剩余数据
        if i == 0:
            rem_time = time_arr.copy()
            rem_degr = degr_arr.copy()
        else:
            mask = time_arr >= cumul_time
            rem_time = time_arr[mask] - cumul_time
            rem_degr = degr_arr[mask]

        if len(rem_time) < 2:
            break

        # MATLAB: F_t_current = @(t) 1 - gamcdf(Xf - state_detection_degradation, alpha*t, 1/u)
        # MATLAB: state_detection_time = fzero(@(t) F_t_current(t) - D_target, [0, max(remaining_time)])
        try:
            t_max = float(rem_time[-1])
            interval = brentq(
                lambda t: failure_prob_conditional(t, params.alpha, params.u, params.Xf, current_degr) - D_target,
                1e-6, t_max
            )
        except ValueError:
            interval = params.E_Lp

        N += 1  # MATLAB: N = N + 1; (在 fzero 之后)

        # MATLAB: if N > 1, max_detection_time = max(E_Lp, state_detection_time)
        # MATLAB: else, max_detection_time = state_detection_time
        if N > 1:
            interval = max(params.E_Lp, interval)

        # MATLAB: interval_state_detection_time(i) = max_detection_time + interval_state_detection_time(i-1)
        cumul_time += interval

        # MATLAB: state_detection_degradation = interp1(remaining_time, remaining_degradation, max_detection_time, 'linear')
        if cumul_time <= time_arr[-1]:
            current_degr = _interp_degradation(time_arr, degr_arr, cumul_time)
        else:
            current_degr = degr_arr[-1]

        inspections.append(InspectionResult(
            time=cumul_time,
            degradation=current_degr,
            interval=interval
        ))

        # MATLAB: 插值后立即检查阈值（每次迭代结尾）
        # if state_detection_degradation >= Xp, P_p++, break
        # if state_detection_degradation >= Xf, P_f++, break
        if current_degr >= params.Xp:
            P_p += 1
            maintenance_type = 'preventive'
            break
        if current_degr >= params.Xf:
            P_f += 1
            maintenance_type = 'failure'
            break

    T = cumul_time if cumul_time > 0 else 1.0
    total_cost = params.C_c * N + params.C_p * P_p + params.C_f * P_f
    unit_cost = total_cost / T

    return MaintenanceResult(
        strategy_name='基于故障风险的状态检测',
        inspections=inspections, N=N, P_p=P_p, P_f=P_f,
        T=T, total_cost=total_cost, unit_cost=unit_cost,
        final_degradation=current_degr, maintenance_type=maintenance_type
    )


# ════════════════════════════════════════════════════════════
#  策略 2: 基于可靠度下降的检测
# ════════════════════════════════════════════════════════════

def strategy_reliability_drop(params: GammaProcessParams,
                              time_arr: np.ndarray,
                              degr_arr: np.ndarray,
                              D_target: float = 0.01) -> MaintenanceResult:
    """基于可靠度下降的故障风险决策

    检测时刻 = 可靠度每下降 D_target 时触发。
    严格对应 MATLAB Section 5 逻辑。
    """
    inspections = []
    # MATLAB: reliability_target = 1 - D_target : -D_target : 0
    reliability_targets = np.arange(1.0 - D_target, 0, -D_target)

    current_time = 0.0
    current_degr = 0.0
    N = 0
    P_p = 0
    P_f = 0
    maintenance_type = 'none'
    # MATLAB: current_time = current_time + time(end)/10
    dt = time_arr[-1] / 10.0

    for target_R in reliability_targets:
        # MATLAB: for target = reliability_target
        # MATLAB: if degradation_value >= Xp, break; end (外循环)
        if current_degr >= params.Xp:
            break

        # MATLAB: while current_reliability > target
        found = False
        t_search = current_time

        while t_search <= time_arr[-1]:
            R = reliability(t_search, params.alpha, params.u, params.Xf)

            if R <= target_R:
                # MATLAB: degradation_value = interp1(time, degradation, current_time, 'linear', 'extrap')
                current_degr = float(np.interp(t_search, time_arr, degr_arr))
                interval = t_search - current_time
                current_time = t_search

                N += 1
                inspections.append(InspectionResult(
                    time=current_time,
                    degradation=current_degr,
                    interval=interval
                ))
                found = True
                break

            # MATLAB: current_time = current_time + time(end)/10
            t_search += dt

            # ── MATLAB: 超时处理 ──
            # if current_time >= time(end)
            #   current_time = time(end);
            #   degradation_value = 1;
            #   判断 Xp && < Xf → P_p; break
            #   判断 Xf → P_f; break
            # end
            if t_search >= time_arr[-1]:
                current_time = time_arr[-1]
                current_degr = 1.0  # MATLAB: degradation_value = 1
                interval = current_time - (inspections[-1].time if inspections else 0)

                N += 1
                inspections.append(InspectionResult(
                    time=current_time, degradation=current_degr, interval=interval
                ))
                found = True

                # MATLAB: 判断 Xp && < Xf
                if current_degr >= params.Xp and current_degr < params.Xf:
                    P_p += 1
                    maintenance_type = 'preventive'
                # MATLAB: 判断 Xf
                elif current_degr >= params.Xf:
                    P_f += 1
                    maintenance_type = 'failure'
                break

        # MATLAB: 内循环 Xp 判断 (>= Xp && < Xf)
        if current_degr >= params.Xp and current_degr < params.Xf:
            P_p += 1
            maintenance_type = 'preventive'
            break

        # MATLAB: 内循环 Xf 判断
        if current_degr >= params.Xf:
            P_f += 1
            maintenance_type = 'failure'
            break

        # MATLAB: if current_time >= time(end), break (外循环)
        if current_time >= time_arr[-1]:
            break

    # MATLAB: if current_time >= time(end)
    #   times = [times current_time];
    #   degradation_values = [degradation_values degradation_value];
    # end  (已在上面处理)

    T = current_time if current_time > 0 else 1.0
    total_cost = params.C_c * N + params.C_p * P_p + params.C_f * P_f
    unit_cost = total_cost / T

    return MaintenanceResult(
        strategy_name='基于可靠度下降的检测',
        inspections=inspections, N=N, P_p=P_p, P_f=P_f,
        T=T, total_cost=total_cost, unit_cost=unit_cost,
        final_degradation=current_degr, maintenance_type=maintenance_type
    )


# ════════════════════════════════════════════════════════════
#  策略 3: 等周期检测
# ════════════════════════════════════════════════════════════

def strategy_equal_interval(params: GammaProcessParams,
                            time_arr: np.ndarray,
                            degr_arr: np.ndarray) -> MaintenanceResult:
    """等周期状态检测策略

    固定检测间隔 = 期望剩余寿命 E_Lp。
    """
    inspections = []
    cumul_time = 0.0
    current_degr = 0.0
    N = 0
    P_p = 0
    P_f = 0
    maintenance_type = 'none'
    interval = params.E_Lp

    for i in range(30):
        if i == 0:
            rem_time = time_arr.copy()
            rem_degr = degr_arr.copy()
        else:
            mask = time_arr >= cumul_time
            rem_time = time_arr[mask] - cumul_time
            rem_degr = degr_arr[mask]

        if len(rem_time) < 2:
            break

        N += 1
        cumul_time += interval

        if cumul_time <= time_arr[-1]:
            current_degr = _interp_degradation(time_arr, degr_arr, cumul_time)
        else:
            current_degr = degr_arr[-1]

        inspections.append(InspectionResult(
            time=cumul_time, degradation=current_degr, interval=interval
        ))

        # MATLAB: 先判断 Xf, 再判断 Xp
        if current_degr >= params.Xf:
            P_f += 1
            maintenance_type = 'failure'
            break
        if current_degr >= params.Xp:
            P_p += 1
            maintenance_type = 'preventive'
            break

    T = cumul_time if cumul_time > 0 else 1.0
    total_cost = params.C_c * N + params.C_p * P_p + params.C_f * P_f
    unit_cost = total_cost / T

    return MaintenanceResult(
        strategy_name='等周期检测',
        inspections=inspections, N=N, P_p=P_p, P_f=P_f,
        T=T, total_cost=total_cost, unit_cost=unit_cost,
        final_degradation=current_degr, maintenance_type=maintenance_type
    )


# ════════════════════════════════════════════════════════════
#  参数寻优：扫描 α, u 最小化单位时间费用
# ════════════════════════════════════════════════════════════

def optimize_params(time_arr: np.ndarray,
                    degr_arr: np.ndarray,
                    Xf: float,
                    Xp: float,
                    E_Lp: float,
                    alpha_range: Tuple[float, float] = (1, 100),
                    u_range: Tuple[float, float] = (10, 200),
                    D_target: float = 0.01,
                    C_c: float = 1300,
                    C_p: float = 28000,
                    C_f: float = 60000,
                    n_grid: int = 20) -> Tuple[GammaProcessParams, float]:
    """网格搜索最优 α, u 参数

    Returns
    -------
    best_params : GammaProcessParams
    best_cu : float, 最优单位时间费用
    """
    alphas = np.linspace(alpha_range[0], alpha_range[1], n_grid)
    us = np.linspace(u_range[0], u_range[1], n_grid)

    best_cu = np.inf
    best_params = None

    for alpha in alphas:
        for u in us:
            params = GammaProcessParams(
                alpha=alpha, u=u, Xf=Xf, Xp=Xp, E_Lp=E_Lp,
                C_c=C_c, C_p=C_p, C_f=C_f
            )
            try:
                result = strategy_risk_based(params, time_arr, degr_arr, D_target)
                if result.unit_cost < best_cu and result.maintenance_type != 'none':
                    best_cu = result.unit_cost
                    best_params = params
            except Exception:
                continue

    return best_params, best_cu


# ════════════════════════════════════════════════════════════
#  Gamma 过程参数估计（最大似然估计 MLE）
# ════════════════════════════════════════════════════════════

def _nll_gamma_params(log_params, dx, dt):
    """
    Gamma 过程增量的负对数似然函数

    模型: ΔX_i ~ Gamma(shape=α·Δt_i, scale=1/u)
    PDF:  f(Δx) = u^(αΔt) / Γ(αΔt) · Δx^(αΔt-1) · exp(-u·Δx)
    对数似然:
      ℓ = Σ [ αΔt_i·log(u) + (αΔt_i-1)·log(Δx_i) - u·Δx_i - log(Γ(αΔt_i)) ]

    使用对数参数化 [log(α), log(u)] 保证正性。
    """
    log_alpha, log_u = log_params
    alpha = np.exp(log_alpha)
    u = np.exp(log_u)

    at = alpha * dt  # shape per increment
    nll = -np.sum(
        at * np.log(u)
        + (at - 1) * np.log(dx)
        - u * dx
        - gammaln(at)
    )
    return nll


def _moments_init(dx, dt):
    """
    矩估计初值 — MLE 优化的起始点

    Gamma(shape, scale=1/u) 的矩:
      E[ΔX] = α·Δt / u
      Var[ΔX] = α·Δt / u²
    单位时间增量: E[dX/dt] = α/u, Var[dX/dt] = α/u²
    ⇒ u = E[dX/dt] / Var[dX/dt], α = E[dX/dt] · u
    """
    dx_per_unit = dx / dt
    mean_dx = np.mean(dx_per_unit)
    var_dx = np.var(dx_per_unit)

    if var_dx < 1e-10 or mean_dx < 1e-10:
        return 1.0, 1.0

    u0 = mean_dx / var_dx
    alpha0 = mean_dx * u0
    return max(alpha0, 0.1), max(u0, 0.1)


def estimate_gamma_params(time_arr: np.ndarray,
                          degr_arr: np.ndarray) -> Tuple[float, float]:
    """从退化数据估计 Gamma 过程参数 (α, u)，使用最大似然估计 (MLE)

    增量模型: ΔX_i ~ Gamma(shape=α·Δt_i, scale=1/u)

    估计步骤：
      1. 矩估计获取初值 (α₀, u₀)
      2. 最大化对数似然 ℓ(α, u)，多起点 Nelder-Mead 优化
      3. 返回最优 (α, u)

    Parameters
    ----------
    time_arr : 时间序列 (h)
    degr_arr : 退化量序列

    Returns
    -------
    alpha_est : float, 估计的形状参数
    u_est : float, 估计的尺度参数
    """
    time_arr = np.asarray(time_arr, dtype=float).ravel()
    degr_arr = np.asarray(degr_arr, dtype=float).ravel()

    # ── 计算增量 ──
    dt = np.diff(time_arr)
    dx = np.diff(degr_arr)

    # 过滤非正增量
    mask = (dt > 0) & (dx > 0)
    dt = dt[mask]
    dx = dx[mask]

    if len(dx) < 2:
        return 1.0, 1.0

    # ── 矩估计初值 ──
    alpha0, u0 = _moments_init(dx, dt)

    # ── MLE 多起点优化 ──
    best_nll = np.inf
    best_params = (alpha0, u0)

    for scale in [1.0, 0.5, 2.0, 0.1, 5.0, 0.2]:
        x0 = np.array([np.log(alpha0 * scale), np.log(u0 * scale)])
        try:
            res = minimize(
                _nll_gamma_params, x0, args=(dx, dt),
                method='Nelder-Mead',
                options={'maxiter': 3000, 'xatol': 1e-10, 'fatol': 1e-10}
            )
            if res.fun < best_nll:
                best_nll = res.fun
                best_params = (np.exp(res.x[0]), np.exp(res.x[1]))
        except Exception:
            continue

    alpha_est, u_est = best_params
    return max(alpha_est, 0.1), max(u_est, 0.1)


# ════════════════════════════════════════════════════════════
#  可视化辅助数据
# ════════════════════════════════════════════════════════════

def reliability_curve(alpha, u, Xf, t_max, n_points=1000):
    """生成可靠度曲线数据"""
    t = np.linspace(0, t_max, n_points)
    R = np.array([reliability(ti, alpha, u, Xf) for ti in t])
    return t, R


def compare_strategies(params: GammaProcessParams,
                       time_arr: np.ndarray,
                       degr_arr: np.ndarray,
                       D_target: float = 0.01) -> dict:
    """三种策略对比

    Returns
    -------
    dict with keys 'risk_based', 'reliability_drop', 'equal_interval'
    """
    r1 = strategy_risk_based(params, time_arr, degr_arr, D_target)
    r2 = strategy_reliability_drop(params, time_arr, degr_arr, D_target)
    r3 = strategy_equal_interval(params, time_arr, degr_arr)

    return {
        'risk_based': r1,
        'reliability_drop': r2,
        'equal_interval': r3,
    }
