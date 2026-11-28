"""条件泊松抽样（Conditional Poisson Sampling）设计。

每卷按独立泊松权重 w_i 抛硬币，只接受总工时不超过预算的名单。
该设计保证：
1. 每份可能抽出的名单都不超时（预算外名单被拒绝）；
2. 只要单卷工时不超过预算，每卷入样概率严格为正；
3. 边缘/联合入样概率可用背包 DP 精确计算，HT 估计与方差无需近似。

权重的绝对尺度决定拒绝概率，不能整体归一化；audit_design 把 log 权重
限制在 +/-audit_WEIGHT_LIMIT 内，保证背包 DP 单元格在 float64 范围内。
"""
from math import exp, log

from .contracts import audit_Design, audit_Unit, audit_CapacityRejected

audit_FLOOR = 1e-6
audit_ITERS = 200
audit_TOL = 1e-9
audit_WEIGHT_LIMIT = 35.0


def _forward_table(weights, costs, budget):
    """F[k][b] = 前 k 卷总占用恰为 b 的子集权重和。"""
    forward = [[0.0] * (budget + 1) for _ in range(len(weights) + 1)]
    forward[0][0] = 1.0
    for k, (weight, cost) in enumerate(zip(weights, costs), 1):
        previous = forward[k - 1]
        current = forward[k]
        for budget_used in range(budget + 1):
            value = previous[budget_used]
            if budget_used >= cost:
                value += weight * previous[budget_used - cost]
            current[budget_used] = value
    return forward


def _backward_table(weights, costs, budget):
    """G[k][b] = 第 k 卷起到末尾总占用恰为 b 的子集权重和，与 F 同尺度。"""
    n = len(weights)
    backward = [[0.0] * (budget + 1) for _ in range(n + 1)]
    backward[n][0] = 1.0
    for k in range(n - 1, -1, -1):
        cost = costs[k]
        weight = weights[k]
        following = backward[k + 1]
        current = backward[k]
        for budget_used in range(budget + 1):
            current[budget_used] = following[budget_used]
            if budget_used >= cost:
                current[budget_used] += weight * following[budget_used - cost]
    return backward


def _mini_partition(weights, costs, limit):
    """一小段卷的占用分布（用于补齐 i、j 之间的中间卷）。"""
    partition = [0.0] * (limit + 1)
    partition[0] = 1.0
    for weight, cost in zip(weights, costs):
        if cost > limit:
            continue
        for budget_used in range(limit, cost - 1, -1):
            partition[budget_used] += weight * partition[budget_used - cost]
    return partition


def _marginals(weights, costs, budget):
    """只算可行概率 Z 与边缘入样概率，O(nB)，供 IPF 迭代使用。"""
    n = len(weights)
    forward = _forward_table(weights, costs, budget)
    backward = _backward_table(weights, costs, budget)
    feasible = sum(forward[n])
    if feasible <= 0.0:
        raise audit_CapacityRejected('抽检容量不足以容纳任何名单')
    inclusion = [0.0] * n
    for i, (weight, cost) in enumerate(zip(weights, costs)):
        limit = budget - cost
        hit = 0.0
        for cost_left, left_mass in enumerate(forward[i]):
            if cost_left > limit:
                break
            hit += left_mass * sum(backward[i + 1][:limit - cost_left + 1])
        inclusion[i] = weight * hit / feasible
    return feasible, inclusion


def audit_moments(weights, costs, risks, budget):
    """返回可行概率 Z、边缘 pi、联合 pi_ij、HT 总量方差、期望查漏。

    注意权重的绝对尺度决定拒绝概率，不能整体归一化；由 audit_design
    把 log 权重限制在 +/-audit_WEIGHT_LIMIT 内保证 float64 不溢出。
    """
    n = len(weights)
    forward = _forward_table(weights, costs, budget)
    backward = _backward_table(weights, costs, budget)
    feasible = sum(forward[n])
    if feasible <= 0.0:
        raise audit_CapacityRejected('抽检容量不足以容纳任何名单')

    inclusion = [0.0] * n
    for i, (weight, cost) in enumerate(zip(weights, costs)):
        limit = budget - cost
        hit = 0.0
        for cost_left, left_mass in enumerate(forward[i]):
            if cost_left > limit:
                break
            hit += left_mass * sum(backward[i + 1][:limit - cost_left + 1])
        inclusion[i] = weight * hit / feasible

    joint = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(i + 1, n):
            cost_pair = costs[i] + costs[j]
            if cost_pair > budget:
                continue  # 两卷无法同时入样，联合概率保持 0
            limit = budget - cost_pair
            middle = _mini_partition(weights[i + 1:j], costs[i + 1:j], limit)
            hit = 0.0
            suffix_sums = [sum(backward[j + 1][:remaining + 1])
                           for remaining in range(limit + 1)]
            for cost_left, left_mass in enumerate(forward[i]):
                if cost_left > limit:
                    break
                for cost_middle, middle_mass in enumerate(middle):
                    remaining = limit - cost_left - cost_middle
                    if remaining < 0:
                        break
                    hit += left_mass * middle_mass * suffix_sums[remaining]
            joint[i][j] = joint[j][i] = weights[i] * weights[j] * hit / feasible

    expected_detection = sum(prob * risk for prob, risk in zip(inclusion, risks))
    # HT 总量 t=sum_{i in S} 1/pi_i 的方差（指示量协方差定义，样本量随机同样成立）：
    # 对角项 Var(I_i)/pi_i^2 = (1-pi_i)/pi_i
    # 交叉项 2*(pi_ij-pi_i*pi_j)/(pi_i*pi_j)
    # 互斥对 pi_ij=0 取极限，贡献 -2。
    variance_total = sum((1.0 - pi_i) / pi_i for pi_i in inclusion)
    for i in range(n):
        for j in range(i + 1, n):
            if joint[i][j] <= 0.0:
                variance_total -= 2.0
            else:
                variance_total += 2.0 * (joint[i][j] - inclusion[i] * inclusion[j]) \
                    / (inclusion[i] * inclusion[j])
    return feasible, inclusion, joint, max(0.0, variance_total), expected_detection


def audit_design(units, budget, detection_floor, seed):
    """整定条件泊松权重：在查漏下限达标前提下尽量等概率、压低 HT 方差。"""
    if not isinstance(budget, int) or isinstance(budget, bool) or budget <= 0 or budget > 5000:
        raise ValueError('抽检分钟须为 1 至 5000 的正整数')
    if not isinstance(detection_floor, (int, float)) or isinstance(detection_floor, bool) \
            or not 0.0 < float(detection_floor) <= 1000.0:
        raise ValueError('预期查漏下限须为正数')
    units = tuple(units)
    if not units:
        raise ValueError('已签回执中没有等待容量或持续观测的卷可抽检')
    if len({unit.reference for unit in units}) != len(units):
        raise ValueError('抽检池存在重复卷号')
    costs = tuple(int(unit.cost) for unit in units)
    risks = tuple(float(unit.risk) for unit in units)
    if any(cost <= 0 for cost in costs):
        raise ValueError('抽检工时须为正整数')
    if any(not 0.0 <= risk <= 1.0 for risk in risks):
        raise ValueError('漏页风险概率须在 0 至 1 之间')
    if min(costs) > budget:
        raise audit_CapacityRejected('抽检容量不足以让每卷都有入样机会')
    if detection_floor > sum(risks) + audit_TOL:
        raise audit_CapacityRejected('预期查漏下限高于全池风险总量，任何设计都无法达标')

    # 乘性迭代（IPF）：把边缘入样概率拉向共同几何均值，得到等概率结构
    log_weights = [0.0] * len(units)
    for _ in range(audit_ITERS):
        log_weights = [max(-audit_WEIGHT_LIMIT, min(audit_WEIGHT_LIMIT, value))
                       for value in log_weights]
        weights = [exp(value) for value in log_weights]
        _, inclusion = _marginals(weights, costs, budget)
        if min(inclusion) < audit_FLOOR:
            raise audit_CapacityRejected('抽检容量不足以让每卷都有正入样机会')
        geometric_target = exp(sum(log(prob) for prob in inclusion) / len(inclusion))
        if max(abs(prob - geometric_target) for prob in inclusion) <= audit_TOL:
            break
        log_weights = [value + log(geometric_target) - log(prob)
                       for value, prob in zip(log_weights, inclusion)]
    log_weights = [max(-audit_WEIGHT_LIMIT, min(audit_WEIGHT_LIMIT, value))
                   for value in log_weights]
    weights = [exp(value) for value in log_weights]

    # 等概率结构若查漏不达标，整体等比抬高权重直到下限达标
    feasible, inclusion = _marginals(weights, costs, budget)
    expected_detection = sum(prob * risk for prob, risk in zip(inclusion, risks))
    if expected_detection < detection_floor - audit_TOL:
        low, high = 0.0, audit_WEIGHT_LIMIT
        for _ in range(60):
            mid = (low + high) / 2.0
            factor = exp(mid)
            _, scaled_inclusion = _marginals([weight * factor for weight in weights], costs, budget)
            scaled_detection = sum(prob * risk for prob, risk in zip(scaled_inclusion, risks))
            if scaled_detection < detection_floor:
                low = mid
            else:
                high = mid
        factor = exp(high)
        weights = [min(exp(audit_WEIGHT_LIMIT), weight * factor) for weight in weights]
        feasible, inclusion = _marginals(weights, costs, budget)
        expected_detection = sum(prob * risk for prob, risk in zip(inclusion, risks))
        if expected_detection + audit_TOL < detection_floor:
            raise audit_CapacityRejected('预算约束下无法达到预期查漏下限')
        if min(inclusion) < audit_FLOOR:
            raise audit_CapacityRejected('抽检容量不足以让每卷都有正入样机会')

    # 权重定稿后只计算一次联合概率与设计方差
    _, inclusion_final, joint, variance_total, detection_final = audit_moments(
        weights, costs, risks, budget)
    inclusion = tuple(min(1.0, max(0.0, prob)) for prob in inclusion_final)
    joint = tuple(tuple(row) for row in joint)
    return audit_Design(budget, float(detection_floor), units, tuple(weights), inclusion, joint,
                        detection_final, feasible, variance_total, int(seed))


def audit_draw(design, rng):
    """按设计抽取一份名单：独立伯努利 + 预算内接受，重试只复用同一设计。"""
    probabilities = [weight / (1.0 + weight) for weight in design.weights]
    while True:
        chosen = tuple(unit.reference for unit, probability in
                       zip(design.units, probabilities) if rng.random() < probability)
        cost = sum(unit.cost for unit in design.units if unit.reference in chosen)
        if cost <= design.budget:
            return chosen, cost
