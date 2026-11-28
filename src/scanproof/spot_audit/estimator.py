"""整池漏页率的 Horvitz-Thompson 估计。

入样概率以签发时锁定的快照为准；未结案样本不能当作无漏页，
因此只要抽检单里还有未结案卷就拒绝估算。
"""
from math import sqrt

from .contracts import audit_Estimate, audit_Finding, audit_OrderOpen


def audit_estimate(order, findings):
    """findings: 仅接受结案卷 {reference: missing_bool}，缺卷即视为未结案。"""
    roster = set(order.roster)
    settled = dict(findings)
    unknown = sorted(roster - set(settled))
    extra = sorted(set(settled) - roster)
    if extra:
        raise ValueError(f'结案结果包含名单外卷号: {extra[0]}')
    if unknown:
        raise audit_OrderOpen(f'还有 {len(unknown)} 卷未结案，不能估算整池漏页率')

    design = order.design
    units = design.units
    inclusion = design.inclusion
    joint = design.joint
    index = {unit.reference: pos for pos, unit in enumerate(units)}
    observed = {reference: 1.0 if bool(missing) else 0.0 for reference, missing in settled.items()}

    weighted_detection = sum(observed[reference] / inclusion[index[reference]] for reference in order.roster)
    rate = weighted_detection / len(units)

    # HT 方差估计量（基于实现的样本名单，对设计方差无偏）：
    # 对角项 (1-pi_i)*(y_i/pi_i)^2
    # 交叉项 2*(pi_ij-pi_i*pi_j)/pi_ij * (y_i/pi_i)*(y_j/pi_j)
    # 互斥对不会同时入样，自然不出现在名单里。
    variance_total = 0.0
    rostered = [index[reference] for reference in order.roster]
    for position, i in enumerate(rostered):
        pi_i = inclusion[i]
        y_i = observed[units[i].reference]
        variance_total += (1.0 - pi_i) * (y_i / pi_i) ** 2
        for j in rostered[position + 1:]:
            pi_j = inclusion[j]
            pi_ij = joint[i][j]
            y_j = observed[units[j].reference]
            if pi_ij <= 0.0:  # 理论上不会发生（两者已同时入样），防御性处理
                continue
            variance_total += 2.0 * (pi_ij - pi_i * pi_j) / pi_ij * (y_i / pi_i) * (y_j / pi_j)
    variance = max(0.0, variance_total) / (len(units) ** 2)

    result_findings = tuple(audit_Finding(reference, bool(settled[reference])) for reference in order.roster)
    return audit_Estimate(order.serial, len(roster), 0, len(units), rate, variance,
                          sqrt(variance), sum(observed.values()), weighted_detection, result_findings)
