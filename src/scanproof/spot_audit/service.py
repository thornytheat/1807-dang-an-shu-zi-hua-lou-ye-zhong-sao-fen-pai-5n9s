import random
from hashlib import sha256

from .contracts import audit_Unit
from .design import audit_design, audit_draw
from .estimator import audit_estimate
from ..accession_log.wire import rescan_fingerprint

audit_POOL_STATES = ('waiting', 'monitor')


def audit_pool_from_receipt(receipt):
    """从已签重扫回执里取等待容量与持续观测的卷，冻结其余状态。"""
    if receipt is None:
        raise ValueError('指定的签发回执不存在')
    payload = receipt.payload
    if 'queue' not in payload:
        raise ValueError('签发回执没有方案清单')
    units = []
    seen = set()
    for entry in payload['queue']:
        if entry['state'] not in audit_POOL_STATES:
            continue
        if entry['reference'] in seen:
            raise ValueError('签发快照含同号单据')
        seen.add(entry['reference'])
        units.append(audit_Unit(entry['reference'], entry['area'],
                                int(entry['request']), float(entry['prediction'])))
    return tuple(units)


def audit_seed(source_revision, budget, detection_floor, units):
    basis = rescan_fingerprint({'source_revision': source_revision, 'budget': budget,
                                'detection_floor': detection_floor,
                                'pool': [unit.public() for unit in units]})
    return int.from_bytes(sha256(basis.encode()).digest()[:8], 'big')


def audit_preview(receipt, budget, detection_floor):
    """生成抽样设计与一份候选名单（不入台账，重试不影响已签名单）。"""
    units = audit_pool_from_receipt(receipt)
    seed = audit_seed(receipt.revision, budget, detection_floor, units)
    design = audit_design(units, budget, detection_floor, seed)
    roster, cost = audit_draw(design, random.Random(seed))
    return design, roster, cost


def audit_issue_order(store, receipt_store, source_revision, budget, detection_floor,
                      key, operator, expected_serial):
    receipt = receipt_store.revision(source_revision)
    units = audit_pool_from_receipt(receipt)
    seed = audit_seed(source_revision, budget, detection_floor, units)
    design = audit_design(units, budget, detection_floor, seed)
    roster, cost = audit_draw(design, random.Random(seed))
    return store.publish(key, operator, expected_serial, source_revision, design, roster, cost)


def audit_order_estimate(store, serial):
    order = store.serial(serial)
    if order is None:
        return None
    findings = store.findings(serial)
    settled = {entry.reference: entry.missing for entry in findings}
    return audit_estimate(order, settled)


def audit_design_quality(design):
    """对外汇报设计的关键统计量，供预览核对达标与误差。"""
    costs = [unit.cost for unit in design.units]
    return {'pool_size': len(design.units),
            'min_inclusion': min(design.inclusion),
            'max_inclusion': max(design.inclusion),
            'expected_roster_cost': sum(prob * cost for prob, cost in zip(design.inclusion, costs)),
            'expected_detection': design.expected_detection,
            'detection_floor': design.detection_floor,
            'detection_met': design.expected_detection + 1e-9 >= design.detection_floor,
            'rate_variance': design.variance_total / (len(design.units) ** 2),
            'feasibility': design.feasibility}
