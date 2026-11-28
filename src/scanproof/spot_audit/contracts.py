from dataclasses import dataclass, field


@dataclass(frozen=True, slots=True)
class audit_Unit:
    """抽检池中的一卷，来自已签回执里等待容量/持续观测的单据。"""
    reference: str
    area: str
    cost: int
    risk: float

    def public(self):
        return {'reference': self.reference, 'area': self.area, 'cost': self.cost, 'risk': self.risk}


@dataclass(frozen=True, slots=True)
class audit_Design:
    """一次抽检单的抽样设计：条件泊松抽样（预算内接受）。

    weights 为各卷的原始泊松权重 exp(lambda)；inclusion 为签发时锁定的入样概率。
    所有可行名单（总工时 <= budget）均有正概率，任何被接受的名单都不会超时。
    joint 为联合入样概率矩阵（签发时一并锁定，供 HT 方差估计使用）。
    """
    budget: int
    detection_floor: float
    units: tuple[audit_Unit, ...]
    weights: tuple[float, ...]
    inclusion: tuple[float, ...]
    joint: tuple[tuple[float, ...], ...]
    expected_detection: float
    feasibility: float
    variance_total: float
    seed: int

    def public(self):
        return {'budget': self.budget, 'detection_floor': self.detection_floor,
                'pool_size': len(self.units),
                'units': [unit.public() for unit in self.units],
                'inclusion': list(self.inclusion),
                'weights': list(self.weights),
                'joint': [list(row) for row in self.joint],
                'expected_detection': self.expected_detection,
                'feasibility': self.feasibility,
                'variance_total': self.variance_total,
                'seed': self.seed}

    def rounded(self):
        """对外展示用的舍入副本，存储与重放始终走全精度 public()（含 joint）。"""
        document = self.public()
        document['inclusion'] = [round(prob, 6) for prob in self.inclusion]
        document['weights'] = [round(weight, 6) for weight in self.weights]
        document.pop('joint')  # 联合矩阵仅内部用于方差估计，不对外展开
        document['expected_detection'] = round(self.expected_detection, 6)
        document['feasibility'] = round(self.feasibility, 8)
        document['variance_total'] = round(self.variance_total, 8)
        return document


@dataclass(frozen=True, slots=True)
class audit_Order:
    """已签发的抽检单：名单与入样概率在签发瞬间固化，重试不换样。"""
    serial: int
    key: str
    operator: str
    issued_at: str
    source_revision: int
    fingerprint: str
    design: audit_Design
    roster: tuple[str, ...]
    cost: int
    supersedes: str | None

    def public(self):
        return {'serial': self.serial, 'key': self.key, 'operator': self.operator,
                'issued_at': self.issued_at, 'source_revision': self.source_revision,
                'fingerprint': self.fingerprint, 'roster': list(self.roster),
                'cost': self.cost, 'supersedes': self.supersedes, 'design': self.design.public()}


@dataclass(frozen=True, slots=True)
class audit_Finding:
    reference: str
    missing: bool
    note: str = ''

    def public(self):
        return {'reference': self.reference, 'missing': self.missing, 'note': self.note}


@dataclass(frozen=True, slots=True)
class audit_Estimate:
    """结案后的整池漏页率 Horvitz-Thompson 估计，概率取自签发时快照。"""
    serial: int
    closed: int
    active: int
    total: int
    rate: float
    variance: float
    standard_error: float
    detected: int
    weighted_detection: float
    findings: tuple[audit_Finding, ...] = field(default_factory=tuple)

    def public(self):
        return {'serial': self.serial, 'closed': self.closed, 'active': self.active,
                'total': self.total, 'rate': round(self.rate, 6),
                'variance': round(self.variance, 8),
                'standard_error': round(self.standard_error, 6),
                'detected': self.detected,
                'weighted_detection': round(self.weighted_detection, 6),
                'findings': [finding.public() for finding in self.findings]}


class audit_CapacityRejected(ValueError):
    """抽检容量不足以让每卷都有正入样机会。"""


class audit_OrderOpen(ValueError):
    """抽检样本未全部结案，不能估算整池漏页率。"""


class audit_ReplayConflict(ValueError):
    pass


class audit_StaleSerial(ValueError):
    pass
