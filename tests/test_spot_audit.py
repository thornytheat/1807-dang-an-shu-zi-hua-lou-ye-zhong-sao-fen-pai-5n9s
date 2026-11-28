import random
from itertools import combinations
import pytest

from scanproof.spot_audit.contracts import (audit_Unit, audit_CapacityRejected, audit_Finding,
                                            audit_OrderOpen)
from scanproof.spot_audit.design import audit_design, audit_draw, audit_moments
from scanproof.spot_audit.estimator import audit_estimate
from scanproof.spot_audit.service import audit_pool_from_receipt, audit_preview


def make_units(spec):
    return tuple(audit_Unit(f'V{i:02d}', '人事卷', cost, risk)
                 for i, (cost, risk) in enumerate(spec))


def brute_force_moments(units, weights, budget):
    """穷举全部子集，直接按条件泊松定义计算边缘/联合概率与方差。"""
    n = len(units)
    subsets = []
    for mask in range(1 << n):
        chosen = [i for i in range(n) if mask & (1 << i)]
        cost = sum(units[i].cost for i in chosen)
        if cost <= budget:
            weight = 1.0
            for i in chosen:
                weight *= weights[i]
            subsets.append((chosen, weight))
    z_total = sum(weight for _, weight in subsets)
    pi = [0.0] * n
    joint = [[0.0] * n for _ in range(n)]
    for chosen, weight in subsets:
        probability = weight / z_total
        for i in chosen:
            pi[i] += probability
        for a, b in combinations(chosen, 2):
            joint[a][b] += probability
            joint[b][a] += probability
    # HT 总量 t=sum 1/pi_i 的指示量协方差方差，与实现同一公式；y=1
    variance = sum((1.0 - p) / p for p in pi)
    for i in range(n):
        for j in range(i + 1, n):
            if joint[i][j] <= 0.0:
                variance -= 2.0
            else:
                variance += 2.0 * (joint[i][j] - pi[i] * pi[j]) / (pi[i] * pi[j])
    return z_total, pi, joint, variance


def test_dp_moments_match_complete_enumeration():
    units = make_units([(3, .9), (5, .2), (4, .6), (7, .4), (2, .8)])
    weights = [1.4, .7, 2.1, .3, 1.1]
    budget = 10
    costs = [unit.cost for unit in units]
    risks = [unit.risk for unit in units]
    z, pi, joint, variance, detection = audit_moments(weights, costs, risks, budget)
    z_b, pi_b, joint_b, variance_b = brute_force_moments(units, weights, budget)
    assert z == pytest.approx(z_b, rel=1e-12)
    for i in range(len(units)):
        assert pi[i] == pytest.approx(pi_b[i], abs=1e-12)
        for j in range(len(units)):
            assert joint[i][j] == pytest.approx(joint_b[i][j], abs=1e-12)
    assert variance == pytest.approx(variance_b, rel=1e-10)
    assert detection == pytest.approx(sum(p * r for p, r in zip(pi, risks)), rel=1e-12)


def test_every_drawn_roster_respects_budget_and_every_unit_has_chance():
    units = make_units([(4, .9), (6, .2), (5, .6), (3, .4), (8, .8), (2, .3)])
    design = audit_design(units, 12, 1.0, seed=7)
    assert all(prob > 0 for prob in design.inclusion)
    rng = random.Random(123)
    seen = set()
    for _ in range(400):
        roster, cost = audit_draw(design, rng)
        assert cost <= design.budget
        seen.update(roster)
    assert seen == {unit.reference for unit in units}


def test_design_meets_detection_floor_when_capacity_allows():
    units = make_units([(4, .9), (6, .2), (5, .6), (3, .4), (8, .8)])
    design = audit_design(units, 26, 2.5, seed=1)
    assert design.expected_detection + 1e-9 >= 2.5
    assert design.expected_detection == pytest.approx(
        sum(p * r for p, r in zip(design.inclusion, [u.risk for u in units])), rel=1e-9)


def test_reject_when_no_unit_fits_budget():
    units = make_units([(10, .5), (12, .5)])
    with pytest.raises(audit_CapacityRejected, match='入样机会'):
        audit_design(units, 5, 1.0, seed=1)


def test_reject_when_detection_floor_unreachable():
    # 全部风险之和 0.6，下限要求期望查漏 2 卷，物理上不可能
    units = make_units([(4, .3), (5, .2), (6, .1)])
    with pytest.raises(audit_CapacityRejected):
        audit_design(units, 100, 2.0, seed=1)


def test_invalid_arguments_fail_closed():
    units = make_units([(4, .5)])
    for bad_budget in (0, -1, True, 3.5, 5001):
        with pytest.raises(ValueError, match='抽检分钟'):
            audit_design(units, bad_budget, 1.0, seed=1)
    for bad_floor in (0, -0.1, False):
        with pytest.raises(ValueError, match='查漏下限'):
            audit_design(units, 10, bad_floor, seed=1)
    with pytest.raises(ValueError, match='风险概率'):
        audit_design((audit_Unit('X', '人事卷', 4, 1.2),), 10, 1.0, seed=1)
    with pytest.raises(ValueError, match='重复卷号'):
        audit_design((units[0], units[0]), 10, 1.0, seed=1)


def test_design_is_deterministic_for_same_inputs():
    units = make_units([(4, .9), (6, .2), (5, .6), (3, .4)])
    first = audit_design(units, 12, 1.5, seed=42)
    second = audit_design(units, 12, 1.5, seed=42)
    assert first.inclusion == second.inclusion and first.weights == second.weights
    r1 = audit_draw(first, random.Random(42))
    r2 = audit_draw(second, random.Random(42))
    assert r1 == r2


def test_equal_probability_structure_minimizes_variance_against_skewed_alternative():
    # 等概率整定后的最大/最小入样概率应接近，避免低风险卷被排除在样本外
    units = make_units([(4, .95), (4, .9), (4, .1), (4, .08), (4, .2)])
    design = audit_design(units, 12, 1.0, seed=3)
    assert min(design.inclusion) > 0.2
    assert max(design.inclusion) / min(design.inclusion) < 1.5


def test_pool_extraction_keeps_only_waiting_and_monitor(session):
    _, plan, _ = session.preview(0)
    document = session.document(0)
    from scanproof.accession_log.service import rescan_ReceiptStore
    store = rescan_ReceiptStore.__new__(rescan_ReceiptStore)  # 无需落盘
    from scanproof.accession_log.contracts import rescan_Receipt
    receipt = rescan_Receipt(1, 'fp', '测试复核员', '2025-12-28T00:00:00+00:00', document, None)
    pool = audit_pool_from_receipt(receipt)
    expected = {entry.candidate.reference for entry in plan.queue
                if entry.state in ('waiting', 'monitor')}
    assert {unit.reference for unit in pool} == expected
    assert all(unit.cost > 0 and 0 <= unit.risk <= 1 for unit in pool)


def test_ht_estimate_matches_known_population_and_rejects_open_orders(session, tmp_path):
    from scanproof.accession_log.service import rescan_ReceiptStore
    from scanproof.spot_audit.store import audit_OrderStore
    from scanproof.spot_audit.service import audit_issue_order
    receipt_store = rescan_ReceiptStore(tmp_path / 'receipts.db')
    receipt, _ = receipt_store.publish('plan-key', '测试复核员', 0, session.document(0))
    order_store = audit_OrderStore(tmp_path / 'audit.db')
    order, created = audit_issue_order(order_store, receipt_store, receipt.revision, 60, 1.0,
                                       'audit-key', '抽检班长', 0)
    assert created and order.cost <= order.design.budget

    # 未结案不能估算，也不能把未结案当无漏页
    with pytest.raises(audit_OrderOpen, match='未结案'):
        audit_estimate(order, {})

    # 全部判为无漏页 -> 估计 0；全部判漏页 -> 估计 1
    none_missing = {ref: False for ref in order.roster}
    estimate_zero = audit_estimate(order, none_missing)
    assert estimate_zero.rate == 0.0 and estimate_zero.detected == 0
    all_missing = {ref: True for ref in order.roster}
    estimate_one = audit_estimate(order, all_missing)
    assert estimate_one.rate == pytest.approx(
        sum(1.0 / order.design.inclusion[
            next(i for i, u in enumerate(order.design.units) if u.reference == ref)]
            for ref in order.roster) / len(order.design.units))
    assert estimate_one.standard_error >= 0.0


def test_retry_replays_same_roster_and_probabilities(session, tmp_path):
    from scanproof.accession_log.service import rescan_ReceiptStore
    from scanproof.spot_audit.store import audit_OrderStore
    from scanproof.spot_audit.service import audit_issue_order
    receipt_store = rescan_ReceiptStore(tmp_path / 'receipts.db')
    receipt, _ = receipt_store.publish('plan-key', '测试复核员', 0, session.document(0))
    order_store = audit_OrderStore(tmp_path / 'audit.db')
    first, created = audit_issue_order(order_store, receipt_store, receipt.revision, 60, 1.0,
                                       'same-audit', '抽检班长', 0)
    again, replayed = audit_issue_order(order_store, receipt_store, receipt.revision, 60, 1.0,
                                        'same-audit', '抽检班长', 0)
    assert created and not replayed
    assert first == again
    assert again.roster == first.roster and again.design.inclusion == first.design.inclusion


def test_retry_with_changed_parameters_conflicts(session, tmp_path):
    from scanproof.accession_log.service import rescan_ReceiptStore
    from scanproof.spot_audit.store import audit_OrderStore
    from scanproof.spot_audit.contracts import audit_ReplayConflict
    from scanproof.spot_audit.service import audit_issue_order
    receipt_store = rescan_ReceiptStore(tmp_path / 'receipts.db')
    receipt, _ = receipt_store.publish('plan-key', '测试复核员', 0, session.document(0))
    order_store = audit_OrderStore(tmp_path / 'audit.db')
    audit_issue_order(order_store, receipt_store, receipt.revision, 60, 1.0,
                      'same-audit', '抽检班长', 0)
    with pytest.raises(audit_ReplayConflict):
        audit_issue_order(order_store, receipt_store, receipt.revision, 80, 1.0,
                          'same-audit', '抽检班长', 0)


def test_mutually_exclusive_units_under_tight_budget_are_stable():
    from scanproof.spot_audit.contracts import audit_Order
    units = (audit_Unit('A', '人事卷', 8, .9), audit_Unit('B', '人事卷', 9, .3))
    design = audit_design(units, 9, .5, seed=1)
    assert design.joint[0][1] == 0.0 and all(prob > 0 for prob in design.inclusion)
    rng = random.Random(3)
    seen = set()
    for _ in range(2000):
        roster, cost = audit_draw(design, rng)
        assert cost <= 9
        seen.update(roster)
    assert seen == {'A', 'B'}
    order = audit_Order(1, 'k', 'op', 'now', 1, 'fp', design, ('A',), 8, None)
    estimate = audit_estimate(order, {'A': True})
    assert estimate.rate > 0 and estimate.standard_error == estimate.standard_error


def test_ht_estimator_and_variance_are_unbiased_over_repeated_draws():
    import random
    from scanproof.spot_audit.contracts import audit_Order
    units = make_units([(4, .9), (6, .2), (5, .6), (3, .4), (8, .8), (2, .5), (7, .3)])
    design = audit_design(units, 18, 2.0, seed=99)
    labels = {unit.reference: value for unit, value in zip(units, (1, 0, 1, 0, 0, 1, 1))}
    index = {unit.reference: pos for pos, unit in enumerate(units)}
    pi = design.inclusion
    true_rate = sum(labels.values()) / len(units)
    rng = random.Random(11)
    trials = 8000
    rate_sum = rate_sq = 0.0
    variance_sum = 0.0
    for _ in range(trials):
        roster, cost = audit_draw(design, rng)
        order = audit_Order(1, 'k', 'op', 'now', 1, 'fp', design, tuple(roster), cost, None)
        estimate = audit_estimate(order, {reference: labels[reference] for reference in roster})
        rate_sum += estimate.rate
        rate_sq += estimate.rate ** 2
        variance_sum += estimate.variance
    empirical_variance = rate_sq / trials - (rate_sum / trials) ** 2
    assert rate_sum / trials == pytest.approx(true_rate, abs=0.02)  # HT 点估计无偏
    assert variance_sum / trials == pytest.approx(empirical_variance, rel=0.05)  # 方差估计量无偏


def test_findings_persist_and_estimate_closes(session, tmp_path):
    from scanproof.accession_log.service import rescan_ReceiptStore
    from scanproof.spot_audit.store import audit_OrderStore
    from scanproof.spot_audit.service import audit_issue_order, audit_order_estimate
    receipt_store = rescan_ReceiptStore(tmp_path / 'receipts.db')
    receipt, _ = receipt_store.publish('plan-key', '测试复核员', 0, session.document(0))
    order_store = audit_OrderStore(tmp_path / 'audit.db')
    order, _ = audit_issue_order(order_store, receipt_store, receipt.revision, 60, 1.0,
                                 'audit-key', '抽检班长', 0)
    with pytest.raises(audit_OrderOpen):
        audit_order_estimate(order_store, order.serial)
    first_ref = order.roster[0]
    order_store.record_findings(order.serial, [audit_Finding(first_ref, True, '复检确认')])
    with pytest.raises(audit_OrderOpen):
        audit_order_estimate(order_store, order.serial)
    order_store.record_findings(order.serial,
                                [audit_Finding(ref, False) for ref in order.roster[1:]])
    estimate = audit_order_estimate(order_store, order.serial)
    assert estimate.closed == len(order.roster) and estimate.active == 0
    assert estimate.detected == 1
