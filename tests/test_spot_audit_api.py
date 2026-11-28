from fastapi.testclient import TestClient
import pytest

from scanproof.api import app


@pytest.fixture()
def client(monkeypatch, tmp_path):
    monkeypatch.setenv('DECISION_LOG', str(tmp_path / 'receipts.db'))
    monkeypatch.setenv('AUDIT_LOG', str(tmp_path / 'audit.db'))
    return TestClient(app)


def signed_revision(client):
    preview = client.post('/api/preview', json={'capacity': 0, 'unavailable': []}).json()
    report = preview['report']
    payload = {'capacity': 0, 'unavailable': [], 'fingerprint': report['fingerprint'],
               'operator': '验收复核员', 'key': 'plan-for-audit', 'expected_revision': 0}
    response = client.post('/api/issue', json=payload)
    assert response.status_code == 201
    return response.json()['revision']


def test_audit_preview_issue_retry_and_estimate_flow(client):
    revision = signed_revision(client)
    preview = client.post('/api/audit/preview',
                          json={'source_revision': revision, 'minutes': 60, 'detection_floor': 1.0})
    assert preview.status_code == 200
    body = preview.json()
    design = body['design']
    assert len(design['units']) == design['pool_size']
    assert all(probability > 0 for probability in design['inclusion'])
    assert body['candidate_cost'] <= 60
    assert design['expected_detection'] + 1e-9 >= design['detection_floor']

    issue_payload = {'source_revision': revision, 'minutes': 60, 'detection_floor': 1.0,
                     'key': 'audit-1', 'operator': '抽检班长', 'expected_serial': 0}
    first = client.post('/api/audit/issue', json=issue_payload)
    assert first.status_code == 201
    first_body = first.json()
    # 重试不换名单、不换概率
    replay = client.post('/api/audit/issue', json=issue_payload)
    assert replay.status_code == 200
    assert replay.json()['roster'] == first_body['roster']
    assert replay.json()['design']['inclusion'] == first_body['design']['inclusion']
    serial = first_body['serial']

    # 改参数重试冲突
    conflict = client.post('/api/audit/issue',
                           json={**issue_payload, 'minutes': 90})
    assert conflict.status_code == 409

    # 未结案不能估算
    assert client.get(f'/api/audit/orders/{serial}/estimate').status_code == 409
    findings = [{'reference': reference, 'missing': False} for reference in first_body['roster']]
    findings[0]['missing'] = True
    posted = client.post(f'/api/audit/orders/{serial}/findings', json=findings)
    assert posted.status_code == 200
    estimate = client.get(f'/api/audit/orders/{serial}/estimate')
    assert estimate.status_code == 200
    result = estimate.json()
    assert result['closed'] == len(first_body['roster']) and result['active'] == 0
    assert result['detected'] == 1 and 0 < result['rate'] <= 1
    assert result['standard_error'] >= 0


def test_audit_rejects_when_capacity_cannot_cover_any_volume(client):
    revision = signed_revision(client)
    response = client.post('/api/audit/preview',
                           json={'source_revision': revision, 'minutes': 1, 'detection_floor': 1.0})
    assert response.status_code == 422
    assert '入样机会' in response.json()['detail']


def test_audit_rejects_unreachable_detection_floor(client):
    revision = signed_revision(client)
    response = client.post('/api/audit/preview',
                           json={'source_revision': revision, 'minutes': 500, 'detection_floor': 999.0})
    assert response.status_code == 422


def test_audit_unknown_revision_and_order_are_404(client):
    assert client.post('/api/audit/preview',
                       json={'source_revision': 77, 'minutes': 60, 'detection_floor': 1.0}).status_code == 404
    assert client.get('/api/audit/orders/77').status_code == 404
    assert client.get('/api/audit/orders/77/estimate').status_code == 404


def test_audit_finding_outside_roster_rejected(client):
    revision = signed_revision(client)
    issue = client.post('/api/audit/issue',
                        json={'source_revision': revision, 'minutes': 60, 'detection_floor': 1.0,
                              'key': 'audit-2', 'operator': '抽检班长', 'expected_serial': 0})
    serial = issue.json()['serial']
    response = client.post(f'/api/audit/orders/{serial}/findings',
                           json=[{'reference': 'NOT-IN-ROSTER', 'missing': True}])
    assert response.status_code == 422


def test_audit_order_index_lists_signed_orders(client):
    revision = signed_revision(client)
    client.post('/api/audit/issue',
                json={'source_revision': revision, 'minutes': 60, 'detection_floor': 1.0,
                      'key': 'audit-3', 'operator': '抽检班长', 'expected_serial': 0})
    index = client.get('/api/audit/orders').json()['orders']
    assert len(index) == 1 and index[0]['key'] == 'audit-3'
    detail = client.get(f'/api/audit/orders/{index[0]["serial"]}').json()
    assert detail['roster'] and detail['findings'] == []
