import json
import sqlite3
from contextlib import closing
from datetime import datetime, timezone

from .contracts import (audit_Design, audit_Estimate, audit_Finding, audit_Order, audit_Unit,
                        audit_ReplayConflict, audit_StaleSerial)
from ..accession_log.wire import rescan_canonical_json, rescan_fingerprint


def _design_from_document(design_document):
    units = tuple(audit_Unit(**entry) for entry in design_document['units'])
    design = audit_Design(design_document['budget'], design_document['detection_floor'], units,
                          tuple(design_document['weights']), tuple(design_document['inclusion']),
                          tuple(tuple(row) for row in design_document['joint']),
                          design_document['expected_detection'], design_document['feasibility'],
                          design_document['variance_total'], design_document['seed'])
    return design


class audit_OrderStore:
    """抽检单签发台账：同一重放标识重试只回放原名单，不重新抽样。"""

    def __init__(self, path):
        self.path = str(path)
        with closing(self.connect()) as connection:
            connection.execute('''CREATE TABLE IF NOT EXISTS audit_orders(
                serial INTEGER PRIMARY KEY, key TEXT UNIQUE NOT NULL, fingerprint TEXT NOT NULL,
                operator TEXT NOT NULL, issued_at TEXT NOT NULL, source_revision INTEGER NOT NULL,
                roster TEXT NOT NULL, cost INTEGER NOT NULL, design TEXT NOT NULL,
                findings TEXT NOT NULL, supersedes TEXT)''')

    def connect(self):
        connection = sqlite3.connect(self.path, timeout=12, isolation_level=None)
        connection.row_factory = sqlite3.Row
        return connection

    @staticmethod
    def hydrate(row):
        if row is None:
            return None
        design = _design_from_document(json.loads(row['design']))
        return audit_Order(row['serial'], row['key'], row['operator'], row['issued_at'],
                           row['source_revision'], row['fingerprint'], design,
                           tuple(json.loads(row['roster'])), row['cost'], row['supersedes'])

    def latest(self):
        with closing(self.connect()) as connection:
            return self.hydrate(connection.execute(
                'SELECT * FROM audit_orders ORDER BY serial DESC LIMIT 1').fetchone())

    def serial(self, number):
        with closing(self.connect()) as connection:
            return self.hydrate(connection.execute(
                'SELECT * FROM audit_orders WHERE serial=?', (number,)).fetchone())

    def timeline(self):
        with closing(self.connect()) as connection:
            return [dict(row) for row in connection.execute(
                'SELECT serial,key,fingerprint,operator,issued_at,source_revision,supersedes '
                'FROM audit_orders ORDER BY serial DESC')]

    def publish(self, key, operator, expected_serial, source_revision, design, roster, cost):
        operator = operator.strip()
        if not 4 <= len(key) <= 96 or not 1 <= len(operator) <= 64:
            raise ValueError('签发人或重放标识格式错误')
        design_document = design.public()
        document = {'source_revision': source_revision, 'design': design_document,
                    'roster': list(roster), 'cost': cost}
        identity = rescan_fingerprint(document)
        with closing(self.connect()) as connection, connection:
            connection.execute('BEGIN IMMEDIATE')
            existing_row = connection.execute(
                'SELECT * FROM audit_orders WHERE key=?', (key,)).fetchone()
            if existing_row:
                existing = self.hydrate(existing_row)
                if existing.fingerprint != identity or existing.operator != operator \
                        or existing.source_revision != source_revision:
                    raise audit_ReplayConflict('抽检重放标识已绑定其他名单或回执版本')
                return existing, False
            current = self.hydrate(connection.execute(
                'SELECT * FROM audit_orders ORDER BY serial DESC LIMIT 1').fetchone())
            serial = current.serial if current else 0
            if expected_serial != serial:
                raise audit_StaleSerial(f'当前抽检单序号为 {serial}')
            issued = datetime.now(timezone.utc).isoformat()
            supersedes = current.fingerprint if current else None
            order = audit_Order(serial + 1, key, operator, issued, source_revision, identity,
                                design, tuple(roster), cost, supersedes)
            connection.execute(
                'INSERT INTO audit_orders VALUES (?,?,?,?,?,?,?,?,?,?,?)',
                (order.serial, order.key, identity, operator, issued, source_revision,
                 rescan_canonical_json(list(order.roster)), cost,
                 rescan_canonical_json(design_document), '[]', supersedes))
            return order, True

    def record_findings(self, serial, findings):
        findings = tuple(audit_Finding(entry.reference, bool(entry.missing), entry.note)
                         for entry in findings)
        with closing(self.connect()) as connection, connection:
            connection.execute('BEGIN IMMEDIATE')
            row = connection.execute('SELECT * FROM audit_orders WHERE serial=?', (serial,)).fetchone()
            if row is None:
                return None
            order = self.hydrate(row)
            valid = {reference for reference in order.roster}
            if any(entry.reference not in valid for entry in findings):
                raise ValueError('结案结果包含名单外卷号')
            stored = {entry['reference']: entry for entry in json.loads(row['findings'])}
            for entry in findings:
                stored[entry.reference] = entry.public()
            connection.execute('UPDATE audit_orders SET findings=? WHERE serial=?',
                               (rescan_canonical_json(list(stored.values())), serial))
            return order, tuple(audit_Finding(item['reference'], bool(item['missing']), item.get('note', ''))
                                for item in stored.values())

    def findings(self, serial):
        with closing(self.connect()) as connection:
            row = connection.execute('SELECT findings FROM audit_orders WHERE serial=?',
                                     (serial,)).fetchone()
        if row is None:
            return None
        return tuple(audit_Finding(item['reference'], bool(item['missing']), item.get('note', ''))
                     for item in json.loads(row['findings']))
