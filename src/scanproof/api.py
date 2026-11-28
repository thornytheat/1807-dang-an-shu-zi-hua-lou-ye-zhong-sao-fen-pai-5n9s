from functools import lru_cache
from pathlib import Path
import os
from typing import Annotated

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import HTMLResponse, Response, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .workflow import Session,rescan_DEFAULT_INPUT,rescan_DEFAULT_CLOCK
from .profile import rescan_TITLE,rescan_ROLE,rescan_DOCUMENT,rescan_OUTCOME,rescan_UNIT,rescan_ACTION,rescan_HOLD,rescan_BASE_CAPACITY,rescan_CAPACITY_LABEL,rescan_AREA_NAMES,rescan_BRIEF
from .accession_log.service import rescan_ReceiptStore, rescan_export_plan, rescan_verify_receipt_chain, rescan_signed_batch_totals, rescan_signed_review_queue
from .accession_log.contracts import rescan_ReplayConflict, rescan_StalePlan
from .spot_audit.store import audit_OrderStore
from .spot_audit.service import audit_pool_from_receipt, audit_preview, audit_issue_order, audit_order_estimate
from .spot_audit.contracts import (audit_CapacityRejected, audit_OrderOpen, audit_ReplayConflict,
                                   audit_StaleSerial, audit_Finding)

app = FastAPI(title=rescan_TITLE,description=rescan_BRIEF,version='1.0.0')
rescan_WEB = Path(__file__).with_name('web')
app.mount('/assets',StaticFiles(directory=rescan_WEB),name='assets')

class rescan_Scenario(BaseModel):
    capacity: int = Field(default=rescan_BASE_CAPACITY, strict=True, ge=0, le=5000)
    unavailable: list[str] = Field(default_factory=list, max_length=3)

class rescan_Issue(rescan_Scenario):
    fingerprint: str = Field(min_length=64,max_length=64)
    key: str = Field(min_length=4,max_length=96)
    operator: str = Field(min_length=1,max_length=64)
    expected_revision: int = Field(ge=0)

class audit_PreviewRequest(BaseModel):
    source_revision: int = Field(ge=1)
    minutes: int = Field(strict=True, ge=1, le=5000)
    detection_floor: float = Field(gt=0, le=1000)

class audit_IssueRequest(audit_PreviewRequest):
    key: str = Field(min_length=4,max_length=96)
    operator: str = Field(min_length=1,max_length=64)
    expected_serial: int = Field(ge=0)

class audit_FindingRequest(BaseModel):
    reference: str = Field(min_length=1,max_length=96)
    missing: bool
    note: str = Field(default='', max_length=200)

@lru_cache(maxsize=3)
def rescan_from_disk(source,clock,source_mtime,clock_mtime):
    return Session(source,clock)


def current():
    try:
        source = Path(os.environ.get('BATCH_SOURCE',rescan_DEFAULT_INPUT))
        clock = Path(os.environ.get('BATCH_CLOCK',rescan_DEFAULT_CLOCK))
        return rescan_from_disk(source,clock,source.stat().st_mtime_ns,clock.stat().st_mtime_ns)
    except (OSError,ValueError) as rescan_error:
        raise HTTPException(status_code=422,detail=str(rescan_error)) from rescan_error


def rescan_storage():
    rescan_destination = Path(os.environ.get('DECISION_LOG','state/receipts.db'))
    rescan_destination.parent.mkdir(parents=True,exist_ok=True)
    return rescan_ReceiptStore(rescan_destination)


def audit_storage():
    destination = Path(os.environ.get('AUDIT_LOG','state/spot-audit.db'))
    destination.parent.mkdir(parents=True,exist_ok=True)
    return audit_OrderStore(destination)


def rescan_preview(session,scenario):
    try:
        return session.document(scenario.capacity,scenario.unavailable)
    except ValueError as rescan_error:
        raise HTTPException(status_code=422,detail=str(rescan_error)) from rescan_error

@app.get('/',response_class=HTMLResponse,include_in_schema=False)
def rescan_workbench():
    return (rescan_WEB/'index.html').read_text(encoding='utf-8')

@app.get('/health')
def rescan_health():
    return {'status':'ok','project':'scanproof'}

@app.get('/api/catalog')
def rescan_catalog():
    return {'title':rescan_TITLE,'role':rescan_ROLE,'document':rescan_DOCUMENT,'outcome':rescan_OUTCOME,'unit':rescan_UNIT,'action':rescan_ACTION,
            'hold':rescan_HOLD,'capacity':rescan_BASE_CAPACITY,'capacity_label':rescan_CAPACITY_LABEL,'areas':rescan_AREA_NAMES,'brief':rescan_BRIEF}

@app.get('/api/plan')
def rescan_active_plan():
    report = current().document()
    rescan_latest = rescan_storage().latest()
    return {'report':report,'revision':rescan_latest.revision if rescan_latest else 0}

@app.post('/api/preview')
def scenario(request:rescan_Scenario):
    session = current()
    return {'report':rescan_preview(session,request),'comparison':session.difference(request.capacity,request.unavailable)}

@app.get('/api/records/{reference}')
def rescan_record(reference:str):
    try:
        return current().explain(reference)
    except KeyError as rescan_error:
        raise HTTPException(status_code=404,detail='本批没有该单据') from rescan_error

@app.get('/api/evidence')
def rescan_evidence():
    return current().evidence()

@app.get('/api/diagnostics')
def rescan_diagnostics():
    return current().diagnostics()

@app.get('/api/rejections')
def rescan_rejections():
    return {'rows':current().rejection_manifest()}

@app.get('/api/export')
def rescan_file_export(capacity:Annotated[int,Query(ge=0,le=5000)]=rescan_BASE_CAPACITY,
                unavailable:Annotated[list[str] | None,Query()]=None):
    try:
        key,plan,_ = current().preview(capacity,unavailable or ())
    except ValueError as rescan_error:
        raise HTTPException(status_code=422,detail=str(rescan_error)) from rescan_error
    rescan_file = rescan_export_plan(plan,key)
    return Response(rescan_file.contents,media_type='text/csv; charset=utf-8',headers={
        'Content-Disposition':f'attachment; filename="{rescan_file.filename}"','X-Content-SHA256':rescan_file.sha256})

@app.post('/api/issue')
def rescan_issue(request:rescan_Issue):
    report = rescan_preview(current(),request)
    if report['fingerprint']!=request.fingerprint:
        raise HTTPException(status_code=409,detail='预览已变更，请重算后签发')
    try:
        rescan_entry,rescan_created = rescan_storage().publish(request.key,request.operator,request.expected_revision,report)
    except (rescan_StalePlan,rescan_ReplayConflict) as rescan_error:
        raise HTTPException(status_code=409,detail=str(rescan_error)) from rescan_error
    except ValueError as rescan_error:
        raise HTTPException(status_code=422,detail=str(rescan_error)) from rescan_error
    return JSONResponse(rescan_entry.public(),status_code=201 if rescan_created else 200)

@app.get('/api/issued')
def rescan_signed_index():
    rescan_book = rescan_storage()
    return {'history':rescan_book.timeline(),'integrity':rescan_verify_receipt_chain(rescan_book)}

@app.get('/api/issued/{revision}/review')
def rescan_signed_review(revision:int):
    rescan_tasks=rescan_signed_review_queue(rescan_storage(),revision)
    if rescan_tasks is None:
        raise HTTPException(status_code=404,detail='签发版本不存在')
    return {'review':rescan_tasks}

@app.get('/api/issued/{revision}/totals')
def rescan_signed_totals(revision:int):
    rescan_result=rescan_signed_batch_totals(rescan_storage(),revision)
    if rescan_result is None:
        raise HTTPException(status_code=404,detail='签发版本不存在')
    return rescan_result

@app.get('/api/issued/{revision}')
def rescan_signed_revision(revision:int):
    rescan_result=rescan_storage().revision(revision)
    if rescan_result is None:
        raise HTTPException(status_code=404,detail='签发版本不存在')
    return rescan_result.public()


@app.post('/api/audit/preview')
def audit_preview_endpoint(request:audit_PreviewRequest):
    receipt_store = rescan_storage()
    receipt = receipt_store.revision(request.source_revision)
    if receipt is None:
        raise HTTPException(status_code=404,detail='签发回执不存在，无法建立抽检池')
    try:
        design, roster, cost = audit_preview(receipt, request.minutes, request.detection_floor)
    except audit_CapacityRejected as error:
        raise HTTPException(status_code=422,detail=str(error)) from error
    except ValueError as error:
        raise HTTPException(status_code=422,detail=str(error)) from error
    return {'source_revision': request.source_revision,
            'design': design.rounded(),
            'candidate_roster': list(roster), 'candidate_cost': cost}


@app.post('/api/audit/issue')
def audit_issue_endpoint(request:audit_IssueRequest):
    try:
        order, created = audit_issue_order(
            audit_storage(), rescan_storage(), request.source_revision,
            request.minutes, request.detection_floor,
            request.key, request.operator, request.expected_serial)
    except audit_CapacityRejected as error:
        raise HTTPException(status_code=422,detail=str(error)) from error
    except (audit_StaleSerial, audit_ReplayConflict) as error:
        raise HTTPException(status_code=409,detail=str(error)) from error
    except ValueError as error:
        raise HTTPException(status_code=422,detail=str(error)) from error
    document = order.public()
    document['design'] = order.design.rounded()
    return JSONResponse(document, status_code=201 if created else 200)


@app.get('/api/audit/orders')
def audit_order_index():
    return {'orders': audit_storage().timeline()}


@app.get('/api/audit/orders/{serial}')
def audit_order_detail(serial:int):
    order = audit_storage().serial(serial)
    if order is None:
        raise HTTPException(status_code=404,detail='抽检单不存在')
    document = order.public()
    document['design'] = order.design.rounded()
    document['findings'] = [entry.public() for entry in audit_storage().findings(serial)]
    return document


@app.post('/api/audit/orders/{serial}/findings')
def audit_record_findings(serial:int, entries:list[audit_FindingRequest]):
    if not entries:
        raise HTTPException(status_code=422,detail='至少提交一条结案结果')
    store = audit_storage()
    if store.serial(serial) is None:
        raise HTTPException(status_code=404,detail='抽检单不存在')
    findings = [audit_Finding(entry.reference, entry.missing, entry.note) for entry in entries]
    try:
        _, stored = store.record_findings(serial, findings)
    except ValueError as error:
        raise HTTPException(status_code=422,detail=str(error)) from error
    return {'serial': serial, 'findings': [entry.public() for entry in stored]}


@app.get('/api/audit/orders/{serial}/estimate')
def audit_pool_estimate(serial:int):
    store = audit_storage()
    if store.serial(serial) is None:
        raise HTTPException(status_code=404,detail='抽检单不存在')
    try:
        estimate = audit_order_estimate(store, serial)
    except audit_OrderOpen as error:
        raise HTTPException(status_code=409,detail=str(error)) from error
    return estimate.public()
