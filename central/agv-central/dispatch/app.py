import hmac
import json
import secrets
from pathlib import Path

from typing import Optional

from fastapi import Body, Depends, FastAPI, Header, Query, Request
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from . import chat
from . import records as rec
from .domain import Conflict, Store, require


def credentials(data_dir):
    path = Path(data_dir)/'credentials.json'
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open('x', encoding='utf-8') as f:
            json.dump({r: secrets.token_urlsafe(32) for r in ('operator','supplier','collector','viewer')}, f)
        path.chmod(0o600)
    keys = json.loads(path.read_text(encoding='utf-8'))
    if 'viewer' not in keys:
        # 12/11: read-only key for the local PC dashboard / chatbot (records only, no commands)
        keys['viewer'] = secrets.token_urlsafe(32)
        tmp = path.with_suffix('.tmp')
        tmp.write_text(json.dumps(keys), encoding='utf-8')
        tmp.chmod(0o600)
        tmp.replace(path)
    return keys


def create_app(data_dir='data', max_age=15, tokens=None, clock=None):
    data_dir = Path(data_dir)
    store = Store(data_dir/'central.sqlite3', max_age=max_age, **({'clock': clock} if clock else {}))
    tokens = tokens or credentials(data_dir)
    app = FastAPI(title='AGV 공통 관제 API', version='1.0.0', docs_url=None, redoc_url=None, openapi_url=None)
    app.state.store = store

    @app.exception_handler(Conflict)
    async def conflict(_request, exc):
        return JSONResponse(status_code=exc.status, content=dict(error=exc.code, message=exc.message, detail=exc.detail))

    @app.middleware('http')
    async def limits(request: Request, call_next):
        length = request.headers.get('content-length', '0')
        limit = store.PHOTO_MAX_BYTES if request.url.path == '/api/v1/robots/me/photos' else 65536
        if not length.isdigit() or int(length) > limit:
            return JSONResponse(status_code=413, content={'message':'요청이 너무 큽니다.'})
        response = await call_next(request)
        response.headers['X-Content-Type-Options'] = 'nosniff'
        response.headers['Referrer-Policy'] = 'no-referrer'
        response.headers['Cache-Control'] = 'no-store'
        return response

    def actor(authorization: str = Header(default='')):
        token = authorization.removeprefix('Bearer ')
        require(token.isascii(), '연결 키를 확인하세요.', 'unauthorized', status=401)
        for role, expected in tokens.items():
            if hmac.compare_digest(token, expected):
                return role
        raise Conflict('연결 키를 확인하세요.', 'unauthorized', status=401)

    def operator(role=Depends(actor)):
        require(role == 'operator', '운영자 권한이 필요합니다.', status=403)
        return role

    def reader(role=Depends(actor)):
        require(role in ('operator', 'viewer'), '조회 권한이 필요합니다.', status=403)
        return role

    def robot(role=Depends(actor)):
        require(role in ('supplier','collector'), '로봇 권한이 필요합니다.', status=403)
        return role

    def supplier(role=Depends(robot)):
        require(role == 'supplier', '공급 측 권한이 필요합니다.', status=403)
        return role

    @app.get('/health')
    def health():
        return {'status':'ok', 'api_version':'1', 'hardware_control':False}

    @app.get('/api/v1/state')
    def state(_=Depends(actor)):
        return store.snapshot()

    @app.post('/api/v1/requests/validate')
    def validate(body: dict = Body(...), _=Depends(operator)):
        return store.validate(body.get('layout'))

    @app.post('/api/v1/requests')
    def register(body: dict = Body(...), idempotency_key: str = Header(default=''), _=Depends(operator)):
        return store.create_job(body, idempotency_key)

    @app.post('/api/v1/requests/{jid}/{action}')
    def action(jid: str, action: str, body: dict = Body(...), _=Depends(operator)):
        return store.operator(jid, action, body)

    @app.post('/api/v1/robots/me/session')
    def session(role=Depends(robot)):
        return store.new_session(role)

    @app.put('/api/v1/robots/me/status')
    def ready(body: dict = Body(...), role=Depends(robot)):
        return store.heartbeat(role, body)

    @app.post('/api/v1/supplier/delete-ack')
    def delete_ack(body: dict = Body(...), _=Depends(supplier)):
        return store.delete_ack(body)

    @app.put('/api/v1/supplier/stock')
    def stock(body: dict = Body(...), role=Depends(supplier)):
        return store.stock_update(role, body)

    @app.put('/api/v1/supplier/config')
    def config(body: dict = Body(...), _=Depends(supplier)):
        return store.supplier_config(body)

    @app.get('/api/v1/robots/me/commands')
    def commands(role=Depends(robot)):
        return store.commands(role)

    @app.post('/api/v1/robots/me/zone/{action}')
    def zone(action: str, body: dict = Body(...), role=Depends(robot)):
        return store.zone(role, action, body)

    @app.post('/api/v1/robots/me/reserve')
    def reserve(body: dict = Body(...), role=Depends(robot)):
        return store.reserve(role, body.get('job_id'), body.get('slot'), body.get('attempt'))

    @app.post('/api/v1/robots/me/supply-cycle')
    def cycle(body:dict=Body(...),role=Depends(robot)):
        return store.supply_cycle(role,body)

    @app.post('/api/v1/robots/me/fault')
    def fault(body:dict=Body(...),role=Depends(robot)):
        return store.robot_fault(role,body)

    @app.post('/api/v1/robots/me/resume')
    def robot_resume(body:dict=Body(...),role=Depends(robot)):
        return store.robot_resume(role,body)

    @app.post('/api/v1/robots/me/events')
    def event(body: dict = Body(...), role=Depends(robot)):
        return store.report(role, body)

    @app.post('/api/v1/robots/me/records')
    def records(body: dict = Body(...), role=Depends(robot)):
        return store.record(role, body)

    @app.post('/api/v1/robots/me/photos')
    async def photo_upload(request: Request, event_id: str = Query(..., max_length=128),
                           name: str = Query(..., max_length=60), sha256: str = Query(..., max_length=64),
                           role=Depends(robot)):
        # 12/11: failure photo (raw JPEG/PNG body) for a record already sent to /robots/me/records
        return store.store_photo(role, event_id, name, sha256, await request.body())

    # ---------- 12/11: read-only operation records (dashboard, chatbot tools, QA) ----------
    Since = Query(default=None, ge=0)
    Until = Query(default=None, ge=0)
    Limit = Query(default=100, ge=0, le=500)

    @app.get('/api/v1/records/summary')
    def records_summary(since: Optional[float] = Since, until: Optional[float] = Until, _=Depends(reader)):
        return rec.summary(store, since, until)

    @app.get('/api/v1/records/jobs')
    def records_jobs(since: Optional[float] = Since, until: Optional[float] = Until, limit: int = Limit, _=Depends(reader)):
        return rec.jobs(store, since, until, limit)

    @app.get('/api/v1/records/picks')
    def records_picks(since: Optional[float] = Since, until: Optional[float] = Until, limit: int = Limit,
                      station: Optional[str] = Query(default=None, max_length=40),
                      color: Optional[str] = Query(default=None, max_length=20),
                      result: Optional[str] = Query(default=None, max_length=40), _=Depends(reader)):
        return rec.picks(store, since, until, station, color, result, limit)

    @app.get('/api/v1/records/pauses')
    def records_pauses(since: Optional[float] = Since, until: Optional[float] = Until, limit: int = Limit, _=Depends(reader)):
        return rec.pauses(store, since, until, limit)

    @app.get('/api/v1/records/links')
    def records_links(since: Optional[float] = Since, until: Optional[float] = Until, limit: int = Limit, _=Depends(reader)):
        return rec.links(store, since, until, limit)

    @app.get('/api/v1/records/runs')
    def records_runs(since: Optional[float] = Since, until: Optional[float] = Until, limit: int = Limit, _=Depends(reader)):
        return rec.runs(store, since, until, limit)

    app.state.llm_post = chat._post      # tests swap in a fake model

    @app.post('/api/v1/chat')
    def records_chat(body: dict = Body(...), _=Depends(reader)):
        # 12/21: operation-records chatbot. Read-only tools only; numbers come from records.py, not the model.
        history = body.get('messages')
        require(isinstance(history, list) and 0 < len(history) <= 20, '대화 형식 오류', status=422)
        for m in history:
            require(isinstance(m, dict) and m.get('role') in ('user', 'assistant') and isinstance(m.get('content'), str)
                    and 0 < len(m['content']) <= 1000, '대화 형식 오류', status=422)
        require(history[-1]['role'] == 'user', '마지막은 질문이어야 합니다.', status=422)
        return chat.answer(store, data_dir, history, clock=store.clock, post=app.state.llm_post)

    @app.get('/api/v1/chat/model')
    def records_chat_model(_=Depends(reader)):
        cfg = chat.settings(data_dir)
        return dict(provider=cfg['provider'], model=cfg['model'], url=cfg['url'])

    @app.get('/api/v1/records/photos')
    def records_photos(since: Optional[float] = Since, until: Optional[float] = Until,
                       job_id: Optional[str] = Query(default=None, max_length=128),
                       limit: int = Query(default=30, ge=0, le=200), _=Depends(reader)):
        return rec.photos(store, since, until, job_id, limit)

    @app.get('/api/v1/records/photos/{photo_id}')
    def records_photo(photo_id: int, _=Depends(reader)):
        path, mime = rec.photo_file(store, photo_id)
        return FileResponse(path, media_type=mime)

    static = Path(__file__).resolve().parents[1]/'static'
    app.mount('/static', StaticFiles(directory=static), name='static')

    @app.get('/')
    def index():
        return FileResponse(static/'index.html')

    @app.get('/records')
    def records_page():
        return FileResponse(static/'records.html')

    return app
