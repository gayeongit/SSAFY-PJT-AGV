'use strict';
const $=id=>document.getElementById(id), names={red:'빨강',blue:'파랑',green:'초록'};
const labels={running:'진행 중',paused:'일시정지',completed:'적재 완료',ended:'종료'};
const OPEN=['running','paused'];
let watchId=null;   // 12/08: open job seen by this screen; when it completes the grid is cleared
let key='', state=null, layout=[[null,null,null],[null,null,null],[null,null,null]], paint='red', pendingKey=null, sending=false, online=false;
function message(text,error=false){$('notice').textContent=text;$('notice').className=error?'error':'';}
async function api(path,body,method='POST',extra={}){
  const r=await fetch('/api/v1'+path,{method:body===undefined?'GET':method,
    headers:{Authorization:'Bearer '+key,...(body===undefined?{}:{'Content-Type':'application/json'}),...extra},
    ...(body===undefined?{}:{body:JSON.stringify(body)}),signal:AbortSignal.timeout(6000)});
  const data=await r.json();if(!r.ok){throw new Error(data.message||'요청 실패 ('+r.status+')');}return data;
}
// 12/02: one job at a time - the server's 'job' is the open job, or the last one (to show its result)
function job(){return state?.job||null;}
function openJob(){const j=job();return j&&!j.deleted&&OPEN.includes(j.status)?j:null;}
function prepared(){return online&&!!state&&!(state.start_blockers||[]).length&&state.robots.every(r=>r.online&&r.ready)&&state.stock.trusted;}
function create(tag,text,cls=''){const el=document.createElement(tag);el.textContent=text;el.className=cls;return el;}
function requestKey(){return Array.from(crypto.getRandomValues(new Uint8Array(16)),b=>b.toString(16).padStart(2,'0')).join('');}
function edit(){pendingKey=null;render();}
function render(){
  const bad=[];const counts={red:0,blue:0,green:0};
  layout.forEach((row,r)=>row.forEach((color,c)=>{if(color){counts[color]++;if(r&&layout[r-1][c]===null)bad.push(r*3+c);}}));
  const total=Object.values(counts).reduce((a,b)=>a+b,0);
  $('grid').replaceChildren();for(let r=2;r>=0;r--)for(let c=0;c<3;c++){
    const color=layout[r][c],b=create('button',color?names[color]:'빈 칸',(color||'')+(bad.includes(r*3+c)?' invalid':''));
    b.setAttribute('aria-label',`${r+1}층 ${c+1}열 ${color?names[color]:'빈 칸'}`);
    b.onclick=()=>{layout[r][c]=paint||null;edit()};$('grid').append(b);
  }
  $('structure').textContent=bad.length?'아래에 받침이 없는 블록이 있습니다.':!total?'블록을 하나 이상 배치해 주세요.':'구조 검사 통과 · 아래층부터 적재';
  $('structure').className='message '+(bad.length?'error':total?'good':'');
  $('stages').replaceChildren();layout.forEach((row,r)=>{const colors=Object.keys(names).filter(c=>row.includes(c));if(colors.length)$('stages').append(create('p',`${r+1}순위 · ${r+1}층　`+colors.map(c=>names[c]+' '+row.filter(x=>x===c).length).join(' · ')));});
  $('counts').replaceChildren();let shortage=false;for(const c of Object.keys(names)){
    const missing=state?Math.max(0,counts[c]-state.stock.available[c]):null;shortage||=missing>0;
    const row=document.createElement('tr');for(const value of [names[c],counts[c],missing===null?'—':missing])row.append(create('td',value));$('counts').append(row);
  }
  const blockers=online?(state?.start_blockers||[]):[];
  const why=!online?'중앙 서버 연결 끊김':openJob()?'진행 중인 작업이 있습니다 (끝나거나 종료한 뒤 시작)':!state?.destination?'공급 측 인계 장소 설정 대기':!total?'블록을 하나 이상 배치하세요':bad.length?'받침이 없는 블록이 있습니다':!state?.stock.trusted?'공급 재고 확인 필요 (젯봇 화면의 칸별 재고)':shortage?'공급 재고가 부족합니다':blockers.length?blockers.map(b=>b.text).join(' / '):'';
  // 12/08: while a job is open, show that job instead of "시작할 수 없음" (it read like the start had failed)
  const cur=openJob();
  $('start').disabled=sending||!!why;$('start').textContent=cur?(cur.status==='running'?'진행 중':'일시정지 중'):'작업 시작';
  $('start-reason').textContent=cur?(cur.status==='running'?`요청한 작업 진행 중 · 적재 ${cur.placed} / ${cur.units.length} 완료`:'요청한 작업 일시정지 중 · 아래 3. 진행에서 재개하거나 종료하세요'):why?'시작할 수 없음 · '+why:'시작할 수 있습니다';
  $('start-reason').className='message '+(cur?(cur.status==='running'?'good':'error'):why?'error':'good');
  $('stock').textContent='재고: '+Object.keys(names).map(c=>names[c]+' '+(online&&state?.stock.trusted?state.stock.counts[c]:'확인 필요')).join(' · ');
  $('destination').textContent='인계 장소: '+(({red:'빨강',blue:'파랑',green:'초록',purple:'보라',orange:'주황',yellow:'노랑'})[state?.destination]||state?.destination||'공급 측 설정 대기');
  for(const role of ['supplier','collector']){const r=state?.robots.find(x=>x.id===role);$(role).textContent=(role==='supplier'?'공급 AGV':'수거·적재 AGV')+' · '+(!online||!r?.online?'연결 끊김':r.ready?'준비 완료':'준비 미완료')+(r?.mode==='simulation'?' [모의 장비]':r?.mode==='hardware'?' [실제 JetBot]':r?.mode==='inventory_only'?' [재고 조회만 연결]':'')+(!r?.ready&&r?.online&&r?.reason?' · '+r.reason:'');$(role).className=online&&r?.ready?'good':'error';}
  $('zone').textContent='인계 구역 · '+(!online?'확인 필요':state?.zone.review?'현장 확인 필요':state?.zone.owner?(state.zone.owner==='supplier'?'공급 AGV':'수거·적재 AGV')+(state.zone.state==='granted'?' 예약':' 사용 중'):'비어 있음');
  $('blockers').hidden=!blockers.length;$('blocker-list').replaceChildren(...blockers.map(b=>{const li=create('li',b.text);li.append(create('span',' → '+b.fix,'muted'));return li;}));
  const j=job(),open=openJob();
  $('status').textContent=j?(open?'':'직전 작업 · ')+labels[j.status]:'작업 없음';$('pause').disabled=sending||!online||j?.status!=='running';
  $('placed').textContent=(j?.placed||0)+' / '+(j?.units.length||0);$('carrying').textContent=((state?.allJobs||state?.jobs||[]).flatMap(x=>x.units).filter(u=>u.state.endsWith('_carry')).length)+'개';
  $('progress').max=j?.units.length||1;$('progress').value=j?.placed||0;
  $('reason').textContent=j?(j.reason||`현재 ${j.stage===null?'완료':(j.stage+1)+'층'} · 공급 완료 ${j.supplied}개 / 유효 적재 ${j.placed}개`):'작업을 시작하면 진행 상황이 여기에 표시됩니다.';
  const recover=!!open&&open.status==='paused';$('resume').hidden=!recover;
  $('resume').disabled=sending||!prepared();
  $('end').hidden=!open;$('end').disabled=sending||!online;
}
function clearOnComplete(){
  const j=job();
  if(watchId&&j&&j.id===watchId&&j.status==='completed'){
    layout=[[null,null,null],[null,null,null],[null,null,null]];pendingKey=null;watchId=null;
    message('작업 완료 · 적재 '+j.placed+' / '+j.units.length+' · 배치를 비웠습니다.');
  }else if(j&&j.id!==watchId&&openJob())watchId=j.id;
  else if(watchId&&j&&j.id===watchId&&!OPEN.includes(j.status))watchId=null;
}
async function refresh(){if(!key)return;try{state=await api('/state');state.allJobs=state.jobs;online=true;$('connection').textContent='연결됨';clearOnComplete();}catch(e){online=false;$('connection').textContent='연결 끊김';message(e.message,true);}render();}
async function execute(fn){sending=true;render();try{await fn();message('반영했습니다.');}catch(e){message(e.message,true);}finally{sending=false;await refresh();}}
$('connect-form').onsubmit=async e=>{e.preventDefault();key=$('key').value.trim();await refresh();if(online){try{localStorage.setItem('agv-central-key',key);}catch{}message('중앙 서버에 연결됐습니다.');}};
$('palette').onclick=e=>{if(!e.target.matches('button'))return;paint=e.target.dataset.color;document.querySelectorAll('[data-color]').forEach(b=>b.setAttribute('aria-pressed',String(b.dataset.color===paint)));};
$('start').onclick=()=>execute(async()=>{pendingKey??=requestKey();await api('/requests',{layout,destination:state.destination},'POST',{'Idempotency-Key':pendingKey});pendingKey=null;});
for(const action of ['pause','resume','end'])$(action).onclick=()=>execute(async()=>{const j=openJob();if(!j)return;if(action==='end'&&!confirm('작업을 종료할까요? 종료하면 정리 후 바로 새 작업을 시작할 수 있습니다.'))return;await api('/requests/'+j.id+'/'+action,{version:j.version});});
try{key=localStorage.getItem('agv-central-key')||'';}catch{}
$('key').value=key;render();if(key)refresh();setInterval(refresh,1500);
