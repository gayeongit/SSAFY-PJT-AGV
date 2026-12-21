"use strict";
const $ = id => document.getElementById(id);
const names = {red:"빨강",blue:"파랑",purple:"보라",green:"초록",orange:"주황",yellow:"노랑"};
const colors = {red:"#ef4444",blue:"#2583cf",purple:"#7040a4",green:"#48ae80",orange:"#f68a1e",yellow:"#dab900"};
const positions = {red:[68,84],blue:[32,84],purple:[14,66],green:[14,31],orange:[51,14],yellow:[85,49]};
const phases = {registering_marker:"놓을 테두리 탐색",idle:"대기",initializing:"장비 초기화 중",preparing:"준비",searching:"수거 칸 탐색",picking:"집기",transporting:"목적지 이동",placing:"내려놓기",completed:"완료",stopped:"정지",error:"확인 필요"};
phases.carrying_recovery="물건 보유 · 주행선 확인 필요";
phases.recovering_transport="주행선·잡힘 재확인 중";
phases.waiting_handoff="인계 칸 비기 대기 (블록 든 채)";
let key = sessionStorage.getItem("jetank-key") || "";
let state = null, editing = false, lastAlert = "", frameUrl = "", connected = false;
let mapMotion = null, mapUpdatedAt = 0, stationDistances = null, routeLength = 0;
let directionLoaded=false, startPositionEditing=false;
function routeStations() {
  const route=$("agv-route");
  routeLength=route.getTotalLength();
  stationDistances={};
  for(const [color,[x,y]] of Object.entries(positions)){
    let best=Infinity, distance=0;
    for(let d=0;d<routeLength;d+=.2){
      const p=route.getPointAtLength(d), error=(p.x-x)**2+(p.y-y)**2;
      if(error<best){best=error;distance=d;}
    }
    stationDistances[color]=distance;
  }
}
function updateMapMotion(){
  if(!stationDistances)routeStations();
  const location=state.location, station=state.current_station;
  mapUpdatedAt=performance.now();
  if(state.mode==="simulation" && location?.origin){
    mapMotion={origin:location.origin,target:location.target,progress:location.progress,
      duration:location.duration,moving:location.moving&&state.busy};
    $("agv-position").textContent=(mapMotion.moving?"모의 이동 · ":"모의 정지 · ")+names[location.origin]+" → "+names[location.target];
  }else{
    const anchor=state.mode==="simulation"?(location?.station||location?.target||station):station;
    mapMotion=anchor?{origin:anchor,target:anchor,progress:0,moving:false}:null;
    $("agv-position").textContent=state.mode==="simulation"
      ? (anchor?"모의 위치 · "+names[anchor]:"첫 칸 인식 대기")
      : (anchor?(state.location_source==="manual"?"운영자 설정 위치 · ":"마지막 인식 위치 · ")+names[anchor]+" · 칸 사이 위치 미측정":"칸 인식 대기 · 실물 위치 미측정");
  }
  $("agv").hidden=!mapMotion;
  $("agv-load").hidden=!state.carrying;
  $("agv-load").style.color=colors[state.carrying?.color]||"transparent";
}
function animateMap(now){
  if(mapMotion){
    const m=mapMotion, route=$("agv-route");
    let progress=m.progress;
    if(m.moving && connected)progress=Math.min(1,progress+(now-mapUpdatedAt)/(m.duration*1000));
    const a=stationDistances[m.origin], b=stationDistances[m.target];
    const sign=state.mission?.direction==="clockwise"?-1:1;
    const span=sign>0?(b-a+routeLength)%routeLength:(a-b+routeLength)%routeLength;
    const distance=(a+sign*span*progress+routeLength)%routeLength;
    const point=route.getPointAtLength(distance);
    const next=route.getPointAtLength((distance+sign*.4+routeLength)%routeLength);
    $("agv").style.left=point.x+"%"; $("agv").style.top=point.y+"%";
    $("agv-icon").style.transform="rotate("+(Math.atan2(next.y-point.y,next.x-point.x)*180/Math.PI)+"deg)";
    $("agv").classList.toggle("carrying",!!state.carrying);
    $("agv").classList.toggle("disconnected",!connected);
  }
  requestAnimationFrame(animateMap);
}
$("key").value = key;
function text(tag, value, className="") {
  const el = document.createElement(tag); el.textContent = value; el.className = className; return el;
}
async function api(path, body) {
  let response;
  try { response = await fetch(path,{method:body === undefined?"GET":"POST",
    headers:{"Authorization":"Bearer "+key,"Content-Type":"application/json"},
    body:body === undefined?undefined:JSON.stringify(body),signal:AbortSignal.timeout(5000)});
  } catch(e) {
    if(e.name==="TimeoutError" || e.name==="AbortError")
      throw Error("서버 응답 대기 시간이 초과됐습니다. JetBot 서버와 네트워크를 확인하세요.");
    throw Error("JetBot 서버에 연결할 수 없습니다. 서버 실행 상태와 네트워크를 확인하세요.");
  }
  const data = await response.json();
  if (!response.ok) throw Error(data.error || "통신 오류");
  return data;
}
function error(message,source="command") {
  $("banner").hidden=false; $("banner").textContent=message; $("banner").dataset.source=source;
}
function offline(message) {
  if(mapMotion?.moving){
    mapMotion.progress=Math.min(1,mapMotion.progress+(performance.now()-mapUpdatedAt)/(mapMotion.duration*1000));
    mapMotion.moving=false;
  }
  connected=false;
  $("connection").textContent="연결 끊김"; $("connection").className="badge";
  ["save-config","initialize","resolve","release-servos","resume-transport","alert-resume-transport","marker-open","border-open","set-start-station"].forEach(id=>$(id).disabled=true);
  $("camera").hidden=true; $("camera-empty").hidden=false;
  $("camera-note").textContent="서버 연결 끊김";
  error(message,"connection");
}
async function command(path,body) {
  try { state=await api(path,body); connected=true; $("banner").hidden=true; render(); return true; }
  catch(e){error(e.message);return false;}
}
function render() {
  phases.checking_marker="출발 전 테두리 확인";
  $("marker-open").disabled=!connected||state.busy||state.mode!=="hardware";
  $("border-open").disabled=$("marker-open").disabled||!!state.carrying||state.needs_robot_review;
  if(state.marker_registration)$("marker-status").textContent=state.marker_registration.message;
  if(!directionLoaded){
    $("direction").value=state.settings.physical_heading;
    directionLoaded=true;
  }
  const busy=state.busy, blocked=busy || !!state.carrying || state.needs_robot_review;
  $("connection").textContent="● 연결됨";$("connection").className="badge online";
  $("mode").textContent=state.mode==="simulation"?"모의 장비":"실제 장비";
  $("phase").textContent=phases[state.phase] || state.phase;
  $("current").textContent=names[state.current_station] || "—";
  $("carrying").textContent=state.carrying?names[state.carrying.color]+" "+(state.carrying.quantity||1)+"개":"없음";
  const m=state.mission;
  updateMapMotion();
  $("completed").textContent=m?m.delivered+" / "+m.quantity:"0 / 0";
  $("progress-bar").style.width=m?(100*m.delivered/m.quantity)+"%":"0";
  $("save-config").disabled=blocked;
  if(document.activeElement!==$("place-slots")&&state.place_slots)$("place-slots").value=String(state.place_slots);
  $("place-slots").disabled=busy; $("reset-config").disabled=blocked;
  if(document.activeElement!==$("place-align")&&typeof state.place_align==="boolean")$("place-align").checked=state.place_align;
  $("place-align").disabled=busy;
  $("set-start-station").disabled=blocked; $("start-station").disabled=blocked;
  if(!startPositionEditing)$("start-station").value=state.current_station||"";
  $("start-position-note").textContent=state.current_station?((state.location_source==="manual"?"운영자 설정 위치 · ":"마지막 인식 위치 · ")+names[state.current_station]):"현재 위치 미설정";
  $("initialize").disabled=blocked; $("resolve").disabled=busy;
  $("release-servos").disabled=busy;
  $("servo-release-status").textContent=state.servos_released?"힘 해제 상태 · 사용 전 출발 칸을 적용하고 자세를 초기화하세요":"서보 힘 해제는 운반 기록을 지우지 않습니다.";
  // 11/18: retry placing the held object (only while holding it at the destination)
  $("retry-place").hidden=!(state.carrying&&m&&state.current_station===m.destination);
  $("retry-place").disabled=busy;
  const canResumeTransport=!!(state.carrying?.grasp_confirmed&&m&&state.carrying.mission_id===m.id&&!m.ended_by_operator&&["carrying_recovery","stopped","error"].includes(state.phase));
  ["resume-transport","alert-resume-transport"].forEach(id=>{
    $(id).hidden=!canResumeTransport;$(id).disabled=busy||!canResumeTransport;
  });
  // 11/18: resume a stopped/failed mission with its progress
  const resumable=!!(m&&!m.ended_by_operator&&m.delivered<m.quantity&&["stopped","error","idle"].includes(state.phase));
  $("resume").hidden=!resumable;
  // 12/10: 중앙 연동 작업은 재고 '확인 필요' 칸이 남아 있으면 이어서 시작 불가 (중앙도 재개를 막기 때문)
  const unchecked=m&&m.external?Object.entries(state.stations||{}).filter(([n,r])=>r.role==="pickup"&&n!==m.destination&&r.needs_check&&Object.values(r.inventory).some(v=>v>0)).map(([n])=>names[n]||n):[];
  $("resume").disabled=busy||!!state.carrying||state.needs_robot_review||unchecked.length>0;
  $("resume-note").hidden=!(resumable&&(state.carrying||unchecked.length));
  $("resume-note").textContent=state.carrying?"들고 있는 물건이 있습니다. 놓기 재시도 또는 운반 상태 정리 후 이어서 시작할 수 있습니다."
    :unchecked.length?"재고 확인이 남은 칸: "+unchecked.join(", ")+" · 아래 칸별 재고에서 블록을 확인하고 ‘확인 완료’를 누르세요.":"";
  const prep=state.preparation||{};
  const borderSides=prep.border_sides||{};
  for(const [side,label] of [["left","좌측"],["right","우측"]]){
    const badge=$("border-"+side+"-status");
    badge.textContent=label+": "+(borderSides[side]?"등록 있음":"등록 없음");
    badge.className="badge "+(borderSides[side]?"online":"");
  }
  const hardwareReady=state.mode!=="hardware"||(prep.start_confirmed&&prep.border_registered);
  
  
  if(state.mode==="hardware"&&!busy){
    const dropSide=state.settings.physical_heading==="clockwise"?"좌측":"우측";
    $("marker-status").textContent=dropSide+" 탐색 · "+(prep.border_registered?"선택 방향 테두리 등록됨 · 목적지 도착 후 인식":"선택 방향 테두리 미등록 · 자동 등록 필요")+
      " · 방향·출발 칸을 변경해도 기존 좌·우 등록값을 재사용합니다.";
  }
  $("device-ready").textContent=state.initialized?"초기화 완료":(state.servos_released?"힘 해제됨 · 초기화 필요":"초기화 필요");
  ["destination","direction"].forEach(id=>$(id).disabled=busy);
  renderIncomingRequest();
  renderMissionItems();
  if(!editing) renderStations();
  document.querySelectorAll("#stations input,#stations select").forEach(el=>el.disabled=blocked);
  $("map-stations").replaceChildren();
  for(const [color,row] of Object.entries(state.stations)){
    const pin=text("div","", "station-info"+(row.needs_check?" needs-check":"")+(state.current_station===color?" current":""));
    pin.style.setProperty("--station",colors[color]);
    pin.append(text("strong",names[color]),text("small",(row.role==="pickup"?"● 수거":"◆ 내려놓기")+" · "+Object.values(row.inventory).reduce((a,b)=>a+b,0)+"개"));
    if(row.needs_check)pin.append(text("small","⚠ "+((row.note||"재고 확인 필요").split(" · ")[0])));
    $("map-stations").append(pin);
  }
  const destination=state.dispatch_destination||$("destination").value;
  $("destination").replaceChildren();
  for(const [color,row] of Object.entries(state.stations)) if(row.role==="dropoff"){
    const option=text("option",names[color]);option.value=color;$("destination").append(option);
  }
  if([...$("destination").options].some(o=>o.value===destination))$("destination").value=destination;
  $("events").replaceChildren(...state.events.slice().reverse().map(e=>{
    const row=text("div","","event");
    row.append(text("time",new Date(e.time*1000).toLocaleTimeString("ko-KR")),text("span",e.message));return row;
  }));
  if(state.alert && state.alert!==lastAlert){
    lastAlert=state.alert;$("alert-text").textContent=state.alert;
    if(!$("alert-dialog").open)$("alert-dialog").showModal();
  }
  if(!state.alert)lastAlert="";
}
function renderStations(){
  $("stations").replaceChildren();
  for(const [color,row] of Object.entries(state.stations)){
    const el=text("div","","station-row");el.dataset.color=color;
    const name=text("div","","station-name"), dot=text("i","","dot");dot.style.background=colors[color];name.append(dot,document.createTextNode(names[color]));
    const role=document.createElement("select");role.dataset.role="role";
    for(const [value,label] of [["pickup","수거용"],["dropoff","내려놓기용"]]){const o=text("option",label);o.value=value;role.append(o);}
    role.value=row.role;role.addEventListener("change",()=>editing=true);
    const inventory=text("div","","inventory");
    for(const c of ["red","blue","green"]){
      const label=text("label",names[c]), input=document.createElement("input");
      input.type="number";input.min=0;input.max=999;input.value=row.inventory[c];input.dataset.object=c;
      input.addEventListener("input",()=>editing=true);label.append(input);inventory.append(label);
    }
    el.append(name,role,inventory);
    if(row.needs_check){
      // 12/10: 그 칸의 블록·재고를 확인했으면 '확인 완료' (재고 숫자는 그대로, 확인 필요 표시만 지움)
      const warn=text("div",row.note,"station-warning"), ok=text("button","확인 완료","subtle");
      ok.type="button";ok.disabled=!!state.busy;ok.onclick=()=>command("/api/station-check",{station:color});
      warn.append(" ",ok);el.append(warn);
    }
    $("stations").append(el);
  }
}

$("connect").onclick=async()=>{key=$("key").value.trim();if(await command("/api/state",undefined)){sessionStorage.setItem("jetank-key",key);}};
$("stop").onclick=()=>command("/api/stop",{});
async function resumeTransport(){
  $("resume-transport").disabled=true;$("alert-resume-transport").disabled=true;
  if($("alert-dialog").open)$("alert-dialog").close();
  await command("/api/resume-transport",{});
}
$("resume-transport").onclick=resumeTransport;
$("alert-resume-transport").onclick=resumeTransport;
$("initialize").onclick=()=>command("/api/initialize",{direction:$("direction").value});
$("direction").onchange=()=>{
  if(connected)command("/api/direction",{direction:$("direction").value});
};
$("camera-connect").onclick=()=>command("/api/camera-connect",{});
$("mission-form").onsubmit=e=>{e.preventDefault();};
$("destination").onchange=()=>{if(connected)command("/api/dispatch-destination",{destination:$("destination").value});};
$("save-config").onclick=async()=>{
  const stations={};
  document.querySelectorAll(".station-row").forEach(row=>{
    const inventory={};row.querySelectorAll("input").forEach(i=>inventory[i.dataset.object]=Number(i.value));
    stations[row.dataset.color]={role:row.querySelector("select").value,inventory};
  });
  if(await command("/api/configure",{stations})){editing=false;render();}
};
$("resume").onclick=()=>{
  const m=state.mission;
  if(m&&confirm("멈춘 작업을 이어서 시작합니다 (완료 "+m.delivered+" / "+m.quantity+"개). 현재 위치와 칸별 재고를 확인하셨나요?"))command("/api/resume",{});
};
$("retry-place").onclick=()=>{
  if(confirm("들고 있는 물건을 목적지 테두리 안에 다시 내려놓습니다. 팔 주변을 비워 주세요."))command("/api/retry-place",{});
};
// 11/19: reset every station to the default layout (orange = drop-off, others = pickup, stock 0)
$("reset-config").onclick=async()=>{
  if(!confirm("모든 칸의 재고를 0으로, 역할을 기본값(주황 = 내려놓기용, 나머지 = 수거용)으로 초기화하고 저장합니다. 확인 필요 표시도 지워집니다."))return;
  const stations={};
  for(const color of Object.keys(state.stations))
    stations[color]={role:color==="orange"?"dropoff":"pickup",inventory:{red:0,blue:0,green:0}};
  if(await command("/api/configure",{stations})){editing=false;renderStations();render();}
};
$("place-slots").onchange=()=>command("/api/place-slots",{slots:Number($("place-slots").value)});
$("place-align").onchange=()=>command("/api/place-align",{enabled:$("place-align").checked});
$("resolve").onclick=()=>{
  if(confirm("실제 물건을 내려놓았으며 칸별 재고를 다시 확인하겠습니다."))command("/api/resolve-carrying",{});
};
$("release-servos").onclick=()=>{
  if(confirm("팔·집게·팬·틸트의 힘을 모두 해제합니다. 팔이 내려가거나 물건이 떨어질 수 있으니 팔과 물건을 받쳐 주세요. 해제할까요?"))command("/api/release-servos",{});
};
$("alert-close").onclick=()=>{$("alert-dialog").close();command("/api/ack-alert",{});};
async function poll(){
  if(key){try{
      state=await api("/api/state"); connected=true;
      if($("banner").dataset.source==="connection")$("banner").hidden=true;
      render();
    }catch(e){offline(e.message);}}
  setTimeout(poll,connected?1000:3000);
}
async function camera(){
  if(key&&connected&&state&&state.mode==="simulation"){
    $("camera").hidden=true; $("camera-empty").hidden=false;
    $("camera-note").textContent="모의 모드 · 영상 없음";
  } else if(key&&connected&&state){try{
    const r=await fetch("/api/camera",{headers:{Authorization:"Bearer "+key},signal:AbortSignal.timeout(3000)});
    if(r.ok){const next=URL.createObjectURL(await r.blob());$("camera").src=next;$("camera").hidden=false;
      $("camera-empty").hidden=true;$("camera-note").textContent="실시간";if(frameUrl)URL.revokeObjectURL(frameUrl);frameUrl=next;
    }else{
      $("camera").hidden=true;$("camera-empty").hidden=false;
      $("camera-note").textContent=state.camera?.message||"카메라 연결 전 / 프레임 확인 필요";
      $("camera-empty").textContent=state.camera?.message||"카메라 프레임을 기다리는 중입니다";
    }
  }catch(e){$("camera-note").textContent="영상 수신 지연";$("camera").hidden=true;$("camera-empty").hidden=false;}}
  setTimeout(camera,500);
}
poll();camera();
requestAnimationFrame(animateMap);


// Marker registration only captures images and saves color; it sends no motion.
let markerShape="color";
let markerPhoto=null, markerPose=null, markerPixels=null, markerStart=null, markerSpec=null;
const markerCanvas=$("marker-canvas"), markerCtx=markerCanvas.getContext("2d");
function pixelHSV(r,g,b){
  r/=255;g/=255;b/=255;
  const hi=Math.max(r,g,b),lo=Math.min(r,g,b),d=hi-lo;
  let h=0;
  if(d)h=hi===r?((g-b)/d)%6:hi===g?(b-r)/d+2:(r-g)/d+4;
  return [((h*30)%180+180)%180,hi?d/hi*255:0,hi*255];
}
function markerReset(){
  markerStart=null;markerSpec=null;$("marker-save").disabled=true;
  if(markerPhoto)markerCtx.drawImage(markerPhoto,0,0);
}
async function markerCapture(){
  try{
    $("marker-capture").disabled=true;
    const result=await api("/api/marker-frame",{shape:markerShape});
    markerPose=result.pose;
    const photo=new Image();photo.src=result.image;await photo.decode();markerPhoto=photo;
    markerCanvas.width=photo.naturalWidth;markerCanvas.height=photo.naturalHeight;
    markerReset();markerPixels=markerCtx.getImageData(0,0,markerCanvas.width,markerCanvas.height);
    if(markerShape==="black_border"){markerSpec={lower:[0,0,0],upper:[179,255,100]};$("marker-save").disabled=false;$("marker-message").textContent="초록색 영역이 검은 테두리 안쪽입니다. 맞으면 저장하세요.";return;}
    $("marker-message").textContent="놓을 판의 무늬·그림자를 피해서, 색이 고른 부분의 왼쪽 위와 오른쪽 아래를 차례로 클릭하세요.";
  }catch(e){$("marker-message").textContent=e.message;}
  finally{$("marker-capture").disabled=false;}
}
$("marker-open").onclick=async()=>{
  markerShape="color";
  markerPhoto=null;markerPixels=null;markerPose=null;markerReset();
  markerCtx.clearRect(0,0,markerCanvas.width,markerCanvas.height);
  $("marker-dialog").showModal();await markerCapture();
};
$("marker-capture").onclick=markerCapture;
$("marker-reset").onclick=()=>{markerReset();$("marker-message").textContent="색이 고른 부분의 두 모서리를 클릭하세요.";};
$("marker-close").onclick=()=>$("marker-dialog").close();
markerCanvas.onclick=e=>{
  if(!markerPixels||markerShape==="black_border")return;
  const box=markerCanvas.getBoundingClientRect();
  const p=[Math.min(markerCanvas.width-1,Math.max(0,Math.floor((e.clientX-box.left)*markerCanvas.width/box.width))),
    Math.min(markerCanvas.height-1,Math.max(0,Math.floor((e.clientY-box.top)*markerCanvas.height/box.height)))];
  if(!markerStart){markerReset();markerStart=p;$("marker-message").textContent="반대쪽 모서리를 클릭하세요.";return;}
  const x0=Math.min(p[0],markerStart[0]),x1=Math.max(p[0],markerStart[0]);
  const y0=Math.min(p[1],markerStart[1]),y1=Math.max(p[1],markerStart[1]);markerStart=null;
  if(x1-x0<5||y1-y0<5){$("marker-message").textContent="5×5픽셀보다 넓은 영역을 선택하세요.";return;}
  const samples=[];
  for(let y=y0;y<=y1;y++)for(let x=x0;x<=x1;x++){
    const i=(y*markerCanvas.width+x)*4,d=markerPixels.data;samples.push(pixelHSV(d[i],d[i+1],d[i+2]));
  }
  const wrap=samples.filter(p=>p[0]<15||p[0]>165).length>samples.length/2;
  const channels=[0,1,2].map(k=>samples.map(p=>k===0&&wrap?(p[0]+90)%180:p[k]).sort((a,b)=>a-b));
  const q=(k,f)=>channels[k][Math.floor((channels[k].length-1)*f)];
  let lo=Math.floor(q(0,.05)-8),hi=Math.ceil(q(0,.95)+8);
  if(wrap){lo=(lo-90+360)%180;hi=(hi-90+360)%180;}else{lo=Math.max(0,lo);hi=Math.min(179,hi);}
  markerSpec={lower:[lo,Math.max(0,Math.floor(q(1,.05)-35)),Math.max(0,Math.floor(q(2,.05)-35))],
    upper:[hi,255,255]};
  markerCtx.drawImage(markerPhoto,0,0);
  const preview=markerCtx.getImageData(0,0,markerCanvas.width,markerCanvas.height);
  for(let i=0;i<preview.data.length;i+=4){
    const d=markerPixels.data,[h,s,v]=pixelHSV(d[i],d[i+1],d[i+2]);
    if((lo<=hi?h>=lo&&h<=hi:h>=lo||h<=hi)&&s>=markerSpec.lower[1]&&v>=markerSpec.lower[2]){
      preview.data[i]=Math.round(d[i]*.55);preview.data[i+1]=Math.round(d[i+1]*.55+255*.45);preview.data[i+2]=Math.round(d[i+2]*.55);
    }
  }
  markerCtx.putImageData(preview,0,0);markerCtx.strokeStyle="#ff4040";markerCtx.lineWidth=2;markerCtx.strokeRect(x0,y0,x1-x0,y1-y0);

  $("marker-message").textContent="초록색으로 덧칠된 부분이 검출 영역입니다. 놓을 판이 맞으면 색을 저장하세요. 바닥까지 포함되면 다시 선택하세요.";
  $("marker-save").disabled=false;
};
$("marker-save").onclick=async()=>{
  if(!markerSpec||!markerPose)return;
  $("marker-save").disabled=true;
  if(await command("/api/marker-color",{hsv:markerSpec,pose:markerPose,shape:markerShape})){
    $("marker-message").textContent="놓을 자리 색을 저장했습니다. 색 등록만 완료됐으며 집게는 움직이지 않았습니다.";
    $("marker-status").textContent="놓을 자리 색 등록 완료";
  }else $("marker-save").disabled=false;
};

$("border-open").onclick=()=>command("/api/register-border",{});
for(const [value,label] of Object.entries(names)){const option=document.createElement("option");option.value=value;option.textContent=label;$("start-station").append(option);}
$("start-station").onchange=()=>{startPositionEditing=true;};
$("set-start-station").onclick=async()=>{const station=$("start-station").value;if(!station){error("출발 칸을 선택하세요");return;}if(await command("/api/start-station",{station})){startPositionEditing=false;render();}};
function renderIncomingRequest(){
  const box=$('request-stages');box.replaceChildren();
  const sync=state?.dispatch_status;
  const jobs=sync?.jobs||[];
  const job=jobs.find(j=>['running','paused','waiting_stock'].includes(j.status))||jobs.find(j=>j.status==='queued')||jobs[0];
  const connectedNow=!!(sync&&state.server_time-sync.received_at<10);
  if(!job){box.append(text('p',connectedNow?'등록된 중앙 요청이 없습니다.':'라즈베리파이 요청 수신 대기 중입니다.','hint'));$('request-total').textContent='요청 등록·수량 수정·시작은 라즈베리파이 관제에서 진행하세요.';return;}
  const status={queued:'시작 대기',running:'진행 중',paused:'정지',waiting_stock:'보충 대기',completed:'완료',ended:'종료'};
  box.append(text('p','중앙 요청 '+job.id.slice(0,8)+' · '+(status[job.status]||job.status)+(connectedNow?'':' · 동기화 대기'),'batch-destination'));
  let total=0;
  (job.layout||[]).forEach((row,index)=>{const counts={red:0,blue:0,green:0};row.forEach(c=>{if(c){counts[c]++;total++;}});const labels=Object.entries(counts).filter(([c,n])=>n).map(([c,n])=>names[c]+' '+n+'개');if(labels.length)box.append(text('p',(index+1)+'순위 · '+labels.join(' / ')));});
  $('request-total').textContent='총 '+total+'개 · 수신 전용 (수정 불가)';
}
function renderMissionItems(){
  const container=$('mission-items');container.replaceChildren();
  const mission=state?.mission;
  if(!mission){container.append(text('p','등록된 운반 작업이 없습니다.','hint'));return;}
  const items=mission.items||[{stage:0,color:mission.color,quantity:mission.quantity,delivered:mission.delivered}];
  const pending=items.filter(item=>item.delivered<item.quantity);
  const current=pending.length?Math.min(...pending.map(item=>item.stage||0)):null;
  container.append(text('p','목적지: '+names[mission.destination]+' · 전체 '+mission.delivered+' / '+mission.quantity+'개'+(current===null?' · 모든 단계 완료':' · 현재 '+(current+1)+'순위'),'batch-destination'));
  const stages=[...new Set(items.map(item=>item.stage||0))].sort((a,b)=>a-b);
  for(const stage of stages){
    const rows=items.filter(item=>(item.stage||0)===stage);
    const done=rows.every(item=>item.delivered>=item.quantity);
    const status=done?'완료':stage===current?(state.busy?'진행 중':state.phase==='error'?'확인 필요':'정지'):'대기';
    const head=text('div','','stage-head'+(stage===current?' active':'')+(done?' done':''));
    head.append(text('strong',(stage+1)+'순위'),
      text('span',rows.reduce((sum,item)=>sum+item.delivered,0)+' / '+rows.reduce((sum,item)=>sum+item.quantity,0)+'개'),text('span',status));
    container.append(head);
    for(const item of rows){
      const finished=item.delivered>=item.quantity;
      const carrying=state.carrying&&state.carrying.color===item.color&&(state.carrying.stage===undefined||state.carrying.stage===stage);
      const row=text('div','','batch-progress'+(stage===current&&!finished?' active':''));
      row.append(text('strong',names[item.color]),text('span',item.delivered+' / '+item.quantity+'개'),
        text('span',finished?'완료':carrying?'운반 중':stage===current?'찾는 중':'대기'));
      container.append(row);
    }
  }
}
