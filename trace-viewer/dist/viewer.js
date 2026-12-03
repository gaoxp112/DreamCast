"use strict";
const $ = id => document.getElementById(id);
const stageNames = ["世界理解","提出假设","独立推演","自主决策","到期反馈"];
const stageCodes = ["1","2.1","2.2","3.1","3.2"];
const tabNames = ["轨迹总览","阶段交互","Worldbook","失败记录"];
const view = {runs:[], run:0, item:null, data:null, tab:0, step:0, branch:0, pane:0, snapshot:"prediction", book:0, version:0, contextOpen:true};
const graphObservers = [];
function el(tag, cls, value) {
  const node = document.createElement(tag);
  if (cls) node.className = cls;
  if (value !== undefined && value !== null) node.textContent = String(value);
  return node;
}
function add(parent, tag, cls, value) {
  const child = el(tag,cls,value); parent.append(child); return child;
}
function btn(parent, label, action, active, cls="") {
  const b = add(parent,"button",cls,label); b.type="button"; b.onclick=action;
  if (active !== undefined) { b.classList.toggle("active",active); b.setAttribute("aria-pressed",String(active)); }
  return b;
}
function clear(node) { node.replaceChildren(); return node; }
function pretty(value) { return typeof value==="string" ? value : JSON.stringify(value,null,2); }
function empty(parent,msg) { add(parent,"div","empty",msg); }
function panel(title) {
  const p=add($("body"),"article","panel");
  const h=add(p,"div","panelhead"); add(h,"h2","",title); return [p,h];
}
function block(parent,label,value,open=true) {
  const d=add(parent,"details","contentbox"); d.open=open; add(d,"summary","",label);
  add(d,"pre","code",pretty(value)); return d;
}
const run=()=>view.runs[view.run];
const errors=()=>view.data.stages.reduce((n,s)=>n+s.failures.length,0);
const stageName=i=>view.data.stages[i].name??stageNames[i];
const stageCode=i=>view.data.stages[i].code??stageCodes[i];
function humanTime(n) {
  if (!Number.isFinite(n)) return "—";
  const s=Math.round(n); return Math.floor(s/60)+" 分 "+s%60+" 秒";
}
async function getJSON(path) {
  if (window.EMBEDDED_ARCHIVE) return window.EMBEDDED_ARCHIVE[path];
  const res=await fetch("data/"+path,{cache:"no-cache"});
  if (!res.ok) throw Error(res.status+" "+path); return res.json();
}
function sidebar() {
  const windows=[...new Set(run().samples.map(x=>x.window))];
  $("runInfo").textContent=run().dataset+" · "+run().samples.length+" 条轨迹";
  $("winCount").textContent=windows.length; clear($("windows"));
  for (const w of windows) {
    const sample=run().samples.find(x=>x.window===w && x.arm===view.item.arm) || run().samples.find(x=>x.window===w);
    const b=btn($("windows"),"",()=>selectSample(sample),w===view.item.window,"win");
    add(b,"span","wicon","▦");const names=add(b,"span");
    add(names,"strong","","窗口 "+w);add(names,"small","",sample.date);
  }
}
async function selectSample(item) {
  const version=++view.version; view.item=item; sidebar();
  $("workspace").setAttribute("aria-busy","true");
  try {
    const data=await getJSON(item.file); if (version!==view.version) return;
    Object.assign(view,{data,branch:0,pane:0}); $("notice").hidden=true; $("workspace").hidden=false; render();
  } catch(e) {
    if(version===view.version) { $("notice").textContent="轨迹读取失败 · "+e.message; $("notice").hidden=false; }
  } finally {
    if(version===view.version) $("workspace").removeAttribute("aria-busy");
  }
}
// Keep the current viewport reachable even when the new panel has very little content.
function keepViewport(update) {
  const x=window.scrollX, y=window.scrollY;
  document.body.style.minHeight=y ? `calc(100vh + ${y}px)` : "";
  update();
  window.scrollTo(x,y);
}
function render() { keepViewport(renderWorkspace); }
function renderWorkspace() {
  for (const observer of graphObservers.splice(0)) observer.disconnect();
  const d=view.data, w=d.window;
  $("crumbRun").textContent=run().name; $("crumbWindow").textContent=w.window_id;
  $("title").textContent="窗口 "+w.window_id+" · 轨迹分析";
  $("subtitle").textContent=w.target_start+" 至 "+w.target_end+"　 ·　"+(run().model||"本地模型");
  clear($("arms"));
  for (const s of run().samples.filter(i=>i.window===view.item.window)) {
    const a=run().arms[s.arm]; const suffix=Array.isArray(a?.future_weather_fields)?(a.future_weather_fields.length?"天气可见":"天气隐去"):"";
    btn($("arms"),s.arm+" 组 "+suffix,()=>selectSample(s),s.arm===d.arm);
  }
  clear($("tabs")); tabNames.forEach((name,i)=>{
    const b=btn($("tabs"),name,()=>{view.tab=i;render();},view.tab===i);
    if (i===3) add(b,"small","",errors());
  });
  clear($("body"));
  if(view.tab===0){metrics();chart();interactions();}
  if(view.tab===1) interactions();
  if(view.tab===2) worldbook();
  if(view.tab===3) allFailures();
  syncLocation();
}
function syncLocation() {
  const url=new URLSearchParams({run:run().name,window:view.data.window.window_id,arm:view.data.arm,tab:view.tab,step:view.step});
  const hash="#"+url.toString();
  if(location.hash!==hash) history.replaceState(null,"",hash);
}
function metrics() {
  const d=view.data, row=add($("body"),"div","metrics");
  const items=[["最终预测 MAE",d.mae.final?.toFixed(3)??"—"],["预测点数",d.final.length],["假设分支",d.branches.length],["样本总耗时",d.stats.total_seconds?humanTime(Number(d.stats.total_seconds)):"—"]];
  for(const [label,val] of items){ const box=add(row,"div","metric");add(box,"span","",label);add(box,"strong","",val); }
}
const plotLeft = 48, plotRight = 16;
const valueAt = (line,i) => line.values[i-line.start];

function timeChart(parent, axis, lines, label, compact=false, yCeiling=0) {
  const {times,split}=axis, n=times.length;
  const phase=i=>i<split?"历史":"预测";
  const stepIndex=i=>i<split?i:i-split;
  const box=add(parent,"div",compact?"chartbox compact":"chartbox");
  const canvas=add(box,"canvas"),tip=add(box,"div","tip");tip.hidden=true;
  canvas.tabIndex=0;canvas.setAttribute("aria-label",label+"。左右方向键查看各时间点。");
  let focus=null;
  function draw(){
    const w=canvas.clientWidth,h=canvas.clientHeight;if(!w||!h)return;
    const scale=window.devicePixelRatio||1;canvas.width=Math.round(w*scale);canvas.height=Math.round(h*scale);
    const c=canvas.getContext("2d");c.scale(scale,scale);
    const left=plotLeft,right=w-plotRight,top=compact?10:29,bottom=h-27;
    const visible=lines.filter(l=>l.on), vals=visible.flatMap(l=>l.values).filter(Number.isFinite);
    const max=Math.max(yCeiling,...vals)||1,min=Math.min(0,...vals),delta=(max-min)/(compact?2:4);
    const step=10**Math.floor(Math.log10(delta)); const tick=([1,2,2.5,5,10].find(t=>t*step>=delta)||10)*step;
    const ymax=Math.ceil(max/tick)*tick,ymin=Math.min(min,-0.045*ymax);
    const X=i=>left+i*(right-left)/Math.max(1,n-1),Y=v=>bottom-(v-ymin)/(ymax-ymin)*(bottom-top);
    c.font="12px system-ui";c.fillStyle="#64697d";c.lineWidth=1;
    for(let v=Math.ceil(ymin/tick)*tick;v<=ymax+1e-8;v+=tick){
      c.strokeStyle="#e6e7f0";c.beginPath();c.moveTo(left,Y(v));c.lineTo(right,Y(v));c.stroke();
      c.textAlign="right";c.fillText(String(+v.toFixed(3)),left-7,Y(v)+4);
    }
    if(split && split<n){
      const boundary=X(split-0.5);
      c.strokeStyle="#85879b";c.setLineDash([4,4]);c.beginPath();c.moveTo(boundary,top-5);c.lineTo(boundary,bottom);c.stroke();c.setLineDash([]);
      if(!compact){
        c.fillStyle="#50566a";c.textAlign="right";c.fillText("历史区间",boundary-7,16);
        c.textAlign="left";c.fillText("预测区间",boundary+7,16);
      }
    }
    const count=Math.min(n,w<520?3:6);
    for(let j=0;j<count;j++){
      const i=Math.round(j*(n-1)/Math.max(1,count-1));
      c.textAlign=j===0?"left":j===count-1?"right":"center";
      c.fillText(times[i]?.slice(5,16)||("step "+stepIndex(i)),X(i),h-6);
    }
    for(const l of visible.slice().reverse()){
      const path=new Path2D();
      let previous = false;
      l.values.forEach((v,i)=>{
        const hasValue=Number.isFinite(v);
        if(hasValue) path[previous?"lineTo":"moveTo"](X(l.start+i),Y(v));
        previous=hasValue;
      });
      const history=visible.find(line=>line.start===0);
      const last=history && valueAt(history,split-1);
      if(l.connect && split && Number.isFinite(last) && Number.isFinite(l.values[0])){
        path.moveTo(X(split-1),Y(last));path.lineTo(X(split),Y(l.values[0]));
      }
      if(l.fill){
        const fill=new Path2D();
        fill.moveTo(X(l.start),bottom);
        l.values.forEach((v,i)=>fill.lineTo(X(l.start+i),Y(v)));
        fill.lineTo(X(l.start+l.values.length-1),bottom);fill.closePath();
        const shade=c.createLinearGradient(0,top,0,bottom);shade.addColorStop(0,"#8974df36");shade.addColorStop(1,"#8974df00");c.fillStyle=shade;c.fill(fill);
      }
      c.strokeStyle=l.color;c.lineWidth=l.fill?2.9:1.8;c.lineJoin="round";c.setLineDash(l.dashed?[5,4]:[]);c.stroke(path);c.setLineDash([]);
    }
    if(focus!==null){c.strokeStyle="#9293a7";c.setLineDash([3,3]);c.beginPath();c.moveTo(X(focus),top);c.lineTo(X(focus),bottom);c.stroke();c.setLineDash([]);
      const readings=visible.filter(l=>Number.isFinite(valueAt(l,focus))).map(l=>l.name+"  "+valueAt(l,focus));
      tip.hidden=false;tip.textContent=(times[focus]||"")+" · "+phase(focus)+" step "+stepIndex(focus)+"\n"+(readings.join("\n")||"无数据");
      tip.style.left=Math.max(0,Math.min(w-tip.offsetWidth,X(focus)+9))+"px";tip.style.top="8px";
    }else tip.hidden=true;
  }
  canvas.onpointermove=e=>{focus=Math.max(0,Math.min(n-1,Math.round((e.clientX-canvas.getBoundingClientRect().left-plotLeft)/(canvas.clientWidth-plotLeft-plotRight)*(n-1))));draw();};
  canvas.onpointerleave=canvas.onblur=()=>{focus=null;draw();};
  canvas.onkeydown=e=>{if(["ArrowRight","ArrowLeft"].includes(e.key)){e.preventDefault();focus=Math.max(0,Math.min(n-1,(focus??0)+(e.key==="ArrowRight"?1:-1)));draw();}};
  const observer=new ResizeObserver(draw);observer.observe(canvas);graphObservers.push(observer);draw();
  return draw;
}
function chart() {
  const d=view.data,[p,h]=panel("历史与预测曲线");
  const history=d.history||[], split=history.length;
  const lines=[
    {name:"历史实测",values:history.map(r=>r[1]),start:0,color:"#526481",on:true},
    {name:"最终预测",values:d.final,start:split,color:"#5945cb",on:true,connect:true,fill:true},
    {name:"实测 GT",values:d.actual.map(r=>r[1]),start:split,color:"#15887d",on:true,connect:true},
    ...d.branches.map((b,i)=>({name:b.hypothesis_id,values:b.predicted_values,start:split,
      color:["#c17926","#467cc0","#bd65a3"][i%3],on:false,connect:true,dashed:true}))
  ].filter(l=>l.values.length);
  if(!lines.length){empty(p,"当前窗口暂无曲线。");return;}
  const n=Math.max(split+(d.forecast_times?.length||0),...lines.map(l=>l.start+l.values.length));
  const times=Array.from({length:n},(_,i)=>i<split?history[i][0]:d.forecast_times?.[i-split]??d.actual[i-split]?.[0]??"");
  const axis={times,split};
  const draw=timeChart(p,axis,lines,"历史实测与预测曲线");
  const legend=add(h,"div","legend");
  lines.forEach(l=>{const b=btn(legend,"",()=>{l.on=!l.on;b.classList.toggle("off",!l.on);b.setAttribute("aria-pressed",l.on);draw();},l.on);b.classList.toggle("off",!l.on);
    add(b,"span","swatch").style.background=l.color;b.append(l.name);});
  const details=add(p,"details","");add(details,"summary","muted","查看逐点数值与分支 MAE");
  details.ontoggle=()=>{if(!details.open||details.querySelector("table"))return;
    add(details,"p","muted",Object.entries(d.mae).map(([k,v])=>k+" MAE "+v.toFixed(3)).join("　"));
    table(details,["区间","step","时间",...lines.map(l=>l.name)],times.map((time,i)=>[i<split?"历史":"预测",i<split?i:i-split,time||"—",...lines.map(l=>valueAt(l,i)??"—")]));
  };
  contextPanel(axis,d.context);
}

const weatherNames = {
  station_direct_radiation_fused:"水平面直接辐射量",
  diffuse_radiation_fused:"散射辐射（DHI，W/m²）",
  direct_normal_irradiance_fused:"法向直接辐照度（DNI，W/m²）",
  shortwave_radiation_fused:"总短波辐射量（W/m²）",
  sunshine_duration_fused:"过去一小时日照时长",
  cloud_cover_high_fused:"高云云量",
  cloud_cover_mid_fused:"中云云量",
  cloud_cover_fused:"总云量",
  relative_humidity_2m_fused:"2 米相对湿度",
  temperature_2m_fused:"2 米气温"
};
const contextStyles = [
  {key:"history", label:"历史输入", css:"observed", color:"#526481"},
  {key:"provided", label:"预测时可见", css:"provided", color:"#177c74"},
  {key:"revealed", label:"反馈后揭晓", css:"revealed", color:"#a3511f", dashed:true}
];
const eventNames = {
  station_precipitation_any:"站点降水（三站任一站）",
  high_dust_proxy:"高沙尘代理指标",
  persistent_snow_proxy:"持续积雪代理指标",
  icing_risk_score:"结冰风险评分"
};

function contextPanel(axis, context) {
  const details = add($("body"),"details","panel context-panel");
  details.open = view.contextOpen;
  details.addEventListener("toggle",()=>{if(details.isConnected) view.contextOpen=details.open;});
  const summary=add(details,"summary","context-summary");
  add(summary,"span","","外生变量与外部事件");
  add(summary,"span","context-toggle");
  const series=context?.series??[], events=context?.events??{};
  const weather=series.filter(item=>!Object.hasOwn(eventNames,item.field));
  const eventInputs=new Map(series.filter(item=>Object.hasOwn(eventNames,item.field)).map(item=>[item.field,item]));
  const weatherHeader=add(details,"div","context-head");
  add(weatherHeader,"h3","","外生变量");
  const legend=add(weatherHeader,"div","context-legend");
  for(const style of contextStyles){
    if(!weather.some(series=>series[style.key]?.some(Number.isFinite))) continue;
    const item=add(legend,"span",style.css);
    add(item,"i","");item.append(style.label);
  }
  if(!weather.length) empty(details,"当前窗口没有归档的外生变量。");
  else if(!weather.some(series=>series.provided.length)){
    add(details,"p","muted","本组预测时未提供未来天气。");
  }
  for(const series of weather){
    const row=add(details,"div","context-row");
    const name=weatherNames[series.field]||series.field;
    add(row,"h4","",name).title=series.field;
    const lines=contextStyles.filter(s=>series[s.key]?.some(Number.isFinite)).map(style=>({
      name:style.label, values:series[style.key], start:style.key==="history"?0:axis.split,
      on:true, color:style.color, dashed:style.dashed
    }));
    if(lines.length) timeChart(row,axis,lines,name,true);
  }
  add(details,"h3","event-heading","外部事件指标");
  if(!Object.keys(events).length&&!eventInputs.size){
    empty(details,"当前窗口没有可用的外部事件记录。");
    return;
  }
  for(const [field,name] of Object.entries(eventNames)){
    const input=eventInputs.get(field), archived=events[field];
    if(!input&&!archived) continue;
    const future=input?.provided.length?input.provided:input?.revealed;
    const values=Array.from({length:axis.times.length},(_,i)=>i<axis.split
      ? (input?.history.length?input.history[i]:archived?.[i])
      : (future?.length?future[i-axis.split]:archived?.[i]));
    const sources=contextStyles.filter(s=>input?.[s.key]?.length).map(s=>s.label);
    if(archived&&(!input?.history.length||!future?.length)) sources.push("数据集回看");
    const sourceLabel=sources.join(" · ");
    if(field!=="icing_risk_score"){
      eventTrack(details,axis,name,values,sourceLabel);
    } else {
      const row=add(details,"div","context-row");
      add(row,"h4","",name);
      add(row,"div","muted",[sourceLabel,"结冰相关条件的满足比例，取值 0–1。"].filter(Boolean).join(" · "));
      if(values.some(Number.isFinite)) timeChart(row,axis,[{name:"风险评分",values,start:0,color:"#8650a5",on:true}],name,true,1);
    }
  }
}

function eventTrack(parent, {times,split}, name, values, sourceLabel) {
  const ranges=[];
  let start=null;
  for(let i=0;i<=values.length;i++){
    if(values[i]===1 && start===null) start=i;
    if(values[i]!==1 && start!==null){ranges.push([start,i-1]);start=null;}
  }
  const section=add(parent,"div","event-row");
  const title=add(section,"div","event-title");
  add(title,"h4","",name);
  const available=values.filter(Number.isFinite).length;
  const hits=ranges.reduce((total,[a,b])=>total+b-a+1,0);
  const status=!available?"无记录":hits?hits+" 个触发点":available<values.length?"已记录时刻未触发":"未触发";
  add(title,"span","muted",[sourceLabel,status].filter(Boolean).join(" · "));
  const track=add(section,"div","event-track");track.setAttribute("aria-hidden","true");
  const pct=i=>Math.max(0,Math.min(100,i*100/Math.max(1,times.length-1)));
  if(split && split<times.length) add(track,"i","event-split").style.left=pct(split-.5)+"%";
  const interval=([a,b])=>a===b?times[a]:times[a]+" 至 "+times[b];
  for(const range of ranges){
    const [a,b]=range, segment=add(track,"i","event-segment");
    segment.style.left=pct(a-.5)+"%";segment.style.right=(100-pct(b+.5))+"%";
    segment.title=interval(range);
  }
  if(ranges.length){
    const list=add(section,"details","event-ranges");
    add(list,"summary","muted","查看 "+ranges.length+" 段触发时间");
    const periods=add(list,"ul");
    for(const range of ranges) add(periods,"li","",interval(range));
  }
}

function table(p,cols,rows){const wrap=add(p,"div","tablewrap code"),t=add(wrap,"table"),head=add(t,"tr");cols.forEach(c=>add(head,"th","",c));for(const row of rows){const tr=add(t,"tr");row.forEach(v=>add(tr,"td","",v));}}
function failures(parent,stage) {
  if(!stage.failures.length)empty(parent,"此步骤没有归档的失败记录。");
  stage.failures.forEach((f,i)=>{
    const row=add(parent,"details","contentbox");row.open=stage.failures.length===1;
    add(row,"summary","bad",(i+1)+". "+f.kind+" · "+(f.reason||"").trim());
    add(row,"p","meta",[f.time,f.id,f.finish&&"finish_reason="+f.finish].filter(Boolean).join("  ·  "));
    if(f.usage)block(row,"Token 用量",f.usage,false);
    if(f.raw!=null)block(row,"失败输出原文",f.raw);
    else empty(row,f.kind==="接口错误"?"此条记录仅有接口返回的错误信息。":"此条记录未留存模型回复原文。");
  });
}
function allFailures() {
  const [p]=panel("失败记录 · "+errors());
  if(!errors()) empty(p,"本条轨迹没有归档的失败记录。");
  view.data.stages.forEach((s,i)=>{if(!s.failures.length)return;
    const h=add(p,"div","drawerhead heading");add(h,"strong","",stageName(i)+" · "+s.failures.length);
    btn(h,"查看该步交互",()=>{view.tab=1;view.step=i;view.branch=0;view.pane=0;render();});failures(p,s);
  });
}
function interactions() {
  const [p,h]=panel("阶段交互"), code=add(h,"span","muted");
  if(view.step>=view.data.stages.length)view.step=0;
  const steps=add(p,"div","stagebuttons"), bar=add(p,"div","drawerhead");
  const panes=add(bar,"div","toolbar"), branches=add(bar,"div","seg"), content=add(p,"div");
  function refresh() {
    keepViewport(()=>{
      const s=view.data.stages[view.step];
      code.textContent="Stage "+stageCode(view.step);
      for (const [group,active] of [[steps,view.step],[panes,view.pane],[branches,view.branch]]) {
        Array.from(group.children).forEach((b,i)=>{
          b.classList.toggle("active",i===active);
          b.setAttribute("aria-pressed",String(i===active));
        });
      }
      panes.lastChild.textContent="失败记录 ("+s.failures.length+")";
      branches.style.display=s.calls.length>1 && view.pane!==2 ? "" : "none";
      clear(content);
      content.classList.remove("full");
      interactionContent(content,s);
      syncLocation();
    });
  }
  function chooseStage(i) {
    view.step=i; view.branch=0; view.pane=0;
    renderBranches();
    refresh();
  }
  view.data.stages.forEach((s,i)=>{
    const b=btn(steps,"",()=>chooseStage(i));
    add(b,"small","","STAGE "+stageCode(i));add(b,"strong","",stageName(i));if(s.failures.length)add(b,"em",""," · "+s.failures.length+" 失败");
  });
  ["输入 Prompt","模型输出","失败记录"].forEach((name,i)=>btn(panes,name,()=>{view.pane=i;refresh();}));
  function renderBranches() {
    clear(branches);
    view.data.stages[view.step].calls.forEach((c,j)=>btn(branches,c.branch||"调用 "+(j+1),()=>{view.branch=j;refresh();}));
  }
  renderBranches();
  refresh();
}
function interactionContent(p,s) {
  if(view.pane===2){failures(p,s);return;}
  const c=s.calls[view.branch];
  if(c){
    if(view.pane===0) c.messages.forEach(m=>block(p,m.role==="user"?"User prompt":m.role==="system"?"System prompt":m.role,m.content,m.role!=="system"));
    else block(p,c.verbatim?"模型回答 · 原始文本":"模型回答 · 由解析结果重排",c.answer);
    const b=btn(p,"展开全文",()=>{p.classList.toggle("full");b.textContent=p.classList.contains("full")?"恢复滚动阅读":"展开全文";});
  }else empty(p,"此步骤尚无已归档的完整交互。");
  if(view.pane===1) s.unmatched.forEach(r=>block(p,"独立归档回复 · "+r.file,r.raw??"未记录正文",false));
}
function field(p,k,v){const d=add(p,"div","kv");add(d,"b","",k);d.append(String(v??"—"));}
function worldbook(){
  const [p,h]=panel("Worldbook 快照"),toggle=add(h,"div","seg");
  for(const [k,v] of [["prediction","预测发布时"],["feedback","到期反馈后"]])btn(toggle,v,()=>{view.snapshot=k;render();},view.snapshot===k);
  const book=view.data.books[view.snapshot];if(!book){empty(p,"此时点尚无已归档的 Worldbook 快照。");return;}
  const bar=add(p,"div","toolbar");["K1 表征规范","K2 机制库","K3 经验库"].forEach((n,i)=>btn(bar,n,()=>{view.book=i;render();},view.book===i));
  if(view.book===0){
    const s=book.standards;add(p,"p","sub",s.explanation);for(const f of s.feature_definitions){
      const d=add(p,"details","contentbox");add(d,"summary","",f.definition+"　·　"+f.current_window_value);field(d,"字段",f.name);field(d,"计算方式",f.calculation);field(d,"训练参照",pretty(f.training_reference));}
  }else{
    const cards=view.book===1?book.mechanisms:book.experiences;if(!cards.length)empty(p,"此时点的"+(view.book===1?"机制库":"经验库")+"为空。");
    for(const card of cards){const d=add(p,"details","contentbox");add(d,"summary","",(card.mechanism_id||card.experience_id)+"　"+(card.name||card.category));for(const [k,v] of Object.entries(card)){
      if(["mechanism_id","experience_id","name"].includes(k))continue;if(typeof v==="object")block(d,k,v,false);else field(d,k,v);
    }}
  }
  block(p,"查看此部分完整 JSON",book[["standards","mechanisms","experiences"][view.book]],false);
}
async function boot(){
  try {
    view.runs=await getJSON("index.json");if(!view.runs?.length)throw Error("没有可读取的实验。");
    const hash=new URLSearchParams(location.hash.slice(1));view.run=Math.max(0,view.runs.findIndex(r=>r.name===hash.get("run")));
    view.runs.forEach((r,i)=>{const o=add($("runs"),"option","",r.name);o.value=i;});$("runs").value=view.run;
    $("runs").onchange=()=>{view.run=Number($("runs").value);selectSample(run().samples[0]);};
    for(const [k,n] of [["tab",tabNames.length],["step",stageNames.length]]){const i=Number(hash.get(k));view[k]=Number.isInteger(i)&&i>=0&&i<n?i:0;}
    await selectSample(run().samples.find(s=>s.window===hash.get("window")&&s.arm===hash.get("arm"))||run().samples[0]);
  }catch(e){$("notice").textContent="无法读取实验目录 · "+e.message;}
}
boot();
