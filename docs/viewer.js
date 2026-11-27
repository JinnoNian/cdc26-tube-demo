"use strict";

(() => {
  const el = id => document.getElementById(id);
  const data = window.TUBE_DATA;
  if (!data || !data.rings || !data.filter) {
    el("error").hidden = false;
    el("error").textContent = "The experiment data could not be loaded. Keep the data folder beside this page and reload.";
    return;
  }
  const scene = el("scene");
  const chart = el("chart");
  const ctx = scene.getContext("2d");
  const cctx = chart.getContext("2d");
  if (!ctx || !cctx) return;
  const horizon = data.params.horizon;
  const selected = { step: data.filter.limitingStep, comparing: false, playing: false };
  const layers = { shell: true, nominal: true, rollouts: true, gates: true, request: false };
  const initialCamera = { yaw: -0.54, pitch: 0.40, zoom: 1 };
  const camera = { ...initialCamera };
  const shellColor = "#77e3d0", sampleColor = "#b9a3fa", nominalColor = "#ffca76", requestColor = "#fb9a87";
  const maxErrors = data.radii.map((_, i) => Math.max(...data.rolloutErrors.map(run => run[i])));
  const shellRings = data.rings;
  const ringSize = shellRings[0].length;
  const extentPoints = data.corridor.flat();
  const bounds = [0,1,2].map(axis => {
    const values = extentPoints.map(p => p[axis]);
    return [Math.min(...values), Math.max(...values)];
  });
  const target = bounds.map(([lo,hi]) => (lo + hi) / 2);
  const diagonal = Math.hypot(...bounds.map(([lo,hi]) => hi-lo));
  const floor = bounds[2][0] - 0.15;
  let frame = 0, lastTick = 0, sceneSize = [0,0], chartSize = [0,0], dirtyScene = true, dirtyChart = true;
  const limited = (v, lo, hi) => Math.min(hi, Math.max(lo, v));
  const formatted = n => Number(n).toFixed(3);

  function fitCanvas(canvas, context) {
    const width = Math.max(1, canvas.clientWidth), height = Math.max(1, canvas.clientHeight);
    const ratio = Math.min(2, window.devicePixelRatio || 1);
    if (canvas.width !== Math.round(width*ratio) || canvas.height !== Math.round(height*ratio)) {
      canvas.width = Math.round(width*ratio);
      canvas.height = Math.round(height*ratio);
    }
    context.setTransform(ratio,0,0,ratio,0,0);
    return [width,height];
  }

  function view(width, height) {
    const cy = Math.cos(camera.yaw), sy = Math.sin(camera.yaw);
    const cp = Math.cos(camera.pitch), sp = Math.sin(camera.pitch);
    function cameraPoint(point) {
      const x = point[0]-target[0], y = point[1]-target[1], z = point[2]-target[2];
      const right = cy*x+sy*y, up = -sy*sp*x+cy*sp*y+cp*z;
      const depth = sy*cp*x-cy*cp*y+sp*z;
      const perspective = 1 / (1-depth/(diagonal*2.1));
      return [right*perspective, up*perspective, depth];
    }
    // Fit the corridor at the initial view, keeping the drawing scale fixed while orbiting.
    const baseRight = [], baseUp = [];
    const cc = Math.cos(initialCamera.yaw), ss = Math.sin(initialCamera.yaw);
    const cp0 = Math.cos(initialCamera.pitch), sp0 = Math.sin(initialCamera.pitch);
    for (let i=0;i<extentPoints.length;i+=2) {
      const pt=extentPoints[i], x=pt[0]-target[0], y=pt[1]-target[1], z=pt[2]-target[2];
      const persp=1/(1-(ss*cp0*x-cc*cp0*y+sp0*z)/(diagonal*2.1));
      baseRight.push((cc*x+ss*y)*persp);
      baseUp.push((-ss*sp0*x+cc*sp0*y+cp0*z)*persp);
    }
    const xmin=Math.min(...baseRight), xmax=Math.max(...baseRight);
    const ymin=Math.min(...baseUp), ymax=Math.max(...baseUp);
    const scale = Math.min((width-40)/(xmax-xmin),(height-82)/(ymax-ymin))*camera.zoom;
    const centerX=width/2-(xmax+xmin)*scale*.5, centerY=height/2+12+(ymax+ymin)*scale*.5;
    return p => {
      const [x,y,d]=cameraPoint(p);
      return [centerX+x*scale, centerY-y*scale, d];
    };
  }

  function path(context, points, close=false) {
    if (!points.length) return;
    context.beginPath();
    context.moveTo(points[0][0],points[0][1]);
    for(let i=1;i<points.length;i++) context.lineTo(points[i][0],points[i][1]);
    if(close) context.closePath();
  }
  function stroke(points, color, width=1, close=false) {
    path(ctx,points,close); ctx.strokeStyle=color;ctx.lineWidth=width;ctx.stroke();
  }
  function dot(p,r,color) {
    ctx.beginPath();ctx.arc(p[0],p[1],r,0,2*Math.PI);ctx.fillStyle=color;ctx.fill();
  }

  function floorGrid(project) {
    ctx.save();
    const x0=Math.floor(bounds[0][0]/2)*2-1, x1=Math.ceil(bounds[0][1]/2)*2+1;
    const y0=Math.floor(bounds[1][0]/2)*2-1, y1=Math.ceil(bounds[1][1]/2)*2+1;
    for(let x=x0;x<=x1;x+=1) stroke([project([x,y0,floor]),project([x,y1,floor])],"rgba(128,171,181,.105)",.7);
    for(let y=y0;y<=y1;y+=1) stroke([project([x0,y,floor]),project([x1,y,floor])],"rgba(128,171,181,.105)",.7);
    ctx.setLineDash([2,4]);
    stroke(data.centers.map(p=>project([p[0],p[1],floor])),"rgba(148,182,185,.23)",.9);
    ctx.restore();
  }

  function drawGates(project) {
    for(const g of data.gates) {
      const ring=g.ring.map(project);
      const active = layers.request && g.step===data.filter.limitingStep;
      path(ctx,ring,true);ctx.fillStyle=active?"rgba(249,153,130,.055)":"rgba(143,181,196,.025)";ctx.fill();
      stroke(ring,active?"rgba(250,156,136,.83)":"rgba(143,181,196,.38)",active?1.65:1,true);
      for(const p of ring) dot(p,active?1.7:1.15,active?requestColor:"rgba(176,203,211,.55)");
    }
  }

  function drawShell(rings) {
    // Back-to-front quads give the translucent shell stable depth as the user orbits.
    const faces=[], stride=4;
    for(let k=1;k<rings.length;k++){
      for(let j=0;j<ringSize;j+=stride){
        const j2=(j+stride)%ringSize;
        const poly=[rings[k-1][j],rings[k-1][j2],rings[k][j2],rings[k][j]];
        const depth=poly.reduce((s,p)=>s+p[2],0)*.25;
        const edge1=[poly[1][0]-poly[0][0],poly[1][1]-poly[0][1]];
        const edge2=[poly[3][0]-poly[0][0],poly[3][1]-poly[0][1]];
        const front=edge1[0]*edge2[1]-edge1[1]*edge2[0]>0;
        const light=(1+Math.cos(j/ringSize*2*Math.PI-.75))/2;
        faces.push([depth,poly,front,light]);
      }
    }
    faces.sort((a,b)=>a[0]-b[0]);
    for(const [,poly,front,light] of faces){
      path(ctx,poly,true);
      ctx.fillStyle=front?`rgba(68,225,191,${.17+.26*light})`:`rgba(43,150,167,${.065+.12*light})`;
      ctx.fill();
    }
    for(let j=0;j<ringSize;j+=8) stroke(rings.map(r=>r[j]),"rgba(111,235,214,.28)",.7);
    for(let k=2;k<rings.length;k+=2){
      const opacity=k%6===0?.55:.31;
      stroke(rings[k],`rgba(135,235,217,${opacity})`,k%6===0?.94:.66,true);
    }
  }

  function drawScene() {
    sceneSize = fitCanvas(scene,ctx);
    const [w,h]=sceneSize, project=view(w,h), k=selected.step;
    ctx.clearRect(0,0,w,h);ctx.lineCap="round";ctx.lineJoin="round";
    floorGrid(project);
    if(layers.gates) drawGates(project);
    const rings=shellRings.map(r=>r.map(project));
    if(layers.shell) drawShell(rings);
    if(layers.rollouts) {
      for(let i=0;i<data.rollouts.length;i++){
        const run=data.rollouts[i].map(project);
        stroke(run,i%3===0?"rgba(208,190,255,.74)":"rgba(177,154,247,.30)",i%3===0?1.15:.75);
        dot(run[k],1.6,"rgba(214,197,255,.78)");
      }
    }
    if(layers.nominal){
      const center=data.centers.map(project);
      stroke(center,"rgba(15,31,35,.63)",3.4);
      stroke(center,nominalColor,1.85);
      dot(center[0],2.5,nominalColor);
    }
    if(layers.request) {
      ctx.setLineDash([5,4]);
      stroke(data.proposedCenters.map(project),requestColor,2.1);
      ctx.setLineDash([]);
    }
    const focus=project(data.centers[k]);
    if(layers.shell && k>0){
      path(ctx,rings[k],true);ctx.fillStyle="rgba(142,245,214,.115)";ctx.fill();
      stroke(rings[k],"rgba(160,255,227,.23)",5,true);
      stroke(rings[k],"#b9ffec",1.85,true);
    }
    dot(focus,5,"rgba(16,40,45,.92)");
    dot(focus,2.8,layers.nominal?nominalColor:shellColor);
    if(layers.shell && k>0){
      const crown=rings[k].reduce((a,b)=>a[1]<b[1]?a:b);
      const lx=limited(crown[0]-22,25,w-25), ly=limited(crown[1]-22,60,h-42);
      stroke([crown,[lx,ly+6]],"rgba(174,242,223,.74)",.9);
      ctx.font="10px ui-monospace, monospace";ctx.textAlign="center";ctx.textBaseline="middle";
      const label="k = "+k;
      const textWidth=k<10?37:43;
      ctx.fillStyle="#163038";ctx.fillRect(lx-textWidth/2,ly-8,textWidth,16);
      ctx.strokeStyle="#446e70";ctx.lineWidth=.7;ctx.strokeRect(lx-textWidth/2,ly-8,textWidth,16);
      ctx.fillStyle="#c5f8e9";ctx.fillText(label,lx,ly+.3);
    }
    // Camera-space orientation triad.
    const o=project(target), arm=Math.min(20,w*.047), line=width=>Math.max(.7,width);
    const origin=[w-38,h-55];
    const axes=[[1,0,0,"#c6d9dc","x"],[0,1,0,"#9accc8","y"],[0,0,1,"#9baebf","z"]];
    ctx.font="9px ui-monospace, monospace";ctx.textAlign="center";ctx.textBaseline="middle";
    const scales=axes.map(([x,y,z])=>project([target[0]+x,target[1]+y,target[2]+z]));
    const unit=Math.max(...scales.map(p=>Math.hypot(p[0]-o[0],p[1]-o[1])));
    axes.forEach((axis,i)=>{
      const p=scales[i],dx=(p[0]-o[0])/unit,dy=(p[1]-o[1])/unit;
      const end=[origin[0]+dx*arm,origin[1]+dy*arm];
      stroke([origin,end],axis[3],line(1));ctx.fillStyle=axis[3];
      ctx.fillText(axis[4],end[0]+dx*6,end[1]+dy*6);
    });
    dot(origin,1.6,"#c5dbd9");
  }

  function drawChart() {
    chartSize=fitCanvas(chart,cctx);
    const [w,h]=chartSize, left=34,right=w-7,top=9,bottom=h-23;
    cctx.clearRect(0,0,w,h);
    const compare=selected.comparing;
    const series=compare?[data.physicalRadii,data.euclideanRadii]:[data.radii,maxErrors];
    const colors=[shellColor,compare?requestColor:sampleColor];
    const logMin=.1;
    const logMax=Math.ceil(Math.log10(Math.max(...data.euclideanRadii)));
    const max=compare?10**logMax:Math.ceil(data.params.limit*10)/10;
    const x=i=>left+(right-left)*(compare?(i-1)/(horizon-1):i/horizon);
    const y=v=>{
      const level=compare?(Math.log10(Math.max(logMin,v))+1)/(logMax+1):v/max;
      return bottom-limited(level,0,1)*(bottom-top);
    };
    const ticks=compare?Array.from({length:logMax+2},(_,i)=>10**(i-1)):[0,max/2,max];
    cctx.font="10px ui-monospace, monospace";cctx.lineWidth=.7;cctx.textBaseline="middle";
    for(const t of ticks) {
      const yy=y(t);cctx.strokeStyle="#32434d";path(cctx,[[left,yy],[right,yy]]);cctx.stroke();
      cctx.textAlign="right";cctx.fillStyle="#99aeb7";
      cctx.fillText(compare?(t>=1000?"1k":String(t)):t.toFixed(t===0?0:2),left-6,yy);
    }
    cctx.textBaseline="top";cctx.textAlign="center";
    for(const i of [compare?1:0,horizon/2,horizon]){
      cctx.fillStyle="#99aeb7";cctx.textAlign=i===horizon?"right":i<2?"left":"center";
      cctx.fillText(String(i),x(i),bottom+7);
    }
    cctx.lineJoin="round";cctx.lineCap="round";
    for(let j=0;j<2;j++){
      const points=series[j].map((v,i)=>[x(i),y(v)]).slice(compare?1:0);
      if(j===0 && !compare){
        path(cctx,[[points[0][0],bottom],...points,[points.at(-1)[0],bottom]],true);
        const fill=cctx.createLinearGradient(0,top,0,bottom);fill.addColorStop(0,"rgba(114,227,206,.12)");fill.addColorStop(1,"rgba(114,227,206,0)");
        cctx.fillStyle=fill;cctx.fill();
      }
      path(cctx,points);cctx.strokeStyle=colors[j];cctx.lineWidth=2;cctx.stroke();
    }
    const k=selected.step;
    if(!compare || k>0){
      const xx=x(k);cctx.setLineDash([2,3]);path(cctx,[[xx,top],[xx,bottom]]);cctx.strokeStyle="#8dabae";cctx.lineWidth=1;cctx.stroke();cctx.setLineDash([]);
      for(let j=0;j<2;j++){cctx.fillStyle=colors[j];cctx.beginPath();cctx.arc(xx,y(series[j][k]),3.2,0,2*Math.PI);cctx.fill();cctx.strokeStyle="#15252d";cctx.lineWidth=1.2;cctx.stroke();}
    }
  }

  function requestRender(sceneDirty=true,chartDirty=false) {
    dirtyScene ||= sceneDirty; dirtyChart ||= chartDirty;
    if(!frame) frame=requestAnimationFrame(render);
  }
  function render(now) {
    frame=0;
    if(selected.playing && (!lastTick || now-lastTick>=145)){
      if(lastTick && selected.step===horizon) setPlaying(false);
      else if(lastTick) changeStep(selected.step+1);
      lastTick=now;
    }
    if(dirtyScene){drawScene();dirtyScene=false;}
    if(dirtyChart){drawChart();dirtyChart=false;}
    if(selected.playing && !frame) frame=requestAnimationFrame(render);
  }
  function changeStep(value){
    const k=limited(Math.round(value),0,horizon);selected.step=k;
    el("step").value=k;el("step").style.setProperty("--progress",`${100*k/horizon}%`);
    el("step-number").textContent=`${k} / ${horizon}`;
    el("section-k").textContent=`k = ${k}`;
    el("radius").textContent=formatted(data.radii[k]);el("observed").textContent=formatted(maxErrors[k]);
    el("wall").textContent=formatted(Math.abs(data.wallClearance[k])<1e-8?0:data.wallClearance[k]);
    requestRender(true,true);
  }
  function setPlaying(on) {
    selected.playing=on;lastTick=0;
    el("play-icon").toggleAttribute("hidden",on);el("pause-icon").toggleAttribute("hidden",!on);
    el("play").setAttribute("aria-label",on?"Pause prediction":"Play prediction");
    el("play").title=on?"Pause prediction":"Play prediction";
    if(on){if(selected.step===horizon)changeStep(0);requestRender();}
  }
  function setMode(comparing){
    selected.comparing=comparing;
    el("metric-mode").setAttribute("aria-pressed",String(!comparing));
    el("compare-mode").setAttribute("aria-pressed",String(comparing));
    const key=el("chart-key").children;
    key[0].lastChild.textContent=comparing?"Metric major semiaxis":"Certified radius";
    key[1].lastChild.textContent=comparing?"Euclidean bound":"Largest sampled error";
    key[1].firstChild.className=comparing?"swatch rose":"swatch purple";
    el("chart-note").textContent=comparing?
      `Both use the same feedback. Workspace radii use a log scale from step 1. The Euclidean multiplier is ${data.params.euclideanFactor.toFixed(3)}.`:
      "Both curves use the contraction metric. The vertical line marks the selected step.";
    chart.setAttribute("aria-label",comparing?"Log plot of metric major semiaxis and Euclidean radius, in workspace units, from step 1 onward.":"Metric error bound and largest sampled metric error across the prediction horizon.");
    requestRender(false,true);
  }
  function applyZoom(amount){ camera.zoom=limited(camera.zoom*amount,.48,3);requestRender(); }
  function reset(){Object.assign(camera,initialCamera);requestRender();}
  function resize(){requestRender(true,true);}
  const pointers=new Map();
  function distanceTouch(){const [a,b]=[...pointers.values()];return Math.hypot(a[0]-b[0],a[1]-b[1]);}
  scene.addEventListener("pointerdown",e=>{
    if(e.button!==0)return;
    pointers.set(e.pointerId,[e.clientX,e.clientY]);scene.setPointerCapture(e.pointerId);
  });
  scene.addEventListener("pointermove",e=>{
    const last=pointers.get(e.pointerId);if(!last)return;
    const prevGap=pointers.size===2?distanceTouch():0;
    pointers.set(e.pointerId,[e.clientX,e.clientY]);
    if(pointers.size===2 && prevGap>1){applyZoom(distanceTouch()/prevGap);return;}
    if(pointers.size===1){
      camera.yaw-=(e.clientX-last[0])*.008;
      camera.pitch=limited(camera.pitch+(e.clientY-last[1])*.008,-1.35,1.45);requestRender();
    }
  });
  for(const name of ["pointerup","pointercancel","lostpointercapture"])scene.addEventListener(name,e=>pointers.delete(e.pointerId));
  scene.addEventListener("wheel",e=>{if(e.ctrlKey || e.metaKey || scene===document.activeElement){e.preventDefault();applyZoom(Math.exp(-e.deltaY*.002));}},{passive:false});
  scene.addEventListener("keydown",e=>{
    const delta=.1;
    switch(e.key){
      case "ArrowLeft":camera.yaw-=delta;break;case "ArrowRight":camera.yaw+=delta;break;
      case "ArrowUp":camera.pitch=limited(camera.pitch+delta,-1.35,1.45);break;
      case "ArrowDown":camera.pitch=limited(camera.pitch-delta,-1.35,1.45);break;
      case "+":case "=":applyZoom(1.15);break;case "-":applyZoom(1/1.15);break;case "Home":reset();break;
      default:return;
    }e.preventDefault();requestRender();
  });
  el("expand").addEventListener("click",()=>{
    const wrap=el("scene-wrap"), on=wrap.classList.toggle("expanded");
    document.body.style.overflow=on?"hidden":"";
    el("expand").setAttribute("aria-label",on?"Close expanded figure":"Expand figure");
    el("expand").title=on?"Close expanded figure":"Expand figure";resize();
  });
  document.addEventListener("keydown",e=>{if(e.key==="Escape" && el("scene-wrap").classList.contains("expanded"))el("expand").click();});
  el("zoom-in").addEventListener("click",()=>applyZoom(1.18));el("zoom-out").addEventListener("click",()=>applyZoom(1/1.18));
  el("reset").addEventListener("click",reset);el("step").max=horizon;
  el("step").addEventListener("input",e=>{setPlaying(false);changeStep(Number(e.target.value));});
  el("play").addEventListener("click",()=>setPlaying(!selected.playing));
  el("metric-mode").addEventListener("click",()=>setMode(false));el("compare-mode").addEventListener("click",()=>setMode(true));
  for(const input of document.querySelectorAll("[data-layer]")) input.addEventListener("change",()=>{layers[input.dataset.layer]=input.checked;requestRender();});
  el("limit").textContent=formatted(data.params.limit);
  el("requested-layer").hidden=false;
  el("filter-description").textContent=`The requested maneuver has amplitude ${data.filter.proposedAmplitude.toFixed(2)}. Within this family of plans, the closest feasible first input gives amplitude ${data.filter.certifiedAmplitude.toFixed(3)}. Its tube reaches the tightened wall limit at step ${data.filter.limitingStep}. Toggle Requested to compare the two paths.`;
  el("inspect-gate").addEventListener("click",()=>{
    const request=document.querySelector('[data-layer="request"]');
    request.checked=true;layers.request=true;
    const gates=document.querySelector('[data-layer="gates"]');gates.checked=true;layers.gates=true;
    setPlaying(false);changeStep(data.filter.limitingStep);reset();
    el("scene-wrap").scrollIntoView({block:"center",behavior:"instant"});scene.focus({preventScroll:true});
  });

  document.addEventListener("visibilitychange",()=>{if(document.hidden)setPlaying(false);});
  if("ResizeObserver" in window){const observer=new ResizeObserver(resize);observer.observe(scene);observer.observe(chart);}
  window.addEventListener("resize",resize);setMode(false);changeStep(selected.step);
})();
