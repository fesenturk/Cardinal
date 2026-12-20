// The independent atlas frames retain their own origins and isotropic scales.
const TISSUES = {
  fly: {title:"Fly neuropils", color:[83,148,152], yaw:.25, pitch:-.32},
  human: {title:"Human atlas", color:[117,144,172], yaw:-.57, pitch:-.14},
  h01: {title:"H01 cortical sample", color:[148,129,172], yaw:.14, pitch:-.45}
};
const number = new Intl.NumberFormat(undefined, {maximumSignificantDigits:3});
const integer = new Intl.NumberFormat();
const rgb = (v, a=1) => `rgba(${v.map(n=>Math.round(n)).join(",")},${a})`;
const mix = (a,b,f) => a.map((v,i)=>v+(b[i]-v)*f);
const heat = rate => mix([215,119,113], [255,246,186], Math.sqrt(Math.min(1,Math.max(0,rate))));

function geometry(raw, tissue) {
  if(!raw?.points?.length || !Array.isArray(raw.names)) return null;
  const points = raw.points.map(([x,y,z,id])=>tissue==="human" ? [x,z,-y,id] : [x,y,z,id]);
  const low=[Infinity,Infinity,Infinity], high=[-Infinity,-Infinity,-Infinity];
  for(const p of points) for(let axis=0;axis<3;axis++) {
    low[axis]=Math.min(low[axis],p[axis]); high[axis]=Math.max(high[axis],p[axis]);
  }
  const center=high.map((max,i)=>(max+low[i])/2);
  let radius=0;
  for(const p of points) {
    for(let i=0;i<3;i++) p[i]-=center[i];
    radius=Math.max(radius,Math.hypot(p[0],p[1],p[2]));
  }
  const centers = new Map();
  for(const p of points) {
    for(let i=0;i<3;i++) p[i]/=radius || 1;
    if(p[3]<0) continue;
    if(!centers.has(p[3])) centers.set(p[3],[0,0,0,0]);
    const mean=centers.get(p[3]); for(let i=0;i<3;i++) mean[i]+=p[i]; mean[3]++;
  }
  for(const mean of centers.values()) for(let i=0;i<3;i++) mean[i]/=mean[3];
  // Anchor a label to a real coordinate, including for hollow or curved regions.
  const anchors=new Map(), radii=new Map();
  points.forEach((p,i)=>{
    const m=centers.get(p[3]); if(!m) return;
    const d=(p[0]-m[0])**2+(p[1]-m[1])**2+(p[2]-m[2])**2;
    if(!radii.has(p[3]) || d<radii.get(p[3])) {anchors.set(p[3],i); radii.set(p[3],d);}
  });
  const triangles = (raw.triangles||[]).map(([a,b,c])=>{
    const ids=[points[a][3],points[b][3],points[c][3]];
    const region=ids[0]===ids[1] || ids[0]===ids[2] ? ids[0] : ids[1]===ids[2] ? ids[1] : -1;
    const pa=points[a],pb=points[b],pc=points[c];
    const ux=pb[0]-pa[0],uy=pb[1]-pa[1],uz=pb[2]-pa[2],vx=pc[0]-pa[0],vy=pc[1]-pa[1],vz=pc[2]-pa[2];
    const nx=uy*vz-uz*vy,ny=uz*vx-ux*vz,nz=ux*vy-uy*vx,n=Math.hypot(nx,ny,nz)||1;
    return {a,b,c,region,normal:[nx/n,ny/n,nz/n]};
  });
  const meshed = new Set();
  for(const {a,b,c} of triangles) {meshed.add(a);meshed.add(b);meshed.add(c);}
  const freePoints = points.map((_,i)=>i).filter(i=>!meshed.has(i));
  return {points,triangles,freePoints,anchors,names:raw.names,source:raw.source};
}

function mount(card, shape, tissue) {
  const style=TISSUES[tissue], canvas=card.querySelector("canvas");
  const select=card.querySelector("select"), choiceLabel=card.querySelector(".anatomy-picker span"), output=card.querySelector("output");
  const context=canvas.getContext("2d");
  const pose={yaw:style.yaw,pitch:style.pitch};
  const screen=shape?.points.map(()=>[0,0,0])||[];
  let rows=[], rowForId=new Map(), picks=[], selected=0, drag=null, frame=0;
  function draw() {
    frame=0;
    const w=canvas.clientWidth,h=canvas.clientHeight;
    if(!w || !h || !shape || !context) return;
    const dpr=Math.min(2,window.devicePixelRatio||1);
    if(canvas.width!==Math.round(w*dpr) || canvas.height!==Math.round(h*dpr)) {
      canvas.width=Math.round(w*dpr); canvas.height=Math.round(h*dpr);
    }
    context.setTransform(dpr,0,0,dpr,0,0);
    context.fillStyle="#101b25"; context.fillRect(0,0,w,h);
    const cy=Math.cos(pose.yaw), sy=Math.sin(pose.yaw), cp=Math.cos(pose.pitch), sp=Math.sin(pose.pitch);
    let sx=0,syMax=0;
    shape.points.forEach(([x,y,z],i)=>{
      const rx=x*cy+z*sy, rz=z*cy-x*sy;
      screen[i][0]=rx; screen[i][1]=y*cp-rz*sp;
      screen[i][2]=y*sp+rz*cp;
      sx=Math.max(sx,Math.abs(rx));syMax=Math.max(syMax,Math.abs(screen[i][1]));
    });
    const scale=Math.min(w*.45/(sx||1), h*.43/(syMax||1));
    for(const s of screen){s[0]=w*.5+scale*s[0];s[1]=h*.5-scale*s[1];}
    const faces=new Map(), dots=new Map();
    const batch=(store,layer,index,shade)=>{
      const id=(layer*16+index)*4+shade;
      let entry=store.get(id);
      if(!entry){entry={layer,index,shade,id,path:new Path2D()};store.set(id,entry);}
      return entry.path;
    };
    const zBin=z=>Math.min(9,Math.max(0,Math.floor((z+1)*5)));
    const activityIndex=id=>rowForId.has(id)?rows.indexOf(rowForId.get(id))+1:0;
    for(const face of shape.triangles) {
      const a=screen[face.a];let b=screen[face.b],c=screen[face.c];
      if((b[0]-a[0])*(c[1]-a[1]) < (b[1]-a[1])*(c[0]-a[0])) [b,c]=[c,b];
      const [nx,ny,nz]=face.normal,rz=nz*cy-nx*sy;
      const light=Math.abs(-.38*(nx*cy+nz*sy)+.7*(ny*cp-rz*sp)+.58*(ny*sp+rz*cp));
      const p=batch(faces,zBin((a[2]+b[2]+c[2])/3),activityIndex(face.region),Math.min(3,Math.floor(light*4)));
      p.moveTo(a[0],a[1]);p.lineTo(b[0],b[1]);p.lineTo(c[0],c[1]);p.closePath();
    }
    for(const i of shape.freePoints) {
      const s=screen[i],idx=activityIndex(shape.points[i][3]),bin=zBin(s[2]);
      const focusRadius = idx === selected+1 ? .55 : 0;
      const radius = idx ? (tissue==="human" ? 2.2 : 1)+bin*.07+focusRadius : .48+bin*.045;
      const p=batch(dots,bin,idx,0);
      p.moveTo(s[0]+radius,s[1]);p.arc(s[0],s[1],radius,0,2*Math.PI);
    }
    function paint(batches,isMesh) {
      // Back-to-front depth bands keep the surrounding anatomy visible underneath deep selections.
      const order=entry=>entry.id+(entry.index===0?0:entry.index===selected+1?2000:1000);
      for(const entry of [...batches.values()].sort((a,b)=>order(a)-order(b))) {
        const depth=entry.layer/9, light=entry.shade/3, focus=entry.index===selected+1;
        const palette=entry.index ? heat(rows[entry.index-1].mean_rate) : style.color;
        const color=mix([12,26,34],palette,isMesh ? .58+.42*light : .85+.15*depth);
        const alpha=entry.index ? (focus ? .82 : .52)+.1*depth : (isMesh ? .20 : .10)+.22*depth;
        context.fillStyle=rgb(color,alpha);context.fill(entry.path);
        if(isMesh){
          context.strokeStyle=focus ? rgb([255,238,211],.43) : rgb(palette,(entry.index ? .18 : .08)+light*.1);
          context.lineWidth=focus ? .68 : .45;
          context.stroke(entry.path);
        }
      }
    }
    paint(faces,true);paint(dots,false);
    picks = [];
    for(const [id,row] of rowForId) {
      const idx=shape.anchors.get(id); if(idx===undefined) continue;
      const p=screen[idx], x=p[0], y=p[1];
      picks.push({x,y,idx:rows.indexOf(row)});
      context.strokeStyle=rgb(heat(row.mean_rate),.85);context.lineWidth=1;
      context.beginPath();context.arc(x,y,3.2,0,2*Math.PI);context.stroke();
      if(row!==rows[selected]) continue;
      context.strokeStyle="#f7f9fa";context.lineWidth=1.5;
      context.beginPath();context.arc(x,y,7,0,2*Math.PI);context.stroke();
      context.beginPath();context.moveTo(x+5,y-5);context.lineTo(x+14,y-14);context.lineTo(x+21,y-14);context.stroke();
    }
  }
  function requestDraw() { if(!frame) frame=requestAnimationFrame(draw); }
  function choose(index) {
    selected=index;select.selectedIndex=index;
    const row=rows[index]; if(!row) return;
    choiceLabel.textContent=row.name;
    const located=shape && [...rowForId.values()].includes(row);
    output.textContent=(located?"":"Location unavailable · ")+"Mean "+number.format(row.mean_rate)+" · "+
      integer.format(row.firing)+" / "+integer.format(row.units)+" fired";
    canvas.setAttribute("aria-label",style.title+" in 3D. "+row.name+". "+output.textContent);
    requestDraw();
  }
  const reset=()=>{pose.yaw=style.yaw;pose.pitch=style.pitch;requestDraw();};
  function set(group) {
    const previousName=rows[selected]?.name;
    const next=group?.regions||[];
    const sameOptions=next.length===rows.length && next.every((row,i)=>row.name===rows[i].name);
    rows=next; rowForId=new Map();
    if(shape) {
      const byName=new Map(rows.map(r=>[r.name,r]));
      shape.names.forEach((name,id)=>{if(byName.has(name)&&shape.anchors.has(id)) rowForId.set(id,byName.get(name));});
    }
    if(!sameOptions) select.replaceChildren(...rows.map((r,i)=>new Option(r.name,String(i))));
    select.disabled=!rows.length;
    if(rows.length) choose(Math.max(0,rows.findIndex(row=>row.name===previousName)));
    else {
      choiceLabel.textContent="No active region";
      output.textContent=group ? integer.format(group.firing)+" / "+integer.format(group.units)+" fired" : "Regional measurements unavailable.";
      canvas.setAttribute("aria-label",style.title+". "+output.textContent);
    }
    requestDraw();
  }
  function turn(dx,dy) {pose.yaw+=dx;pose.pitch=Math.max(-Math.PI*.49,Math.min(Math.PI*.49,pose.pitch+dy));requestDraw();}
  select.onchange=()=>choose(select.selectedIndex);
  canvas.onkeydown=e=>{
    const dirs={ArrowLeft:[-.15,0],ArrowRight:[.15,0],ArrowUp:[0,.15],ArrowDown:[0,-.15]};
    if(e.key==="Home") {e.preventDefault();reset();}
    else if(dirs[e.key]) {e.preventDefault();turn(...dirs[e.key]);}
  };
  canvas.onpointerdown=e=>{if(e.button!==0 || !e.isPrimary)return; canvas.focus({preventScroll:true});canvas.setPointerCapture(e.pointerId);drag={x:e.clientX,y:e.clientY,distance:0};};
  canvas.onpointermove=e=>{
    if(!drag)return;
    const dx=e.clientX-drag.x,dy=e.clientY-drag.y;drag.x=e.clientX;drag.y=e.clientY;drag.distance+=Math.hypot(dx,dy);
    if(dx||dy)turn(dx*.012,-dy*.012);
  };
  canvas.onpointerup=e=>{
    if(drag && drag.distance<4) {
      const rect=canvas.getBoundingClientRect(), x=e.clientX-rect.left, y=e.clientY-rect.top;
      const near=picks.map(p=>[Math.hypot(x-p.x,y-p.y),p.idx]).sort((a,b)=>a[0]-b[0])[0];
      if(near && near[0]<16) choose(near[1]);
    }
    drag=null;
  };
  canvas.onlostpointercapture=canvas.onpointercancel=()=>{drag=null;};
  new ResizeObserver(requestDraw).observe(canvas);
  return {set,reset};
}

export async function createReplyAnatomy(container) {
  const response=await fetch("/brain/anatomy.json",{credentials:"same-origin"});
  if(!response.ok) throw Error("Anatomy unavailable");
  const atlas=await response.json();
  if(atlas.version!==1 || !atlas.groups) throw Error("Unknown anatomy");
  const groupViews={};
  for(const [key,style] of Object.entries(TISSUES)) {
    const card=document.createElement("figure");card.className="anatomy-card";card.dataset.tissue=key;
    const heading=document.createElement("h4");heading.textContent=style.title;
    if(atlas.groups[key]?.source) heading.title=atlas.groups[key].source;
    const canvas=document.createElement("canvas");canvas.tabIndex=0;canvas.setAttribute("role","img");
    canvas.setAttribute("aria-describedby","anatomyHelp");canvas.textContent="Regional measurements follow the model.";
    const caption=document.createElement("figcaption"), select=document.createElement("select"), readout=document.createElement("output");
    select.setAttribute("aria-label","Locate a region in "+style.title);readout.setAttribute("aria-live","off");
    const picker=document.createElement("label"), displayed=document.createElement("span");
    picker.className="anatomy-picker";picker.append(displayed,select);caption.append(picker,readout);
    card.append(heading,canvas,caption);container.append(card);
    const shape=geometry(atlas.groups[key], key);
    groupViews[key]=mount(card,shape,key);
  }
  return {
    show(regions){for(const key of Object.keys(groupViews)) groupViews[key].set(regions[key]);},
    clear(){for(const view of Object.values(groupViews)) view.set(null);},
    reset(){for(const view of Object.values(groupViews)) view.reset();}
  };
}
