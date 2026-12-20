/* Local expressive portrait. The unmodified canonical_face_model.obj geometry is
 * from Google MediaPipe v0.10.21, Apache-2.0. See cardinal_face_model.LICENSE.
 * https://github.com/google-ai-edge/mediapipe/blob/v0.10.21/mediapipe/modules/face_geometry/data/canonical_face_model.obj
 * The cranium, neck, ears, lighting and expression rig are drawn here.
 */
(() => {
  'use strict';
  const meshURL = new URL('mesh.obj', document.currentScript.src);
  const TAU = Math.PI * 2;
  const cap = (value, lo = 0, hi = 1) => Math.max(lo, Math.min(hi, value));
  const mix = (a, b, t) => a + (b - a) * t;
  const gaussian = (v, spread) => Math.exp(-(v * v) / (spread * spread));
  const noise = i => {
    let n=Math.imul(i ^ 0x72c36591,0x45d9f3b);
    n=Math.imul(n ^ n>>>16,0x45d9f3b);
    return ((n ^ n>>>16)>>>0)/4294967296;
  };
  const outline = [10,338,297,332,284,251,389,356,454,323,361,288,397,365,379,378,400,377,152,148,176,149,150,136,172,58,132,93,234,127,162,21,54,103,67,109];
  const eyes = [
    {upper:[33,246,161,160,159,158,157,173,133], lower:[33,7,163,144,145,153,154,155,133]},
    {upper:[263,466,388,387,386,385,384,398,362], lower:[263,249,390,373,374,380,381,382,362]},
  ];
  const brows = [[70,63,105,66,107], [336,296,334,293,300]];
  const upperLip = [78,191,80,81,82,13,312,311,310,415,308];
  const lowerLip = [78,95,88,178,87,14,317,402,318,324,308];
  const upperLipRidge = [61,185,40,39,37,0,267,269,270,409,291];
  const lowerLipRidge = [61,146,91,181,84,17,314,405,321,375,291];
  const jawline = outline.slice(7,31);
  const lowerSkin = new Set([14,17,84,181,91,146,314,405,321,375,...lowerLip.slice(1,-1)]);
  const upperSkin = new Set([0,37,39,40,185,267,269,270,409,...upperLip.slice(1,-1)]);
  const lidWeight = new Map();
  for (const eye of eyes) {
    for (const [indices, coefficient] of [[eye.upper,1],[eye.lower,-0.48]]) {
      indices.forEach((id,i) => lidWeight.set(id, Math.sin(i * Math.PI / (indices.length-1)) * coefficient));
    }
  }

  let meshPromise;
  function loadGeometry() {
    if (meshPromise) return meshPromise;
    meshPromise = fetch(meshURL, {credentials:'same-origin'}).then(async response => {
      if (!response.ok) throw new Error('Face geometry is unavailable.');
      const points = [], triangles = [];
      for (const line of (await response.text()).split(/\r?\n/)) {
        if (line.startsWith('v ')) points.push(line.slice(2).trim().split(/\s+/).map(Number));
        if (line.startsWith('f ')) triangles.push(line.slice(2).trim().split(/\s+/).map(part => Number(part.split('/')[0])-1));
      }
      if (points.length !== 468 || triangles.length !== 898 ||
          points.some(p => p.length !== 3 || !p.every(Number.isFinite)) ||
          triangles.some(t => t.length !== 3 || !t.every(i => Number.isInteger(i) && i >= 0 && i < points.length))) {
        throw new Error('Face geometry could not be read.');
      }
      return buildGeometry(points, triangles);
    }).catch(error => { meshPromise = null; throw error; });
    return meshPromise;
  }

  // One subdivision follows the underlying curvature. Midpoints also follow
  // both animated endpoints, keeping eyelids and lip seams attached.
  function buildGeometry(landmarks, triangles) {
    const face = landmarks.map(p => p.slice()), normals = landmarks.map(() => [0,0,0]);
    for (const [a,b,c] of triangles) {
      const u = landmarks[b].map((v,k) => v-landmarks[a][k]);
      const v = landmarks[c].map((n,k) => n-landmarks[a][k]);
      const n = [u[1]*v[2]-u[2]*v[1], u[2]*v[0]-u[0]*v[2], u[0]*v[1]-u[1]*v[0]];
      for (const i of [a,b,c]) for (let k=0;k<3;k++) normals[i][k] += n[k];
    }
    for (const normal of normals) {
      const len = Math.hypot(...normal) || 1;
      for (let k=0;k<3;k++) normal[k] /= len;
    }
    const mids = [], midpointIds = new Map(), edgeIds = new Set(), edges = [];
    function midpoint(a,b) {
      const key = Math.min(a,b)*468 + Math.max(a,b);
      if (midpointIds.has(key)) return midpointIds.get(key);
      const delta = face[b].map((v,k) => v-face[a][k]);
      const bevel = cap(delta.reduce((s,v,k) => s+v*(normals[b][k]-normals[a][k]),0)/8, -0.12,0.12);
      const offset = normals[a].map((v,k) => (v+normals[b][k])*0.5*bevel);
      const t=.40+.20*noise(key);
      const id = face.length;
      face.push(face[a].map((v,k) => mix(v,face[b][k],t) + offset[k]));
      mids.push([a,b,t,...offset]);
      midpointIds.set(key,id);
      return id;
    }
    function edge(a,b,original) {
      const key = Math.min(a,b)*3000+Math.max(a,b);
      if (edgeIds.has(key)) return;
      edgeIds.add(key);
      const x = (face[a][0]+face[b][0])/2, y = (face[a][1]+face[b][1])/2, z = (face[a][2]+face[b][2])/2;
      const cheek = gaussian(Math.abs(x)-4.6,2)*gaussian(y+0.25,2.5);
      const light = cap(0.23 + 0.38*cap((z+1)/8) + 0.19*cheek + (original?0.10:0) +
        (original?0:-.14) + .22*(noise(key+941)-.5) +
        0.08*Math.sin(x*0.8+y*1.25) + 0.12*Math.sin(x*0.5-y*0.7));
      edges.push([a,b,cap(Math.floor(light*8),0,7)]);
    }
    for (const [a,b,c] of triangles) {
      const ab=midpoint(a,b), bc=midpoint(b,c), ca=midpoint(c,a);
      edge(a,ab,true); edge(ab,b,true); edge(b,bc,true); edge(bc,c,true); edge(c,ca,true); edge(ca,a,true);
      edge(ab,bc,false); edge(bc,ca,false); edge(ca,ab,false);
    }
    const groups = Array.from({length:8}, () => []);
    edges.forEach(([a,b,l]) => groups[l].push([a,b]));
    const bust=buildBust();
    const reflected=new Map(landmarks.map(([x,y,z],i)=>[[x,y,z].join(','),i]));
    const mirror=i=>reflected.get([-landmarks[i][0],...landmarks[i].slice(1)].join(','));
    const contours=[[193,122,196,3,51,45],[220,115,48,64,98,97],[97,167,37]];
    const noseContours=[...contours,...contours.map(ids=>ids.map(mirror))];
    const sparks=[], extras=[];
    function sampleLine(a,b,count,ink,store,seed) {
      for (let i=0;i<count;i++) {
        const hash=seed+i*983;
        const pos=noise(hash), size=noise(hash+3)**2;
        store.push([a,b,pos,ink*(.36+.64*noise(hash+11)),.011+.038*size,
          (noise(hash+21)-.5)*.083,(noise(hash+31)-.5)*.083]);
      }
    }
    edges.forEach(([a,b],i)=>{
      const [x,y]=face[a], ax=Math.abs(x);
      const eye=gaussian(ax-3.24,1.57)*gaussian(y-2.62,.55);
      const nose=gaussian(ax-0.75,0.65)*gaussian(y+.13,2.11);
      const lips=gaussian(ax-1.45,1.38)*gaussian(y+4.25,.44);
      const rim=gaussian(ax-6.6,1.18)*gaussian(y,5);
      const chin=gaussian(y+8.4,1.38);
      const ink=cap(.73*eye+.95*nose+.67*lips+.82*rim+.79*chin+.07);
      if (noise(i+290) > ink*.93) return;
      sampleLine(a,b,Math.ceil(ink*6),ink,sparks,i*37);
    });
    jawline.slice(1).forEach((b,i) => sampleLine(jawline[i],b,32,.98,sparks,1985+i*29));
    bust.edges.forEach(([a,b],i)=>{
      const [x,y,z]=bust.points[a], ax=Math.abs(x);
      const slope=Math.sqrt((x/7.8)**2+(Math.max(0,y-3.5)/9.65)**2);
      const scalp=cap((y-3)/5)*cap((slope-.79)*5+.20);
      const rim=cap((ax-5.1)/2.5)*cap((y+12)/7);
      const neck=gaussian(y+10.8,2.6)*gaussian(ax-3.2,.9);
      const ink=cap(scalp+rim+neck*.60);
      if (noise(i+907)>ink*.87) return;
      sampleLine(a,b,Math.ceil(ink*(y>3?6:3)),ink,extras,i*53+17601);
    });
    return {face, mids, groups, sparks, extras, extra:bust,noseContours};
  }

  function buildBust() {
    const points=[], edges=[];
    function rings(rows, brightness, close=true) {
      let prev;
      rows.forEach((row,j) => {
        const start=points.length;
        points.push(...row);
        for (let i=0;i<row.length;i++) {
          const after = (i+1)%row.length;
          if (close || i+1<row.length) edges.push([start+i,start+after,brightness]);
          if (prev !== undefined) {
            edges.push([prev+i,start+i,brightness]);
            if (close || i+1<row.length) edges.push([prev+i,start+after,brightness*0.65]);
          }
        }
        prev=start;
      });
    }
    // The face mesh ends at the forehead. Extend it with a cranial vault.
    // Vary triangulation positions deterministically, preserving the silhouette.
    const skull = [];
    for (let j=0;j<=16;j++) {
      const row=[];
      for (let i=0;i<50;i++) {
        const seed=(j*50+i)*1669;
        const polar=(j+cap(noise(seed)-.5,-.33,.33))*1.52/16;
        const a=(i+(j%2)*.43+(noise(seed+8)-.5)*.42)/50*TAU;
        const r=Math.cos(polar);
        row.push([7.90*r*Math.sin(a),3.0+9.85*Math.sin(polar),
          -2.9+7.75*r*Math.cos(a)-.45*Math.sin(polar)]);
      }
      skull.push(row);
    }
    rings(skull,0.64);
    // Taper the neck between the mandible, sternum and clavicles.
    const neck=[], levels=[
      [-5.8,3.8,3.4,-2.05],[-6.7,3.65,3.3,-2.05],[-7.7,3.45,3.2,-1.85],
      [-8.6,3.28,3.06,-1.65],[-9.6,3.22,3.0,-1.55],[-10.5,3.28,3.03,-1.45],
      [-11.4,3.52,3.09,-1.3],[-12.2,4.05,3.21,-1.25],[-13,4.95,3.45,-1.1],
      [-13.7,6.36,3.75,-0.95],[-14.35,8.2,3.98,-0.95],[-14.95,10.25,4.1,-0.95],
      [-15.65,12.15,4.2,-1.15],[-16.5,13.65,4.2,-1.3],[-17.6,14.6,4.08,-1.45],
    ];
    levels.forEach(([y,rx,rz,zc],j) => {
      const row=[];
      for (let i=0;i<42;i++) {
        const a=(i+(j%2)*0.36)/42*TAU, sx=Math.sin(a), sz=Math.cos(a);
        const muscle=gaussian(Math.abs(sx)-mix(0.8,0.19,j/14),0.12)*cap(sz);
        row.push([rx*sx, y+0.7*cap((j-7)/6)*Math.abs(sx), zc+rz*sz+muscle*.45]);
      }
      neck.push(row);
    });
    rings(neck,0.66);
    for (const sign of [-1,1]) {
      const ear=[];
      for (let j=0;j<6;j++) {
        const t=j/5, row=[];
        for (let i=0;i<28;i++) {
          const a=i/28*TAU, ox=Math.cos(a), oy=Math.sin(a);
          const r=1-0.82*t;
          row.push([sign*(7.48+(0.91*ox+0.19*oy)*r + .16*Math.sin(t*Math.PI)),
            .07+(2.10*oy+.23*ox)*r, -2.40+0.39*oy+0.66*ox*r-0.25*Math.sin(t*TAU)]);
        }
        ear.push(row);
      }
      rings(ear,0.66);
    }
    return {points,edges};
  }

  function signals(emotions={}, regulation={}) {
    // Controller publishes normalized [0,1] drives and signed valence.
    const read = name => {
      const n = Number(emotions?.[name] ?? regulation?.[name] ?? 0);
      return Number.isFinite(n) ? cap(n, -1, 1) : 0;
    };
    const peak = (...items) => Math.max(0,...items);
    return {
      smile:peak(read('joy'),read('happiness'),read('warmth')*.60,read('affiliation')*.38,read('valence')*.52),
      sorrow:peak(read('sadness'),read('loss')*.8,-read('valence')*.40),
      anger:peak(read('anger'),read('irritability'),read('frustration')),
      alarm:peak(read('fear'),read('unease')*.67),
      wonder:peak(read('surprise'),read('startle'),read('curiosity')*.42,read('exploration')*.26),
      pain:peak(read('nociception'),read('pain'),read('soreness')*.68),
      disgust:peak(read('disgust'),read('aversion')*.8),
      alert:peak(read('arousal'),read('cortical_salience')*.45),
      fatigue:peak(read('fatigue'),read('sleepiness')),
    };
  }

  function deform(geometry, values, blink, out) {
    const {smile,sorrow,anger,alarm,wonder,pain,disgust,alert,fatigue} = values;
    for (let i=0;i<468;i++) {
      const [x,y,z]=geometry.face[i], ax=Math.abs(x), sign=Math.sign(x);
      const brow=gaussian(y-4.75,0.85)*gaussian(ax-3.35,2.15);
      const inner=cap((5.2-ax)/3.5), cheek=gaussian(y+0.6,1.8)*gaussian(ax-4.2,1.9);
      const corner=gaussian(ax-2.3,1.02)*gaussian(y+4.3,.96);
      const jaw=cap((-y-4.25)/4.2), mouth=gaussian(x,2.5)*gaussian(y+4.5,1.55);
      const sneer=gaussian(ax-1.55,1.18)*gaussian(y+2.8,1.06);
      let dx=sign*(corner*(smile*.35-sorrow*.14)+brow*(-anger*.32-alarm*.16)*inner);
      let dy=brow*(wonder*1.25+alarm*.94+sorrow*(1.65*inner-.48)-anger*(.08+1.37*inner)-pain*.36) +
        cheek*(smile*.63+disgust*.40) + corner*(smile*.96-sorrow*.80-disgust*.2) + sneer*(disgust*.73+pain*.32);
      const open=cap(wonder*.88+alarm*.58+pain*.26+Math.max(0,alert-.6)*.60);
      dy-=jaw*(open*1.14);
      if (upperSkin.has(i)) dy+=mouth*(open*.24+disgust*.45);
      if (lowerSkin.has(i)) dy-=mouth*(open*.77+sorrow*.19);
      // Bring the rest pose's open mouth gently together. Vary the seam at
      // Cupid's bow and both corners; preserve natural opening when startled.
      const restSeal=(1-open)*gaussian(x,1.65);
      if (upperLip.includes(i)) dy-=(.21+.055*gaussian(ax-.64,.32))*restSeal;
      if (lowerLip.includes(i)) dy+=(.35-.055*gaussian(ax-.64,.32))*restSeal;
      const lid=lidWeight.get(i);
      if (lid !== undefined) dy+=lid*((wonder*.40+alarm*.34+alert*.055-anger*.20-smile*.15-pain*.26-fatigue*.25)*(1-blink)-blink*.46);
      out[i][0]=x+dx;
      out[i][1]=y+dy;
      out[i][2]=z+cheek*smile*.20 + brow*anger*.18 + mouth*(disgust*.12-open*.15);
    }
    geometry.mids.forEach(([a,b,t,x,y,z],j) => {
      const p=out[468+j];
      p[0]=mix(out[a][0],out[b][0],t)+x;
      p[1]=mix(out[a][1],out[b][1],t)+y;
      p[2]=mix(out[a][2],out[b][2],t)+z;
    });
  }

  function project(p, target, camera) {
    const [x,y,z]=p;
    const side=x*camera.cy+z*camera.sy, depth=z*camera.cy-x*camera.sy;
    const high=y*camera.cp-depth*camera.sp, front=depth*camera.cp+y*camera.sp;
    const s=camera.scale*53/(53-front);
    target[0]=camera.x+side*s;
    target[1]=camera.y-high*s;
    target[2]=front;
  }
  function contour(ctx, coords, indices, close=false) {
    ctx.beginPath();
    const p=coords[indices[0]];
    ctx.moveTo(p[0],p[1]);
    for (let i=1;i<indices.length;i++) {
      const q=coords[indices[i]];
      ctx.lineTo(q[0],q[1]);
    }
    if (close) ctx.closePath();
  }
  function pathBetween(ctx, points, lines) {
    ctx.beginPath();
    for (const [a,b] of lines) {
      const p=points[a], q=points[b];
      ctx.moveTo(p[0],p[1]); ctx.lineTo(q[0],q[1]);
    }
  }
  function iris(ctx,coords,eye,brightness,scale) {
    const loop=[...eye.upper,...eye.lower.slice(1,-1).reverse()];
    const a=coords[eye.upper[0]], b=coords[eye.upper[8]], upper=coords[eye.upper[4]], lower=coords[eye.lower[4]];
    const x=mix(a[0],b[0],.51), y=mix(a[1],b[1],.50), r=Math.abs(a[0]-b[0])*.205;
    if (!r) return;
    ctx.save();
    contour(ctx,coords,loop,true);
    ctx.fillStyle='#073040'; ctx.fill(); ctx.clip();
    const light=ctx.createRadialGradient(x,y,0,x,y,r*1.17);
    light.addColorStop(0,'#b6f8ff'); light.addColorStop(.24,'#26e4f4');
    light.addColorStop(.58,'#b7fbff'); light.addColorStop(.79,'#20c4e6'); light.addColorStop(1,'#063343');
    ctx.fillStyle=light;
    ctx.fillRect(x-r*1.25,y-r*1.25,2.5*r,2.5*r);
    ctx.strokeStyle='rgba(151,248,255,.72)'; ctx.lineWidth=cap(scale*.013,.32,.8);
    ctx.beginPath();
    for (let i=0;i<26;i++) {
      const a=i/26*TAU;
      ctx.moveTo(x+r*.47*Math.cos(a),y+r*.47*Math.sin(a));
      ctx.lineTo(x+r*.88*Math.cos(a+.06),y+r*.88*Math.sin(a+.06));
    }
    ctx.stroke();
    ctx.fillStyle='#1295b1'; ctx.beginPath(); ctx.arc(x,y,r*(.39-.1*brightness),0,TAU); ctx.fill();
    ctx.fillStyle='#c8fbff'; ctx.beginPath(); ctx.arc(x-r*.23,y-r*.24,r*.14,0,TAU); ctx.fill();
    ctx.restore();
    contour(ctx,coords,eye.upper); ctx.strokeStyle='rgba(137,242,255,.90)'; ctx.lineWidth=cap(scale*.055,.60,2); ctx.stroke();
    contour(ctx,coords,eye.lower); ctx.strokeStyle='rgba(60,196,219,.65)'; ctx.lineWidth=cap(scale*.028,.5,1.3); ctx.stroke();
    const aperture=cap(Math.abs(upper[1]-lower[1])/(r*1.18));
    const glow=ctx.createRadialGradient(x,y,0,x,y,r*3.6);
    glow.addColorStop(0,'rgba(74,244,255,'+aperture*.34+')'); glow.addColorStop(.35,'rgba(17,217,251,'+aperture*.24+')');
    glow.addColorStop(1,'rgba(0,158,255,0)'); ctx.fillStyle=glow; ctx.fillRect(x-r*3.6,y-r*3.6,r*7.2,r*7.2);
  }
  function drawSparks(ctx,coords,samples,s) {
    // Batch eight brightness levels. Each glint belongs to an edge of the
    // projected surface and follows its two endpoints when the face moves.
    const bins=Array.from({length:8},()=>new Path2D());
    const halos=new Path2D();
    for (const [a,b,t,intensity,size,ox,oy] of samples) {
      const p=coords[a], q=coords[b], bin=cap(Math.round(intensity*7),0,7);
      const x=mix(p[0],q[0],t)+ox*s,y=mix(p[1],q[1],t)+oy*s;
      const r=Math.max(.24,s*size*(.7+intensity*.46));
      bins[bin].moveTo(x+r,y); bins[bin].arc(x,y,r,0,TAU);
      if (intensity>.65 && size>.034) {halos.moveTo(x+r*2.6,y); halos.arc(x,y,r*2.6,0,TAU);}
    }
    ctx.fillStyle='rgba(0,180,247,.095)'; ctx.fill(halos);
    bins.forEach((path,i)=>{
      ctx.fillStyle='rgba('+Math.round(41+i*15)+','+Math.round(154+i*14)+',255,'+(.18+.10*i)+')';
      ctx.fill(path);
    });
  }
  function drawPortrait(ctx, geometry, pose, projected, extra, w, h, camera, values, blink) {
    const s=camera.scale;
    deform(geometry,values,blink,pose);
    pose.forEach((p,i)=>project(p,projected[i],camera));
    geometry.extra.points.forEach((p,i)=>project(p,extra[i],camera));
    ctx.fillStyle='#010409'; ctx.fillRect(0,0,w,h);
    const bg=ctx.createRadialGradient(w*.5,h*.43,0,w*.5,h*.43,Math.max(h*.75,w*.47));
    bg.addColorStop(0,'#06131f'); bg.addColorStop(.56,'#020912'); bg.addColorStop(1,'#010308');
    ctx.fillStyle=bg; ctx.fillRect(0,0,w,h);
    ctx.lineJoin='round'; ctx.lineCap='round';
    const extraBatches=Array.from({length:7},()=>[]);
    for (const line of geometry.extra.edges) {
      const [a,b,l]=line, p=extra[a], q=extra[b];
      const depth=(p[2]+q[2])/2, low=Math.max(p[1],q[1])/h;
      const fade=1-.74*cap((low-.76)/.23);
      const level=cap(Math.round(l*(.52+.56*cap((depth+6)/10))*fade*8),1,6);
      extraBatches[level].push(line);
    }
    ctx.lineWidth=cap(s*.028,.55,1.22);
    extraBatches.forEach((lines,i)=>{
      if (!lines.length) return;
      pathBetween(ctx,extra,lines); ctx.strokeStyle='rgba(57,168,202,'+(.025+i*.064)+')'; ctx.stroke();
    });
    drawSparks(ctx,extra,geometry.extras,s);
    // The face occludes the back of the head even as the view rotates.
    contour(ctx,projected,outline,true);
    const skin=ctx.createRadialGradient(camera.x-s,camera.y-s,s*.45,camera.x,camera.y,s*10.7);
    skin.addColorStop(0,'#06121d'); skin.addColorStop(.60,'#030c15'); skin.addColorStop(1,'#020810');
    ctx.fillStyle=skin; ctx.fill();
    geometry.groups.forEach((lines,l)=>{
      pathBetween(ctx,projected,lines);
      ctx.lineWidth=cap(s*(.014+l*.00125),.36,.92);
      ctx.strokeStyle='rgba('+Math.round(39+l*7)+','+Math.round(131+l*12)+','+Math.round(162+l*11)+','+(.055+.051*l)+')'; ctx.stroke();
    });
    // A sparse subset of landmarks is emphasized; there are no random neurons.
    ctx.fillStyle='rgba(133,243,255,.65)';
    ctx.beginPath();
    for (let i=0;i<projected.length;i++) {
      if ((i*2654435761>>>0)%13!==0) continue;
      const p=projected[i]; ctx.moveTo(p[0]+s*.031,p[1]); ctx.arc(p[0],p[1],s*.031,0,TAU);
    }
    ctx.fill();
    drawSparks(ctx,projected,geometry.sparks,s);
    contour(ctx,projected,jawline); ctx.lineWidth=cap(s*.035,.6,1.35); ctx.strokeStyle='rgba(59,201,222,.58)'; ctx.stroke();
    for (const brow of brows) {
      contour(ctx,projected,brow); ctx.strokeStyle='rgba(90,192,214,.29)'; ctx.lineWidth=cap(s*.038,.5,1.2); ctx.stroke();
    }
    geometry.noseContours.forEach((path,i)=>{
      contour(ctx,projected,path); ctx.strokeStyle=i%3===2?'rgba(93,205,218,.39)':'rgba(97,219,237,.56)';
      ctx.lineWidth=cap(s*.031,.5,1.2); ctx.stroke();
    });
    const mouthLoop=[...upperLip,...lowerLip.slice(1,-1).reverse()];
    contour(ctx,projected,mouthLoop,true); ctx.fillStyle='#04131b'; ctx.fill();
    contour(ctx,projected,upperLip); ctx.strokeStyle='rgba(83,205,228,.43)'; ctx.lineWidth=cap(s*.025,.5,1); ctx.stroke();
    contour(ctx,projected,upperLipRidge); ctx.strokeStyle='rgba(117,222,239,.54)'; ctx.lineWidth=cap(s*.044,.6,1.55); ctx.stroke();
    contour(ctx,projected,lowerLipRidge); ctx.strokeStyle='rgba(99,190,215,.49)'; ctx.lineWidth=cap(s*.040,.5,1.3); ctx.stroke();
    for (const eye of eyes) iris(ctx,projected,eye,values.alert,s);
    const fade=ctx.createLinearGradient(0,h*.82,0,h*.99);
    fade.addColorStop(0,'rgba(1,4,9,0)'); fade.addColorStop(1,'#010409');
    ctx.fillStyle=fade; ctx.fillRect(0,h*.82,w,h*.18);
  }

  async function mount(canvas) {
    const geometry=await loadGeometry();
    const ctx=canvas.getContext('2d',{alpha:false});
    if (!ctx) throw new Error('This browser could not draw the face.');
    const pose=geometry.face.map(p=>p.slice()), projected=geometry.face.map(()=>[0,0,0]);
    const extra=geometry.extra.points.map(()=>[0,0,0]);
    const motion=window.matchMedia('(prefers-reduced-motion: reduce)');
    let active=true, visible=true, destroyed=false, frame=0, lastDraw=-Infinity;
    let w=0,h=0,dpr=0,drag=null,yaw=0,pitch=0;
    let target=signals(), current={...target}, settle=false;
    function isVisible() { return active && visible && !destroyed && !document.hidden; }
    function schedule() { if (!frame && isVisible()) frame=requestAnimationFrame(render); }
    function cancel() { if (frame) cancelAnimationFrame(frame); frame=0; }
    function render(time) {
      frame=0;
      if (!isVisible()) return;
      if (!motion.matches && time-lastDraw<34) { schedule(); return; }
      const bounds=canvas.getBoundingClientRect(), density=Math.min(window.devicePixelRatio || 1,2);
      if (bounds.width<1 || bounds.height<1) return;
      if (w!==bounds.width || h!==bounds.height || dpr!==density) {
        w=bounds.width; h=bounds.height; dpr=density;
        canvas.width=Math.max(1,Math.round(w*dpr)); canvas.height=Math.max(1,Math.round(h*dpr));
        ctx.setTransform(canvas.width/w,0,0,canvas.height/h,0,0);
      }
      const elapsed=Number.isFinite(lastDraw)?Math.min((time-lastDraw)/1000,.25):.25;
      lastDraw=time;
      if (settle && !motion.matches) {
        const blend=1-Math.exp(-elapsed*6.5);
        settle=false;
        for (const key of Object.keys(current)) {
          current[key]=mix(current[key],target[key],blend);
          if (Math.abs(current[key]-target[key])>.002) settle=true;
        }
      }
      if (!settle || motion.matches) current={...target};
      const t=time/1000;
      // An occasional short blink is deliberately independent of the drives.
      const phase=(t+1.4)%5.8;
      const blink=motion.matches?0:Math.exp(-((phase-.16)**2)/.0045);
      const ay=yaw+(motion.matches || drag ?0:Math.sin(t*.26)*.017);
      const ax=pitch+(motion.matches || drag?0:Math.sin(t*.33)*.009);
      const scale=Math.min(w/23.0,h/30.6);
      const camera={scale,x:w*.5,y:h*.5,cy:Math.cos(ay),sy:Math.sin(ay),cp:Math.cos(ax),sp:Math.sin(ax)};
      drawPortrait(ctx,geometry,pose,projected,extra,w,h,camera,current,blink);
      if (!motion.matches) schedule();
    }
    const resize=new ResizeObserver(schedule); resize.observe(canvas);
    const intersection=new IntersectionObserver(entries=>{
      visible=!!entries[0]?.isIntersecting; if (visible) schedule(); else cancel();
    }); intersection.observe(canvas);
    function visibilityChanged(){ if (isVisible()) schedule(); else cancel(); }
    function motionChanged(){ cancel(); schedule(); }
    function pointerDown(e) {
      if (drag || e.button!==0) return;
      drag={id:e.pointerId,x:e.clientX,y:e.clientY,yaw,pitch};
      canvas.setPointerCapture(e.pointerId);
    }
    function pointerMove(e) {
      if (drag?.id!==e.pointerId) return;
      yaw=cap(drag.yaw+(e.clientX-drag.x)/Math.max(w,1)*1.7,-.53,.53);
      pitch=cap(drag.pitch+(e.clientY-drag.y)/Math.max(h,1)*.9,-.23,.23);
      schedule();
    }
    function pointerUp(e) { if (drag?.id===e.pointerId) drag=null; }
    function front(){ yaw=0; pitch=0; schedule(); }
    function keyDown(e) {
      if (!isVisible() || e.altKey || e.ctrlKey || e.metaKey) return;
      switch (e.key) {
        case 'ArrowLeft': yaw=cap(yaw-.08,-.53,.53); break;
        case 'ArrowRight': yaw=cap(yaw+.08,-.53,.53); break;
        case 'ArrowUp': pitch=cap(pitch-.055,-.23,.23); break;
        case 'ArrowDown': pitch=cap(pitch+.055,-.23,.23); break;
        case 'Home': front(); break;
        default: return;
      }
      e.preventDefault(); schedule();
    }
    const listeners=[['pointerdown',pointerDown],['pointermove',pointerMove],['pointerup',pointerUp],
      ['pointercancel',pointerUp],['lostpointercapture',pointerUp],['dblclick',front],['keydown',keyDown]];
    for (const [name,fn] of listeners) canvas.addEventListener(name,fn);
    document.addEventListener('visibilitychange',visibilityChanged);
    motion.addEventListener('change',motionChanged);
    schedule();
    return {
      update(emotions={},regulation={}) { target=signals(emotions,regulation); settle=true; schedule(); },
      setActive(value) { active=!!value; visibilityChanged(); },
      destroy() {
        destroyed=true; cancel(); resize.disconnect(); intersection.disconnect();
        document.removeEventListener('visibilitychange',visibilityChanged); motion.removeEventListener('change',motionChanged);
        for (const [name,fn] of listeners) canvas.removeEventListener(name,fn);
      },
    };
  }
  window.CardinalFace=Object.freeze({mount});
})();
