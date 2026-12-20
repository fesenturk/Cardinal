const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const test = require('node:test');
const puppeteer = require('./minecraft/remote/node_modules/puppeteer-core');

// This isolated page intercepts all browser requests and never contacts Manager.
test('local portrait morphs brows, eyelids and mouth and suspends animation', async () => {
  const program = process.env.CHROME_PATH || [
    'C:/Program Files/Google/Chrome/Application/chrome.exe',
    'C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe',
    '/usr/bin/chromium','/usr/bin/google-chrome',
  ].find(name => fs.existsSync(name));
  assert.ok(program,'A local Chromium executable (or CHROME_PATH) is required');
  const browser=await puppeteer.launch({executablePath:program,headless:true,args:['--disable-background-networking']});
  try {
    const page=await browser.newPage();
    await page.setViewport({width:740,height:740,deviceScaleFactor:1});
    await page.emulateMediaFeatures([{name:'prefers-reduced-motion',value:'reduce'}]);
    await page.setRequestInterception(true);
    const html='<!doctype html><style>*{margin:0}canvas{width:740px;height:740px;display:block}</style>'+
      '<canvas tabindex="0"></canvas><script src="/face/renderer.js"></script>';
    const routes=new Map([
      ['/',{contentType:'text/html',body:html}],
      ['/face/renderer.js',{contentType:'text/javascript',body:fs.readFileSync(path.join(__dirname,'cardinal_face.js'))}],
      ['/face/mesh.obj',{contentType:'text/plain',body:fs.readFileSync(path.join(__dirname,'cardinal_face_model.obj'))}],
    ]);
    page.on('request',request=>{
      const url=new URL(request.url());
      const record=url.origin==='http://portrait.test' && routes.get(url.pathname);
      if (record) request.respond(record); else request.abort();
    });
    await page.goto('http://portrait.test/',{waitUntil:'load'});
    const result=await page.evaluate(async () => {
      const canvas=document.querySelector('canvas');
      const effect=window.effect=await CardinalFace.mount(canvas);
      const tick=()=>new Promise(resolve=>requestAnimationFrame(()=>requestAnimationFrame(resolve)));
      const ctx=canvas.getContext('2d');
      const capture=()=>ctx.getImageData(0,0,canvas.width,canvas.height).data;
      function difference(a,b,x,y,w,h) {
        let n=0;
        for (let dy=0;dy<h;dy++) for(let dx=0;dx<w;dx++) {
          const i=((y+dy)*canvas.width+x+dx)*4;
          if (Math.abs(a[i+1]-b[i+1])>8) n++;
        }
        return n;
      }
      await tick(); const neutral=capture();
      effect.update({joy:1},{}); await tick(); const smile=capture();
      effect.update({sadness:1},{}); await tick(); const sorrow=capture();
      effect.update({surprise:1},{}); await tick(); const startle=capture();
      effect.update({},{arousal:1}); await tick(); const activated=capture();
      effect.update({surprise:1},{}); await tick();
      effect.setActive(false); effect.update({anger:1},{}); await tick(); const paused=capture();
      effect.setActive(true); await tick(); const angry=capture();
      canvas.focus(); canvas.dispatchEvent(new KeyboardEvent('keydown',{key:'ArrowRight'}));
      await tick(); const rotated=capture();
      canvas.dispatchEvent(new KeyboardEvent('keydown',{key:'Home'})); await tick(); const centered=capture();
      effect.update({},{}); await tick();
      const eyesCropped=difference(neutral,startle,238,279,264,42);
      return {smile:difference(neutral,smile,289,449,162,67),
        arousal:difference(neutral,activated,289,449,162,67),
        frown:difference(sorrow,smile,289,449,162,67),
        brows:difference(angry,startle,211,205,318,72),
        eyelids:eyesCropped, paused:difference(startle,paused,0,0,740,740),
        rotation:difference(angry,rotated,0,0,740,740),home:difference(angry,centered,0,0,740,740)};
    });
    for(const key of ['smile','arousal','frown','brows','eyelids','rotation']) assert.ok(result[key]>100,key+' '+result[key]);
    assert.equal(result.paused,0); assert.equal(result.home,0);
    console.log('Changed pixels (green channel delta >8)',result);
    if(process.env.CARDINAL_FACE_PREVIEW) {
      await page.screenshot({path:process.env.CARDINAL_FACE_PREVIEW});
    }
    await page.evaluate(()=>window.effect.destroy());
  } finally { await browser.close(); }
});
