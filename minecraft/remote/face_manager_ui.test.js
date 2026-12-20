const assert = require('node:assert/strict');
const {existsSync, readFileSync} = require('node:fs');
const path = require('node:path');
const {setTimeout:delay} = require('node:timers/promises');
const {test} = require('node:test');
const puppeteer = require('puppeteer-core');

test('Face tab holds the measured expression and stops polling when hidden', {timeout:30000}, async t => {
  const executablePath = [process.env.CHROME_PATH,'C:/Program Files/Google/Chrome/Application/chrome.exe',
    'C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe','/usr/bin/chromium','/usr/bin/google-chrome',
    '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome'].find(file => file && existsSync(file));
  assert.ok(executablePath,'Set CHROME_PATH to an installed Chromium browser');
  const browser = await puppeteer.launch({executablePath,headless:true,pipe:true,
    args:['--disable-background-networking','--disable-extensions','--disable-sync']});
  t.after(() => browser.close());
  const page = await browser.newPage(), origin = 'http://127.0.0.1:18085';
  const html = readFileSync(path.join(__dirname,'../../cardinal_manager.html'),'utf8');
  const errors = [], outside = [];
  let reads = 0, scripts = 0, meshLoads = 0, realRenderer = false, releaseScript;
  const portrait = Buffer.from('iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVQIHWP4z8DwHwAFgAI/ScLbtAAAAABJRU5ErkJggg==','base64');
  let profile = {revision:0,bio:'I enjoy walking the halls.',portrait:null,activity:{step:42,applications:3}};
  const writes = [];
  let sample = {available:true,step:41,emotions:{joy:.742,anger:.024},regulation:{arousal:.65,nociception:0}};
  const scriptReady = new Promise(resolve => {releaseScript = resolve;});
  page.on('pageerror',e => errors.push(e.message));
  await page.evaluateOnNewDocument(() => {
    const clock = Date.now; window.timeShift = 0; Date.now = () => clock() + window.timeShift;
  });
  await page.setRequestInterception(true);
  page.on('request',async req => {
    const url = new URL(req.url());
    if(url.origin !== origin) {outside.push(url.href);return req.abort();}
    if(url.pathname === '/') return req.respond({status:200,contentType:'text/html',body:html});
    if(url.pathname.startsWith('/face/identity')) {
      assert.equal(req.headers()['x-cardinal-desktop'],'__DESKTOP_TOKEN__');
      if(url.pathname === '/face/identity/portrait.png')
        return req.respond({status:profile.portrait?200:204,contentType:'image/png',body:profile.portrait?portrait:undefined});
      if(req.method() === 'POST') {
        const submitted = JSON.parse(req.postData()); writes.push(submitted);
        if(submitted.revision !== profile.revision)
          return req.respond({status:409,contentType:'application/json',body:JSON.stringify({error:'Profile changed'})});
        profile = {...profile,revision:profile.revision+1,bio:submitted.bio};
        if(Object.hasOwn(submitted,'portrait')) profile.portrait = submitted.portrait ? {width:1,height:1,sha256:'abc'} : null;
      }
      return req.respond({status:200,contentType:'application/json',body:JSON.stringify(profile)});
    }
    if(url.pathname === '/face/renderer.js') {
      scripts++; await scriptReady;
      if(realRenderer) return req.respond({status:200,contentType:'application/javascript',
        body:readFileSync(path.join(__dirname,'../../cardinal_face.js'),'utf8')});
      return req.respond({status:200,contentType:'application/javascript',body:`window.CardinalFace={mount:async canvas=>{
        await Promise.resolve();window.faceCalls=0;
        return {update(e,r){window.faceCalls++;window.lastMotion=[e,r]},setActive(a){window.animating=a},destroy(){window.faceDestroyed=true}};
      }}`});
    }
    if(url.pathname === '/face/mesh.obj') {
      meshLoads++;
      return req.respond({status:200,contentType:'text/plain',body:readFileSync(path.join(__dirname,'../../cardinal_face_model.obj'),'utf8')});
    }
    if(url.pathname === '/face/state') {
      reads++; return req.respond({status:200,contentType:'application/json',body:JSON.stringify(sample)});
    }
    return req.respond({status:200,contentType:'application/json',body:'{}'});
  });
  await page.goto(origin+'/#discord');
  await page.waitForSelector('#discordView:not([hidden])');
  assert.equal(reads,0); assert.equal(scripts,0);
  await page.click('[data-tab=face]'); await page.waitForSelector('#faceView[data-signal=live]');
  assert.equal(await page.$eval('#faceStatus',el=>el.textContent),'Brain sample received');
  await page.click('[data-tab=server]'); releaseScript();
  await page.waitForFunction(()=>window.animating===false);
  const hiddenReads = reads; await delay(850); assert.equal(reads,hiddenReads);
  await page.click('[data-tab=face]'); await page.waitForFunction(()=>window.animating===true);
  assert.equal(scripts,1); assert.deepEqual(await page.evaluate(()=>window.lastMotion),[sample.emotions,sample.regulation]);
  assert.match(await page.$eval('#faceValues',el=>el.textContent),/joy0.742/);
  assert.match(await page.$eval('#faceStep',el=>el.textContent),/41/);
  await page.emulateMediaFeatures([{name:'prefers-reduced-motion',value:'reduce'}]);
  await page.setViewport({width:375,height:667});
  const size = await page.$eval('#faceCanvas',el=>({w:el.clientWidth,h:el.clientHeight,overflow:document.documentElement.scrollWidth>innerWidth}));
  assert.ok(size.w>250 && size.w<=375 && size.h>=240 && !size.overflow);
  await page.evaluate(()=>{window.timeShift=9000;});
  await page.waitForSelector('#faceView[data-signal=frozen]');
  assert.equal(await page.evaluate(()=>window.animating),false);
  sample = {...sample,emotions:{...sample.emotions,joy:.4},regulation:{...sample.regulation,arousal:.8}};
  await page.waitForSelector('#faceView[data-signal=live]');
  assert.equal(await page.$eval('#faceStatus',el=>el.textContent),'Live brain signal');
  assert.equal(await page.$eval('#faceStep',el=>el.textContent),'Brain step 41');
  assert.deepEqual(await page.evaluate(()=>window.lastMotion),[sample.emotions,sample.regulation]);
  sample = {available:false};
  await page.waitForSelector('#faceView[data-signal=offline]');
  assert.match(await page.$eval('#faceStatus',el=>el.textContent),/last expression held/);
  assert.equal(await page.$eval('#faceCanvas',el=>el.hidden),false);
  sample = {available:true,step:42,emotions:{joy:.125},regulation:{arousal:.25}};
  await page.waitForSelector('#faceView[data-signal=live]');
  assert.equal(await page.evaluate(()=>window.animating),true);
  assert.match(await page.$eval('#faceValues',el=>el.textContent),/joy0.125/);
  await page.evaluate(()=>{location.hash='discord';}); await page.waitForSelector('#faceView[hidden]');
  const afterHash = reads; await delay(850); assert.equal(reads,afterHash);
  sample = {available:false}; await page.goto(origin+'/#face');
  await page.reload(); await page.waitForSelector('#faceView[data-signal=offline]');
  assert.equal(await page.$eval('#faceCanvas',el=>el.hidden),true);
  assert.equal(await page.$eval('#faceSignals',el=>el.hidden),true);
  realRenderer = true;
  sample = {available:true,step:50,emotions:{joy:.9,happiness:.8,anger:0,fear:0,sadness:0},regulation:{arousal:.4,valence:.9}};
  await page.reload(); await page.waitForSelector('#faceCanvas:not([hidden])',{timeout:8000});
  assert.equal(meshLoads,1);
  const painted = () => {
    const image = document.createElement('canvas'); image.width = 256; image.height = 180;
    const ctx = image.getContext('2d');ctx.drawImage(document.getElementById('faceCanvas'),0,0,256,180);
    const pixels = ctx.getImageData(0,0,256,180).data;
    let bright = 0;
    for(let i=0;i<pixels.length;i+=4) if(pixels[i+3]>35 && Math.max(pixels[i],pixels[i+1],pixels[i+2])>75) bright++;
    return bright>100;
  };
  await page.waitForFunction(painted,{timeout:8000});
  const first = await page.$eval('#faceCanvas',el=>el.toDataURL());
  await page.focus('#faceCanvas'); await page.keyboard.press('ArrowRight');
  await page.waitForFunction(data=>document.getElementById('faceCanvas').toDataURL()!==data,{timeout:3000},first);
  await page.keyboard.press('Home');
  await page.waitForFunction(data=>document.getElementById('faceCanvas').toDataURL()===data,{timeout:3000},first);
  sample = {available:true,step:51,emotions:{joy:0,happiness:0,anger:.9,fear:.3,sadness:0},regulation:{arousal:.8,valence:-.7}};
  await page.waitForFunction(() => document.getElementById('faceStep').textContent.includes('51'));
  await page.waitForFunction(data=>document.getElementById('faceCanvas').toDataURL()!==data,{timeout:5000},first);
  await page.waitForFunction(()=>document.getElementById('selfBio').value==='I enjoy walking the halls.');
  assert.match(await page.$eval('#selfActivity',el=>el.textContent),/step 42/);
  await page.$eval('#selfBio',el=>{el.value='I make friends across worlds.';el.dispatchEvent(new Event('input'));});
  await page.$eval('#selfPortraitFile',(el,base64)=>{
    const file = new File([Uint8Array.from(atob(base64),c=>c.charCodeAt(0))],'portrait.png',{type:'image/png'});
    const transfer = new DataTransfer(); transfer.items.add(file); el.files=transfer.files;
    el.dispatchEvent(new Event('change'));
  },portrait.toString('base64'));
  await page.waitForSelector('#selfPortrait:not([hidden])');
  await page.click('[data-tab=server]'); await page.click('[data-tab=face]');
  assert.equal(await page.$eval('#selfBio',el=>el.value),'I make friends across worlds.');
  await page.click('#selfApply'); await page.waitForFunction(()=>document.getElementById('selfStatus').textContent==='Profile applied.');
  assert.deepEqual(writes[0],{revision:0,bio:'I make friends across worlds.',portrait:portrait.toString('base64')});
  await page.reload(); await page.waitForFunction(()=>document.getElementById('selfPortrait').naturalWidth===1);
  assert.equal(await page.$eval('#selfBio',el=>el.value),profile.bio);
  profile={...profile,portrait_impression:'Blue near the center, blue across the top.'};
  await page.waitForFunction(()=>document.getElementById('selfActivity').textContent.includes('Blue near the center'));
  profile={...profile,revision:2,bio:'Saved from another window.'};
  await page.$eval('#selfBio',el=>{el.value='Local unsaved edit';el.dispatchEvent(new Event('input'));});
  await page.click('#selfApply');
  await page.waitForFunction(()=>document.getElementById('selfApply').textContent==='Apply my edits');
  assert.equal(await page.$eval('#selfBio',el=>el.value),'Local unsaved edit');
  await page.click('#selfReload'); assert.equal(await page.$eval('#selfBio',el=>el.value),profile.bio);
  await page.click('#selfPortraitRemove'); await page.click('#selfApply');
  await page.waitForFunction(()=>document.getElementById('selfStatus').textContent==='Profile applied.');
  assert.deepEqual(writes.at(-1),{revision:2,bio:'Saved from another window.',portrait:null});
  assert.deepEqual(errors,[]); assert.deepEqual(outside,[]);
});
