const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const {test} = require('node:test');
const puppeteer = require('puppeteer-core');

test('live anatomy updates and saved Discord replies retain their own regional samples', {timeout:45000}, async t => {
  const executablePath = [process.env.CHROME_PATH,'C:/Program Files/Google/Chrome/Application/chrome.exe',
    'C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe','/usr/bin/chromium','/usr/bin/google-chrome',
    '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome'].find(p=>p && fs.existsSync(p));
  assert.ok(executablePath);
  const browser = await puppeteer.launch({executablePath,headless:true,pipe:true,
    args:['--disable-background-networking','--disable-extensions','--disable-sync']});
  t.after(()=>browser.close());
  const page=await browser.newPage(), root=path.join(__dirname,'../..'), origin='http://127.0.0.1:18085';
  const atlas=fs.readFileSync(path.join(root,'cardinal_reply_anatomy.json')), groups=JSON.parse(atlas).groups;
  const snapshot={running:true,settings:{mode:'fixed',guild_id:'31',channel_id:'41',allowed:{}},
    guilds:[],channels:{},presence:'online',setup:{},speech_traces:[]};
  function record(id,trace){
    return {source:'resident',trigger:'mention',guild_id:'31',channel_id:'41',message_id:id,
      sent_at:'2026-11-22T22:00:00Z',url:origin,trace};
  }
  function areas(step,swap=false){
    const result={step,window_ms:50};
    for(const [key,group] of Object.entries(groups)) {
      const sourceNames=group.names.slice(0,2);
      if(swap) sourceNames.reverse();
      result[key]={firing:11,units:100,mean_rate:.3,regions:sourceNames.map((name,i)=>({
        name,units:50,firing:i?5:6,mean_rate:i?.12:.82}))};
    }
    return result;
  }
  const drive=(step,x)=>({step,frame:'body',unit:'normalized drive',x,y:.12,z:-.32});
  const errors=[],reads=[];
  let step=20, down=false, liveReads=0, discordReads=0, captured=Date.now()/1000;
  let rejectGeometry=true;
  page.on('pageerror',e=>errors.push(e.message));
  await page.setRequestInterception(true);
  page.on('request', async req=>{
    const u=new URL(req.url());
    if(u.origin!==origin) return req.abort();
    if(u.pathname==='/') return req.respond({contentType:'text/html',body:fs.readFileSync(path.join(root,'cardinal_manager.html'))});
    if(u.pathname==='/brain/regions') {
      liveReads++;
      return req.respond({contentType:'application/json',status:down?503:200,
        body:JSON.stringify({available:true,step,sampled_at:captured,region_activity:areas(step,step===21),motor_output:drive(step,step===20?.21:-.43)})});
    }
    if(u.pathname==='/discord') discordReads++;
    if(u.pathname==='/brain/anatomy.js') return req.respond({contentType:'application/javascript',body:fs.readFileSync(path.join(root,'cardinal_reply_anatomy.js'))});
    if(u.pathname==='/brain/anatomy.json') {
      reads.push(u.pathname);
      if(rejectGeometry){rejectGeometry=false;return req.respond({status:503,body:'{}'});}
      return req.respond({contentType:'application/json',body:atlas});
    }
    if(u.pathname==='/discord/synapses') return req.respond({status:404,body:'{}'});
    return req.respond({contentType:'application/json',body:JSON.stringify(u.pathname==='/discord'?snapshot:{})});
  });
  await page.setViewport({width:1280,height:900});
  await page.goto(origin+'/#brain');
  snapshot.speech_traces=[record('101',{model:'Cardinal'}),record('102',{neuro_step:16,region_activity:areas(16,true),motor_output:drive(16,.69)}),
    record('103',{neuro_step:17,region_activity:areas(17)})];
  await page.waitForSelector('#anatomyRetry:not([hidden])');
  assert.match(await page.$eval('#anatomyStatus',e=>e.textContent),/coordinates are unavailable/);
  assert.equal(discordReads,0);
  assert.match(await page.$eval('#motorNumbers',e=>e.textContent),/\+0\.210/);
  const firstTip=await page.$eval('#motorTip',e=>e.getAttribute('cx'));
  assert.ok(await page.$eval('#liveRegions',e=>!e.hidden));
  await page.click('#anatomyRetry');
  await page.waitForSelector('#brainAnatomy:not([hidden]) .anatomy-card[data-tissue="fly"] select option');
  const fly='.anatomy-card[data-tissue="fly"]';
  const canvas=fly+' canvas',afterFrame=()=>page.evaluate(()=>new Promise(done=>requestAnimationFrame(()=>requestAnimationFrame(done))));
  await afterFrame();
  const image=()=>page.$eval(canvas,c=>c.toDataURL());
  assert.match(await page.$eval(fly+' output',e=>e.textContent),/Mean 0.82.+6 \/ 50/);
  for(const k of ['fly','human','h01']) {
    const painted=await page.$eval('.anatomy-card[data-tissue="'+k+'"] canvas',c=>{
      const pixels=c.getContext('2d').getImageData(0,0,c.width,c.height).data;
      let anatomy=0,hot=0;
      for(let i=0;i<pixels.length;i+=4) {if(Math.max(pixels[i],pixels[i+1],pixels[i+2])>65)anatomy++;if(pixels[i]>120 && pixels[i]>pixels[i+2]+20) hot++;}
      return {anatomy,hot};
    });
    assert.ok(painted.anatomy>100 && painted.hot>5, k+' '+JSON.stringify(painted));
  }
  const start=await image();
  await page.focus(canvas);await page.keyboard.press('ArrowRight');await afterFrame();assert.notEqual(await image(), start);
  await page.keyboard.press('Home');await afterFrame();assert.equal(await image(), start);
  await page.select(fly+' select','1');await afterFrame();
  assert.match(await page.$eval(fly+' output',e=>e.textContent),/Mean 0.12.+5 \/ 50/);
  assert.notEqual(await image(), start);
  await page.focus(canvas);await page.keyboard.press('ArrowRight');await afterFrame();
  const turned=await image();
  step=22;captured=Date.now()/1000;
  await page.waitForFunction(()=>document.querySelector('#liveRegionalStatus').textContent.includes('step 22'));
  assert.notEqual(await page.$eval('#motorTip',e=>e.getAttribute('cx')),firstTip);
  await afterFrame();assert.equal(await image(),turned);
  step=21;captured=Date.now()/1000-35;
  await page.waitForFunction(()=>document.querySelector('#liveRegionalStatus').textContent.includes('Last sample · Brain step 21'));
  assert.equal(await page.$eval(fly+' select',e=>e.selectedIndex),0);
  down=true;
  await page.waitForFunction(()=>document.querySelector('#liveRegionalStatus').textContent.includes('Feed unavailable'));
  await page.select('#brainSource','reply');
  await page.waitForSelector('#discordGraphSelector option[value="102"]');
  await page.select('#discordGraphSelector','102');await afterFrame();
  assert.match(await page.$eval('#motorNumbers',e=>e.textContent),/\+0\.690/);
  assert.ok(await page.$eval(canvas,(c,name)=>c.getAttribute('aria-label').includes(name),groups.fly.names[1]));
  await page.select('#discordGraphSelector','101');await page.waitForSelector('#brainAnatomy[hidden]');
  assert.ok(await page.$eval('#motorReadout',e=>e.hidden));
  await page.select('#discordGraphSelector','103');await afterFrame();
  assert.deepEqual(reads,['/brain/anatomy.json','/brain/anatomy.json']);
  down=false;step=24;captured=Date.now()/1000;
  await page.select('#brainSource','live');
  await page.waitForFunction(()=>document.querySelector('#liveRegionalStatus').textContent.includes('Live · Brain step 24'));
  await page.setViewport({width:390,height:800});
  const widths=await page.$$eval('.anatomy-card',els=>els.map(el=>el.getBoundingClientRect().width));
  assert.ok(widths.every(w=>w>250 && w<390));
  await page.click('[data-tab=server]');const inactiveReads=liveReads;
  await new Promise(resolve=>setTimeout(resolve,1350));assert.equal(liveReads,inactiveReads);
  assert.deepEqual(errors,[]);
});
