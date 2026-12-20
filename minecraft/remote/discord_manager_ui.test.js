const assert = require('node:assert/strict');
const { existsSync, readFileSync } = require('node:fs');
const path = require('node:path');
const { test } = require('node:test');
const puppeteer = require('puppeteer-core');

test('Discord manager selects, saves, starts and stops fixed and automatic routes offline', {timeout:45000}, async t => {
  const executablePath = [
    process.env.CHROME_PATH, 'C:/Program Files/Google/Chrome/Application/chrome.exe',
    'C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe', '/usr/bin/chromium',
    '/usr/bin/google-chrome', '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome'
  ].find(file => file && existsSync(file));
  assert.ok(executablePath, 'Set CHROME_PATH to an installed Chromium browser');
  const browser = await puppeteer.launch({executablePath, headless:true, pipe:true,
    args:['--disable-background-networking','--disable-extensions','--disable-sync']});
  t.after(() => browser.close());
  const page = await browser.newPage();
  const html = readFileSync(path.join(__dirname, '../../cardinal_manager.html'), 'utf8');
  const snapshot = {running:false, setup:{token:false}, rest_verified:false, presence:'offline', bot:null, guilds:[], channels:{},
    settings:{mode:'fixed', guild_id:'', channel_id:'', allowed:{}}};
  const a = '111111111111111111', b = '222222222222222222';
  const guilds = [{id:a, name:'Workshop'}, {id:b, name:'Gardens'}];
  const channels = {[a]:[{id:'101',name:'ideas'},{id:'102',name:'general'}], [b]:[{id:'201',name:'lobby'}]};
  const actions = [], errors = [], outside = [], testMessages = [];
  const origin = 'http://127.0.0.1:18085';
  let rejectNext = false;
  let commandResult = {};
  await page.evaluateOnNewDocument(() => {
    Object.defineProperty(navigator, 'clipboard', {value:{writeText:async text => {window.copiedDraft = text;}}});
  });
  page.on('pageerror', e => errors.push(e.message));
  await page.setRequestInterception(true);
  page.on('request', async req => {
    const url = new URL(req.url());
    if(url.protocol === 'blob:' && url.origin === origin) return req.continue();
    if(url.origin !== origin) {
      outside.push(url.href); return req.abort();
    }
    if(url.pathname === '/') return req.respond({status:200, contentType:'text/html', body:html});
    if(url.pathname === '/discord/synapses') {
      assert.equal(JSON.parse(req.postData()).message_id,'452');
      return req.respond({status:200,contentType:'image/png',body:Buffer.from(
        'iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+a0ZkAAAAASUVORK5CYII=','base64')});
    }
    if(url.pathname !== '/discord') return req.respond({status:200, contentType:'application/json', body:'{}'});
    const {action,guild_id,channel_id,request_id,settings,text,context,token,include_signal_graph} = JSON.parse(req.postData());
    actions.push(action);
    if(rejectNext) {
      rejectNext = false;
      return req.respond({status:400,contentType:'application/json',body:'{"error":"Connection unavailable"}'});
    }
    if(action === 'refresh') Object.assign(snapshot, {guilds, rest_verified:true, presence:'connecting', bot:{id:a,name:'Cardinal'}, setup:{token:true}});
    if(action === 'credential' && token === 'offline-test-bot-credential') snapshot.setup.token = true;
    if(action === 'register_command') snapshot.command = {...commandResult};
    if(action === 'draft') {
      const draft = text === 'Where should we meet?' && context === 'Suggest the old mill.' ? 'Meet me at the old mill.' : '';
      return req.respond({status:200,contentType:'application/json',body:JSON.stringify({...snapshot,draft})});
    }
    if(action === 'channels') snapshot.channels[guild_id] = channels[guild_id];
    if(action === 'send_test') {
      testMessages.push({request_id,guild_id,channel_id,text,...(include_signal_graph === undefined ? {} : {include_signal_graph})});
      const id = '333333333333333333';
      const url = testMessages.length === 1 ? 'https://example.invalid/' : 'https://discord.com/channels/' + guild_id + '/' + channel_id + '/' + id;
      return req.respond({status:200,contentType:'application/json',body:JSON.stringify({...snapshot,test_message:{id,url,guild_id,channel_id}})});
    }
    if(action === 'save') Object.assign(snapshot, {settings});
    if(action === 'start') Object.assign(snapshot, {running:true,active_guild_id:snapshot.settings.guild_id,
      active_channel_id:snapshot.settings.channel_id});
    if(action === 'stop') snapshot.running = false;
    return req.respond({status:200,contentType:'application/json',body:JSON.stringify(snapshot)});
  });
  const ready = selector => page.waitForFunction(s => !document.querySelector(s).disabled, {}, selector);
  const feedback = text => page.waitForFunction(value => document.getElementById('discordFeedback').textContent === value, {}, text);
  await page.goto(origin + '/#discord');
  await page.waitForSelector('#discordView:not([hidden])');
  await page.waitForFunction(() => document.querySelector('#discordIdentity').textContent === 'Bot token needed');
  assert.ok(await page.$eval('#discordSetup', el => el.open));
  assert.ok(await page.$eval('#discordRegisterCommand',el=>el.disabled));
  assert.ok(await page.$eval('#discordPersonalInstall',el=>el.hidden && !el.hasAttribute('href')));
  assert.ok(await page.$eval('#discordStart', el => el.disabled));
  assert.ok(await page.$eval('#discordGenerate', el => el.disabled));
  await page.type('#discordIncoming', 'Where should we meet?');
  await page.type('#discordDirection', 'Suggest the old mill.');
  await page.click('#discordGenerate');
  await page.waitForFunction(() => document.getElementById('discordReply').value === 'Meet me at the old mill.');
  await page.type('#discordReply', ' At noon.');
  await page.click('#discordCopy');
  await page.waitForFunction(() => window.copiedDraft === 'Meet me at the old mill. At noon.');
  assert.deepEqual(actions.filter(action => action !== 'status'), ['draft']);
  assert.ok(await page.$eval('#discordGraphBody',el => el.hidden));
  assert.equal(await page.$eval('#discordCredential', el => el.getAttribute('type')), 'password');
  assert.equal(await page.$eval('#discordCredential', el => el.autocomplete), 'off');
  await page.type('#discordCredential', 'offline-test-bot-credential');
  await page.click('#discordCredentialSave'); await feedback('Server list refreshed.');
  assert.equal(await page.$eval('#discordCredential', el => el.value), '');
  assert.ok(actions.indexOf('credential') < actions.indexOf('refresh'));
  assert.equal(await page.$eval('body', el => el.innerText.includes('offline-test-bot-credential')), false);
  assert.equal(await page.$eval('#discordBotId', el => el.textContent), a);
  assert.equal(await page.$eval('#discordVerified', el => el.textContent), 'Verified');
  assert.equal(await page.$eval('#discordPresence', el => el.textContent), 'Connecting…');
  assert.equal(await page.$eval('#discordRunning', el => el.textContent), 'Stopped');
  assert.equal(await page.$eval('#discordCommandRegistered',el=>el.textContent),'Not checked');
  await ready('#discordStart'); await page.click('#discordStart'); await feedback('Chat started.');
  assert.match(await page.$eval('#discordModeHelp',el=>el.textContent),/listens for DMs and \/cardinal commands/);
  assert.deepEqual(snapshot.settings.allowed,{});
  assert.deepEqual(testMessages,[]);
  await page.click('#discordStop'); await feedback('Chat stopped.');
  snapshot.presence = 'online'; await page.evaluate(() => discordStatus());
  assert.equal(await page.$eval('#discordPresence', el => el.textContent), 'Online');
  await page.select('#discordGuild', a);
  await ready('#discordChannel'); await page.select('#discordChannel', '102');
  commandResult = {registered:false,message:'Enable User Install and try again.'};
  await page.click('#discordRegisterCommand'); await feedback(commandResult.message);
  assert.equal(await page.$eval('#discordCommandRegistered',el=>el.textContent),'Unconfirmed');
  assert.ok(await page.$eval('#discordPersonalInstall',el=>el.hidden));
  commandResult = {registered:true,user_install:true,gateway_delivery:false,application_id:a,
    install_url:'https://example.invalid/ignore',message:'Clear the external interaction endpoint.'};
  const settingsBefore = JSON.stringify(snapshot.settings);
  await page.click('#discordRegisterCommand'); await feedback(commandResult.message);
  assert.equal(await page.$eval('#discordCommandGateway',el=>el.textContent),'External endpoint');
  assert.equal(await page.$eval('#discordCommandUser',el=>el.textContent),'Enabled');
  assert.equal(await page.$eval('#discordPersonalInstall',el=>el.href),'https://discord.com/oauth2/authorize?client_id='+a+'&scope=applications.commands&integration_type=1');
  assert.equal(await page.$eval('#discordInvite',el=>el.href),'https://discord.com/oauth2/authorize?scope=bot&permissions=101376&client_id='+a);
  assert.equal(await page.$eval('#discordChannel',el=>el.value),'102');
  assert.equal(await page.$eval('#discordReply',el=>el.value),'Meet me at the old mill. At noon.');
  assert.equal(JSON.stringify(snapshot.settings),settingsBefore);
  snapshot.command.gateway_delivery = true;
  snapshot.command.last_context = {status:'unavailable',readable:0,source:'selected'};
  await page.evaluate(() => discordStatus());
  assert.equal(await page.$eval('#discordCommandGateway',el=>el.textContent),'Discord Gateway');
  assert.match(await page.$eval('#discordCommandContext',el=>el.textContent),/0 channel messages.*unavailable.*selected post/);
  snapshot.command.last_context = {status:'available',readable:2,source:'history'};
  await page.evaluate(() => discordStatus());
  assert.match(await page.$eval('#discordCommandContext',el=>el.textContent),/2 channel messages.*readable/);
  assert.ok(await page.$eval('#discordTestSend', el => el.disabled));
  assert.deepEqual(testMessages, []);
  await page.select('#discordTestChannel', '101'); await page.type('#discordTestText', 'A single test.');
  await page.click('#discordTestSend');
  await page.waitForFunction(() => document.getElementById('discordTestFeedback').dataset.error === 'true');
  assert.ok(await page.$eval('#discordTestLink', el => el.hidden && !el.hasAttribute('href')));
  await page.click('#discordTestSend');
  await page.waitForSelector('#discordTestLink:not([hidden])');
  assert.equal(await page.$eval('#discordTestLink', el => el.href), 'https://discord.com/channels/' + a + '/101/333333333333333333');
  assert.equal(testMessages[0].request_id,testMessages[1].request_id);
  assert.match(testMessages[0].request_id,/^[\da-f-]{36}$/);
  assert.deepEqual(testMessages[0],{request_id:testMessages[0].request_id,guild_id:a,channel_id:'101',text:'A single test.'});
  assert.equal(snapshot.running,false);
  assert.ok(await page.$eval('#discordTestGraph', el => el.disabled));
  await page.$eval('#discordTestText',el=>{el.value='';el.dispatchEvent(new Event('input'));});
  await page.select('#discordTestGraph','yes'); await page.click('#discordTestSend');
  await page.waitForSelector('#discordTestLink:not([hidden])');
  assert.equal(testMessages[2].include_signal_graph,true);
  assert.ok(await page.$eval('#discordGraphBody',el => el.hidden));
  assert.equal(await page.$eval('#discordShareGraph',el => el.checked),false);
  await page.click('#discordShareGraph');
  await page.select('#discordOpener','102');
  await page.click('#discordStart'); await feedback('Chat started.');
  assert.deepEqual(snapshot.settings, {mode:'fixed',guild_id:a,channel_id:'102',opener_channel_id:'102',share_signal_graph:true,allowed:{}});
  assert.equal(await page.$eval('#discordDestination', el => el.textContent), 'Workshop / #general');
  snapshot.presence = 'reconnecting'; await page.evaluate(() => discordStatus());
  assert.equal(await page.$eval('#discordPresence', el => el.textContent), 'Reconnecting…');
  assert.equal(await page.$eval('#discordRunning', el => el.textContent), 'Running');
  const record = (id,trace) => ({source:'resident',message_id:id,guild_id:a,channel_id:'102',
    url:'https://discord.com/channels/'+a+'/102/'+id,sent_at:'2026-11-22T12:20:00Z',trace});
  const missing = record('451',{model:'Resident',nodes:[],edges:[]});
  const signal = record('452',{model:'Resident',neuro_step:830,fly_cells:139255,human_regions:1574,
    fired_synapses:{available:true,step:830,edges:[{source:14,target:212,weight:0.0062}]},
    region_activity:{step:830,window_ms:50,fly:{units:100,firing:9,mean_rate:.1,
      regions:[{name:'Ellipsoid body',units:30,firing:6,mean_rate:.354}]},human:{units:20,firing:3,mean_rate:.15,
      regions:[{name:'Left precuneus',units:1,firing:1,mean_rate:.88}]}},
    face_state:{step:830,emotions:{joy:.72},regulation:{arousal:.3}},
    reply_effect:{method:'readout_ablation_tv_v1',positions:[1,4],without_fly:.012,without_human:0},
    conditioning:'numeric',regulation:{joy:0.72,sadness:0},pathways:{social:{fly:0.62,human:0.48}},motor_used:true,body_connected:true,
    motor:{action:'walk',source:'observed',tick:45,movement:{x:-0.22,y:0,z:0.14,unit:'blocks/tick',from_tick:44,to_tick:45}},nodes:[{id:'fly',label:'Fly populations'},{id:'regulation',label:'Brain regulation'},
      {id:'motor',label:'Body movement'},{id:'decoder',label:'Resident decoder'},{id:'reply',label:'Discord reply'}],
    edges:[{from:'fly',to:'regulation',label:'sampled activity'},{from:'regulation',to:'decoder',label:'numerical input'},
      {from:'motor',to:'decoder',label:'movement context'},{from:'decoder',to:'reply',label:'generated text'}]});
  snapshot.speech_traces = [missing,signal,{...signal,message_id:'453',source:'draft',trace:{model:'PRIVATE DRAFT'}},
    {...signal,message_id:'454',guild_id:'@me',trace:{model:'PRIVATE DM'}}];
  snapshot.last_direct = {kind:'dm',start_ms:25,sent_ms:304,text:'PRIVATE DM'};
  snapshot.decision = 'Waiting'; await page.evaluate(() => discordStatus());
  assert.equal(await page.$('#discordView #discordGraphSelector'),null);
  await page.click('button[data-tab="brain"]');
  await page.select('#brainSource','reply');
  await page.waitForSelector('#discordGraphBody:not([hidden])');
  const graph = await page.$eval('#discordGraphText',el => el.textContent);
  assert.match(graph,/14 → 212 · weight 0.0062/); assert.match(graph,/joy 0.72/);
  assert.match(graph,/social pathway — fly 0.62 · human 0.48/); assert.match(graph,/walk/);
  assert.equal(await page.$eval('#discordGraphJump',el => el.href),signal.url);
  assert.equal(await page.$$eval('#discordRegions tbody tr',rows=>rows.length),2);
  assert.match(graph,/Ellipsoid body — mean 0.354 · 6 \/ 30 fired/);
  assert.match(graph,/Reply-time expression — joy 0.72/);
  assert.match(await page.$eval('#discordEffect',el=>el.textContent),/Muting the fly pathway readout moved 1.2%.+Muting the human readout moved 0%.+positions 1, 4/);
  await page.waitForSelector('#discordGraphScroll img');
  assert.deepEqual(await page.$$eval('#discordMotion output',xs=>xs.map(x=>x.textContent)),['-0.22','0','+0.14']);
  await page.click('#discordGraphCopy'); assert.equal(await page.evaluate(() => window.copiedDraft),graph);
  assert.match(await page.$eval('#discordDecision',el => el.textContent),/Last DM started in 25 ms, sent in 304 ms/);
  assert.equal(await page.$eval('#discordView',el=>el.textContent.includes('PRIVATE')),false);
  await page.select('#discordGraphSelector','451');
  assert.ok(await page.$eval('#discordRegions',el=>el.hidden));
  assert.match(await page.$eval('#discordEffect',el=>el.textContent),/not measured/);
  assert.match(await page.$eval('#discordGraphText',el=>el.textContent),/Movement — Unavailable/);
  assert.match(await page.$eval('#discordGraphScroll',el=>el.textContent),/No firing sample/);
  assert.ok(await page.$eval('#discordMotion',el=>el.hidden));
  assert.equal(testMessages.length,3);
  await page.click('button[data-tab="discord"]');
  await page.click('#discordStop'); await feedback('Chat stopped.');
  await page.select('#discordMode', 'server');
  assert.ok(await page.$eval('#discordStart', el => !el.disabled));
  await page.click('#discordAllowed input[value="101"]');
  assert.equal(await page.$eval('#discordOpener',el=>el.value),'');
  await page.select('#discordOpener','101');
  await page.click('#discordSave'); await feedback('Settings saved.');
  assert.deepEqual(snapshot.settings.allowed, {[a]:['101']});
  await page.select('#discordMode', 'roam'); await page.select('#discordGuild', b);
  await page.waitForSelector('#discordAllowed input[value="201"]:enabled');
  assert.ok(await page.$eval('#discordTestSend', el => el.disabled));
  assert.ok(await page.$eval('#discordTestLink', el => el.hidden));
  await page.click('#discordAllowed input[value="201"]');
  await page.evaluate(() => discordStatus());
  assert.equal(await page.$eval('#discordCount', el => el.textContent), '2 allowed channels across 2 servers.');
  await page.click('#discordStart'); await feedback('Chat started.');
  assert.deepEqual(snapshot.settings.allowed, {[a]:['101'],[b]:['201']});
  assert.equal(snapshot.settings.mode, 'roam');
  assert.equal(snapshot.settings.opener_channel_id,'101');
  await page.select('#discordOpener','rotate');
  await page.click('#discordSave');await feedback('Settings saved.');
  assert.equal(snapshot.settings.opener_channel_id,'rotate');
  assert.equal(snapshot.running,true);
  assert.match(await page.$eval('#discordOpenerHelp',e=>e.textContent),/two minutes/);
  await page.click('#discordStop'); await feedback('Chat stopped.');
  rejectNext = true; await page.click('#discordRefresh'); await feedback('Connection unavailable');
  assert.equal(await page.$eval('#discordFeedback', el => el.dataset.error), 'true');
  await page.click('button[data-tab="server"]'); await page.waitForSelector('#discordView[hidden]');
  assert.deepEqual(errors, []); assert.deepEqual(outside, []);
  assert.equal(actions.filter(action => action === 'start').length, 3);
});
