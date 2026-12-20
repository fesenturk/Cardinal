'use strict'
const { test } = require('node:test')
const assert = require('node:assert/strict')
const { checkProfile, chooseVersion, chatParts, RemotePlayer, gameBridge } = require('./client')
const { NativeBot, NativeBody } = require('./native')
const { PlayerBody } = require('./body')
const { Vec3 } = require('vec3')
const { helpLinks, pageCount, indexTopics, advertisedSyntax } = require('./roleplay_help')
const { wireSpeech, sceneMessage } = require('./roleplay_chat')
const { isLotc, readCard } = require('./lotc_persona')
const { readBiome } = require('./custom_biomes')
const { supervise } = require('./client')

test('loopback probes use numeric hosts and reject every other route before DNS', () => {
  const { loopbackEndpoint } = require('./network_policy')
  for (const host of ['localhost', 'LOCALHOST.', '127.0.0.1']) {
    assert.deepEqual(loopbackEndpoint(host, 25565), { host: '127.0.0.1', port: 25565 })
  }
  assert.equal(loopbackEndpoint('0:0:0:0:0:0:0:1', 1).host, '::1')
  assert.equal(loopbackEndpoint('127.255.0.2', 65535).host, '127.255.0.2')
  for (const host of ['mc.lotc.co', 'localhost.example', 'localhost@elsewhere', '127.1', '127.000.0.1',
    '10.0.0.1', '0.0.0.0', '192.0.2.1', '::', '::ffff:192.0.2.1', '::1%12', null]) {
    assert.throws(() => loopbackEndpoint(host, 25565), /blocked/)
  }
  for (const port of [0, 65536, '25565', '8084@example.test', undefined]) {
    assert.throws(() => loopbackEndpoint('127.0.0.1', port), /blocked/)
  }
})

test('direct helpers refuse authentication, help, persona edits and native login on the local client', async () => {
  const { authenticate } = require('./client')
  const { collect } = require('./roleplay_help')
  const { installedClient } = require('./native')
  await assert.rejects(authenticate('Fixture', () => {}), /sign-in.*blocked/)
  await assert.rejects(installedClient('unused'), /blocked/)
  for (const target of ['lotc', 'fables']) {
    await assert.rejects(collect('Fixture', target), /blocked/)
    await assert.rejects(collect('Fixture', target, () => {}, 'character', {}), /blocked/)
  }
  assert.throws(() => new NativeBot([], { address: '127.0.0.1:25565', token: 'real' }), /blocked/)
  assert.throws(() => new NativeBot([], { address: 'example.test:25565', token: '0' }), /blocked/)
})

test('worker refuses external traffic before resolving, probing or signing in', { timeout: 20000 }, async () => {
  const { spawn } = require('node:child_process')
  // Exercise the real stdin dispatcher. Network calls are intercepted in the
  // child so a future regression cannot transmit a probe or an account token.
  const harness = `
    const net = require('node:net')
    const dns = require('node:dns')
    const deny = () => { process.stderr.write('NETWORK ATTEMPT'); throw Error('Unexpected network call') }
    net.connect = net.createConnection = net.Socket.prototype.connect = deny
    dns.lookup = dns.resolveSrv = global.fetch = deny
    require('minecraft-protocol').ping = async ({host, port}) => {
      process.stderr.write('probe ' + host + ':' + port)
      return { version: { protocol: 777 } }
    }
    process.argv[1] = require.resolve('./client')
    require('node:module').runMain()
  `
  const cases = [
    ...['authenticate', 'connect', 'read_help', 'check_character', 'probe'].map(action => [action, 'public.invalid']),
    ['connect', '127.0.0.1'], ['probe', 'LOCALHOST.']
  ]
  for (const [action, host] of cases) {
    const child = spawn(process.execPath, ['-e', harness], { cwd: __dirname, windowsHide: true })
    let output = '', calls = ''
    child.stdout.on('data', bytes => { output += bytes })
    child.stderr.on('data', bytes => { calls += bytes })
    const result = new Promise((resolve, reject) => {
      child.once('error', reject)
      child.once('close', resolve)
    })
    const permitted = action === 'probe' && host === 'LOCALHOST.'
    try {
      const settings = { action, host, port: 25565 }
      if (action !== 'probe') Object.assign(settings, { account: 'TestResident', address: 'public.invalid',
        profile: 'lotc', approved_roleplay_account: 'TestResident' })
      child.stdin.write(JSON.stringify(settings) + '\n')
      assert.equal(await result, permitted ? 0 : 1)
      assert.match(output, permitted ? /reachable/ : /blocked/)
      assert.equal(calls, permitted ? 'probe 127.0.0.1:25565' : '')
    } finally { child.kill() }
  }
})

test('a persona is read from the signed-in account’s own card', () => {
  assert.ok(isLotc('mc.lotc.co.:25565'))
  assert.equal(isLotc('mc.lotc.co.example'), false)
  const lines = ['~~~~~~ Persona#42 of FinchPilot ~~~~~~', 'Name: Alder', 'Gender: Male', 'Race: Highlander']
  assert.deepEqual(readCard(lines, 'finchpilot'), { number:'42', account:'FinchPilot', name:'Alder', gender:'Male', race:'Highlander' })
  assert.equal(readCard(lines,'OtherPilot'), null)
  assert.equal(readCard(['Name: Alder','Selected!'],'FinchPilot'), null)
})

test('Talon accepts one named destination; caller-supplied endpoints cannot create a tunnel', async () => {
  const talon = require('./talon_transport')
  const valid = { transport:'proton_talon', action:'connect', address:talon.address, host:'talonworld.xyz', port:25888 }
  assert.equal(talon.requested(valid), true)
  for (const override of [{host:'mc.lotc.co'}, {address:'127.0.0.1:25888'}, {port:25565},
    {transport:'direct'}, {action:'read_help'}, {roleplay_profile:'lotc'}]) {
    assert.equal(talon.requested({...valid,...override}), false)
  }
  assert.throws(() => talon.requireActive({gamePort:25888,proxyPort:8080,proxyToken:'0'.repeat(64)}))
  assert.throws(() => talon.validateReady({phase:'ready',game_port:1,proxy_port:1,proxy_token:'0'.repeat(64)}))
})

test('Talon status and sign-in sockets go only to the sidecar; its loss revokes the capability', async () => {
  const { execFile } = require('node:child_process')
  const { promisify } = require('node:util')
  const script = `
    const assert = require('node:assert/strict')
    const net = require('node:net')
    const http = require('node:http')
    const { once, EventEmitter } = require('node:events')
    const { PassThrough } = require('node:stream')
    async function test () {
      const game = net.createServer(s => s.end())
      const proxy = http.createServer()
      const token = 'd'.repeat(64)
      let challenged = false
      proxy.on('connect', (req,s) => {
        assert.equal(req.url, 'login.live.com:443')
        assert.equal(req.headers['proxy-authorization'], 'Basic '+Buffer.from('cardinal:'+token).toString('base64'))
        challenged = true
        s.end('HTTP/1.1 403 Forbidden\\r\\nContent-Length: 0\\r\\n\\r\\n')
      })
      game.listen(0, '127.0.0.1'); proxy.listen(0, '127.0.0.1')
      await Promise.all([once(game,'listening'),once(proxy,'listening')])
      const fs = require('node:fs')
      const originalExists = fs.existsSync
      fs.existsSync = p => String(p).endsWith('proton.conf') || String(p).endsWith('cardinal-talon-tunnel.exe') || originalExists(p)
      const sidecar = new EventEmitter()
      sidecar.exitCode = null; sidecar.stdin = new PassThrough(); sidecar.stdout = new PassThrough()
      sidecar.stdin.once('data', () => sidecar.stdout.write(JSON.stringify({phase:'ready',game_port:game.address().port,proxy_port:proxy.address().port,proxy_token:token})+'\\n'))
      sidecar.stdin.once('finish', () => { sidecar.exitCode=0; sidecar.emit('exit',0) })
      require('node:child_process').spawn = () => sidecar
      process.env.LOCALAPPDATA = process.cwd()
      const t = require('./talon_transport')
      const tunnel = await t.open({transport:'proton_talon',host:'talonworld.xyz',port:25888,address:t.address,action:'connect'},new AbortController().signal)
      const ping = t.pingSettings(tunnel)
      assert.equal(ping.host, 'talonworld.xyz')
      const observed = once(game, 'connection')
      ping.connect({setSocket:s => s.resume()}); await observed
      const fetch = t.authFetch(tunnel)
      await assert.rejects(fetch('https://example.invalid'), /outside/)
      assert.equal((await fetch('https://login.live.com/test')).status,403)
      assert.ok(challenged)
      tunnel.close(); await tunnel.ended
      await assert.rejects(fetch('https://login.live.com/test'), /blocked/)
      assert.throws(() => t.pingSettings(tunnel), /blocked/)
      game.close(); proxy.close()
    }
    test().catch(e => { console.error(e); process.exit(1) })
  `
  await promisify(execFile)(process.execPath, ['-e', script], { cwd:__dirname,timeout:12000 })
})

test('desktop lease is private, single-use and revoked by the worker stop signal', async () => {
  const { execFile } = require('node:child_process')
  const { promisify } = require('node:util')
  const script = `
    const assert = require('node:assert/strict')
    require('node:child_process').spawn = () => { throw Error('Unexpected second tunnel') }
    const t = require('./talon_transport')
    assert.equal(process.env.CARDINAL_DESKTOP_TALON,undefined)
    async function test() {
      const controller = new AbortController()
      const opts = {transport:'proton_talon',host:'talonworld.xyz',port:25888,address:t.address,action:'probe',game_port:42}
      const tunnel = await t.open(opts,controller.signal)
      assert.equal(tunnel.gamePort,10001)
      const ping = t.pingSettings(tunnel), fetch = t.authFetch(tunnel)
      controller.abort()
      await tunnel.ended
      assert.throws(() => ping.connect({}), /blocked/)
      await assert.rejects(fetch('https://login.live.com/test'), /blocked/)
      await assert.rejects(t.open(opts,new AbortController().signal), /descriptor/)
    }
    test().catch(e => {console.error(e);process.exitCode=1})
  `
  const descriptor = { phase:'ready',game_port:10001,proxy_port:10002,proxy_token:'a'.repeat(64) }
  await promisify(execFile)(process.execPath, ['-e',script], {
    cwd:__dirname,env:{...process.env,CARDINAL_DESKTOP_TALON:JSON.stringify(descriptor)},timeout:10000
  })
})

test('a nine-bit direct biome palette preserves all 64 values and the next section boundary', () => {
  const { SmartBuffer } = require('smart-buffer')
  const { DirectPaletteContainer } = require('prismarine-chunk/src/pc/common/PaletteContainer')
  const container = new DirectPaletteContainer({bitsPerValue:9,capacity:64,noSizePrefix:true})
  for (let i=0; i<64; i++) container.set(i, 380+i)
  const bytes = new SmartBuffer()
  container.write(bytes)
  bytes.writeUInt8(77)
  const input = SmartBuffer.fromBuffer(bytes.toBuffer())
  const section = readBiome(input,9,true)
  for (let i=0; i<64; i++) assert.equal(section.data.get(i),380+i)
  assert.equal(input.readUInt8(),77)
  assert.throws(() => readBiome(SmartBuffer.fromBuffer(Buffer.from([19])),9,true))
})

test('long sessions recover from transient drops and end on a server kick', async () => {
  let clock = 0, attempts = 0
  const delays=[]
  const signal = new AbortController().signal
  await assert.rejects(supervise(async () => {
    attempts++
    if(attempts===1) clock+=4*3600000
    if(attempts===3) throw Object.assign(Error('kicked'),{kicked:true})
    throw Object.assign(Error('socketClosed'),{wasReady:attempts===1})
  }, {signal,retry:true,now:()=>clock,sleep:async ms=>{clock+=ms;delays.push(ms)},status:()=>{}}),/kicked/)
  assert.deepEqual(delays,[5000,10000])
  assert.equal(attempts,3)
})

test('guest help follows only the published help menu and keeps page and syntax information', () => {
  const links = { extra: [
    { clickEvent: { action: 'run_command', value: '/help Roleplay' } },
    { click_event: { action: 'suggest_command', command: '/help Shop Plugin' } },
    { clickEvent: { action: 'run_command', value: '/modreq hello' } },
    { clickEvent: { action: 'run_command', value: '/help page\n/say hi' } }
  ] }
  assert.deepEqual(helpLinks(links), ['/help roleplay', '/help shop plugin'])
  assert.equal(pageCount(['Help [Page 1 of 4]']), 4)
  assert.deepEqual(indexTopics(['Available Help Topics', '[chat] [shop plugin]']), ['/help chat', '/help shop plugin'])
  const nodes = [{ children: [1] }, { flags: { command_node_type: 1, has_command: 1 }, extraNodeData: { name: 'channel' }, children: [2] },
    { flags: { command_node_type: 2, has_command: 1 }, extraNodeData: { name: 'channel name' }, children: [1] }]
  assert.deepEqual(advertisedSyntax({rootIndex: 0, nodes}), ['/channel', '/channel <channel name>'])
})

const self = 'b0697320-a345-412f-8dbc-4495554ac14d'
const other = 'f411638d-11c0-4324-8523-eef8d230b839'
const outsider = '5f140605-e953-4891-836a-380c528757ad'
const msg = (translate, sender, text) => ({ translate, with: [sender, text] })

test('a model which supplies its own quotes sends a single IC utterance and recognizes the server echo', async () => {
  const {p,broadcast}=player()
  p.roleplay='lotc'
  p.persona={name:'Cardinal'}
  await p.deliver({id:'quote',seq:7,channel:'public',text:'“Do you live on this side of the river?”'})
  assert.deepEqual(broadcast,['#rp "Do you live on this side of the river?"'])
  p.message('Cardinal: “Do you live on this side of the river?”','system')
  assert.equal(p.ack,7)
})

test('LoTC keeps RP, local OOC, addressed global OOC and DMs in their original audiences', async () => {
  const {p,broadcast,whispers}=player()
  p.roleplay='lotc'
  p.persona={name:'Cardinal'}
  p.message('[OOC] BirchPilot: Anyone buying bread?','system')
  p.message('[OOC] BirchPilot: ExampleResident, what time do we start?','system',outsider)
  p.message('[LOOC] BirchPilot: Cardinal, can we pause a minute?','system',outsider)
  p.message(msg('commands.message.display.incoming','BirchPilot','Meet me later?'),'system',outsider)
  p.message('[BirchPilot -> me] A second private question.','system')
  p.message('[BirchPilot -> me] Someone else posing as a player.','system',other)
  assert.deepEqual(p.heard.map(h=>h.channel),['ooc','looc','whisper','whisper'])
  const reply=async(index,text)=>{
    const turn=p.heard[index]
    await p.deliver({id:turn.event_id,turn:turn.event_id,seq:index+1,recipient:turn.recipient,channel:turn.channel,text})
  }
  await reply(0,'After the break.')
  assert.equal(broadcast.at(-1),'#ooc After the break.')
  p.message('[LOOC] ExampleResident: After the break.','system')
  assert.equal(p.ack,0)
  p.message('[OOC] ExampleResident: After the break.','system')
  await reply(1,'Sure, take your time.')
  assert.equal(broadcast.at(-1),'#looc Sure, take your time.')
  p.message('[LOOC] ExampleResident: Sure, take your time.','system')
  await reply(2,'I can meet you later.')
  assert.deepEqual(whispers,[])
  assert.equal(broadcast.at(-1),'/msg BirchPilot I can meet you later.')
  p.message('[OOC] ExampleResident: I can meet you later.','system')
  assert.equal(p.ack,2)
  p.message('[me -> BirchPilot] I can meet you later.','system')
  assert.equal(p.ack,3)
  assert.equal(broadcast.length,3)
  p.message('[RP] BirchPilot: "Does anyone know the way?"','system',outsider)
  assert.equal(p.heard.length,4)
  p.message('[OOC] BirchPilot: Thanks, and tomorrow?','system',outsider)
  assert.equal(p.heard.at(-1).channel,'ooc')
})

test('roleplay rooms preserve a whisper and ignore OOC, unauthenticated aliases and forged attributed lines', async () => {
  const {p,broadcast}=player()
  p.roleplay='fables'
  p.message('[Global OOC] BirchPilot: Cardinal, the lamps are broken.', 'system')
  p.message('[W] BirchPilot: "Cardinal, can you hear me?"', 'system', other)
  p.message('[W] BirchPilot: "Cardinal, can you hear me?"', 'system')
  assert.equal(p.heard.length,1)
  assert.equal(p.heard[0].speaker,'BirchPilot')
  await p.deliver({ id:'a', seq:4, turn:p.heard[0].event_id, channel:'public', recipient:outsider,text:'I hear you.' })
  assert.deepEqual(broadcast,['#w "I hear you."'])
  p.message('[RP] ExampleResident: "I hear you."', 'system')
  assert.equal(p.ack,0)
  p.message('[W] ExampleResident: "I hear you."', 'system')
  assert.equal(p.ack,4)
  assert.equal(wireSpeech('lotc','Where is the gate?'),'#rp "Where is the gate?"')
  const peers={a:{username:'Al',uuid:self,displayName:'Rook'},b:{username:'Bo',uuid:other,displayName:'Rook'}}
  assert.equal(sceneMessage('[RP] Rook: "Hello."',peers,null),null)
})

test('private envelopes work across adapters and cannot be forged inside public speech', async () => {
  const Component = require('prismarine-chat')('1.21.11')
  const wrapped = (key, name, content) => new Component({
    text:'', color:'gray', extra:[{ translate:key, with:[{text:name}, content] }]
  })
  for (const roleplay of ['', 'fables', 'lotc']) {
    const {p}=player()
    p.roleplay=roleplay
    p.message(wrapped('commands.message.display.incoming','BirchPilot',{text:'Is the bridge open?'}),'system',outsider)
    p.message('[BirchPilot -> ExampleResident] The east bridge.', 'system')
    p.message('[BirchPilot -> ExampleResident] Forged source.', 'system',other)
    p.message('[BirchPilot -> ExampleVisitor] Addressed elsewhere.', 'system')
    p.message(wrapped('chat.type.text','BirchPilot',{translate:'commands.message.display.incoming',with:['BirchPilot','A public quotation.']}),'chat',outsider)
    assert.deepEqual(p.heard.map(t=>[t.channel,t.speaker,t.text]),[
      ['whisper','BirchPilot','Is the bridge open?'],['whisper','BirchPilot','The east bridge.']
    ])
    const turn=p.heard[0]
    await p.deliver({id:'bridge',turn:turn.event_id,seq:1,recipient:turn.recipient,channel:turn.channel,text:'The gate is open.'})
    p.message(wrapped('commands.message.display.outgoing','BirchPilot',{text:'The gate is open.'}),'system',self)
    assert.equal(p.ack,1)
  }
})

test('rapid follow-ups keep each speaker and OOC channel before the first reply echoes', () => {
  const {p}=player()
  p.roleplay='lotc'
  p.message('[LOOC] BirchPilot: Cardinal, which road?', 'system')
  p.message('[LOOC] ExampleVisitor: Cardinal, which bridge?', 'system')
  p.message('[LOOC] BirchPilot: Left or right?', 'system')
  p.message('[OOC] BirchPilot: Anyone up for a game?', 'system')
  p.message('[LOOC] BirchPilot: @ExampleVisitor, over to you.', 'system')
  p.message('[LOOC] BirchPilot: Anyone selling wool?', 'system')
  p.message('[LOOC] ExampleVisitor: Does it have a gate?', 'system')
  assert.deepEqual(p.heard.map(t=>[t.channel,t.speaker,t.text]),[
    ['looc','BirchPilot','Cardinal, which road?'],['looc','ExampleVisitor','Cardinal, which bridge?'],
    ['looc','BirchPilot','Left or right?'],['looc','ExampleVisitor','Does it have a gate?']
  ])
})

test('native roleplay whispers use the private command transport and wait for a matching echo', async () => {
  const {p}=player()
  const sent=[]
  p.bot=Object.assign(Object.create(NativeBot.prototype),{players:p.bot.players,send:row=>sent.push(row)})
  p.roleplay='lotc'
  p.message('[BirchPilot -> me] Ready?', 'system')
  const turn=p.heard[0]
  await p.deliver({id:'native',turn:turn.event_id,seq:2,recipient:turn.recipient,channel:turn.channel,text:'Meet at the gate.'})
  assert.deepEqual(sent,[{type:'whisper',to:'BirchPilot',text:'Meet at the gate.',command:'/msg'}])
  p.message('[me -> ExampleVisitor] Meet at the gate.', 'system')
  assert.equal(p.ack,0)
  p.message('[me -> BirchPilot] Meet at the gate.', 'system')
  assert.equal(p.ack,2)
})

test('manager displays overheard and acknowledged game chat once, with private endpoints and no action bar', async () => {
  const {p}=player()
  const log=[]
  p.roleplay='lotc'
  p.persona={name:'Cardinal'}
  p.status=r=>{if(r.chat_line)log.push(r.chat_line)}
  p.message('[OOC] BirchPilot: Anyone selling apples?','system')
  assert.equal(p.heard.length,0)
  p.message('[BirchPilot -> me] Free later?','system',outsider)
  await p.deliver({id:'wrong-room',turn:p.heard[0].event_id,seq:1,recipient:outsider,channel:'public',text:'After sundown.'})
  assert.equal(p.inFlight,null)
  await p.deliver({id:'reply',turn:p.heard[0].event_id,seq:1,recipient:outsider,channel:'whisper',text:'After sundown.'})
  assert.equal(log.length,2)
  p.message('[me -> BirchPilot] After sundown.','system')
  p.message('Cardinal: “The road is open.”','system')
  p.message('Town bulletin','system')
  p.message('Stamina','game_info')
  assert.deepEqual(log.map(x=>[x.channel,x.author,x.to,x.body]),[
    ['ooc','BirchPilot','','Anyone selling apples?'],['whisper','BirchPilot','Cardinal','Free later?'],
    ['whisper','Cardinal','BirchPilot','After sundown.'],['public','Cardinal','','“The road is open.”'],
    ['server','','','Town bulletin']])
})

test('mixed in-character drafts echo their emote before the quoted words on the wire', async () => {
  const {p,broadcast}=player()
  p.roleplay='lotc';p.persona={name:'Cardinal'}
  await p.deliver({id:'mixed',seq:1,channel:'public',text:'*nods*\n“Which road leads north?”'})
  assert.deepEqual(broadcast,['#rp *nods'])
  p.message('Cardinal nods.', 'system')
  assert.deepEqual(broadcast,['#rp *nods','#rp "Which road leads north?"'])
  assert.equal(p.ack,0)
  p.message('Cardinal: “Which road leads north?”','system')
  assert.equal(p.ack,1)
})

function player (chatMode = 'social') {
  const whispers = []
  const broadcast = []
  const reports = []
  const bot = { players: { ExampleVisitor: { username: 'ExampleVisitor', uuid: other }, BirchPilot: { username: 'BirchPilot', uuid: outsider } },
    whisper: (...args) => whispers.push(args), chat: text => broadcast.push(text), supportFeature: () => false }
  const p = new RemotePlayer(bot, { account: { name: 'ExampleResident', id: self }, companion: 'ExampleVisitor', chatMode,
    address: 'localhost', bridge: (route, data) => reports.push({ route, data }), status: () => {} })
  p.ready = true
  p.name = 'Cardinal'
  return { p, whispers, broadcast, reports }
}

test('one optional Jev group decision preserves the original listener, words and channel', async () => {
  const {p} = player()
  p.jevAttention = true
  p.bot.frame = {audible_ids:[other, outsider]}
  const packets = []
  p.post = async (route, data) => { packets.push({route,data}); return {choice:'reply'} }
  p.message(msg('chat.type.text','BirchPilot','Anyone up for exploring?'),null,outsider)
  await new Promise(resolve => setImmediate(resolve))
  assert.deepEqual(packets, [{route:'attention',data:{session:p.session,text:'Anyone up for exploring?',channel:'public',nearby:2}}])
  assert.deepEqual(p.heard.map(t => [t.recipient,t.text,t.channel]), [[outsider,'Anyone up for exploring?','public']])
  p.message(msg('commands.message.display.incoming','ExampleVisitor','a private message'),null,other)
  p.message(msg('chat.type.text','BirchPilot','Cardinal, are you free?'),null,outsider)
  p.message(msg('chat.type.text','BirchPilot','@ExampleVisitor are you free?'),null,outsider)
  assert.equal(packets.length,1)
  assert.deepEqual(p.heard.slice(1).map(t=>t.channel),['whisper','public'])
})

test('a late Jev result cannot interrupt a new direct turn or reach a departed group', async () => {
  for (const supersede of ['new turn','left','quit','listen','yield','unavailable']) {
    const {p} = player()
    p.jevAttention = true
    p.bot.frame = {audible_ids:[other,outsider]}
    let finish
    p.post = () => new Promise(resolve => { finish=resolve })
    p.message(msg('chat.type.text','BirchPilot','Anyone up for exploring?'),null,outsider)
    if (supersede==='new turn') p.message(msg('commands.message.display.incoming','ExampleVisitor','Hi there'),null,other)
    if (supersede==='left') p.bot.frame.audible_ids = [other]
    if (supersede==='quit') p.closed=true
    finish({choice: ['listen','yield','unavailable'].includes(supersede) ? supersede : 'reply'})
    await new Promise(resolve => setImmediate(resolve))
    assert.ok(p.heard.every(t=>t.channel==='whisper'))
  }
})

test('incoming messages reach the controller in order while the frame is busy; racing output delivers once', async () => {
  const {p,whispers} = player()
  p.claimed=true
  p.speechReady=true
  p.working=true
  const incoming=[]
  let acknowledgeFirst, returnWords
  p.post=async (route, data) => {
    if (route==='speech-ready') return new Promise(resolve=>{returnWords=resolve})
    assert.equal(route,'hear')
    incoming.push(data)
    if(incoming.length===1) await new Promise(resolve=>{acknowledgeFirst=resolve})
    return {queued:true}
  }
  for(const line of ['Hi there','How have you been?']) p.message(msg('commands.message.display.incoming','BirchPilot',line),null,outsider)
  await new Promise(resolve=>setImmediate(resolve))
  assert.deepEqual(incoming.map(t=>t.text),['Hi there'])
  acknowledgeFirst()
  await p.hearing
  assert.deepEqual(incoming.map(t=>t.text),['Hi there','How have you been?'])
  assert.equal(new Set(incoming.map(t=>t.event_id)).size,2)
  const cmd={seq:1,id:'speech',turn:incoming[0].event_id,channel:'whisper',recipient:outsider,text:'Good to see you.'}
  returnWords({command:cmd})
  await p.offerSpeech(cmd)
  await new Promise(resolve=>setImmediate(resolve))
  p.message(msg('commands.message.display.outgoing','BirchPilot',cmd.text),null,self)
  await p.offerSpeech(cmd)
  assert.deepEqual(whispers,[['BirchPilot',cmd.text]])
  assert.equal(p.ack,1)
})

test('a group greeting interrupts self-talk and local OOC keeps its own context and reply channel', async () => {
  const {p,broadcast,reports}=player()
  p.roleplay='lotc'
  p.bot.entity={position:new Vec3(0,64,0)}
  p.bot.players.ExampleVisitor.entity={position:new Vec3(3,64,2)}
  const speaker=p.bot.players.BirchPilot
  delete p.bot.players.BirchPilot
  p.bot.entities={8:{type:'player',username:speaker.username,uuid:speaker.uuid,position:new Vec3(0,64,4),yaw:0}}
  p.message('[LOOC] [VIP] Visitor: Which entrance are we using?','system')
  assert.equal(p.heard.length,0)
  await p.deliver({id:'aside',seq:1,speech_kind:'self_talk',channel:'public',text:'My sleeves feel heavy.'})
  assert.equal(reports.at(-1).data.reason,'conversation in progress')
  p.message('[watch] BirchPilot: “Heill there.”','system',outsider)
  p.message('[LOOC] [VIP] BirchPilot: What do you think?','system')
  assert.deepEqual(p.heard.map(t=>[t.speaker,t.channel,t.text]),[
    ['BirchPilot','public','Heill there.'],['BirchPilot','looc','What do you think?']])
  assert.equal(p.heard[0].nearby_chat,undefined)
  assert.deepEqual(p.heard[1].nearby_chat,['Visitor: Which entrance are we using?'])
  const turn=p.heard[1]
  p.heard=[]
  p.quietUntil=0
  assert.equal(p.conversationActive(),true)
  await p.deliver({id:'reply',turn:turn.event_id,seq:2,channel:'looc',recipient:outsider,text:'The east entrance.'})
  assert.deepEqual(broadcast,['#looc The east entrance.'])
  p.message('[LOOC] ExampleResident: The east entrance.','system')
  assert.equal(p.replyAudiences.get(turn.event_id).pendingUntil,0)
})

test('native public chat and group gaze agree on the speaker before submitting a turn', () => {
  const {p}=player('replies')
  p.roleplay='lotc'
  p.bot.frame={audible_ids:[outsider,other],avatars:[{id:outsider,distance:4,facing_resident:true}]}
  p.message(msg('chat.type.text','BirchPilot','Good afternoon.'),null,other)
  p.message(msg('chat.type.text','ExampleVisitor','Look at the gate.'),null,other)
  p.message(msg('chat.type.text','BirchPilot','Are we early?'),null,outsider)
  assert.deepEqual(p.heard.map(t=>[t.text,t.recipient,t.channel]),[['Are we early?',outsider,'public']])
  assert.deepEqual(p.heard[0].nearby_chat,['ExampleVisitor: Look at the gate.'])
})

test('live LoTC echo confirms the same resident before and after a persona rename', async () => {
  const { p, broadcast } = player()
  p.roleplay = 'lotc'
  for (const [index, alias] of ['Alder', p.name].entries()) {
    p.persona = { name: alias }
    await p.deliver({id:'line'+index, seq:index+1, channel:'public', text:"I'll take this road"})
    assert.equal(broadcast.at(-1), '#rp "I\'ll take this road"')
    p.message(alias + ': “I’ll take a different road.”', 'system')
    p.message(alias + ': “I’ll take this road.”', 'system', other)
    p.message('[OOC] ' + alias + ': “I’ll take this road.”', 'system')
    assert.equal(p.ack, index)
    p.message(alias + ': “I’ll take this road.”', 'system')
    assert.equal(p.ack, index+1)
    assert.equal(p.name, 'Cardinal')
  }
  await p.deliver({id:'gesture',seq:3,channel:'public',text:'*raises a hand*'})
  assert.equal(broadcast.at(-1),'#rp *raises a hand')
  p.message(p.name+' raises a hand.', 'system')
  assert.equal(p.ack,3)
})

test('a nearby two-person roleplay exchange continues through character names and the server echo', async () => {
  const { p, broadcast } = player()
  p.roleplay = 'lotc'
  p.persona = {name:'Alder'}
  p.bot.entity = {position:new Vec3(0,64,0)}
  const speaker = p.bot.players.BirchPilot
  speaker.entity = {position:new Vec3(15,64,0)}
  function dialogue (words, cardInBody=false) {
    const click_event = {action:'run_command',command:'/card BirchPilot'}
    return {toString:()=> 'Tess: “'+words+'”', json:{extra:[
      {text:'Tess', ...(!cardInBody && {click_event})}, {text:': “'+words+'”', ...(cardInBody && {click_event})}]}}
  }
  p.message(dialogue('Do you live here?',true),'system')
  p.message(dialogue('Do you live here?'),'system')
  assert.deepEqual(p.heard.map(h=>h.text),['Do you live here?'])
  await p.deliver({id:'r',seq:4,recipient:outsider,channel:'public',text:'I just arrived.'})
  assert.equal(broadcast.at(-1),'#rp "I just arrived."')
  p.message('Alder: “I just arrived.”','system')
  speaker.entity.position=new Vec3(8,64,0)
  p.message(dialogue('Where from?'),'system')
  assert.deepEqual(p.heard.map(h=>h.text),['Do you live here?','Where from?'])
  assert.equal(p.ack,4)
})

test('optic mapping preserves different protocol state IDs, stair facing, and arbitrary packed palettes', () => {
  const source = require('prismarine-registry')('1.21.11'), target = require('prismarine-registry')('1.21.4')
  const {state,column} = require('./chunk_eye').palettes(source, '1.21.4')
  const id = source.blocksByName.dark_oak_stairs.minStateId + 8
  const result = require('prismarine-block')(target).fromStateId(state(id),0)
  assert.equal(result.name,'dark_oak_stairs')
  assert.deepEqual(result.getProperties(),require('prismarine-block')(source).fromStateId(id,0).getProperties())
  const Packed = require('prismarine-chunk/src/pc/common/BitArrayNoSpan')
  const values = [id,source.blocksByName.stone.defaultState,0,id]
  const direct = JSON.stringify({type:'direct',data:Packed.fromArray(values,16).toJson()})
  const section = JSON.stringify({data:direct})
  const mapped = JSON.parse(JSON.parse(column(JSON.stringify({sections:[section],biomes:[]}))).sections[0])
  const data = require('prismarine-chunk/src/pc/common/PaletteContainer').fromJson(mapped.data)
  assert.deepEqual(values.map((_,i)=>data.get(i)),values.map(state))
  const Chunk = require('prismarine-chunk')
  const original = new (Chunk('1.21.11'))({minY:-64,worldHeight:384})
  for (const y of [-35, 286]) original.setBlockStateId(new Vec3(2,y,3),id)
  for (const [base,y] of [[-64,-35],[64,286]]) {
    const mappedColumn = Chunk('1.21.4').fromJson(column(original.toJson(),base))
    assert.equal(mappedColumn.getBlockStateId(new Vec3(2,y-base,3)),state(id))
    assert.equal(original.getBlockStateId(new Vec3(2,y,3)),id)
  }
})

test('the licensed Java name and previously verified UUID must both match', () => {
  assert.deepEqual(checkProfile({ name: 'ExampleResident', id: self.replaceAll('-', '') }, 'exampleresident', self), { name: 'ExampleResident', id: self })
  assert.throws(() => checkProfile({ name: 'ExampleVisitor', id: other }, 'ExampleResident', null))
  assert.throws(() => checkProfile({ name: 'ExampleResident', id: outsider }, 'ExampleResident', self))
  assert.throws(() => checkProfile({ name: 'ExampleResident', id: '123' }, 'ExampleResident', null))
})
test('match exact advertised protocols including the installed Java client', () => {
  assert.equal(chooseVersion(777), '26.3')
  assert.equal(chooseVersion(774), '1.21.11')
  assert.throws(() => chooseVersion(9999999))
})
test('companion can use either name publicly or send a private whisper', () => {
  const { p } = player('companion')
  for (const text of ['Hey, Cardinal?', 'ExampleResident, hello!']) p.message(msg('chat.type.text','ExampleVisitor',text), null, other)
  p.message(msg('commands.message.display.incoming','ExampleVisitor','hello'), null, other)
  for (const [name, id, text] of [['ExampleVisitor',other,'cardinally'],['Outsider',outsider,'Cardinal?'],['ExampleVisitor',outsider,'Cardinal?'],['ExampleResident',self,'Cardinal']])
    p.message(msg('chat.type.text',name,text), null, id)
  assert.deepEqual(p.heard.map(h=>h.text), ['Hey, Cardinal?', 'ExampleResident, hello!', 'hello'])
  assert.ok(p.heard.every(h=>h.recipient===other))
  assert.ok(p.heard.every(h=>h.channel==='whisper'))
})
test('only the server echo of each outgoing private part advances delivery', () => {
  const { p, whispers } = player()
  p.inFlight={seq:12, parts:['one','two'], index:0, channel:'whisper', to:'ExampleVisitor'}
  p.message(msg('commands.message.display.outgoing','ExampleVisitor','one'),null, outsider)
  p.message(msg('commands.message.display.outgoing','Somebody','one'),null, self)
  p.message(msg('commands.message.display.outgoing','ExampleVisitor','different'),null, self)
  assert.equal(p.inFlight.index,0)
  p.message(msg('commands.message.display.outgoing','ExampleVisitor','one'),null, self)
  assert.deepEqual(whispers,[['ExampleVisitor','two']]); assert.equal(p.ack,0)
  p.message(msg('commands.message.display.outgoing','ExampleVisitor','two'),null, self)
  assert.equal(p.ack,12); assert.equal(p.inFlight,null); assert.equal(p.heard.length,0)
})
test('public and whispered turns keep each player and audience even without the companion', async () => {
  const { p, whispers, broadcast } = player()
  delete p.bot.players.ExampleVisitor
  p.message(msg('chat.type.text','BirchPilot','Does anyone have coal?'),null,outsider)
  p.message(msg('chat.type.text','BirchPilot','@ExampleResident, hello'),null,other)
  p.message(msg('chat.type.text','BirchPilot','@Cardinal, hello'),null,outsider)
  p.message(msg('commands.message.display.incoming','BirchPilot','A secret'),null,outsider)
  assert.deepEqual(p.heard.map(h=>[h.speaker,h.channel]),[['BirchPilot','public'],['BirchPilot','whisper']])
  await p.deliver({id:'one',seq:1,text:'Hello there.',recipient:outsider,channel:'public'})
  assert.deepEqual(broadcast,['@BirchPilot Hello there.'])
  p.message(msg('chat.type.text','ExampleResident',broadcast[0]),null,other)
  assert.equal(p.ack,0)
  p.message(msg('chat.type.text','ExampleResident',broadcast[0]),null,self)
  assert.equal(p.ack,1)
  p.message(msg('chat.type.text','BirchPilot','What about tomorrow?'),null,outsider)
  p.message(msg('chat.type.text','BirchPilot','@ExampleVisitor goodbye'),null,outsider)
  p.message(msg('chat.type.text','BirchPilot','Trading coal!'),null,outsider)
  assert.deepEqual(p.heard.map(h=>h.text),['@Cardinal, hello','A secret','What about tomorrow?'])
  await p.deliver({id:'two',seq:2,text:'Quietly.',recipient:outsider,channel:'whisper'})
  assert.deepEqual(whispers,[['BirchPilot','Quietly.']])
  p.message(msg('chat.type.text','ExampleResident','Quietly.'),null,self)
  assert.equal(p.ack,1)
  p.message(msg('commands.message.display.outgoing','BirchPilot','Quietly.'),null,self)
  assert.equal(p.ack,2)
})
test('self-talk is unaddressed speech and never turns a quoted command into a server command', async () => {
  const { p, broadcast } = player()
  await p.deliver({id:'solo',seq:3,text:'/spawn would be useful.',speech_kind:'self_talk',channel:'public'})
  assert.deepEqual(broadcast,['… /spawn would be useful.'])
  p.message(msg('chat.type.text','ExampleResident',broadcast[0]),null,self)
  assert.equal(p.ack,3)
  assert.equal(p.heard.length,0)
  assert.equal(p.conversations.size,0)
})
test('a replacement resident recognizes its own name and account with no designated companion', () => {
  const { p } = player()
  p.account={name:'AmberComet',id:self}
  p.name='Míra Vale'
  p.companion=''
  delete p.bot.players.ExampleVisitor
  for (const text of ['ExampleResident?','Cardinal?','Míra Valley?','Míra Vale, hi!','@AmberComet, hello'])
    p.message(msg('chat.type.text','BirchPilot',text),null,outsider)
  assert.deepEqual(p.heard.map(t=>t.text),['Míra Vale, hi!','@AmberComet, hello'])
})
test('walking and gaze follow the person selected by the resident', () => {
  const target={username:'MintOwl',entity:{position:new Vec3(6,2,1),eyeHeight:1.62}}
  const looks=[]
  const body=Object.create(PlayerBody.prototype)
  body.distance=0
  body.bot={entity:{position:new Vec3(0,2,1)},players:{MintOwl:target},
    pathfinder:{setGoal(goal){this.goal=goal}},lookAt:async point=>{looks.push(point)}}
  body.move({action:'approach',target:'MintOwl',walk_request:9,space:2})
  assert.equal(body.nav.goal,'MintOwl')
  assert.equal(body.nav.range,6)
  body.move({action:'listen',target:'MintOwl'})
  assert.deepEqual(looks,[target.entity.position.offset(0,1.62,0)])
})

test('idle eyes turn out of a bookshelf corner once; glass, deliberate looks and sealed spaces stay still', t => {
  const WorldSync=require('prismarine-world/src/worldsync')
  const registry=require('minecraft-data')('1.21.11'), Block=require('prismarine-block')('1.21.11')
  const world=new WorldSync(), looks=[], explicit=[], goals=[]
  const entity={position:new Vec3(.5,5,.5),yaw:0,pitch:0,eyeHeight:1.62}
  let near='bookshelf', enclosed=false, now=10000
  t.mock.method(Date,'now',()=>now)
  world.getBlock=point=>{
    const p=point.floored()
    const wall=p.z<0 || p.x<0 || (enclosed && (p.x>0 || p.z>0))
    const b=Block.fromStateId(registry.blocksByName[wall?near:'air'].defaultState,0)
    b.position=p
    return b
  }
  const body=Object.create(PlayerBody.prototype)
  body.bot={entity,world,blockAt:world.getBlock,players:{},
    pathfinder:{setGoal(goal){if(goal)goals.push(goal)}},
    look:async(yaw,pitch)=>{looks.push(yaw); Object.assign(entity,{yaw,pitch})},
    lookAt:async p=>explicit.push(p)}
  body.move({action:'observe'})
  assert.equal(looks.length,1)
  const dir=new Vec3(-Math.sin(entity.yaw),0,-Math.cos(entity.yaw))
  assert.equal(world.raycast(entity.position.offset(0,1.62,0),dir,5),null)
  for(let i=0;i<10;i++){now+=1100;body.move({action:'observe'})}
  assert.equal(looks.length,1)
  entity.yaw=0
  now+=1100
  body.move({action:'observe',look_point:[0,6,-1]})
  assert.deepEqual(explicit,[new Vec3(0,6,-1)])
  assert.equal(looks.length,1)
  enclosed=true
  body.move({action:'observe'})
  assert.equal(looks.length,1)
  enclosed=false; near='glass'; now+=1100
  body.move({action:'observe'})
  assert.equal(looks.length,1)
  assert.deepEqual(goals,[])
})

test('wandering retries a different reachable exit after bouncing in place and keeps steering during a glance', t => {
  const body=Object.create(PlayerBody.prototype), pos=new Vec3(.5,5,.5), looks=[]
  let now=10000
  t.mock.method(Date,'now',()=>now)
  const pathfinder={setGoal(goal){this.goal=goal},*getPathFromTo(movement,start,goal){
    const first=new Vec3(Math.sign(goal.x),5,Math.sign(goal.z))
    yield {result:{status:'success',path:[first,new Vec3(goal.x,5,goal.z)]}}
  }}
  body.bot={entity:{position:pos,yaw:0,pitch:0},players:{},pathfinder,lookAt:async point=>looks.push(point)}
  body.move({action:'explore'})
  assert.deepEqual([pathfinder.goal.x,pathfinder.goal.z],[0,-4])
  body.glance([4,6,0])
  pos.y+=1
  now+=2250
  body.move({action:'explore',target:'Someone',look_point:[5,6,0]})
  assert.deepEqual([pathfinder.goal.x,pathfinder.goal.z],[-4,0])
  assert.deepEqual(looks,[])
  body.move({action:'observe'})
  assert.deepEqual(looks,[new Vec3(4.5,6.5,.5)])
})
test('an enclosed wanderer waits without turning, then takes a short route when a door opens', () => {
  const body=Object.create(PlayerBody.prototype), pos=new Vec3(0,5,0), assigned=[]
  let open=false, probes=0
  const pathfinder={setGoal(goal){this.goal=goal;assigned.push(goal)},*getPathFromTo(movement,start,goal){
    probes++
    const path=open && goal.x===1 && goal.z===0 ? [new Vec3(1,5,0)] : []
    yield {result:{status:path.length?'success':'noPath',path}}
  }}
  body.bot={entity:{position:pos,yaw:0},pathfinder}
  body.wander('explore',null,'explore',0)
  const attempts=probes
  body.wander('explore',null,'explore',500)
  assert.equal(probes,attempts)
  assert.deepEqual(assigned,[])
  open=true
  body.wander('explore',null,'explore',1001)
  assert.deepEqual(assigned.map(g=>[g.x,g.z]),[[1,0]])
})

test('the installed pathfinder and Java physics walk out through an opened doorway', () => {
  const {EventEmitter}=require('node:events')
  const {Physics,PlayerState}=require('prismarine-physics')
  const version='1.21.11', registry=require('prismarine-registry')(version), Block=require('prismarine-block')(version)
  const bot=new EventEmitter(), controlState={forward:false,back:false,left:false,right:false,sprint:false,sneak:false,jump:false}
  let open=false
  const world={getBlock(point) {
    const at=point.floored()
    const corridor=open && at.z===0 && at.x>0 && at.x<=5
    const wall=(at.x!==0 || at.z!==0) && !corridor && at.y<9
    const block=Block.fromStateId(registry.blocksByName[at.y<5 || wall?'stone':'air'].defaultState,0)
    block.position=at
    return block
  }}
  Object.assign(bot,{version,registry,blockAt:world.getBlock,physics:Physics(registry,world),entities:{},players:{},controlState,
    game:{minY:-64},inventory:{items:()=>[],slots:[]},jumpTicks:0,jumpQueued:false,fireworkRocketDuration:0,
    entity:{position:new Vec3(.5,5,.5),velocity:new Vec3(0,0,0),yaw:0,pitch:0,onGround:true,effects:{},attributes:{}}})
  bot.clearControlStates=()=>{for(const key of Object.keys(controlState))controlState[key]=false}
  bot.setControlState=(key,value)=>{controlState[key]=value}
  bot.look=async(yaw,pitch)=>{Object.assign(bot.entity,{yaw,pitch})}
  require('mineflayer-pathfinder').pathfinder(bot)
  const body=new PlayerBody(bot)
  body.wander('explore',null,'explore',0)
  assert.equal(bot.pathfinder.goal,null)
  assert.equal(bot.entity.yaw,0)
  open=true
  body.wander('explore',null,'explore',1050)
  assert.ok(bot.pathfinder.goal?.x>0)
  let collisions=0
  for(let tick=0;tick<45;tick++){
    bot.emit('physicsTick')
    bot.physics.simulatePlayer(new PlayerState(bot,controlState),world).apply(bot)
    if(bot.entity.isCollidedHorizontally)collisions++
  }
  assert.ok(bot.entity.position.x>=3.2)
  assert.ok(Math.abs(bot.entity.position.z-.5)<.25)
  assert.equal(collisions,0)
})

test('a missing listener or disabled initiative has an undelivered receipt', async () => {
  const { p, reports, whispers, broadcast } = player('replies')
  delete p.bot.players.BirchPilot
  await p.deliver({id:'lost',seq:1,text:'Private.',recipient:outsider,channel:'whisper'})
  await p.deliver({id:'idea',seq:2,text:'Rain.',speech_kind:'self_talk',channel:'public'})
  assert.deepEqual(reports.map(r=>[r.route,r.data.id]),[['undelivered','lost'],['undelivered','idea']])
  assert.equal(p.ack,0)
  assert.deepEqual([whispers,broadcast],[[],[]])
})
test('an unaddressed private message never defaults to a saved companion in public mode', async () => {
  const {p, reports, whispers, broadcast}=player('social')
  await p.deliver({id:'unaddressed',seq:1,text:'Private',channel:'whisper'})
  assert.equal(reports[0].route,'undelivered')
  assert.deepEqual([whispers,broadcast],[[],[]])
})
test('a transient controller failure retries the same turn, while a conflict returns immediately', async t => {
  const responses=[()=>{throw Error('connection reset')},()=>Response.json({queued:true}),()=>Response.json({error:'busy'},{status:409})]
  const fetch = t.mock.method(global,'fetch',async()=>responses.shift()())
  const send=gameBridge(8084,'fixture')
  assert.deepEqual(await send('hear',{event_id:'unique'}),{queued:true})
  assert.equal(fetch.mock.calls[0].arguments[1].body,fetch.mock.calls[1].arguments[1].body)
  await assert.rejects(send('hear',{event_id:'next'}),/busy/)
  assert.equal(fetch.mock.calls.length,3)
})
test('multiline and long Unicode replies remain content inside one whisper command', () => {
  const parts=chatParts('hello\n/test '+'🙂'.repeat(110),42)
  assert.ok(parts.every(s=>s.length<=42 && s.isWellFormed() && !s.includes('\n')))
  assert.equal(parts.join('').replaceAll(' ',''), 'hello/test'+'🙂'.repeat(110))
})
test('each fresh vanilla exposure reaches the brain once', () => {
  const bot={frame:{exposure:Date.now(),retina:{rgb:'123'},eye_jpeg:{data:'x'}}}
  const body=new NativeBody(bot)
  assert.equal(body.frame(12,'a','w',0).retina.tick,12)
  assert.equal(body.frame(13,'a','w',0).eye_jpeg,undefined)
  bot.camera={exposure:Date.now()+1,retina:{rgb:'456'},eye_png:{data:'lossless'}}
  bot.frame={}
  assert.equal(body.frame(14,'a','w',0).eye_png.data,'lossless')
  assert.equal(body.frame(15,'a','w',0).eye_png,undefined)
})
