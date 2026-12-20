'use strict'

// Independent vanilla clients in the disposable loopback world created by remote_trial.py.
const assert = require('node:assert/strict')
const fs = require('node:fs')
const path = require('node:path')
const { createHash } = require('node:crypto')
const { setTimeout: wait } = require('node:timers/promises')
const { RemotePlayer, gameBridge, uuid } = require('./client')
const { NativeBot } = require('./native')

async function run (dir) {
  const fixture = JSON.parse(fs.readFileSync(path.join(dir, 'fixture.json')))
  const trace = { cases: [], ack: 0, camera: false, receipt: false }
  const address = '127.0.0.1:' + Number(fixture.gamePort)
  function actor (name, companion, command) {
    const id = createHash('md5').update('OfflinePlayer:' + name).digest()
    id[6] = (id[6] & 0x0f) | 0x30
    id[8] = (id[8] & 0x3f) | 0x80
    const profile = { name, id: uuid(id.toString('hex')) }
    const bot = new NativeBot(command, { account: name, uuid: profile.id, token: '0', address, companion })
    bot.on('error', e => { trace.error = e.message })
    return { bot, profile }
  }
  const [account, observer, guestName] = fixture.names
  const self = actor(account, fixture.social ? '' : observer, fixture.commands[0])
  const visitor = actor(observer, account, fixture.commands[1])
  const guest = fixture.social ? actor(guestName, account, fixture.commands[2]) : null
  const bridge = gameBridge(fixture.brainPort, fs.readFileSync(path.join(dir, 'bridge.key'), 'utf8').trim())
  let remote
  const observed = []
  const outgoing = []
  const heard = []
  async function until (check, label, ms = 100000) {
    const deadline = Date.now() + ms
    while (!await check()) {
      if (trace.error || Date.now() > deadline) throw Error(trace.error || label)
      await wait(250)
    }
  }
  try {
    remote = new RemotePlayer(self.bot, { account: self.profile, address, companion: fixture.social ? '' : observer,
      bridge: async (route, data) => {
        const answer = await bridge(route, data)
        if (route === 'frame') {
          if (data.retina && (data.eye_png || data.eye_jpeg)) trace.camera = true
          if (data.eye_png && !trace.native_eye) {
            const png = Buffer.from(data.eye_png.data, 'base64')
            assert.ok(png.subarray(0, 8).equals(Buffer.from([137,80,78,71,13,10,26,10])))
            trace.native_eye = { width: png.readUInt32BE(16), height: png.readUInt32BE(20), format: 'PNG' }
          }
          if (data.ack>0) trace.ack=data.ack
          for (const cmd of answer.commands || []) if (!outgoing.some(v=>v.seq===cmd.seq)) outgoing.push(cmd)
        }
        if (route === 'hear' && !answer.duplicate) heard.push([data.event_id, data.text, data.speaker, data.channel])
        return answer
      }, status: s => {if (s.phase === 'error') trace.error = s.message} })
    self.bot.on('spawn', () => remote.spawn().catch(e => remote.fail(e)))
    self.bot.on('message', (...args) => remote.message(...args))
    visitor.bot.on('message', msg => {
      if (msg.translate === 'commands.message.display.incoming') observed.push(msg.with[1])
    })
    const wire = []
    if (guest) {
      for (const client of [visitor, guest]) client.bot.on('message', msg => {
        if (msg.with[0] === self.profile.name) wire.push({ listener: client.profile.name, key: msg.translate, text: msg.with[1] })
      })
    }
    await until(() => remote.ready && visitor.bot.frame && self.bot.players[observer] && visitor.bot.players[account], 'two players did not spawn')
    const getState=async()=>await (await fetch('http://127.0.0.1:'+fixture.brainPort+'/state')).json()
    const frame=(await getState()).minecraft.frame
    assert.ok(remote.name)
    assert.equal(frame.body,remote.name)
    assert.equal(frame.account_name,account)
    assert.equal(frame.version,'26.3')
    trace.body=frame.body
    trace.account=frame.account_name
    if (guest) {
      assert.equal(frame.companion,'')
      trace.configuredCompanion = frame.companion
      await until(() => guest.bot.players[account] && self.bot.players[guestName] && fs.existsSync(path.join(dir, 'apart-ready')), 'third player never appeared')
      const seen = (client, key, words) => wire.filter(m => m.listener === client.profile.name && m.key === key).map(m => m.text).join(' ').includes(words)
      const publicKey = 'chat.type.text'
      const whisperKey = 'commands.message.display.incoming'
      const draftTiming=async cmd=>{
        const event=(await getState()).minecraft.events.find(e=>e.turn_id===cmd.turn)
        assert.ok(event?.draft_seconds?.length,'missing model generation receipt for an unsolicited line')
        return {draftSeconds:event.draft_seconds,providerTimings:event.provider_timings,draftChecks:event.topic_evidence?.draft_checks}
      }
      const strangerChat = 'Does anyone have spare coal?'
      visitor.bot.chat(strangerChat)
      if (fixture.playerPriority) {
        fs.writeFileSync(path.join(dir, 'meet'), '')
        await until(async () => {
          const game = (await getState()).minecraft
          if (game.initiative?.kind !== 'opener' || game.initiative.listener !== guestName || game.initiative.state !== 'considering') return false
          trace.opportunityAtMessage = { ...game.initiative, distance: game.frame.avatars.find(a => a.name === guestName)?.distance }
          return true
        }, 'no background opener to interrupt', 150000)
      }
      for (const kind of fixture.playerPriority ? [] : ['self_talk', 'opener']) {
        if (kind === 'opener') fs.writeFileSync(path.join(dir, 'meet'), '')
        await until(() => outgoing.some(c => c.speech_kind === kind && (!c.recipient || c.recipient === guest.profile.id)), 'no voluntary ' + kind, 170000)
        const cmd = outgoing.find(c => c.speech_kind === kind && (!c.recipient || c.recipient === guest.profile.id))
        const words = (kind === 'opener' ? '@' + guestName + ' ' : '') + cmd.text
        if (kind === 'opener') assert.ok(!cmd.text.toLowerCase().endsWith(', ' + frame.body.toLowerCase() + '.'), 'resident greeted the listener by its own name')
        await until(() => trace.ack >= cmd.seq && seen(visitor, publicKey, words) && seen(guest, publicKey, words), kind + ' missed a public listener', 25000)
        const note = { kind, channel: cmd.channel, speaker: self.profile.name, listener: kind === 'opener' ? guestName : null, words: cmd.text, deliveredTo: [visitor.profile.name,guest.profile.name] }
        if (fixture.openers) Object.assign(note,await draftTiming(cmd))
        trace.cases.push(note)
        console.log(JSON.stringify(note))
      }
      if (fixture.openers) {
        fs.writeFileSync(path.join(dir,'next-guest'),'')
        await until(()=>outgoing.some(c=>c.speech_kind==='opener' && c.recipient===visitor.profile.id),'no independent opener to the second listener',190000)
        const cmd=outgoing.find(c=>c.speech_kind==='opener' && c.recipient===visitor.profile.id)
        const line='@'+observer+' '+cmd.text
        await until(()=>trace.ack>=cmd.seq && seen(visitor,publicKey,line) && seen(guest,publicKey,line),'second public opener did not reach both clients',35000)
        trace.cases.push({kind:'second opener',channel:cmd.channel,listener:observer,words:cmd.text,deliveredTo:[observer,guestName],...await draftTiming(cmd)})
        const lines=trace.cases.map(c=>c.words)
        const starts=lines.map(line=>(line.toLowerCase().match(/[\w']+/g)||[]).slice(0,2).join(' '))
        assert.equal(new Set(starts).size,lines.length,'the resident kept using the same opening words')
        const aside=trace.cases.find(c=>c.kind==='self_talk').words
        assert.ok(!/\b(?:you|your|yours|yourself)\b/i.test(aside),'the lone resident addressed an absent listener')
        assert.doesNotMatch(aside,/^(?:this|that) water (?:is|looks|sounds)\b/i,'the resident claimed to see water in the dry sandstone room')
        for (const {listener,words} of trace.cases.filter(c=>c.listener)) {
          assert.doesNotMatch(words,new RegExp(`\\b(?:you\\s+(?:and|or)\\s+${listener}|${listener}\\s+(?:and|or)\\s+you)\\b`,'i'),'the resident mistook the addressee for a third person')
        }
        assert.ok(lines.every(line=>line && !/[,;:\-–—(]\s*$/.test(line)),'an opening ended mid-sentence')
        trace.receipt=true
        return
      }
      const requests = [
        [guest, 'public', frame.body + ', what is two plus three?'],
        [visitor, 'whisper', 'Which Minecraft username do you use on this server?'],
        [guest, 'whisper', 'What is my Minecraft username?']
      ]
      for (const [client, channel, question] of requests) {
        if (channel === 'public') client.bot.chat(question)
        else client.bot.whisper(account, question)
      }
      for (const [client, channel, question] of requests) {
        await until(() => heard.some(([,q]) => q === question), 'never received ' + question)
        const [id, , sender, receivedChannel] = heard.find(([,q]) => q === question)
        assert.equal(sender,client.profile.name)
        assert.equal(receivedChannel,channel)
        const belongs = c => c.turn === id || (c.notice && c.id === id)
        await until(() => outgoing.some(belongs), 'no model answer to ' + question, 150000)
        const cmd = outgoing.find(belongs)
        assert.ok(!cmd.notice, 'turn failed in the speech worker: ' + question)
        assert.equal(cmd.channel,channel)
        assert.equal(cmd.recipient,client.profile.id)
        const actual = (channel === 'public' ? '@' + sender + ' ' : '') + cmd.text
        const listeners = channel === 'public' ? [visitor, guest] : [client]
        await until(() => trace.ack >= cmd.seq && listeners.every(c => seen(c,channel === 'public' ? publicKey : whisperKey,actual)), 'missing delivered reply to ' + question, 35000)
        if (channel === 'whisper') assert.ok(!wire.some(m => (m.listener !== sender || m.key === publicKey) && m.text.includes(cmd.text)))
        const note = { question, from: sender, channel, answer: cmd.text, deliveredTo: listeners.map(c => c.profile.name) }
        trace.cases.push(note)
        console.log(JSON.stringify(note))
      }
      const replies = trace.cases.filter(c => c.question)
      assert.match(replies[0].answer,/\bfive\b|\b5\b/i)
      assert.ok(replies[1].answer.includes(account))
      assert.ok(replies[2].answer.includes(guestName))
      assert.ok(!heard.some(([,q,s]) => q === strangerChat || s === self.profile.name))
      trace.ignoredUnaddressed = true
      trace.noSelfEcho = true
      trace.receipt = true
      return
    }
    for (const question of ['What is your name?', 'Which Minecraft username do you use on this server?']) {
      visitor.bot.whisper(account,question)
      await until(()=>heard.some(([,q])=>q===question),'resident never received the whisper')
      const id=heard.find(([id,q])=>q===question)[0]
      await until(()=>outgoing.some(c=>(c.turn===id || c.id===id) && !c.notice),'model did not answer this question')
      const cmd=outgoing.find(c=>c.turn===id || c.id===id)
      await until(()=>trace.ack>=cmd.seq && observed.join(' ').includes(cmd.text),'visitor never received a confirmed model answer')
      trace.cases.push({question,answer:cmd.text})
      console.log(JSON.stringify(trace.cases.at(-1)))
    }
    assert.ok(trace.cases[0].answer.toLowerCase().includes(frame.body.toLowerCase()))
    assert.ok(trace.cases[1].answer.toLowerCase().includes(account.toLowerCase()))
    await until(()=>trace.camera,'no first-person image received',20000)
    assert.deepEqual(trace.native_eye, { width: 1920, height: 1080, format: 'PNG' })
    await until(async () => {
      const state = Buffer.from(await (await fetch('http://127.0.0.1:'+fixture.brainPort+'/brain/activity')).arrayBuffer())
      const meta = JSON.parse(state.subarray(4,4+state.readUInt32LE(0)))
      const eye = meta.open_imagination?.resident_eye
      if (eye?.width !== 1920 || eye.height !== 1080 || eye.input_pixel_sha256 !== eye.decoded_pixel_sha256 || !eye.session) return false
      trace.reconstructed_eye = { tick:eye.stamp, samples:eye.sample_count, cells:eye.measured_cells, pixelError:eye.max_channel_error }
      return trace.reconstructed_eye.pixelError === 0
    }, 'no matching native multiplayer neural eye recording', 45000)
    const separation=()=>Math.hypot(self.bot.frame.x-visitor.bot.frame.x,self.bot.frame.z-visitor.bot.frame.z)
    fs.writeFileSync(path.join(dir,'walk-setup'),'ready')
    await until(()=>separation()>=6.5,'walking test start positions not observed',12000)
    const before=separation()
    trace.walk={before:Math.round(before*10)/10}
    visitor.bot.whisper(account,'Come stand beside me, please.')
    await until(()=>heard.some(([,text])=>text==='Come stand beside me, please.') && separation()<=4,'walk did not reduce the distance between the two players',55000)
    trace.walk.after=Math.round(separation()*10)/10
    trace.receipt=true
  } catch (e) {
    trace.error=e.message
    const state=await fetch('http://127.0.0.1:'+fixture.brainPort+'/state',{signal:AbortSignal.timeout(3000)})
      .then(r=>r.json()).catch(()=>null)
    if (state?.minecraft) {
      const {initiative,pending,speech,events}=state.minecraft
      trace.diagnostic={initiative,pending,speech:speech?.kind,errors:events.filter(v=>v.kind==='speech error').map(v=>v.text)}
    }
    throw e
  } finally {
    if (remote) await remote.stop()
    self.bot.quit()
    visitor.bot.quit()
    if (guest) guest.bot.quit()
    fs.writeFileSync(path.join(dir,'result.json'), JSON.stringify({...trace,received:observed,heard:heard.map(v=>v[1])},null,2))
  }
}
run(process.argv[2]).catch(e=>{console.error(e.message);process.exitCode=1})
