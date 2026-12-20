'use strict'

const fs = require('node:fs')
const path = require('node:path')
const os = require('node:os')
const { randomUUID, createHash } = require('node:crypto')
const { createInterface } = require('node:readline')
const { setTimeout: wait } = require('node:timers/promises')
const { Authflow, Titles } = require('prismarine-auth')
const protocol = require('minecraft-protocol')
const mcData = require('minecraft-data')
const mineflayer = require('mineflayer')
const { PlayerBody, peer, norm } = require('./body')
const { NativeBot, NativeBody, installedClient } = require('./native')
const { wireSpeech, roleplayParts, sceneMessage, sameUtterance, isOoc, privateMessage, localObservation } = require('./roleplay_chat')
const { isLotc, activePersona } = require('./lotc_persona')
const { loopbackEndpoint, requireIsolatedNetwork } = require('./network_policy')
const talon = require('./talon_transport')
const roleplayServers = require('./roleplay_servers.json')
const nativeVersion = require('../release.json').game

const root = path.resolve(__dirname, '../..')
const playerName = /^[a-zA-Z0-9_]{1,16}$/
const write = fields => process.stdout.write('CARDINAL ' + JSON.stringify(fields) + '\n')

// Styling may wrap a translated message. Never interpret children of authored content as a separate envelope.
function chatEnvelope (message) {
  for (let i = 0; i < 8 && !message?.translate && !message?.text && message?.extra?.length === 1; i++) {
    message = message.extra[0]
  }
  return message
}

function uuid (value) {
  const hex = norm(value)
  if (!/^[0-9a-f]{32}$/.test(hex)) throw Error('Invalid Minecraft profile UUID.')
  return [hex.slice(0, 8), hex.slice(8, 12), hex.slice(12, 16), hex.slice(16, 20), hex.slice(20)].join('-')
}

function checkProfile (profile, expected, pinned) {
  if (!profile || profile.name?.toLowerCase() !== expected.toLowerCase()) {
    throw Error('The signed-in Minecraft profile does not match ' + expected + '. Choose the Microsoft account that owns that Java profile.')
  }
  const id = uuid(profile.id)
  if (pinned && id !== pinned) throw Error('This username now belongs to a different Minecraft profile.')
  return { name: profile.name, id }
}

async function authenticate (account, status, tunnel) {
  talon.requireActive(tunnel)
  if (!playerName.test(account)) throw Error('Invalid Java account.')
  const directory = path.join(process.env.LOCALAPPDATA || path.join(os.homedir(), '.local', 'share'), 'Cardinal', 'Microsoft', account.toLowerCase())
  fs.mkdirSync(directory, { recursive: true, mode: 0o700 })
  const pin = path.join(directory, 'bound-profile.json')
  const pinned = fs.existsSync(pin) ? JSON.parse(fs.readFileSync(pin, 'utf8')).id : null
  const code = data => status({ phase: 'sign_in', code: data.user_code, expires: Date.now() + (data.expires_in || 900) * 1000 })
  // Same official device flow and account-specific cache as the Java protocol client.
  const options = { authTitle: Titles.MinecraftNintendoSwitch, deviceType: 'Nintendo', flow: 'live' }
  const flow = new Authflow(account, directory, options, code)
  let result
  // prismarine-auth's live flow uses global fetch for Live, Xbox and Java.
  // This worker handles only one interaction; restore the local brain's fetch after sign-in.
  const previousFetch = global.fetch
  global.fetch = talon.authFetch(tunnel)
  try { result = await flow.getMinecraftJavaToken({ fetchProfile: true }) } catch {
    throw Error('Microsoft sign-in did not complete. Verify the account owns Java Edition and try Sign in again.')
  } finally { global.fetch = previousFetch }
  let profile
  // The library returns an empty profile on transport failure. Keep cached credentials for retry.
  if (!result.profile?.name || !result.profile.id) throw Error('The private tunnel could not verify the Java profile.')
  try { profile = checkProfile(result.profile, account, pinned) } catch (error) {
    // Only reset this account's authflow cache so a new device sign-in can select the right account.
    new Authflow(account, directory, { ...options, forceRefresh: true }, code)
    throw error
  }
  if (!pinned) fs.writeFileSync(pin, JSON.stringify(profile), { mode: 0o600, flag: 'wx' })
  return { profile, token: result.token }
}

function chooseVersion (protocolNumber) {
  if (protocolNumber === 777 && nativeVersion === '26.3') return nativeVersion
  // Use a known codec for exactly the protocol the server advertised.
  const version = [...mineflayer.testedVersions].reverse().find(v => mcData.versionsByMinecraftVersion.pc[v]?.version === protocolNumber)
  if (!version) throw Error('This server advertises Java protocol ' + protocolNumber + ', which this client does not support.')
  return version
}

function gameBridge (port, key) {
  loopbackEndpoint('127.0.0.1', port)
  return async (route, body) => {
    const payload = JSON.stringify(body)
    const optional = route === 'attention' || route === 'speech-ready'
    const deadline = Date.now() + (route === 'attention' ? 700 : optional ? 9000 : 20000)
    for (let attempt = 0; ; attempt++) {
      let response
      let data
      try {
        response = await fetch('http://127.0.0.1:' + port + '/minecraft/remote/' + route, {
          method: 'POST', redirect: 'error', signal: AbortSignal.timeout(Math.max(1, deadline - Date.now())),
          headers: { 'Content-Type': 'application/json', 'X-Cardinal-Bridge': key }, body: payload
        })
        data = await response.json()
      } catch (error) {
        if (optional || attempt >= 2 || Date.now() >= deadline) throw Error('Cardinal’s local controller lost the ' + route + ' request: ' + error.message)
      }
      if (data && response.ok) return data
      if (optional) return {}
      if (data && (!([502, 503, 504].includes(response.status)) || attempt >= 2)) {
        throw Error(data.error || 'Cardinal controller returned ' + response.status)
      }
      await wait(150 * (attempt + 1))
    }
  }
}

function chatParts (text, limit = 180) {
  const words = text.replace(/[\r\n\x00-\x1f\x7f]/g, ' ').trim()
  const parts = []
  let start = 0
  while (start < words.length) {
    let end = Math.min(start + limit, words.length)
    if (end < words.length) {
      const space = words.lastIndexOf(' ', end)
      if (space > start) end = space
      if (/[\uD800-\uDBFF]/.test(words[end - 1])) end--
    }
    parts.push(words.slice(start, end))
    start = end + (words[end] === ' ' ? 1 : 0)
  }
  return parts
}

class RemotePlayer {
  constructor (bot, { account, address, companion = '', chatMode = 'social', roleplay = '', bridge, status = write }) {
    this.bot = bot
    this.account = account
    this.address = address.toLowerCase()
    this.companion = companion
    this.chatMode = chatMode
    this.roleplay = roleplay
    this.volumes = new Map()
    this.replyAudiences = new Map()
    this.connectingChat = []
    this.conversations = new Map()
    this.localLines = []
    this.quietUntil = 0
    this.post = bridge
    this.status = status
    this.session = randomUUID()
    this.ack = 0
    this.heard = []
    this.hearing = null
    this.jevAttention = false
    this.speechReady = false
    this.waitingForSpeech = false
    this.delivering = false
    this.attentionPending = false
    this.turnRevision = 0
    this.inFlight = null
    this.started = Date.now()
    this.steps = 0
    this.received = 0
    this.closed = false
    this.ready = false
    this.claimed = false
    this.stopPromise = null
  }

  async spawn () {
    const b = this.bot
    checkProfile({ name: b.username, id: b._client.uuid }, this.account.name, this.account.id)
    if (this.closed) return
    this.body = b instanceof NativeBot ? new NativeBody(b) : new PlayerBody(b,roleplayServers[this.roleplay]?.localSpeechRange)
    if (this.journey) this.body.journey = this.journey
    if (this.claimed || this.joining) return
    this.joining = true
    if (this.roleplay === 'lotc' && isLotc(this.address)) {
      this.persona = await activePersona(b, this.account.name)
      if (this.closed) return
      if (this.body instanceof PlayerBody) {
        const { RealmAtlas } = require('./realm_atlas')
        const file = path.join(root, 'artifacts/cardinal-minecraft', 'lotc-trip-' + this.account.id + '-' + this.persona.number + '.json')
        this.body.journey = this.journey = new RealmAtlas(roleplayServers.lotc.journeys, file, this.persona.race)
      }
    }
    this.claimed = true
    const binding = await this.post('claim', { session: this.session, account: this.account.name, profile_id: this.account.id,
      companion: this.companion, chat_mode: this.chatMode })
    if (this.closed) { await this.post('release', { session: this.session }).catch(() => {}); return }
    this.name = binding.resident
    this.jevAttention = binding.jev_attention === true
    this.speechReady = binding.speech_ready === true
    if (this.roleplay === 'fables') b.chat('$ic')
    this.lastHealth = b.health
    await this.step()
    if (this.closed) return
    this.ready = true
    if(this.journey)this.journey.discoverRealms(b).catch(()=>{})
    this.status({ phase: 'connected', resident: this.name, profile: this.account.name, version: b.version, persona: this.persona?.name })
    for(const line of this.connectingChat.splice(0))this.message(...line)
    this.timer = setInterval(() => {
      if (!this.working && !this.closed) this.step().catch(e => this.fail(e))
    }, 550)
  }

  scenePeers () {
    const peers = { ...this.bot.players }
    for (const entity of Object.values(this.bot.entities || {})) {
      if (entity.type === 'player' && playerName.test(entity.username || '') && /^[a-f0-9]{32}$/i.test(norm(entity.uuid)) && !peers[entity.username]) {
        peers[entity.username] = { username:entity.username, uuid:entity.uuid, entity }
      }
    }
    return peers
  }

  observeLocal (channel, author, body) {
    if (this.chatMode === 'companion') return
    const now = Date.now()
    this.localLines = this.localLines.filter(line => now-line.time < 45000).slice(-11)
    this.localLines.push({channel,author,body:body.slice(0,300),time:now})
    this.quietUntil = now + 15000
  }

  rememberConversation (room, recipient) {
    const key = room + '/' + recipient
    const now = Date.now()
    for (const [entry, until] of this.conversations) if (until <= now) this.conversations.delete(entry)
    this.conversations.delete(key)
    if (this.conversations.size >= 256) this.conversations.delete(this.conversations.keys().next().value)
    this.conversations.set(key, now + 45000)
  }

  conversationActive () {
    const now=Date.now()
    if (this.heard.length || now<this.quietUntil) return true
    for (const turn of this.replyAudiences.values()) if (turn.pendingUntil>now) return true
    return false
  }

  nearbyAddressee (speaker, peers) {
    const frame=this.bot.frame
    if (frame?.audible_ids?.length===1 && norm(frame.audible_ids[0])===norm(speaker.uuid)) return true
    if (frame?.avatars?.some(a=>norm(a.id)===norm(speaker.uuid) && a.facing_resident && a.distance<=7)) return true
    const here=this.bot.entity?.position
    const range=roleplayServers[this.roleplay]?.localSpeechRange ?? 5
    const near=p=>p.entity?.position && here && here.distanceTo(p.entity.position)<=range
    if (speaker.gamemode===3 || !near(speaker)) return false
    const others=Object.values(peers).filter(p=>norm(p.uuid)!==norm(this.account.id) && p.gamemode!==3 && near(p))
    if (others.length===1) return true
    const {position,yaw}=speaker.entity
    const dx=here.x-position.x, dz=here.z-position.z
    const horizontal=Math.hypot(dx,dz)
    return horizontal>0 && Number.isFinite(yaw) && here.distanceTo(position)<=7 &&
      (-Math.sin(yaw)*dx-Math.cos(yaw)*dz)/horizontal > .94
  }

  nearbyGroup (speaker) {
    const ids = this.bot.frame?.audible_ids
    if (Array.isArray(ids)) {
      const heard = new Set(ids.map(norm))
      heard.delete(norm(this.account.id))
      return heard.has(norm(speaker.uuid)) ? Math.min(64, heard.size) : 0
    }
    const here = this.bot.entity?.position
    if (!here) return 0
    const range = roleplayServers[this.roleplay]?.localSpeechRange ?? 10
    const near = new Set(Object.values(this.scenePeers())
      .filter(p => p.uuid && p.gamemode !== 3 && p.entity?.position && here.distanceTo(p.entity.position) <= range)
      .map(p => norm(p.uuid)))
    near.delete(norm(this.account.id))
    return near.has(norm(speaker.uuid)) ? Math.min(64, near.size) : 0
  }

  async considerGroup (p, content, room, volume, context, nearby) {
    const revision = this.turnRevision
    this.attentionPending = true
    try {
      const answer = await this.post('attention', { session: this.session, text: content, channel: room, nearby })
      if (answer?.choice === 'reply' && !this.closed && revision === this.turnRevision && this.nearbyGroup(p) >= 2) {
        this.queueHeard(p, content, room, volume, context)
      }
    } catch {
      // Optional attention can yield to the room if the classifier is unavailable.
    } finally {
      this.attentionPending = false
    }
  }

  message (msg, position, sender) {
    if (this.closed || !msg || position==='game_info') return
    if (!this.ready) {
      if(this.connectingChat.length>=100)this.connectingChat.shift()
      this.connectingChat.push([msg,position,sender])
      return
    }
    let volume, roleplayEcho, display, peers
    const visible=String(msg?.toString() || '').replace(/§[0-9a-fk-orx]/gi,'').trim()
    msg = chatEnvelope(msg)
    if (position === 'system' && !msg?.translate) {
      peers = this.scenePeers()
      peers[this.account.name] = { ...peers[this.account.name], username:this.account.name, uuid:this.account.id, persona:this.persona?.name }
      msg = privateMessage(msg, this.account.name, peers, sender) || msg
    }
    const publish=(channel,author,body,to='')=>{
      if(!body || body==='[object Object]')return
      this.status({phase:'connected',chat_line:{time:Date.now(),channel,author,body:String(body).slice(0,1200),to}})
    }
    const nativeDM=['commands.message.display.incoming','commands.message.display.outgoing'].includes(msg?.translate)
    const nativePublic=msg?.translate==='chat.type.text'
    if (this.roleplay && nativePublic) {
      if (msg.with?.length!==2) return
      peers=this.scenePeers()
      const from=msg.with[0].toString()
      const player=Object.values(peers).find(p=>p.username?.toLowerCase()===from.toLowerCase())
      if (!player?.uuid || norm(sender)!==norm(player.uuid)) {
        publish('public','',from+': '+msg.with[1].toString())
        return
      }
      volume='ic'
    } else if (this.roleplay && !nativeDM) {
      if (this.persona && this.inFlight && position !== 'game_info') {
        const own = this.inFlight.parts[this.inFlight.index]
        const rendered = msg.toString().replace(/§[a-f0-9k-orx]/gi, '').trim()
        if (own && rendered.includes(own)) roleplayEcho=rendered.replace(own, '{own line}').slice(0,190)
        if (/^(?:you (?:cannot|must|may not|need to)|you (?:do not|don't) have permission|please slow down|unknown channel)/i.test(rendered)) {
          this.status({ phase: 'connected', delivery_issue: rendered.slice(0, 155) })
        }
      }
      peers ??= this.scenePeers()
      peers[this.account.name] = { ...peers[this.account.name], username: this.account.name, uuid: this.account.id, persona: this.persona?.name }
      const line = sceneMessage(msg, peers, sender, this.roleplay)
      if (!line) {
        const candidate = this.roleplay==='lotc' && position==='system' && (!sender || /^0+$/.test(norm(sender))) && localObservation(visible)
        const observation = candidate && (candidate.channel==='looc' || !visible.startsWith('[') || /^\[(?:RP|IC)\]/i.test(visible)) && candidate
        if (observation) this.observeLocal(observation.channel, observation.author, observation.body)
        publish(observation ? observation.channel : 'server','',visible)
        return
      }
      msg = { translate: 'chat.type.text', with: [line.from, line.text] }
      sender = line.id
      volume = line.volume
      display=line.display
    }
    if (!msg?.translate || !Array.isArray(msg.with) || msg.with.length !== 2) {publish('server','',visible);return}
    const [from, content] = msg.with.map(part => part.toString())
    const outgoing = msg.translate === 'commands.message.display.outgoing'
    const publicLine = msg.translate === 'chat.type.text'
    const room = publicLine ? (isOoc(volume) ? volume : 'public') : 'whisper'
    if (sender && /^0+$/.test(norm(sender)))sender=null
    const ours = from.toLowerCase() === this.account.name.toLowerCase()
    const pending = this.inFlight
    if(publicLine || outgoing || msg.translate==='commands.message.display.incoming'){
      const ownName=this.persona?.name || this.name || this.account.name
      const author=outgoing || ours ? (isOoc(room)?this.account.name:ownName) : display || from
      const body=publicLine && volume && !isOoc(room) && !content.startsWith('*') ? '“'+content+'”' : content
      publish(room,author,body,publicLine?'':outgoing?from:ownName)
    } else {publish('server','',visible);return}
    if (outgoing || (publicLine && ours)) {
      if (sender && norm(sender) !== norm(this.account.id)) return
      if (pending && (publicLine ? pending.channel === room :
        pending.channel === 'whisper' && from.toLowerCase() === pending.to.toLowerCase()) &&
          (!volume || volume === pending.volume) && (volume ? sameUtterance(pending.parts[pending.index], content) : content === pending.parts[pending.index])) {
        pending.index++
        if (pending.index === pending.parts.length) {
          this.ack = pending.seq
          this.inFlight = null
          const audience=this.replyAudiences.get(pending.turn)
          if (audience) audience.pendingUntil=0
          if (publicLine && pending.recipient && (!pending.turn || this.conversations.has(room + '/' + pending.recipient)))
            this.rememberConversation(room, pending.recipient)
          this.status({ phase: 'connected', delivered: this.ack, channel: pending.channel,
            speech_kind: pending.kind || 'reply', listener: pending.to || null, last_line: pending.parts.join(' '),
            ...(this.roleplay && publicLine && {echo_format:roleplayEcho || null}), delivery_issue: null })
          if (this.speechReady) setImmediate(() => this.watchSpeech())
        } else this.sendPart()
      }
      return
    }
    if (!publicLine && msg.translate !== 'commands.message.display.incoming') return
    if (ours || !content.trim() || content.length > 512) return
    const p = peers ? Object.values(peers).find(p => p.username?.toLowerCase()===from.toLowerCase()) : peer(this.bot, from)
    if (!p?.uuid || !playerName.test(p.username)) return
    if (sender && norm(sender) !== norm(p.uuid)) return
    if (this.chatMode === 'companion' && p.username.toLowerCase() !== this.companion.toLowerCase()) return
    const recipient = uuid(p.uuid)
    const local = this.roleplay==='lotc' && (room==='public' || room==='looc')
    const sharedLocal = local && (volume==='ic' || room==='looc')
    const context = sharedLocal ? this.localLines.filter(l=>l.channel===room && Date.now()-l.time<45000)
      .slice(-3).map(l=>l.author+': '+l.body) : []
    if (sharedLocal) this.observeLocal(room,display || from,content)
    if (room==='whisper') this.quietUntil = Date.now()+15000
    if (publicLine) {
      const normalize = words => words.toLowerCase().match(/[\p{L}\p{N}_]+/gu)?.join(' ') || ''
      const terms = ' ' + normalize(content) + ' '
      const aliases = [this.name, this.account.name, this.persona?.name].filter(Boolean).map(normalize).filter(Boolean)
      const addressed = aliases.some(alias => terms.includes(' ' + alias + ' '))
      const namedOther = (content.match(/@[a-z0-9_]+/ig) || []).some(handle => !aliases.includes(handle.slice(1).toLowerCase()))
      const key = room + '/' + recipient
      const followUp = this.chatMode !== 'companion' && this.conversations.get(key) > Date.now() && !namedOther
      if (namedOther && !addressed) this.conversations.delete(key)
      const direct = local && this.chatMode !== 'companion' && !namedOther && this.nearbyAddressee(p,peers)
      if (!addressed && !followUp && !direct) {
        if (this.jevAttention && this.chatMode === 'social' && !namedOther && !this.attentionPending &&
            (sharedLocal || (room === 'public' && (!this.roleplay || volume === 'ic')))) {
          const nearby = this.nearbyGroup(p)
          if (nearby >= 2) void this.considerGroup(p, content, room, volume, context, nearby)
        }
        return
      }
    }
    this.queueHeard(p, content, room, volume, context)
  }

  queueHeard (p, content, room, volume, context) {
    const recipient = uuid(p.uuid)
    if (this.heard.length >= 64 || this.heard.filter(turn => turn.recipient === recipient).length >= 12) return
    const channel = this.chatMode==='companion' ? 'whisper' : room
    this.turnRevision++
    if (channel !== 'whisper') this.rememberConversation(channel, recipient)
    const event_id=randomUUID()
    if(this.replyAudiences.size>=256)this.replyAudiences.delete(this.replyAudiences.keys().next().value)
    this.replyAudiences.set(event_id,{channel,recipient,pendingUntil:Date.now()+90000})
    if (volume) {
      if (this.volumes.size >= 256) this.volumes.delete(this.volumes.keys().next().value)
      this.volumes.set(event_id,volume)
    }
    const pointing=!isOoc(room) && (!this.roleplay || room==='public') && /\b(look|over there|this one|that one|pointing|watch)\b/i.test(content) && this.body?.pointing?.(p.username)
    const gesture={}
    if (pointing && this.worldId) {
      this.body.glance(pointing.position)
      Object.assign(gesture,{gesture:event_id,orient_gesture:true,pointed_handle:['b',this.worldId,...pointing.position,pointing.kind].join(':')})
    }
    this.heard.push({ event_id, recipient, speaker: p.username, text: content, channel, ...(context.length && {nearby_chat:context}), ...gesture })
    this.received++
    this.flushHeard()
  }

  flushHeard () {
    if (!this.ready || !this.claimed || this.closed || !this.heard.length || this.hearing) return
    this.hearing = Promise.resolve().then(async () => {
      while (!this.closed && this.heard.length) {
        const turn = this.heard[0]
        await this.post('hear', { ...turn, session: this.session })
        this.heard.shift()
        const audience = this.replyAudiences.get(turn.event_id)
        if (audience) audience.submitted = true
        if (this.speechReady) void this.watchSpeech()
      }
    }).catch(error => this.fail(error)).finally(() => {
      this.hearing = null
      if (!this.closed && this.heard.length) this.flushHeard()
    })
  }

  async watchSpeech () {
    if (this.closed || this.inFlight || this.waitingForSpeech ||
        !Array.from(this.replyAudiences.values()).some(a => a.submitted && a.pendingUntil > Date.now())) return
    this.waitingForSpeech = true
    try {
      let result
      try {
        result = await this.post('speech-ready', { session: this.session, after: this.ack })
      } catch {
        // The regular world frame also carries every unacknowledged command.
        return
      }
      await this.offerSpeech(result.command)
    } catch (error) {
      this.fail(error)
    } finally {
      this.waitingForSpeech = false
    }
  }

  async offerSpeech (cmd) {
    if (!cmd || cmd.seq <= this.ack || this.closed || this.inFlight || this.delivering) return
    this.delivering = true
    try {
      await this.deliver(cmd)
    } finally {
      this.delivering = false
    }
  }

  sendPart () {
    const p = this.inFlight
    p.sent = Date.now()
    const part = p.parts[p.index]
    const direct=roleplayServers[this.roleplay]?.directMessageCommand
    if (p.channel === 'whisper' && direct && !(this.bot instanceof NativeBot)) this.bot.chat(direct+' '+p.to+' '+part)
    else if (p.channel === 'whisper' && direct) this.bot.whisper(p.to, part, direct)
    else if (p.channel === 'whisper') this.bot.whisper(p.to, part)
    else this.bot.chat(this.roleplay ? wireSpeech(this.roleplay,part,p.volume) : part)
  }

  async rejectDelivery (cmd, reason) {
    await this.post('undelivered', { session: this.session, seq: cmd.seq, id: cmd.id, reason })
    const audience=this.replyAudiences.get(cmd.turn)
    if (audience) audience.pendingUntil=0
    this.inFlight = null
    if (this.persona) this.status({ phase:'connected', delivery_issue: reason })
  }

  async deliver (cmd) {
    const channel = cmd.notice ? 'whisper' : (cmd.channel || 'whisper')
    if (['opener','self_talk'].includes(cmd.speech_kind) && this.conversationActive())
      return this.rejectDelivery(cmd,'conversation in progress')
    const origin=this.replyAudiences.get(cmd.turn)
    if (origin && ((!cmd.notice && channel!==origin.channel) || norm(cmd.recipient)!==norm(origin.recipient)))
      return this.rejectDelivery(cmd,'reply audience changed')
    const person = cmd.recipient
      ? Object.values(this.roleplay ? this.scenePeers() : this.bot.players).find(p => norm(p.uuid) === norm(cmd.recipient))
      : channel === 'whisper' && this.chatMode === 'companion' ? peer(this.bot, this.companion) : null
    if ((cmd.recipient || channel === 'whisper' || isOoc(channel)) && !person?.uuid) return this.rejectDelivery(cmd, 'listener left')
    if(channel==='whisper' && !playerName.test(person.username))return this.rejectDelivery(cmd,'invalid private recipient')
    const oocReply=this.roleplay==='lotc' && isOoc(channel) && Boolean(cmd.turn) && !['opener','self_talk'].includes(cmd.speech_kind)
    if ((!['whisper', 'public'].includes(channel) && !oocReply) || (channel !== 'whisper' && this.chatMode === 'companion') ||
        (['opener','self_talk'].includes(cmd.speech_kind) && this.chatMode === 'replies')) return this.rejectDelivery(cmd, 'conversation mode changed')
    const limit = Math.min(180, (this.bot.supportFeature('lessCharsInChat') ? 100 : 256) - (person?.username.length || 0) - 8)
    const parts = this.roleplay && channel === 'public' ? roleplayParts(this.roleplay,cmd.text,limit,chatParts) : chatParts(cmd.text,limit)
    if (!parts.length) return this.rejectDelivery(cmd, 'empty speech')
    if (channel === 'public') {
      if (person && !this.roleplay) parts[0] = '@' + person.username + ' ' + parts[0]
      // Mineflayer treats a leading slash as a command. Render quoted commands as speech on every chunk.
      for (let i = 0; i < parts.length; i++) if (parts[i].trimStart().startsWith('/')) parts[i] = '… ' + parts[i]
    }
    const volume = isOoc(channel) ? channel : this.volumes.get(cmd.turn) || 'ic'
    this.inFlight = { id: cmd.id, seq: cmd.seq, turn:cmd.turn, channel, volume, kind: cmd.speech_kind, recipient: cmd.recipient, to: person?.username, parts, index: 0 }
    this.sendPart()
  }

  async step () {
    if (this.working || this.closed) return
    this.working = true
    try {
      const b = this.bot
      const world = uuid(createHash('sha256').update(this.address + '/' + b.game.dimension).digest('hex').slice(0, 32))
      this.worldId=world
      const tick = Math.floor((Date.now() - this.started) / 50)
      const frame = this.body.frame(tick, this.session, world, this.ack)
      if (!(b instanceof NativeBot) && b.world?.getColumnAt && b.registry && !this.closed) {
        if (this.eyeWorld !== world || this.eyes?.needsRecenter()) {
          if (this.eyes) await this.eyes.close()
          const { ChunkEye } = require('./chunk_eye')
          this.eyes = new ChunkEye(b, eyesight => this.status({ phase:'connected', eyesight }))
          this.eyeWorld = world
        }
        Object.assign(frame, this.eyes.take(tick))
      }
      if (this.roleplay) {
        frame.roleplay_profile = this.roleplay
        frame.conversation_active = this.conversationActive()
      }
      if (this.persona) frame.roleplay_persona = { name: this.persona.name, race: this.persona.race }
      if (this.chatMode === 'companion') frame.avatars = (frame.avatars || []).map(a =>
        a.name?.toLowerCase() === this.companion.toLowerCase() ? a : { detail: 'silhouette', distance: a.distance })
      if (this.table) frame.table_action = this.table
      const output = await this.post('frame', frame)
      if (this.closed) return
      if (typeof output.jev_attention === 'boolean') this.jevAttention = output.jev_attention
      if (b.health < this.lastHealth) await this.post('damage', { session: this.session, id: randomUUID(), tick,
        cause: 'other', amount: this.lastHealth - b.health, capacity: Math.max(20, this.lastHealth) })
      this.lastHealth = b.health
      this.flushHeard()
      if (this.closed) return
      this.body.move(output.motor)
      this.steps++
      if (this.persona && this.steps % 16 === 0) this.status({ phase: 'connected', persona: this.persona.name,
        steps: this.steps, distance: Math.round(this.body.distance * 10) / 10, motor: output.motor?.action, received: this.received,
        ...(frame.journey && { journey: frame.journey }) })
      this.body.use(output.hands).catch(e => this.fail(e))
      if (output.table?.id) this.table = { request: output.table.id, state: 'failed' }
      if (this.inFlight && Date.now() - this.inFlight.sent > 15000) {
        await this.rejectDelivery(this.inFlight, 'server did not confirm delivery')
        return
      }
      const cmd = output.commands?.find(c => c.seq > this.ack)
      await this.offerSpeech(cmd)
    } finally { this.working = false }
  }

  fail (error) {
    if (this.closed) return
    this.failure = error
    this.status({ phase: 'error', message: String(error.message || error).slice(0, 230) })
    this.stop().catch(() => {})
  }

  stop () {
    if (this.stopPromise) return this.stopPromise
    this.closed = true
    this.journey?.save(true)
    clearInterval(this.timer)
    this.stopPromise = Promise.all([this.eyes?.close(), this.claimed ? this.post('release', { session: this.session }).catch(() => {}) : null])
    this.bot.quit()
    return this.stopPromise
  }
}

async function supervise (attempt, { signal, retry, sleep = wait, now = Date.now, status = write }) {
  let failures = 0
  while (!signal.aborted) {
    const began = now()
    try { return await attempt() } catch (error) {
      if (signal.aborted) return
      if (now() - began > 120000 && error.wasReady) failures = 0
      if (!retry || error.kicked || !/ECONNRESET|EPIPE|ETIMEDOUT|ECONNREFUSED|socketClosed|socket hang up|keepAliveError|keepalive timeout/i.test(String(error.message)) || failures >= 5) throw error
      const seconds = Math.min(60, 5 * 2 ** failures++)
      status({ phase: 'reconnecting', message: 'Connection lost. Reconnecting in ' + seconds + ' seconds.' })
      await sleep(seconds * 1000, undefined, { signal })
    }
  }
}

async function main () {
  const input = createInterface({ input: process.stdin })
  const controller = new AbortController()
  let active, started = false
  async function run (options) {
    if (options.action === 'probe' && !options.transport) {
      const endpoint = loopbackEndpoint(options.host, options.port)
      const info = await protocol.ping({ ...endpoint, closeTimeout: 8500, noPongTimeout: 1000 })
      write({ phase: 'reachable', version: chooseVersion(info.version.protocol) })
      return input.close()
    }
    if (!talon.requested(options)) requireIsolatedNetwork()
    const tunnel = await talon.open(options, controller.signal)
    try {
      await Promise.race([runTalon(options, tunnel), tunnel.ended.then(() => {
        throw Error('Cardinal’s private Talon connection closed.')
      })])
    } finally { tunnel.close() }
  }
  async function runTalon (options, tunnel) {
    const { action, account, companion = '' } = options
    let info
    try { info = await protocol.ping(talon.pingSettings(tunnel)) } catch {
      throw Error('Talon World did not return a status response through the private tunnel.')
    }
    const version = chooseVersion(info.version.protocol)
    if (action === 'probe') {
      write({ phase: 'reachable', version })
      return
    }
    if (!playerName.test(account) || (companion && (!playerName.test(companion) || account.toLowerCase() === companion.toLowerCase())) ||
      (options.chat_mode === 'companion' && !companion)) throw Error('Check the resident account and optional companion in Multiplayer.')
    if (version !== nativeVersion) throw Error('Install a matching native client for Talon World before signing in.')
    const command = action === 'connect' ? await installedClient('python', tunnel) : null
    const signed = await authenticate(account, write, tunnel)
    write({ phase: 'signed_in', profile: signed.profile.name })
    if (action === 'authenticate') return
    const key = fs.readFileSync(path.join(root, 'artifacts/cardinal-minecraft/bridge.key'), 'utf8').trim()
    const bot = new NativeBot(command, { account: signed.profile.name, uuid: signed.profile.id, token: signed.token,
      address: talon.address, companion }, tunnel)
    const player = active = new RemotePlayer(bot, { account: signed.profile, address: talon.address, companion,
      chatMode: options.chat_mode, bridge: gameBridge(8084, key),
      status: row => {
        if (row.phase === 'error' && /127\.0\.0\.1|localhost|\[::1\]/i.test(row.message)) {
          write({ phase:'error', message:'The private Talon game connection closed.' })
        } else write(row)
      } })
    write({ phase: 'connecting', profile: signed.profile.name, version })
    bot.on('message', (msg, position, sender) => player.message(msg, position, sender))
    bot.on('spawn', () => player.spawn().catch(e => player.fail(e)))
    bot.on('error', e => player.fail(e))
    let kicked
    bot.on('kicked', reason => {
      const detail = (typeof reason === 'string' ? reason : reason?.text || reason?.value?.text?.value || '').slice(0, 140)
      kicked = Object.assign(Error('Server disconnected the player. ' + detail), { kicked: true })
      player.fail(kicked)
    })
    const [reason] = await new Promise(resolve => bot.once('end', (...args) => resolve(args)))
    await player.stop()
    if (active === player) active = null
    if (!controller.signal.aborted) {
      const error = kicked || player.failure || Error(String(reason || 'Connection ended.'))
      if (/127\.0\.0\.1|localhost|\[::1\]/i.test(error.message)) throw Error('The private Talon game connection closed.')
      error.wasReady = player.ready
      throw error
    }
  }
  input.on('line', line => {
    try {
      const options = JSON.parse(line)
      if (options.action === 'stop') { controller.abort(); input.close(); return }
      if (['return_checkpoint','visit_city','tour_cities','add_city'].includes(options.action)) {
        const player=active, atlas=player?.journey
        if (!player?.ready || player.closed || !atlas)return
        const update=async()=>{
          if(options.action==='tour_cities')atlas.setTour(options.enabled===true)
          else if(options.action==='add_city')atlas.addCity(options.name,options.x,options.z)
          else {
            const id=options.id || atlas.current.route.id
            if(options.action==='return_checkpoint' && !atlas.trip(id).memory.checkpoint?.verified)throw Error('This destination has no confirmed binding')
            await atlas.visit(player.bot,id)
          }
        }
        update().then(()=>player.status({phase:'connected',message:'',journey:atlas.measure(player.bot)}))
          .catch(e=>player.status({phase:'connected',message:e.message}))
        return
      }
      if (started) return
      started = true
      supervise(() => run(options), { signal: controller.signal, retry: options.action === 'connect' && isLotc(options.address) })
        .catch(e => { if (!controller.signal.aborted) { write({ phase: 'error', message: String(e.message).slice(0, 230) }); process.exitCode = 1 } })
        .finally(() => input.close())
    } catch { write({ phase: 'error', message: 'Invalid multiplayer settings.' }); input.close() }
  })
  input.on('close', () => { controller.abort(); if (active) active.stop().finally(() => process.exit(process.exitCode || 0)); else process.exit(process.exitCode || 0) })
}

if (require.main === module) main()
module.exports = { RemotePlayer, authenticate, checkProfile, chooseVersion, chatParts, gameBridge, supervise, uuid }
