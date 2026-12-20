'use strict'

const { EventEmitter } = require('node:events')
const { spawn, execFile } = require('node:child_process')
const { createInterface } = require('node:readline')
const { promisify } = require('node:util')
const path = require('node:path')
const root = path.resolve(__dirname, '../..')
const release = require('../release.json')
const { loopbackEndpoint, requireIsolatedNetwork } = require('./network_policy')
const talon = require('./talon_transport')

async function installedClient (python, tunnel) {
  talon.requireActive(tunnel)
  const prepared = await promisify(execFile)(python, ['-m', 'minecraft.remote_native'], { cwd: root, windowsHide: true, timeout: 65000 })
  return JSON.parse(prepared.stdout)
}

// Game actions and sightings travel over a private pipe to the installed vanilla Java client.
class NativeBot extends EventEmitter {
  constructor (command, login, tunnel) {
    super()
    if (tunnel) {
      talon.requireActive(tunnel)
      if (login.address !== talon.address || !login.token || login.token === '0') requireIsolatedNetwork()
      login = { ...login, transport: 'proton_talon', gamePort: tunnel.gamePort,
        proxyPort: tunnel.proxyPort, proxyToken: tunnel.proxyToken }
    } else {
      if (login?.token !== '0' || login?.transport) requireIsolatedNetwork()
      const target = /^127\.0\.0\.1:(\d+)$/.exec(login?.address)
      const { host, port } = loopbackEndpoint('127.0.0.1', target ? Number(target[1]) : 0)
      login = { ...login, address: host + ':' + port }
    }
    this.version = release.game
    this.players = {}
    this.game = {}
    this._client = {}
    const gameDir = command[command.indexOf('--gameDir') + 1]
    this.child = spawn(command[0], command.slice(1), { cwd: gameDir, windowsHide: true, stdio: ['pipe', 'pipe', 'pipe'] })
    this.child.stderr.resume()
    this.child.stdin.on('error', () => {})
    this.child.on('error', e => this.emit('error', e))
    this.timer = setTimeout(() => this.emit('error', Error('Minecraft did not enter the server within two minutes.')), 120000)
    this.child.once('exit', code => {
      clearTimeout(this.timer)
      if (code && !this.stopping) this.emit('error', Error('The vanilla game client exited (' + code + ').'))
      this.emit('end')
    })
    createInterface({ input: this.child.stdout }).on('line', line => {
      if (!line.startsWith('CARDINAL_GAME ')) return
      try {
        const event = JSON.parse(line.slice(14))
        if (event.type === 'error') return this.emit('error', Error(event.message))
        if (event.type === 'frame') {
          const first = !this.frame
          this.frame = event.frame
          if (event.frame.retina) {
            const { exposure, retina, eye_png, eye_jpeg } = event.frame
            this.camera = { exposure, retina, eye_png, eye_jpeg }
          }
          this.lastFrameAt = Date.now()
          this.health = event.frame.health
          this.players = event.peers
          this.game.dimension = event.dimension
          if (first) {
            this.username = event.name
            this._client.uuid = event.uuid
            clearTimeout(this.timer)
            this.emit('spawn')
          }
        } else if (event.type === 'message') {
          this.emit('message', { translate: event.key, with: [event.name, event.text] }, null, event.uuid)
        } else if (event.type === 'systemLine' || event.type === 'roleplayLine') {
          this.emit('message', event.text, 'system', null)
        }
      } catch (e) { this.emit('error', e) }
    })
    this.send(login)
  }

  send (row) { if (this.child.stdin.writable && !this.child.stdin.destroyed) this.child.stdin.write(JSON.stringify(row) + '\n') }
  whisper (to, text, command) { this.send({ type: 'whisper', to, text, ...(command && {command}) }) }
  chat (text) { this.send({ type: 'chat', text }) }
  supportFeature () { return false }
  quit () {
    if (this.stopping) return
    this.stopping = true
    clearTimeout(this.timer)
    this.child.stdin.end()
    const deadline = setTimeout(() => { if (this.child.exitCode === null) this.child.kill() }, 7500)
    deadline.unref()
  }
}

class NativeBody {
  constructor (bot) { this.bot = bot; this.lastCapture = 0 }
  frame (tick, session, world, ack) {
    if (this.bot.lastFrameAt && Date.now() - this.bot.lastFrameAt > 12000) {
      throw Error('Minecraft stopped sending fresh player observations.')
    }
    const frame = { ...this.bot.frame, ...this.bot.camera, session, world_id: world, tick, ack }
    const stamp = frame.exposure
    if (frame.retina && stamp > this.lastCapture && Date.now() - stamp < 2400) {
      frame.retina = { ...frame.retina, tick }
      this.lastCapture = stamp
    } else {
      delete frame.retina
      delete frame.eye_jpeg
      delete frame.eye_png
    }
    delete frame.exposure
    return frame
  }
  move (command) { if (command) this.bot.send({ type: 'motor', command }) }
  pointing (name) { return this.bot.frame?.avatars?.find(v=>v.name===name)?.looking_at }
  glance (position) { this.bot.send({type:'glance',position}) }
  async use (command) { if (command?.id) this.bot.send({ type: 'hand', command }) }
}

module.exports = { NativeBot, NativeBody, installedClient }
