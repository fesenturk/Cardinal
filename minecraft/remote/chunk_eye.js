'use strict'

const { createServer } = require('node:http')
const { randomBytes } = require('node:crypto')
const { existsSync } = require('node:fs')
const path = require('node:path')
const { EventEmitter } = require('node:events')
const { WorldView } = require('prismarine-viewer/viewer/lib/worldView')
const { getVersion } = require('prismarine-viewer/viewer/lib/version')
const Packed = require('prismarine-chunk/src/pc/common/BitArrayNoSpan')
const registry = require('prismarine-registry')
const block = require('prismarine-block')

// Translate palettes, not the live chunks. State IDs change between Java releases.
function palettes (source, version) {
  const target = registry(version), SourceBlock = block(source), TargetBlock = block(target)
  const states = new Map(), biomes = new Map()
  function state (id) {
    if (states.has(id)) return states.get(id)
    const from = source.blocksByStateId[id], to = from && target.blocksByName[from.name]
    let result = from?.boundingBox === 'empty' ? 0 : target.blocksByName.stone.defaultState
    if (to) {
      if (JSON.stringify(from.states) === JSON.stringify(to.states)) result = to.minStateId + id - from.minStateId
      else {
        const properties = SourceBlock.fromStateId(id, 0).getProperties()
        const defaults = TargetBlock.fromStateId(to.defaultState, 0).getProperties()
        for (const property of to.states || []) {
          const value = properties[property.name]
          if (value !== undefined && (!property.values || property.values.includes(String(value)))) defaults[property.name] = value
        }
        result = TargetBlock.fromProperties(to.id, defaults, 0).stateId
        if (!(result >= to.minStateId && result <= to.maxStateId)) result = to.defaultState
      }
    }
    states.set(id, result)
    return result
  }
  function biome (id) {
    if (!biomes.has(id)) biomes.set(id, (target.biomesByName[source.biomes[id]?.name] || target.biomesByName.plains).id)
    return biomes.get(id)
  }
  function remap (json, lookup) {
    const p = JSON.parse(json)
    if (p.type === 'single') p.value = lookup(p.value)
    else if (p.type === 'indirect') p.palette = p.palette.map(lookup)
    else if (p.type === 'direct') {
      // Some chunk library versions lose the contents of a direct palette on JSON import.
      const values = Packed.fromJson(p.data).toArray().map(lookup)
      const palette = [...new Set(values)], index = new Map(palette.map((v, i) => [v, i]))
      const packed = new Packed({ bitsPerValue: Math.max(1, Math.ceil(Math.log2(palette.length))), capacity: values.length })
      values.forEach((v, i) => packed.set(i, index.get(v)))
      return JSON.stringify({ type: 'indirect', palette, data: packed.toJson(), maxBits: 16, maxBitsPerBlock: 16 })
    }
    return JSON.stringify(p)
  }
  function column (json, base) {
    const data = JSON.parse(json)
    if (!Array.isArray(data.biomes) || !Array.isArray(data.sections)) return json
    // The viewer meshes sixteen sections starting at zero. Translate the region
    // around the player into that space, including negative or high terrain.
    if (Number.isFinite(base) && Number.isFinite(data.minY)) {
      const first = (base - data.minY) / 16
      const count = Math.min(16, data.sections.length - first)
      data.sections = data.sections.slice(first, first + count)
      data.biomes = data.biomes.slice(first, first + count)
      data.minY = 0
      data.worldHeight = count * 16
      for (const key of ['skyLightSections', 'blockLightSections']) {
        data[key] = data[key].slice(first, first + count + 2)
      }
      for (const key of ['skyLightMask', 'blockLightMask', 'emptySkyLightMask', 'emptyBlockLightMask']) {
        const original = Packed.fromLongArray(data[key], 1)
        const shifted = new Packed({bitsPerValue:1,capacity:count+2})
        for (let i = 0; i < count + 2; i++) shifted.set(i, original.get(first + i))
        data[key] = shifted.toLongArray()
      }
      data.blockEntities = {}
    }
    data.sections = data.sections.map(s => {
      const section = JSON.parse(s)
      section.data = remap(section.data, state)
      return JSON.stringify(section)
    })
    data.biomes = data.biomes.map(s => remap(s, biome))
    return JSON.stringify(data)
  }
  return { state, column }
}

function executable () {
  return [process.env.CARDINAL_CHROMIUM, process.env.PROGRAMFILES && path.join(process.env.PROGRAMFILES, 'Google/Chrome/Application/chrome.exe'),
    process.env['ProgramFiles(x86)'] && path.join(process.env['ProgramFiles(x86)'], 'Microsoft/Edge/Application/msedge.exe'),
    '/usr/bin/chromium', '/usr/bin/google-chrome', '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome']
    .find(p => p && existsSync(p))
}

class ChunkEye {
  constructor (bot, report) {
    this.bot = bot
    this.report = report
    this.assets = getVersion(bot.version)
    this.closed = false
    this.lastAttempt = 0
    this.lastCapture = 0
    this.base = this.verticalBase()
  }

  verticalBase () {
    const y = this.bot.entity.position.y
    const min = this.bot.game.minY || 0
    const top = min + (this.bot.game.height || 256)
    return Math.max(min, Math.min(top - 256, Math.floor((y - 112) / 16) * 16))
  }

  needsRecenter () {
    const y = this.bot.entity.position.y - this.base
    return (y < 20 || y > 236) && this.verticalBase() !== this.base
  }

  async open () {
    if (!this.assets || !executable()) throw Error('A supported asset pack and Chrome or Edge are required.')
    const app = require('express')()
    const prefix = '/' + randomBytes(18).toString('hex')
    require('prismarine-viewer/lib/common').setupRoutes(app, prefix)
    const server = this.server = createServer(app)
    const io = this.io = new (require('socket.io').Server)(server, { path: prefix + '/socket.io', serveClient: false })
    const bot = this.bot, mapping = palettes(bot.registry, this.assets)
    io.on('connection', socket => {
      if (this.closed || this.socket) return socket.disconnect(true)
      this.socket = socket
      const emitter = new EventEmitter()
      const view = this.view = new WorldView(bot.world, 4, bot.entity.position, emitter)
      for (const event of ['loadChunk', 'unloadChunk', 'entity', 'blockUpdate']) {
        emitter.on(event, packet => {
          if (this.closed || socket.disconnected) return
          if (event === 'loadChunk') packet = { ...packet, chunk: mapping.column(packet.chunk, this.base) }
          if (event === 'blockUpdate') packet = { ...packet, pos:packet.pos.offset(0,-this.base,0), stateId: mapping.state(packet.stateId) }
          if (event === 'entity') {
            if (packet.id===bot.entity.id) return
            if (bot.entities?.[packet.id]?.metadata?.[0] & 0x20) packet = {id:packet.id, delete:true}
            else if (packet.pos) packet = {...packet,pos:packet.pos.offset(0,-this.base,0)}
          }
          socket.emit(event, packet)
        })
      }
      socket.emit('version', this.assets)
      view.listenToBot(bot)
      view.init(bot.entity.position).catch(e => this.error(e))
      socket.on('disconnect', () => {
        view.removeListenersFromBot(bot)
        if (this.view === view) { this.view = null; this.socket = null }
      })
    })
    await new Promise((resolve, reject) => { server.once('error', reject); server.listen(0, '127.0.0.1', resolve) })
    const origin = 'http://127.0.0.1:' + server.address().port
    const browser = await require('puppeteer-core').launch({ executablePath: executable(), headless: true, pipe: true,
      args: ['--disable-background-timer-throttling', '--disable-renderer-backgrounding', '--disable-background-networking',
        '--enable-unsafe-swiftshader', '--disable-extensions'] })
    if (this.closed) { await browser.close(); return }
    this.browser = browser
    const page = this.page = await browser.newPage()
    await page.setViewport({ width: 1920, height: 1080, deviceScaleFactor: 1 })
    await page.setRequestInterception(true)
    page.on('request', req => {
      if (req.url().startsWith(origin + '/') || req.url().startsWith('data:') || req.url().startsWith('blob:')) req.continue().catch(() => {})
      else req.abort().catch(() => {})
    })
    page.on('pageerror', e => this.error(e))
    await page.evaluateOnNewDocument(() => {
      const request = window.requestAnimationFrame.bind(window)
      // The brain samples at about one exposure per second. Keep the mesh and
      // entity animation current without competing with inference at monitor FPS.
      window.requestAnimationFrame = cb => setTimeout(() => request(cb), 100)
    })
    await page.goto(origin + prefix + '/', { waitUntil: 'domcontentloaded', timeout: 30000 })
    await page.evaluate(() => {
      const previous = THREE.Scene.prototype.onBeforeRender
      THREE.Scene.prototype.onBeforeRender = function (renderer, scene, camera, ...args) {
        if (camera.isPerspectiveCamera) window.eyeScene = { renderer, scene, camera }
        return previous.call(this, renderer, scene, camera, ...args)
      }
    })
    this.running = true
  }

  error (error) {
    const message = String(error?.message || error).slice(0, 140)
    if (!this.closed && message !== this.lastError) { this.lastError = message; this.report(message) }
  }

  async capture (world) {
    const bot = this.bot, e = bot.entity, pos = e.position.clone(), eye = pos.offset(0, e.eyeHeight || e.height * .9 || 1.62, 0)
    const yaw = e.yaw, pitch = e.pitch, view = this.view
    if (!view || !this.socket || !Number.isFinite(yaw + pitch)) return
    await view.updatePosition(pos)
    if (!view.loadedChunks[(Math.floor(pos.x / 16) * 16) + ',' + (Math.floor(pos.z / 16) * 16)]) return
    this.socket.emit('position', { pos: eye.offset(0, -1.6 - this.base, 0), yaw, pitch })
    // Render synchronously at the sampled eye pose; the UI's normal tween is for spectators.
    const data = await this.page.evaluate(({ xyz, yaw, pitch }) => {
      if (!window.eyeScene) return null
      const { renderer, scene, camera } = window.eyeScene
      if (!scene.children.some(m => m.isMesh && m.geometry.attributes.position?.count && m.material.map?.image)) return null
      camera.position.fromArray(xyz)
      camera.rotation.set(pitch, yaw, 0, 'YXZ')
      renderer.render(scene, camera)
      const canvas = renderer.domElement
      const small = document.createElement('canvas')
      small.width = 24; small.height = 16
      const ctx = small.getContext('2d', { willReadFrequently: true })
      ctx.drawImage(canvas, 0, 0, 24, 16)
      const bytes = ctx.getImageData(0, 0, 24, 16).data
      const rgb = Array.from(bytes).filter((_, i) => i % 4 !== 3)
      return { jpeg: canvas.toDataURL('image/jpeg', .92).split(',')[1], rgb }
    }, { xyz: eye.offset(0,-this.base,0).toArray(), yaw, pitch })
    if (this.closed || !data?.jpeg || this.bot.game.dimension !== world) return
    const head = 180 - yaw * 180 / Math.PI, tilt = -pitch * 180 / Math.PI
    this.latest = { time: Date.now(), world, eye: eye.toArray(), yaw: head, pitch: tilt, data: data.jpeg, rgb: Buffer.from(data.rgb).toString('base64') }
    if (!this.sawFrame) { this.sawFrame = true; this.report('Rendering live terrain at 1920 × 1080') }
  }

  take (tick) {
    if (this.closed) return {}
    const now = Date.now(), world = this.bot.game.dimension
    if (!this.busy && (!this.running ? now - this.lastAttempt >= 15000 : now - this.lastCapture >= 800)) {
      this.busy = true
      if (!this.running) this.lastAttempt = now
      this.lastCapture = now
      const job = this.running ? this.capture(world) : this.open()
      job.catch(async e => { this.error(e); await this.dispose() }).finally(() => { this.busy = false })
    }
    const v = this.latest
    this.latest = null
    if (!v || v.world !== world || now - v.time > 2300) return {}
    const e = this.bot.entity, yaw = 180 - e.yaw * 180 / Math.PI, pitch = -e.pitch * 180 / Math.PI
    if (Math.abs(((yaw - v.yaw) % 360 + 540) % 360 - 180) > 15 || Math.abs(pitch - v.pitch) > 12 ||
        Math.hypot(e.position.x - v.eye[0], e.position.z - v.eye[2]) > 1) return {}
    return { eye_jpeg: { source: 'multiplayer chunk renderer', assets: this.assets, data: v.data, eye: v.eye, yaw: v.yaw, pitch: v.pitch },
      retina: { tick, width: 24, height: 16, rgb: v.rgb, yaw: v.yaw, pitch: v.pitch } }
  }

  async dispose () {
    this.running = false
    this.latest = null
    const { browser, io, server } = this
    this.browser = this.page = this.io = this.server = null
    if (io) io.close()
    if (server?.listening) server.close()
    if (browser) await browser.close().catch(() => {})
  }

  close () { this.closed = true; return this.dispose() }
}

module.exports = { ChunkEye, palettes }
