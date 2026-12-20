'use strict'

const fs = require('node:fs')
const net = require('node:net')
const path = require('node:path')
const { spawn } = require('node:child_process')
const { createInterface } = require('node:readline')
const { once } = require('node:events')
const fetchViaAgent = require('node-fetch')
const { HttpsProxyAgent } = require('https-proxy-agent')
const { requireIsolatedNetwork } = require('./network_policy')

const host = 'talonworld.xyz'
const port = 25888
const address = host + ':' + port
const authHosts = new Set(['login.live.com', 'login.microsoftonline.com', 'api.minecraftservices.com',
  'device.auth.xboxlive.com', 'title.auth.xboxlive.com', 'user.auth.xboxlive.com',
  'xsts.auth.xboxlive.com', 'sisu.xboxlive.com'])
const active = new WeakSet()
// Only the desktop supervisor supplies this credential. Never pass it to Java or other children.
let desktopDescriptor = process.env.CARDINAL_DESKTOP_TALON
delete process.env.CARDINAL_DESKTOP_TALON
const desktopManaged = desktopDescriptor !== undefined

function requested (options) {
  return options.transport === 'proton_talon' && options.address === address &&
    options.host === host && options.port === port &&
    ['probe', 'authenticate', 'connect'].includes(options.action) &&
    !options.roleplay_profile && !options.approved_roleplay_account
}

function requireActive (tunnel) {
  if (!active.has(tunnel)) requireIsolatedNetwork()
}

function validPort (value) { return Number.isInteger(value) && value > 0 && value < 65536 }

function validateReady (row) {
  if (row?.phase !== 'ready' || !validPort(row.game_port) || !validPort(row.proxy_port) ||
      row.game_port === row.proxy_port || typeof row.proxy_token !== 'string' || !/^[a-f0-9]{64}$/.test(row.proxy_token)) {
    throw Error('The private Talon tunnel could not start.')
  }
}

async function open (options, signal) {
  if (!requested(options) || signal.aborted) requireIsolatedNetwork()
  if (desktopManaged) {
    let row
    try { row = JSON.parse(desktopDescriptor) } catch { throw Error('Invalid private Talon tunnel descriptor.') }
    finally { desktopDescriptor = undefined }
    validateReady(row)
    let finish
    const ended = new Promise(resolve => { finish = resolve })
    const tunnel = Object.freeze({ gamePort: row.game_port, proxyPort: row.proxy_port,
      proxyToken: row.proxy_token, ended, close })
    function close () {
      signal.removeEventListener('abort', close)
      active.delete(tunnel)
      finish()
    }
    signal.addEventListener('abort', close, { once: true })
    active.add(tunnel)
    return tunnel
  }
  const executable = path.resolve(__dirname, '../../artifacts/cardinal-minecraft/talon-tunnel/cardinal-talon-tunnel.exe')
  const profile = path.join(process.env.LOCALAPPDATA || '', 'Cardinal', 'Network', 'proton.conf')
  if (!path.isAbsolute(profile) || !fs.existsSync(profile)) throw Error('Add a local Proton WireGuard profile in Cardinal Manager first.')
  if (!fs.existsSync(executable)) throw Error('Build the Cardinal Talon tunnel before connecting.')
  const child = spawn(executable, [], { windowsHide: true, stdio: ['pipe','pipe','ignore'] })
  child.stdin.on('error', () => {})
  const lines = createInterface({ input: child.stdout })
  function stop () {
    child.stdin.end()
    const timer = setTimeout(() => { if (child.exitCode === null) child.kill() }, 1500)
    timer.unref()
  }
  signal.addEventListener('abort', stop, { once: true })
  let timer, tunnel
  const ended = new Promise(resolve => {
    const complete = () => {
      signal.removeEventListener('abort', stop)
      if (tunnel) active.delete(tunnel)
      resolve()
    }
    child.once('exit', complete)
    child.once('error', complete)
  })
  try {
    const started = once(lines, 'line')
    child.stdin.write(JSON.stringify({ profile }) + '\n')
    const [first] = await Promise.race([started,
      ended.then(() => { throw Error('Cardinal’s private Talon tunnel stopped during startup.') }),
      new Promise((resolve, reject) => { timer = setTimeout(() => reject(Error('The private Talon tunnel timed out.')), 30000) })])
    const row = JSON.parse(first)
    validateReady(row)
    if (signal.aborted || child.exitCode !== null) throw Error('Talon connection cancelled.')
    tunnel = Object.freeze({ gamePort: row.game_port, proxyPort: row.proxy_port,
      proxyToken: row.proxy_token, ended, close: stop })
    active.add(tunnel)
    return tunnel
  } catch (error) {
    stop()
    throw error instanceof SyntaxError ? Error('Invalid Talon tunnel startup response.') : error
  } finally {
    clearTimeout(timer)
    lines.close()
  }
}

function pingSettings (tunnel) {
  requireActive(tunnel)
  return { host, port, closeTimeout: 11000, noPongTimeout: 1000,
    connect (client) {
      requireActive(tunnel)
      client.setSocket(net.connect(tunnel.gamePort, '127.0.0.1'))
    } }
}

function authFetch (tunnel) {
  requireActive(tunnel)
  const credential = Buffer.from('cardinal:' + tunnel.proxyToken).toString('base64')
  const agent = new HttpsProxyAgent('http://127.0.0.1:' + tunnel.proxyPort,
    { headers: { 'Proxy-Authorization': 'Basic ' + credential } })
  return async (input, options = {}) => {
    requireActive(tunnel)
    const url = new URL(input)
    if (url.protocol !== 'https:' || url.username || url.password || url.port || !authHosts.has(url.hostname)) {
      throw Error('The requested sign-in endpoint is outside the Talon tunnel.')
    }
    return fetchViaAgent(url, { ...options, agent, redirect: 'error', timeout: 20000 })
  }
}

module.exports = { address, requested, requireActive, validateReady, open, pingSettings, authFetch }
