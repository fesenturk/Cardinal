'use strict'

// A player-directed help visit. This client has no resident controller or action loop.
const fs = require('node:fs/promises')
const path = require('node:path')
const { setTimeout: delay } = require('node:timers/promises')
const protocol = require('minecraft-protocol')
const { requireIsolatedNetwork } = require('./network_policy')
const { authenticate, checkProfile, chooseVersion } = require('./client')

const servers = require('./roleplay_servers.json')

function clean (value) {
  return value.replace(/§[0-9a-fk-orx]/gi, '').replace(/[\x00-\x08\x0b-\x1f\x7f]/g, '').trim()
}

function pageCount (lines) {
  for (const line of lines) {
    const match = line.match(/(?:page\s+|\[|\()\s*\d+\s*(?:of|\/)\s*(\d+)/i)
    if (match) return Number(match[1])
  }
  return 1
}

function helpRoots (packet) {
  const children = packet.nodes?.[packet.rootIndex]?.children || []
  return children.map(i => packet.nodes[i]?.extraNodeData?.name)
    .filter(name => /^(?:help|chat|channel|channels|helpguide|guide|tutorial|rules|wiki|walkthrough)$/i.test(name))
}

// These forms come from the command tree sent to this particular logged-in profile.
// Follow children only. A redirect can point back to the root or refer to an alias.
function advertisedSyntax (packet) {
  const nodes = packet.nodes || []
  const forms = new Set()
  function walk (index, parts, parents) {
    const node = nodes[index]
    if (!node || parents.has(index) || parents.size > 16 || forms.size >= 2000) return
    const data = node.extraNodeData
    if (!data?.name) return
    const term = node.flags.command_node_type === 2 ? '<' + data.name + '>' : data.name
    const path = [...parts, term]
    if (node.flags.has_command || !node.children?.length) forms.add('/' + path.join(' '))
    const visited = new Set(parents).add(index)
    for (const child of node.children || []) walk(child, path, visited)
  }
  for (const index of nodes[packet.rootIndex]?.children || []) walk(index, [], new Set())
  return [...forms].sort()
}

function helpLinks (component) {
  const commands = new Set()
  function scan (node) {
    if (!node || typeof node !== 'object') return
    const click = node.click_event || node.clickEvent
    const value = click?.command || click?.value
    if (['run_command', 'suggest_command'].includes(click?.action) &&
        typeof value === 'string' && /^\/help(?: [a-z0-9][a-z0-9 -]{0,50})?$/i.test(value)) commands.add(value.toLowerCase())
    for (const child of [...(Array.isArray(node) ? node : []), ...(node.extra || []), ...(node.with || [])]) scan(child)
  }
  scan(component)
  return [...commands]
}

function indexTopics (lines) {
  if (!lines.some(line => /available help topics/i.test(line))) return []
  return lines.filter(line => /^(?:\[[a-z -]+\]\s*)+$/i.test(line))
    .flatMap(line => [...line.matchAll(/\[([a-z][a-z -]{0,40})\]/gi)].map(m => '/help ' + m[1].toLowerCase()))
}

function personaMenu (client, Chat) {
  const menus = []
  let window
  const label = component => clean(Chat.fromNotch(component).toString()).slice(0, 220)
  client.on('open_window', packet => {
    window = { id: packet.windowId, title: label(packet.windowTitle), slots: new Map() }
    menus.push(window)
  })
  function setSlot (index, item) {
    const info = item?.components || []
    const name = info.find(c => c.type === 'custom_name') || info.find(c => c.type === 'item_name')
    const lore = info.find(c => c.type === 'lore')
    if (!name && !lore) { window.slots.delete(index); return }
    window.slots.set(index, { slot: index, name: name ? label(name.data) : '',
      lore: Array.isArray(lore?.data) ? lore.data.slice(0, 12).map(label).filter(Boolean) : [] })
  }
  client.on('window_items', packet => {
    if (!window || packet.windowId !== window.id) return
    // Server container slots precede the 36 carried player inventory slots.
    window.size = Math.max(0, packet.items.length - 36)
    window.slots.clear()
    for (let i = 0; i < window.size; i++) setSlot(i, packet.items[i])
  })
  client.on('set_slot', packet => {
    if (window && packet.windowId === window.id && packet.slot >= 0 && packet.slot < window.size) setSlot(packet.slot, packet.item)
  })
  client.on('close_window', () => { window = undefined })
  return () => menus.map(m => ({ title: m.title, slots: [...m.slots.values()].filter(s => s.name || s.lore.length) }))
}

async function visit (account, server = 'lotc', notify = () => {}, purpose = 'help', edit = null) {
  if (!/^[a-z0-9_]{1,16}$/i.test(account)) throw Error('Choose a licensed Java profile.')
  if (!Object.hasOwn(servers, server)) throw Error('Choose lotc or fables.')
  const character = purpose === 'character'
  if (character && server !== 'lotc') throw Error('The persona card is specific to Lord of the Craft.')
  const { host, commands } = servers[server]
  const record = { host, account, time: new Date().toISOString(), phase: 'checking', commands: [], responses: [] }
  let client, ended = false, capture = null
  try {
    const ping = await protocol.ping({ host, port: 25565, closeTimeout: 7000, noPongTimeout: 1200 })
    record.advertised = ping.version
    record.version = chooseVersion(ping.version.protocol)
    const signed = await authenticate(account, notify)
    record.phase = 'joining'
    notify(character ? { phase: 'checking_character', message: 'Reading the signed-in profile’s own persona card and menu.' }
      : { phase: 'reading_help', message: 'Joining to read server help.' })
    const Chat = require('prismarine-chat')(record.version)
    client = protocol.createClient({ ...signed.options, host, version: record.version, hideErrors: true })
    const menus = character ? personaMenu(client, Chat) : null
    record.states = []
    record.handshake = []
    client.on('state', state => record.states.push(state))
    client.on('packet', (_, meta) => {
      if (!['play','status'].includes(meta.state) && !record.handshake.includes(meta.name)) record.handshake.push(meta.name)
    })
    function fail (reason) { if (!ended) { record.error = clean(String(reason)).slice(0, 550); ended = true } }
    client.on('error', e => fail(e.message))
    const disconnected = p => fail(Chat.fromNotch(p.reason).toString() || 'Server declined the visit.')
    client.on('kick_disconnect', disconnected)
    client.on('disconnect', disconnected)
    client.on('end', reason => fail(reason || 'Guest session ended.'))
    client.on('declare_commands', packet => {
      if (character) return
      record.commands = helpRoots(packet)
      record.advertisedSyntax = advertisedSyntax(packet)
    })
    const resourcePack = packet => {
      record.resourcePack = packet.forced ? 'required' : 'optional'
      // A text-only visitor can decline an optional asset pack just as a player can.
      // Always answer during configuration; the server is waiting for the decision.
      client.write('resource_pack_receive', { uuid: packet.uuid, hash: packet.hash, result: 1 })
      if (packet.forced) fail('The server requires a graphical client with its resource pack loaded.')
    }
    client.on('add_resource_pack', resourcePack)
    client.on('resource_pack_send', resourcePack)
    client.on('position', packet => client.write('teleport_confirm', { teleportId: packet.teleportId }))
    client.on('systemChat', ({ formattedMessage, positionId }) => {
      if (!capture || positionId !== 1) return
      const component = Chat.fromNotch(formattedMessage)
      const lines = clean(component.toString()).split('\n').map(clean).filter(Boolean)
      if (lines.some(line => /latest news|^• \[Link\]/i.test(line))) return
      for (const line of lines) {
        // Plugin room traffic can also arrive as system chat. Keep help output only.
        if (/^(?:<[^>]+>|\[(?:OOC|RP|WS|G|LOOC|Wandering Soul|Help)\]\s+[^:]{1,45}:)/i.test(line)) continue
        if (capture.lines.length < 400) capture.lines.push(line)
        else capture.truncated = true
      }
      for (const link of helpLinks(component.json)) if (!capture.helpLinks.includes(link)) capture.helpLinks.push(link)
    })
    let spawned = false
    client.once('login', packet => {
      try {
        checkProfile({ name: client.username, id: client.uuid }, account, signed.profile.id)
        if (character) record.gameMode = packet.worldState?.gamemode ?? packet.gameMode
        spawned = true
      }
      catch (e) { fail(e.message) }
    })
    const deadline = Date.now() + 45000
    while (!spawned && !ended && Date.now() < deadline) await delay(120)
    if (!spawned || ended) throw Error(record.error || 'Guest lobby timed out during ' + (client.state || 'login') + '.')
    record.joined = true
    await delay(1400)
    async function read (command) {
      if (ended) throw Error(record.error)
      const response = { command, lines: [], helpLinks: [] }
      capture = response
      record.responses.push(response)
      client.chat(command)
      await delay(1750)
      if (!response.lines.length && !ended) await delay(1400)
      capture = null
      if (ended) throw Error(record.error)
      return response.lines
    }
    if (character) {
      let cardLines = await read('/card ' + signed.profile.name)
      if (edit) {
        const { readCard } = require('./lotc_persona')
        const before = readCard(cardLines, signed.profile.name)
        if (!before || before.number !== edit.number) throw Error('The selected character does not match the requested persona number.')
        if (!/^[\p{L}][\p{L} '-]{0,30}$/u.test(edit.name) || !/^[^\r\n\x00-\x1f]{1,200}$/u.test(edit.bio)) throw Error('Invalid character name or biography.')
        const ownCard = () => read('/card ' + signed.profile.name)
        const cleanBio = lines => {
          const index = lines.findIndex(line => /^(?:description|biography|bio|info):/i.test(line))
          if (index < 0) return ''
          const parts = [lines[index].replace(/^[^:]+:\s*/, '')]
          for (const line of lines.slice(index + 1)) {
            if (/^~|^[\w ()-]{1,28}:|^[-=]{3}|^https?:|^click /i.test(line) || /[“”<>]/.test(line)) break
            parts.push(line)
          }
          return parts.join(' ').replace(/\s+/g,' ').trim()
        }
        const beforeBio = cleanBio(cardLines)
        record.edit = { number: before.number, before: before.name, beforeBio, requested: edit.name, bio: edit.bio }
        if (before.name !== edit.name) {
          const reply = await read('/persona name ' + edit.name)
          cardLines = await ownCard()
          if (readCard(cardLines, signed.profile.name)?.name !== edit.name) throw Error('Rename was not confirmed. ' + reply.slice(0,1).join(' ').slice(0,150))
        }
        if (!cardLines.join(' ').replace(/\s+/g,' ').includes(edit.bio)) {
          if (beforeBio && !/^(?:none|n\/a|not set|no description)[.!]?$/i.test(beforeBio)) await read('/persona clearinfo')
          const reply = await read('/persona addinfo ' + edit.bio)
          cardLines = await ownCard()
          if (!cardLines.join(' ').replace(/\s+/g,' ').includes(edit.bio)) throw Error('Biography was not confirmed on the card. ' + reply.slice(0,1).join(' ').slice(0,150))
        }
        if (readCard(cardLines, signed.profile.name)?.number !== edit.number) throw Error('Unexpected card in final verification.')
        record.edit.verified = true
      }
      record.persona = require('./lotc_persona').readCard(cardLines, signed.profile.name)
      await read('/menu')
      const name = record.persona?.name
      record.selected = Boolean(name && menus().some(m => m.slots.some(s => s.name === name && s.lore.includes('Selected!'))))
      // The full account menu also contains billing and linked service identifiers.
      record.responses = record.responses.map(r => ({ command: r.command, lines: r.lines.filter(line =>
        /^(?:~+ ?Persona#|Name:|Race:|Gender:)|you (?:are not|do not have|don't have|need to).*(?:persona|whitelist)/i.test(line) || (edit && line.includes(edit.bio))) }))
      record.phase = 'character_checked'
      return record
    }
    const queue = [...commands]
    if (server === 'fables') {
      for (const name of ['chat','guide','tutorial','rules'].filter(name => record.commands.includes(name))) queue.push('/help ' + name)
    }
    const seen = new Set()
    for (let i = 0; i < queue.length; i++) {
      const command = queue[i]
      if (seen.has(command)) continue
      if (seen.size === 200) { record.remainingTopics = queue.slice(i).filter(c => !seen.has(c)); break }
      seen.add(command)
      const lines = await read(command)
      const denied = lines.find(line => /spectators cannot execute any command/i.test(line))
      if (denied) { record.accessNotice = denied; break }
      if (!command.startsWith('/help')) continue
      const links = record.responses.at(-1).helpLinks
      queue.push(...(links.length ? links : indexTopics(lines)))
      if (!/ \d+$/.test(command)) {
        const pages = pageCount(lines)
        for (let n = 2; n <= Math.min(pages, 200); n++) queue.push(command + ' ' + n)
        if (pages > 200) record.paginationStopped = 201
      }
    }
    record.phase = record.accessNotice ? 'spectator_restricted'
      : record.responses.some(r => r.lines.length) ? 'help_read' : 'no_help_output'
  } catch (e) {
    record.phase = 'unavailable'
    record.error = clean(e.message).slice(0, 550)
    if (edit) record.responses = []
  } finally {
    ended = true
    if (client) client.end()
  }
  return record
}

async function collect (account, server, notify, purpose = 'help', edit = null) {
  requireIsolatedNetwork()
  const record = await visit(account, server, notify, purpose, edit)
  const directory = path.resolve(__dirname, '../../artifacts/cardinal-minecraft')
  await fs.mkdir(directory, { recursive: true })
  const save = async name => {
    const file = path.join(directory, server + name + '.json')
    const pending = file + '.' + require('node:crypto').randomUUID() + '.tmp'
    try {
      await fs.writeFile(pending, JSON.stringify(record, null, 2) + '\n', 'utf8')
      await fs.rename(pending, file)
    } finally { await fs.rm(pending, { force: true }) }
  }
  if (edit) await save('-persona-edit-' + account.toLowerCase())
  if (purpose === 'character') {
    if (record.phase === 'character_checked') await save('-character-' + account.toLowerCase())
  }
  else {
    await save('-guest-visit')
    if (record.phase === 'help_read') await save('-guest-help')
  }
  return record
}

if (require.main === module) {
  const edit = process.argv[4] === 'edit-persona' ? { number:process.argv[5],name:process.argv[6],bio:process.argv[7] } : null
  collect(process.argv[2] || '', process.argv[3] || 'lotc', row => console.log('CARDINAL ' + JSON.stringify({ phase: row.phase })), edit ? 'character' : process.argv[4], edit).then(record => {
    console.log(JSON.stringify({ phase: record.phase, version: record.version, joined: !!record.joined,
      error: record.error, commands: record.commands, responses: record.responses.map(r => [r.command, r.lines.length]) }))
    process.exit(record.joined && record.phase !== 'unavailable' ? 0 : 1)
  }).catch(e => { console.error(e.message); process.exit(1) })
}

module.exports = { collect, pageCount, helpRoots, helpLinks, indexTopics, advertisedSyntax }
