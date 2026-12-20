'use strict'

// The channel grammar operates on the wire. The model produces ordinary speech.
const profiles = require('./roleplay_servers.json')
const volumes = new Map([['rp', 'ic'], ['ic', 'ic'], ['w', 'w'], ['whisper', 'w'], ['q', 'q'], ['quiet', 'q'], ['s', 's'], ['shout', 's']])
const oocTags = new Map([['ooc','ooc'],['global ooc','ooc'],['looc','looc'],['l-ooc','looc'],['local ooc','looc']])
const isOoc = channel => channel==='looc' || channel==='ooc'

function speechContent (text) {
  const line=String(text ?? '').trim()
  // A model can supply its own outer quotes. The server receives exactly one enclosing pair.
  const quoted=/^(?:"([^"]*)"|“([^”]*)”)$/su.exec(line)
  return (quoted ? quoted[1] ?? quoted[2] : line).replace(/["“”]/g, '’')
}

function roleplayParts (profile, text, limit, split) {
  if(profile!=='lotc')return split(speechContent(text),limit)
  const draft=String(text).trim(),parts=[]
  const spoken=words=>parts.push(...split(speechContent(words),limit))
  let start=0
  // A standalone stage direction is a local emote. Asterisks inside a spoken sentence are emphasis.
  for(const emote of draft.matchAll(/(?:^|\n\s*|(?<=[.!?…”"])\s+)\*([^*\r\n]+)\*(?=\s|$)/gu)){
    spoken(draft.slice(start,emote.index))
    for(const part of split(emote[1],Math.min(173,limit-2)))parts.push('*'+part+'*')
    start=emote.index+emote[0].length
  }
  spoken(draft.slice(start))
  return parts
}

function wireSpeech (profile, words, volume = 'ic') {
  if (profile==='lotc' && isOoc(volume)) return '#'+volume+' '+words
  if (!Object.hasOwn(profiles, profile) || !['ic', 'w', 'q', 's'].includes(volume)) throw Error('Unknown roleplay channel.')
  // Keep a model's quotation inside the outer speech span and prevent prefixes in its text from changing channels.
  const gesture = profile === 'lotc' && /^\*([^*\r\n]{1,175})\*$/.exec(words)
  const speech = gesture ? '*' + gesture[1].replace(/["“”]/g, '’') : '"' + speechContent(words) + '"'
  if (volume !== 'ic') return '#' + volume + ' ' + speech
  return profile === 'lotc' ? '#rp ' + speech : speech
}

function unquote (text) {
  return /^["“][\s\S]*["”]$/.test(text) ? text.slice(1, -1) : text
}

// A server can deliver nearby speech before the tab list identifies its speaker.
// Such lines are observations only. They never authorize a reply to an account.
function localObservation (text) {
  const ooc = /^\[(?:LOOC|L-OOC|Local OOC)\]\s*(?:\[[^\]\n]{1,24}\]\s*)*([\w]{1,16}):\s+(.+)$/iu.exec(text)
  if (ooc) return { channel:'looc', author:ooc[1], body:ooc[2] }
  if (/^\[(?:OOC|Global(?: OOC)?|PM|DM|MSG|Help|Trade|W|Whisper|Q|Quiet|S|Shout)\]/i.test(text)) return null
  const rp = /^(?:\[[^\]\n]{1,24}\]\s*)*([^:[\]<>“”"\n]{1,64}):\s*["“](.+)["”]$/u.exec(text)
  return rp && { channel:'public', author:rp[1], body:rp[2] }
}

function authorAccount (message, author) {
  // The character name in the server's prefix can link to its owner's card.
  // Stop at the prefix boundary. A clickable name in the words spoken has no authority.
  let left = author.length, owner
  function visit (node, inherited) {
    if (!node || left <= 0) return
    if (Array.isArray(node)) { for (const child of node) visit(child, inherited); return }
    const click = node.click_event || node.clickEvent || inherited
    const value = typeof node === 'string' ? node : node.text || ''
    if (value && left > 0) {
      const match = /^\/(?:card|view|(?:persona|p) (?:card|view)) ([a-z0-9_]{1,16})$/i.exec(click?.command || click?.value || '')
      if (match) owner = match[1]
      left -= value.length
    }
    for (const child of node.extra || []) visit(child, click)
  }
  visit(message.json, null)
  return owner
}

function privateMessage (message, own, players, sender) {
  const text=message.toString().replace(/§[0-9A-FK-ORX]/gi,'').trim()
  const arrow=/^(?:\[(?:PM|MSG|DM)\]\s*)?\[?([\w]{1,16})\s*(?:->|→|»|➜)\s*([\w]{1,16})\]?\s*:?\s+(.+)$/iu.exec(text)
  const from=/^(?:\[(?:PM|MSG|DM)\]\s*)?(?:from\s+([\w]{1,16}):\s*|([\w]{1,16}) whispers(?: to you)?:?\s+)(.+)$/iu.exec(text)
  const to=/^(?:\[(?:PM|MSG|DM)\]\s*)?(?:to\s+([\w]{1,16}):\s*|you whisper to ([\w]{1,16}):?\s+)(.+)$/iu.exec(text)
  const mine=name=>[own.toLowerCase(),'me','you'].includes(name.toLowerCase())
  if (arrow && mine(arrow[1])===mine(arrow[2])) return null
  const outgoing=arrow ? mine(arrow[1]) : Boolean(to)
  const row=arrow || from || to
  if (!row) return null
  const other=arrow ? (outgoing?arrow[2]:arrow[1]) : row[1] || row[2]
  const peer=Object.values(players).find(p=>p.username?.toLowerCase()===other.toLowerCase() && p.uuid)
  if (!peer || peer.username.toLowerCase()===own.toLowerCase()) return null
  const source=outgoing ? Object.values(players).find(p=>p.username?.toLowerCase()===own.toLowerCase())?.uuid : peer.uuid
  const uuid=s=>String(s || '').replaceAll('-','').toLowerCase()
  if(sender && !/^0+$/.test(uuid(sender)) && uuid(source)!==uuid(sender))return null
  return {translate:'commands.message.display.'+(outgoing?'outgoing':'incoming'),with:[peer.username,row[3]]}
}

function sceneMessage (message, players, sender, profile = '') {
  // Attribute server channel lines to a unique online account before accepting them.
  // A displayed persona name alone does not identify a player across servers.
  if (!message) return null
  const rendered = message.toString().replace(/§[0-9A-FK-ORX]/gi, '').trim()
  const line = /^\[([^\]]{1,16})\]\s*(.+)$/u.exec(rendered)
  // The live LoTC local channel renders Name: “words” without a channel tag.
  const label=line?.[1].toLowerCase()
  const taggedPersona = line && !volumes.has(label) && profile==='lotc' && localObservation(rendered)?.channel==='public'
  const local = profile === 'lotc' && (!line || taggedPersona)
  if (!line && (!local || /^[[(<]/.test(rendered))) return null
  const volume = local ? 'ic' : volumes.get(label) || (profile==='lotc' && oocTags.get(label))
  if (!volume) return null
  const payload = taggedPersona ? rendered.replace(/^(?:\[[^\]\n]{1,24}\]\s*)+/u,'') : local ? rendered : isOoc(volume) ? line[2].replace(/^(?:\[[^\]\n]{1,24}\]\s*)+/u,'') : line[2]
  const quote = local && /^([^:<>“”"\n]{1,64}):\s*["“](.+)["”]$/u.exec(payload)
  const account = quote ? authorAccount(message, rendered.slice(0,rendered.indexOf(':'))) : null
  const peerNames = Object.values(players || {})
  const matches = []
  for (const player of peerNames) {
    if (!player.username || !player.uuid) continue
    if (account && player.username.toLowerCase() !== account.toLowerCase()) continue
    const aliases = [player.username, player.persona, player.displayName?.toString()].filter(Boolean)
    if (quote && (account || (sender && player.uuid.replaceAll('-', '').toLowerCase() === sender.replaceAll('-', '').toLowerCase()))) aliases.unshift(quote[1])
    const alias = aliases.find(n => payload.toLowerCase().startsWith(n.toLowerCase() + ': ') ||
      payload.toLowerCase().startsWith(n.toLowerCase() + ' '))
    if (!alias) continue
    const suffix = payload.slice(alias.length)
    const body = suffix.replace(/^:\s*|^\s+/, '').trim()
    if (!body || (local && suffix.startsWith(':') && !quote) ||
        (local && !quote && !player.persona && !sender && authorAccount(message, alias)?.toLowerCase() !== player.username.toLowerCase())) continue
    const speaking = suffix.startsWith(':') || /^["“]/.test(body)
    if(isOoc(volume) && !suffix.startsWith(':'))continue
    matches.push({ from: player.username, display:alias, id: player.uuid, volume, text: isOoc(volume) ? body : speaking ? unquote(body) : '*' + body.replace(/^\*|\*$/g,'') + '*' })
  }
  if (matches.length !== 1) return null
  const id = (sender || '').replace(/-/g, '').toLowerCase()
  if (id && !/^0+$/.test(id) && id !== matches[0].id.replace(/-/g, '').toLowerCase()) return null
  return matches[0]
}

function sameUtterance (sent, echoed) {
  // LoTC supplies a full stop on local lines that end without punctuation.
  const normalize = value => value.normalize('NFC').replace(/[‘’]/g, "'").replace(/[“”]/g, '"').replace(/\s+/g, ' ').trim()
  const a = normalize(sent), b = normalize(echoed)
  return a === b || (!/[.!?…*]$/.test(a) && b === a + '.') ||
    (a.startsWith('*') && a.endsWith('*') && b === a.slice(0, -1) + '.*')
}

module.exports = { wireSpeech, speechContent, roleplayParts, sceneMessage, sameUtterance, isOoc, privateMessage, localObservation }
