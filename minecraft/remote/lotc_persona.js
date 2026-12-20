'use strict'

const host = 'mc.lotc.co'
const isLotc = address => String(address).toLowerCase().replace(/\.(?=:|$)/, '').replace(/:25565$/, '') === host

function readCard (lines, account) {
  const heading = /^~*\s*Persona\s*#(\d+)\s+of\s+([A-Za-z0-9_]{1,16})\s*~*$/i
  const index = lines.findIndex(line => heading.test(line))
  if (index < 0) return null
  const [, number, owner] = heading.exec(lines[index])
  if (owner.toLowerCase() !== account.toLowerCase()) return null
  const card = { number, account: owner }
  for (const line of lines.slice(index + 1, index + 16)) {
    if (heading.test(line)) break
    const field = /^(Name|Race|Gender):\s*(.{1,64})$/i.exec(line)
    if (field) card[field[1].toLowerCase()] = field[2].trim()
  }
  return card.name ? card : null
}

function activePersona (bot, account) {
  return new Promise((resolve, reject) => {
    const lines = []
    let settle
    const timer = setTimeout(() => finish(null, 'The server did not return a selected persona for ' + account + '.'), 9000)
    function finish (card, error) {
      clearTimeout(timer)
      clearTimeout(settle)
      bot.removeListener('message', message)
      bot.removeListener('end', end)
      if (error) reject(Error(error))
      else resolve(card)
    }
    function end () { finish(null, 'The connection ended during the persona lookup.') }
    function message (msg, position) {
      if (position !== 'system') return
      lines.push(...msg.toString().replace(/§[0-9a-fk-orx]/gi, '').split('\n').map(s => s.trim()))
      if (lines.length > 64) lines.splice(0, lines.length - 64)
      const card = readCard(lines, account)
      if (card?.race) finish(card)
      else if (card) { clearTimeout(settle); settle = setTimeout(() => finish(readCard(lines, account)), 350) }
    }
    bot.on('message', message)
    bot.once('end', end)
    try { bot.chat('/card ' + account) } catch (e) { finish(null, e.message) }
  })
}

module.exports = { isLotc, readCard, activePersona }
