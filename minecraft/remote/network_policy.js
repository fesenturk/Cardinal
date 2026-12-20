'use strict'

const { isIPv4, isIPv6 } = require('node:net')

const blocked = 'External multiplayer and account sign-in are blocked on this PC. A separate network has not been configured.'

// This host has no isolated outbound route. Pass only the literal loopback
// endpoint to the protocol library, so even localhost never triggers a lookup.
function requireIsolatedNetwork () {
  throw Error(blocked)
}

function loopbackEndpoint (host, port) {
  if (typeof host !== 'string' || !Number.isInteger(port) || port < 1 || port > 65535) throw Error(blocked)
  if (/^localhost\.?$/i.test(host)) return { host: '127.0.0.1', port }
  if (isIPv4(host) && host.startsWith('127.')) return { host, port }
  if (isIPv6(host) && !host.includes('%') && new URL('http://[' + host + ']').hostname === '[::1]') {
    return { host: '::1', port }
  }
  throw Error(blocked)
}

module.exports = { loopbackEndpoint, requireIsolatedNetwork }
