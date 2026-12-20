'use strict'

const { Movements, goals } = require('mineflayer-pathfinder')
const { Vec3 } = require('vec3')

const degrees = 180 / Math.PI
const norm = s => String(s || '').replaceAll('-', '').toLowerCase()
const eye = e => e.position.offset(0, e.eyeHeight || e.height * 0.9 || 1.62, 0)
const view = e => new Vec3(-Math.sin(e.yaw) * Math.cos(e.pitch), Math.sin(e.pitch), -Math.cos(e.yaw) * Math.cos(e.pitch))
const horizontalRange = (a,b) => Math.hypot(a.x-b.x, a.z-b.z)
const peer = (bot, name) => Object.values(bot.players).find(p => p.username?.toLowerCase() === name.toLowerCase())

function sees (bot, entity) {
  const start = eye(bot.entity)
  const delta = eye(entity).minus(start)
  const distance = delta.norm()
  if (distance < 0.1) return true
  if (distance > 16 || view(bot.entity).dot(delta.scaled(1 / distance)) < 0.39) return false
  const hit = bot.world.raycast(start, delta.scaled(1 / distance), distance)
  return !hit || (hit.intersect || hit.position).distanceTo(start) + 0.12 >= distance
}

function visibleDistance (bot, start, direction, range) {
  let distance = range
  bot.world.raycast(start, direction, range, (block, ray) => {
    if (block.transparent) return false
    const hit = ray.intersect(block.shapes, block.position)
    if (!hit) return false
    distance = Math.min(range, start.distanceTo(hit.pos))
    return true
  })
  // A missing chunk gives no evidence that this direction is open.
  for (let d=0; d<distance; d++) {
    if (!bot.blockAt(start.plus(direction.scaled(d)), false)) return null
  }
  return bot.blockAt(start.plus(direction.scaled(distance)), false) ? distance : null
}

function itemLabel (item) {
  const custom = item.customName
  if (!custom) return item.displayName || item.name
  try {
    const text = require('prismarine-chat')(item.version || '1.21.11')
    const label = typeof custom === 'string' ? JSON.parse(custom) : custom
    return new text(label).toString() || item.displayName || item.name
  } catch { return typeof custom === 'string' ? custom : item.displayName || item.name }
}

function surroundings (bot, speechRange=10) {
  const e = bot.entity
  // Tab decorations and scripted nameplates can have an entity but no Java player identity.
  const people = Object.values(bot.players).filter(p => p.entity && p.entity.id !== e.id && p.gamemode !== 3 &&
    /^[A-Za-z0-9_]{1,16}$/.test(p.username || '') && /^[a-f0-9]{32}$/i.test(norm(p.uuid)))
  const others = people.filter(p => sees(bot, p.entity)).sort((a, b) => e.position.distanceTo(a.entity.position) - e.position.distanceTo(b.entity.position))
  const avatars = others.slice(0, 4).map(p => {
    const distance = e.position.distanceTo(p.entity.position)
    const slots = ['main hand', 'off hand', 'feet', 'legs', 'chest', 'head']
    const gear = Object.fromEntries((p.entity.equipment || []).flatMap((item, i) => item && slots[i] ? [[slots[i], item.name]] : []))
    return { name: p.username, id: p.uuid, distance: Math.min(16, distance), detail: 'clear', gear, skin: {}, skin_pending: true }
  })
  const audible_ids = people.filter(p => e.position.distanceTo(p.entity.position) <= speechRange).map(p=>p.uuid)
  return { avatars, players: others.length, within_earshot:audible_ids.length, audible_ids }
}

class PlayerBody {
  constructor (bot, speechRange=10) {
    this.speechRange=speechRange
    this.bot = bot
    this.lastPosition = bot.entity.position.clone()
    this.distance = 0
    this.lastGoal = ''
    this.walk = null
    this.nav = { request: 0, state: 'idle', goal: '', range: -1, progress: 0, traveled: 0 }
    this.hand = { request: 0, state: 'idle', verb: '', detail: '' }
    const movement = new Movements(bot)
    movement.canDig = false
    movement.allow1by1towers = false
    movement.scafoldingBlocks = []
    movement.allowParkour = false
    this.movement = movement
    bot.pathfinder.setMovements(movement)
  }

  frame (tick, session, world, ack) {
    const b = this.bot
    const e = b.entity
    const pos = e.position
    const step = pos.distanceTo(this.lastPosition)
    if (step < 8) this.distance += step
    this.lastPosition = pos.clone()
    const below = b.blockAt(pos.offset(0, -0.15, 0))
    const here = b.blockAt(eye(e))
    const ahead = b.blockAtCursor(12)
    const gear = b.inventory.items().slice(0, 36).map(i => ({ material: i.name, name: itemLabel(i), amount: i.count, slot: i.slot,
      consumable: Boolean(b.registry.foodsByName?.[i.name]) || ['honey_bottle', 'potion', 'milk_bucket'].includes(i.name) }))
    const visible = surroundings(b,this.speechRange)
    if (this.nav.request) {
      const other = peer(b, this.nav.goal)?.entity
      if (other) {
        this.nav.range = pos.distanceTo(other.position)
        this.nav.traveled = this.distance - this.nav.start
        this.nav.progress = Math.max(0, this.nav.initial - this.nav.range)
        if (this.nav.range <= this.nav.space + 0.8) this.nav.state = 'arrived'
        else if (b.pathfinder.isMoving()) this.nav.state = 'walking'
      }
    }
    return { session, world_id: world, tick, ack, body_type: 'player', version: b.version,
      x: pos.x, y: pos.y, z: pos.z, place: here?.biome?.name?.replaceAll('_', ' ') || String(b.game.dimension),
      day: Boolean(b.time.isDay), rain: Boolean(b.isRaining), mara: false, food: b.food, health: Math.max(0, b.health),
      underfoot: below?.name || '', ahead: ahead?.name || '', light: Math.max(here?.light || 0, here?.skyLight || 0),
      wet: Boolean(e.isInWater), sheltered: here?.skyLight === 0 && b.game.dimension === 'overworld',
      surroundings: [below?.name, ahead?.name].filter(Boolean), ...visible,
      sight_blocks: ahead ? [{kind:ahead.name,position:ahead.position.toArray()}] : [],
      fixation: ahead?.position.toArray(),
      pose: { head_yaw: 180 - e.yaw * degrees, body_yaw: 180 - e.yaw * degrees, pitch: -e.pitch * degrees,
        speed: Math.hypot(e.velocity.x, e.velocity.z), stride: Math.min(1, step) },
      legs: { grounded: e.onGround, striding: step > 0.025 && step < 8, vertical: e.velocity.y, landing: 0,
        phase: this.distance % (2 * Math.PI), footfalls: Math.floor(this.distance / 0.65) },
      ...(this.journey && { journey: this.journey.measure(b) }),
      navigation: this.nav, player_action: { ...this.hand, items: gear, held: b.heldItem?.name || '', hotbar: b.quickBarSlot + 1,
        consumables: gear.filter(i => i.consumable).map(i => i.material) } }
  }

  pointing (name) {
    const other=peer(this.bot,name)?.entity
    if (!other || !sees(this.bot,other) || this.bot.entity.position.distanceTo(other.position)>10) return null
    const block=this.bot.world.raycast(eye(other),view(other),7)
    return block ? {kind:block.name,position:block.position.toArray()} : null
  }

  glance (point) {
    this.lookPoint=new Vec3(...point).offset(.5,.5,.5)
    this.lookUntil=Date.now()+2400
  }

  observeSpace (now) {
    const b=this.bot, e=b.entity
    if (now<this.nextObservation || !b.world?.raycast || !b.blockAt) return
    this.nextObservation=now+1000
    const start=eye(e), close=visibleDistance(b,start,view(e),1.8)
    if (close===null || close>=1.8) return
    // Compare complete fields of view so a thin gap doesn't win over an open room.
    const reach=yaw=>visibleDistance(b,start,new Vec3(-Math.sin(yaw),0,-Math.cos(yaw)),6) ?? 0
    let best=0, heading=null
    for (const turn of [0,45,-45,90,-90,135,-135,180]) {
      const yaw=e.yaw+turn/degrees
      const center=reach(yaw)
      if (center<Math.max(2.5,close+1.25)) continue
      const score=center+.4*Math.min(reach(yaw+.24),reach(yaw-.24))
      if (score>best+.05) {best=score; heading=yaw}
    }
    if (heading!==null) b.look(heading,0).catch(()=>{})
  }

  wander (action, person, key, now) {
    const b = this.bot, pos = b.entity.position
    if (key !== this.lastGoal || !this.walk) {
      if (b.pathfinder.goal) b.pathfinder.setGoal(null)
      const heading = action === 'retreat' && person
        ? Math.atan2(person.position.x - pos.x, person.position.z - pos.z) : b.entity.yaw
      this.walk = { heading, goal:null, rejected:new Map(), retryAt:0 }
      this.lastGoal = key
    }
    const walk = this.walk
    if (walk.goal) {
      const distance = horizontalRange(walk.goal,pos)
      if (distance < walk.best - .20) { walk.best=distance; walk.advanced=now }
      if (distance > .8 && b.pathfinder.goal && now-walk.advanced < 2200) return
      if (distance > .8) walk.rejected.set(walk.exit, now+8000)
      if (b.pathfinder.goal) b.pathfinder.setGoal(null)
      walk.goal = null
    }
    if (now < walk.retryAt) return
    for (const [cell, expiry] of walk.rejected) if (expiry <= now) walk.rejected.delete(cell)
    walk.retryAt = now+1000
    const base = action === 'retreat' && person
      ? Math.atan2(person.position.x-pos.x,person.position.z-pos.z) : walk.heading
    const cell = pos.floored()
    for (const length of [4, 2, 1]) {
      for (const turn of [0, Math.PI/2, -Math.PI/2, Math.PI]) {
        const yaw = base+turn
        const goal = new goals.GoalXZ(cell.x+Math.round(-length*Math.sin(yaw)), cell.z+Math.round(-length*Math.cos(yaw)))
        // Read individual grid steps so a failed doorway is excluded even on a straight route.
        const probe = b.pathfinder.getPathFromTo(this.movement, pos, goal, { timeout:5, tickTimeout:5, searchRadius:8, optimizePath:false })
        const result = probe.next().value?.result
        probe.return()
        if (result?.status !== 'success') continue
        const first = result.path.find(p=>Math.floor(p.x)!==cell.x || Math.floor(p.z)!==cell.z)
        if (!first) continue
        const exit = [Math.floor(first.x), Math.floor(first.y), Math.floor(first.z)].join('/')
        if (walk.rejected.has(exit)) continue
        walk.goal = new Vec3(goal.x+.5, pos.y, goal.z+.5)
        walk.heading = Math.atan2(Math.sin(yaw), Math.cos(yaw))
        walk.exit = exit
        walk.best = horizontalRange(pos, walk.goal)
        walk.advanced = now
        b.pathfinder.setGoal(goal)
        return
      }
    }
  }

  move (motor) {
    const b = this.bot
    if (!motor?.action || !b.entity) return
    if (this.journey?.walk(b, this.movement, motor)) {
      this.lastGoal = ''
      this.walk = null
      return
    }
    const { action, target, walk_request: request = 0 } = motor
    const person = target ? peer(b, target)?.entity : null
    const range = Math.max(1, Math.min(6, motor.space || 2))
    const key = action === 'explore' ? 'explore' : [action, target, request].join('/')
    const now = Date.now()
    if (action === 'explore' || action === 'retreat') {
      this.wander(action, person, key, now)
      return
    }
    if (key !== this.lastGoal || (!b.pathfinder.goal && action === 'approach' && person && b.entity.position.distanceTo(person.position) > range + 1)) {
      this.walk = null
      this.lastGoal = key
      b.pathfinder.setGoal(null)
      if (action === 'approach' && person) {
        b.pathfinder.setGoal(new goals.GoalFollow(person, range), true)
        if (request) this.nav = { request, state: 'walking', goal: target, range: b.entity.position.distanceTo(person.position),
          initial: b.entity.position.distanceTo(person.position), start: this.distance, space: range, progress: 0, traveled: 0 }
      } else if (request) this.nav = { request, state: 'idle', goal: target || '', range: -1, progress: 0, traveled: 0 }
    }
    if (action === 'approach' && person && b.entity.position.distanceTo(person.position) > range+.8) return
    if (Date.now()<this.lookUntil) b.lookAt(this.lookPoint).catch(()=>{})
    else if (motor.look_point) b.lookAt(new Vec3(...motor.look_point)).catch(()=>{})
    else if (person && ['listen', 'notice', 'observe'].includes(action)) b.lookAt(eye(person)).catch(() => {})
    else if (action === 'observe' && !target && this.hand?.state !== 'busy') this.observeSpace(now)
  }

  async use (command) {
    if (!command?.id || this.hand.request === command.id || this.hand.state === 'busy') return
    const b = this.bot
    const hand = this.hand = { request: command.id, verb: command.verb, state: 'busy', detail: '' }
    try {
      const find = () => b.inventory.items().find(i => command.item_slot != null ? i.slot === command.item_slot :
        [itemLabel(i), i.name].some(s => s.toLowerCase() === String(command.arg || '').toLowerCase()))
      if (command.verb === 'hold' || command.verb === 'consume') {
        const item = find() || (!command.arg && b.heldItem)
        if (!item) throw Error('item unavailable')
        await b.equip(item, 'hand')
        hand.detail = itemLabel(item)
        if (command.verb === 'consume') {
          await b.consume()
        }
      } else if (command.verb === 'cancel') { b.deactivateItem(); b.pathfinder.setGoal(null) }
      else if (command.verb === 'stand' || command.verb === 'sneak') b.setControlState('sneak', command.verb === 'sneak')
      else throw Error('unavailable on this multiplayer body')
      hand.state = 'done'
    } catch (e) { hand.state = 'failed'; hand.detail = e.message.slice(0, 100) }
  }
}

module.exports = { PlayerBody, peer, norm, sees }
