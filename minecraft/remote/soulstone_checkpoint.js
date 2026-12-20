'use strict'

const { setTimeout: wait } = require('node:timers/promises')
const { Vec3 } = require('vec3')

function menuText (bot, data) {
  if (typeof data === 'string') return data.replace(/§./g, '')
  if (!data || typeof data !== 'object') return ''
  try { return require('prismarine-chat')(bot.version).fromNotch(data).toString().replace(/§./g,'') }
  catch { return '' }
}

function entries (bot, window) {
  return window.slots.slice(0,window.inventoryStart).flatMap((item,slot)=>item ? [{
    slot, material:item.name, name:menuText(bot,item.customName) || item.displayName,
    lore:(item.customLore || []).map(v=>menuText(bot,v))
  }] : [])
}

const teleport = row => row?.lore.some(line => /(?:left[- ]click|click).*teleport/i.test(line))
const key = text => String(text).trim().toLowerCase()

function emeraldColumns (bot, hint) {
  const emerald=bot.registry.blocksByName.emerald_block.id
  const found=bot.findBlocks({matching:emerald,maxDistance:88,count:180})
  if(hint && bot.entity.position.distanceTo(hint)<110 && bot.blockAt(hint)?.type===emerald)found.unshift(hint)
  const columns=new Map()
  for(const p of found){
    if(bot.blockAt(p.offset(0,1,0))?.type!==emerald || bot.blockAt(p.offset(0,2,0))?.type!==emerald)continue
    const id=p.x+','+p.z
    if(!columns.has(id) || columns.get(id).y>p.y)columns.set(id,p)
  }
  return [...columns.values()].sort((a,b)=>a.distanceTo(bot.entity.position)-b.distanceTo(bot.entity.position))
}

function surveyPoints (x,z) {
  const points=[[x,z]]
  for(let ring=1;ring<=3;ring++){
    for(let a=-ring;a<ring;a++)points.push([x+a*64,z-ring*64])
    for(let b=-ring;b<ring;b++)points.push([x+ring*64,z+b*64])
    for(let a=ring;a>-ring;a--)points.push([x+a*64,z+ring*64])
    for(let b=ring;b>-ring;b--)points.push([x-ring*64,z+b*64])
  }
  return points
}

function freeBinding (rows) {
  // The personal menu places the default Cloud Temple binding in position zero.
  const base=rows.find(row=>key(row.name)==='cloud temple' && teleport(row))
  if (!base) return null
  // Personal bindings share the interior of the Cloud Temple row. Locked icons occupy their slots.
  for (let number=1;base.slot%9+number<8;number++) {
    const slot=base.slot+number
    const shown=rows.find(row=>row.slot===slot)
    if (/locked/i.test(shown?.name || ''))break
    if (!shown || /^(?:empty|unbound|unbound slot|empty slot)$/i.test(shown.name)) return {number,slot}
  }
  return null
}

class SoulstoneCheckpoint {
  constructor (journey) {
    this.trip=journey
    this.failed=new Set()
    this.note=''
    this.busy=false
    this.searchIndex=journey.memory.pillarIndex
    this.nextScan=0
  }

  status () {
    const saved=this.trip.memory.checkpoint
    return { verified:saved?.verified===true, label:saved?.label, number:saved?.number,
      position:saved?.position || this.trip.memory.pillarPosition, status:this.note || this.trip.memory.searchOutcome || (saved?.verified?'Saved in soulstone menu':
        this.trip.memory.arrived?'Looking for a public soulstone pillar':'Will bind an empty slot after arrival') }
  }

  async personalMenu (bot) {
    const personal=window=>/^soulstone menu$/i.test(menuText(bot,window?.title).trim())
    if(bot.currentWindow && personal(bot.currentWindow))return {window:bot.currentWindow,rows:entries(bot,bot.currentWindow)}
    if (bot.currentWindow) throw Error('Another game menu is open')
    let stone=bot.inventory.items().find(i=>/soulstone/i.test(menuText(bot,i.customName)))
    if (!stone) {
      bot.chat('/soulstone claim')
      await wait(1300)
      stone=bot.inventory.items().find(i=>/soulstone/i.test(menuText(bot,i.customName)))
    }
    if (!stone) throw Error('Waiting for a personal soulstone')
    await bot.equip(stone,'hand')
    await bot.look(bot.entity.yaw,Math.PI/2,true)
    await bot.waitForTicks(2)
    bot.activateItem()
    for(let i=0;i<24 && !bot.currentWindow;i++) await wait(100)
    const window=bot.currentWindow
    if (!window || !personal(window)) {
      if(window)bot.closeWindow(window)
      throw Error('The server did not open the personal soulstone menu')
    }
    // Container contents can arrive on the packet after open_window.
    for(let i=0;i<12 && !entries(bot,window).some(teleport);i++) await wait(100)
    return {window,rows:entries(bot,window)}
  }

  seek (bot) {
    const pos=bot.entity.position
    const now=this.trip.now()
    if (this.retryAt>now) return null
    if (!this.site && now>=this.nextScan) {
      this.nextScan=now+5500
      const landmark=this.trip.route.nationPillar && new Vec3(...this.trip.route.nationPillar)
      const found=emeraldColumns(bot,landmark)
      this.trip.onColumns?.(found)
      const wanted=this.trip.route.columnOnly
      this.site=found.find(p=>!this.failed.has(p.x+','+p.z) && (!wanted || (p.x===landmark.x && p.z===landmark.z)))
      if(this.site){
        this.siteSince=now;this.siteProgress=pos.clone()
        this.trip.memory.pillarPosition=this.site.toArray()
        this.trip.save()
      }
    }
    if (!this.site) {
      const route=this.trip.route
      if(route.columnOnly && this.failed.has(route.nationPillar[0]+','+route.nationPillar[2])){
        this.finishSurvey('Column surveyed without an available public binding')
        return null
      }
      const search=route.pillarSearch || (this.searchPoints ??= surveyPoints(route.position[0],route.position[2]))
      if(!Number.isInteger(this.searchIndex)){
        const distance=i=>Math.hypot(pos.x-search[i][0],pos.z-search[i][1])
        this.searchIndex=search.reduce((best,_,i)=>distance(i)<distance(best)?i:best,0)
      }
      if(this.searchIndex>=search.length){
        this.finishSurvey('Search finished without a confirmed soulstone')
        return null
      }
      const target=search[this.searchIndex]
      const point=new Vec3(target[0],Math.floor(pos.y),target[1])
      if(this.progressIndex!==this.searchIndex){
        this.progressIndex=this.searchIndex;this.surveyProgress=pos.clone();this.surveyMoved=now
      }
      if(Math.hypot(pos.x-this.surveyProgress.x,pos.z-this.surveyProgress.z)>4){
        this.surveyProgress=pos.clone();this.surveyMoved=now
      }
      if(Math.hypot(pos.x-point.x,pos.z-point.z)<5 || now-this.surveyMoved>45000)this.searchIndex++
      this.trip.memory.pillarIndex=this.searchIndex
      this.note='Looking for an emerald pillar inside '+this.trip.route.destination
      this.trip.roadLeg=true
      return point
    }
    const own=this.site
    if(this.siteProgress && pos.distanceTo(this.siteProgress)>4){this.siteSince=now;this.siteProgress=pos.clone()}
    const face=[own,own.offset(0,1,0),own.offset(0,2,0)].map(p=>bot.blockAt(p)).find(b=>b &&
      pos.offset(0,1.62,0).distanceTo(b.position.offset(.5,.5,.5))<=4.25 && bot.canSeeBlock(b))
    if(!face){
      if(now-this.siteSince>85000){this.failed.add(own.x+','+own.z);this.site=null}
      this.note='Walking to the city soulstone pillar'
      return own
    }
    bot.pathfinder.setGoal(null)
    this.busy=true
    this.note='Checking available soulstone slots'
    this.bind(bot,face).catch(error=>{
      this.note=error.message
      this.retryAt=this.trip.now()+30000
    }).finally(()=>{this.busy=false})
    return null
  }

  finishSurvey (reason) {
    this.note=this.trip.memory.searchOutcome=reason
    this.trip.state='arrived'
    this.trip.detail=reason
    this.trip.save(true)
  }

  async bind (bot, block) {
    const {window,rows}=await this.personalMenu(bot)
    bot.closeWindow(window)
    const base=rows.find(row=>key(row.name)==='cloud temple' && teleport(row))
    if(!base)throw Error('Waiting for the server to identify the personal binding slots')
    const existing=rows.find(row=>teleport(row) &&
      this.trip.route.checkpointNames?.some(n=>key(row.name)===key(n)))
    const empty=freeBinding(rows)
    let selected=existing
    if (!existing) {
      if(!empty){
        this.trip.memory.pillarPosition=block.position.toArray()
        this.finishSurvey('Pillar recorded; all available personal binding slots are occupied or locked')
        return
      }
      await bot.lookAt(block.position.offset(.5,.5,.5),true)
      this.note='Binding soulstone slot '+empty.number
      if(bot.activateBlock){
        await bot.waitForTicks(2)
        await bot.activateBlock(block)
        const waitWindow=async match=>{
          for(let i=0;i<30;i++){
            const w=bot.currentWindow
            if(w && match(menuText(bot,w.title)) && entries(bot,w).length)return w
            await wait(100)
          }
          return null
        }
        const pillar=await waitWindow(title=>/pillar/i.test(title))
        const bind=pillar && entries(bot,pillar).find(row=>row.lore.some(s=>/left[- ]click to bind to this pillar/i.test(s)))
        if(!bind){
          if(bot.currentWindow)bot.closeWindow(bot.currentWindow)
          this.failed.add(block.position.x+','+block.position.z);this.site=null
          throw Error('This emerald column did not offer a public binding')
        }
        await bot.clickWindow(bind.slot,0,0)
        const choices=await waitWindow(title=>/override soulstone|(?:choose|select).*binding/i.test(title))
        const options=choices && entries(bot,choices)
        const anchor=options?.find(row=>key(row.name)==='cloud temple' && row.lore.some(s=>/cannot override/i.test(s)))
        const replacement=options?.find(row=>row.slot===empty.slot)
        if(!anchor || anchor.slot+empty.number!==empty.slot || (replacement && !/^(?:empty|unbound)(?: slot)?$/i.test(replacement.name))){
          if(bot.currentWindow)bot.closeWindow(bot.currentWindow)
          throw Error('The pillar did not confirm the selected slot is still empty')
        }
        await bot.clickWindow(empty.slot,0,0)
        await wait(450)
        if(bot.currentWindow===choices)bot.closeWindow(choices)
      }else{
        bot.chat('/ss bind '+empty.number)
        await wait(1600)
      }
      const check=await this.personalMenu(bot)
      selected=check.rows.find(row=>row.slot===empty.slot && teleport(row) && row.name &&
        !rows.some(old=>old.slot===row.slot && teleport(old)))
      bot.closeWindow(check.window)
      if(!selected){
        throw Error('The pillar did not add a destination to the personal soulstone menu')
      }
    }
    this.trip.memory.checkpoint={verified:true,label:selected.name,slot:selected.slot,number:selected.slot-base.slot,
      position:block.position.toArray(),verifiedAt:new Date().toISOString()}
    delete this.trip.memory.searchOutcome
    this.trip.state='arrived'
    this.trip.detail='Return destination saved'
    this.note='Verified in personal soulstone menu'
    this.trip.save(true)
  }

  async returnTo (bot) {
    const saved=this.trip.memory.checkpoint
    if (!saved?.verified || this.busy) return
    this.busy=true
    try {
      bot.pathfinder.setGoal(null)
      const {window,rows}=await this.personalMenu(bot)
      const matching=rows.filter(row=>key(row.name)===key(saved.label) && teleport(row))
      const destination=matching.find(row=>row.slot===saved.slot) || (matching.length===1?matching[0]:null)
      if(!destination) {
        bot.closeWindow(window)
        saved.verified=false
        this.trip.save(true)
        throw Error('Saved destination is absent from the personal soulstone menu')
      }
      const location=new Vec3(...saved.position)
      if(bot.entity.position.distanceTo(location)<8){bot.closeWindow(window);this.note='Already at the saved pillar';return}
      const origin=bot.entity.position.clone()
      await bot.clickWindow(destination.slot,0,0)
      this.note='Waiting for the soulstone to transport the player'
      for(let i=0;i<24;i++){
        await wait(500)
        if(bot.entity.position.distanceTo(location)<18 && bot.entity.position.distanceTo(origin)>2){
          this.note='Returned to '+saved.label
          return
        }
      }
      this.note='Server has not confirmed the return. The soulstone may be recharging.'
    } catch(error){this.note=error.message}
    finally{this.busy=false}
  }
}

module.exports={SoulstoneCheckpoint,menuText,freeBinding,emeraldColumns,surveyPoints}
