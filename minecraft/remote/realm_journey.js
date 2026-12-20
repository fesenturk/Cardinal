'use strict'

const fs = require('node:fs')
const { goals } = require('mineflayer-pathfinder')
const { Vec3 } = require('vec3')
const { SoulstoneCheckpoint, menuText } = require('./soulstone_checkpoint')

const horizontal = (a, b) => Math.hypot(a.x - b.x, a.z - b.z)
const road = /^(?:dirt_path|gravel|cobblestone|stone_bricks|packed_mud|coarse_dirt)$/
const bearings = [0, 30, -30, 60, -60, 90, -90, 125, -125, 180]
const words = value => String(value || '').toLowerCase().replace(/[^a-z0-9]+/g, ' ').trim()

// Collision surfaces at the center of a candidate footstep, including slabs and stairs.
function standingHeight (bot, x, z, feet) {
  const surfaces=[]
  for (let y=Math.floor(feet)-2; y<=Math.floor(feet+2.8); y++) {
    const block=bot.blockAt(new Vec3(x,y,z))
    if (!Array.isArray(block?.shapes) || /lava|fire|cactus|magma/.test(block.name)) return null
    for (const [left,bottom,back,right,top,front] of block.shapes) {
      if (left<.8 && right>.2 && back<.8 && front>.2) surfaces.push([y+bottom,y+top])
    }
  }
  const heights=surfaces.map(shape=>shape[1]).filter(y=>y<=feet+1.01 && y>=feet-1.01)
  return heights.sort((a,b)=>b-a).find(y=>surfaces.every(([bottom,top])=>top<=y+.001 || bottom>=y+1.8)) ?? null
}

function travelOption (menu, targets) {
  const named = targets.map(words)
  for (const item of menu) {
    const text = words([item.name, ...item.lore].join(' '))
    if (/\b(bind|unbind|purchase|buy|destroy|delete|edit|cooldown)\b/.test(words(item.name))) continue
    if (!/\b(travel|teleport|warp)\b/.test(text) || !/\b(left click|click to|teleport to|travel to)\b/.test(text)) continue
    if (named.some(label => text.includes(label))) return item.slot
  }
  return null
}

class RealmJourney {
  constructor (route, file, now = Date.now) {
    this.route = route
    this.finish = new Vec3(...route.position)
    this.file = file
    this.now = now
    this.memory = { id: route.id, closest: null, initial: null, arrived: false }
    if (file && fs.existsSync(file)) {
      const data = JSON.parse(fs.readFileSync(file, 'utf8'))
      if (data.id === route.id) Object.assign(this.memory, data)
    }
    if (route.registerCheckpoint) this.checkpoint = new SoulstoneCheckpoint(this)
    this.state = this.memory.arrived ? (this.checkpoint && !this.memory.checkpoint?.verified && !this.memory.searchOutcome ? 'finding a soulstone' : 'arrived') : 'traveling'
    this.recent = []
    this.blockedSteps = new Map()
    this.stalls = 0
    this.lastSave = -Infinity
  }

  save (force = false) {
    if (!this.file || (!force && this.now() - this.lastSave < 15000)) return
    fs.writeFileSync(this.file + '.tmp', JSON.stringify(this.memory))
    fs.renameSync(this.file + '.tmp', this.file)
    this.lastSave = this.now()
  }

  measure (bot) {
    const pos = bot.entity.position
    const here = String(bot.game.dimension)
    const correctWorld = here === this.route.dimension
    if(correctWorld && this.route.horizontalMarker)this.finish.y=Math.floor(pos.y)
    const range = correctWorld ? Math.round(horizontal(pos, this.finish)) : null
    if (range !== null) {
      this.memory.initial ??= range
      if (this.memory.closest === null || range < this.memory.closest) this.memory.closest = range
      if (this.transitStart && horizontal(pos, this.transitStart)>100 && range < horizontal(this.transitStart,this.finish)) {
        this.memory.landing = pos.toArray().map(Math.round)
        this.memory.roadIndex = 0
        this.transitStart = this.leg = this.via = null
        this.ownsGoal = false
        this.retryAt = 0
        this.state = 'traveling'
        this.recent = []
        this.save(true)
      }
      if (!this.memory.arrived && pos.distanceTo(this.finish) <= this.route.radius) {
        this.memory.arrived = true
        this.memory.arrival = pos.toArray().map(Math.round)
        this.state = this.checkpoint && !this.memory.checkpoint?.verified ? 'finding a soulstone' : 'arrived'
        this.save(true)
      }
      this.save()
    }
    return { destination: this.route.destination, realm: this.route.realm, state: correctWorld ? this.state : 'outside mapped world',
      remaining: range, elevation_delta:correctWorld && !this.route.horizontalMarker?Math.round(this.finish.y-pos.y):null,
      closest: this.memory.closest, initial: this.memory.initial, arrival: this.memory.arrival,
      waypoint: this.leg?.toArray().map(Math.round), landing: this.memory.landing,
      road_index: this.memory.roadIndex, road_count: this.route.road?.length, stalls:this.stalls,
      checkpoint: this.checkpoint?.status(), last_obstacle:this.lastObstacle, detail: this.detail || '' }
  }

  pause (bot, reason) {
    this.endStep(bot)
    this.terrainWalk?.()
    this.citySearch=null
    this.pillarPlan=null
    if (this.ownsGoal && bot.pathfinder.goal === this.goal) bot.pathfinder.setGoal(null)
    this.ownsGoal = false
    this.leg = null
    if (!this.memory.arrived) this.state = 'paused'
    this.detail = reason
  }

  endStep (bot) {
    if (!this.footStep) return
    clearTimeout(this.footStep.timer)
    bot.removeListener('physicsTick',this.footStep.tick)
    bot.setControlState('forward',false)
    bot.setControlState('jump',false)
    this.footStep=null
  }

  levelCorner (bot, from, to) {
    const x1=Math.floor(from.x), z1=Math.floor(from.z), x2=Math.floor(to.x), z2=Math.floor(to.z)
    if(!bot.blockAt || Math.abs(x1-x2)!==1 || Math.abs(z1-z2)!==1 || Math.abs(from.y-to.y)>.52)return null
    for(const [x,z] of [[x1,z2],[x2,z1]]){
      const y=to.y
      let supported=false,clear=true
      for(let h=Math.floor(y-.55);h<y+1.8;h++){
        const block=bot.blockAt(new Vec3(x,h,z))
        if(!Array.isArray(block?.shapes)){clear=false;break}
        for(const [a,lo,b,c,hi,d] of block.shapes){
          if(c<=.2 || a>=.8 || d<=.2 || b>=.8)continue
          if(h+hi<=y+.04 && h+hi>=y-.53)supported=true
          if(h+hi>y+.04 && h+lo<y+1.8)clear=false
        }
      }
      if(clear && supported)return new Vec3(x+.5,y,z+.5)
    }
    return null
  }

  followSurface (bot, end) {
    if (!bot.on || !bot.setControlState || !this.path?.length) return false
    const last=this.path.findIndex(p=>horizontal(p,end)<.25 && Math.abs(p.y-end.y)<.6)
    if(last<0)return false
    const origin=bot.entity.position
    let first=0
    for(let i=1;i<=Math.min(20,last);i++)if(origin.distanceTo(this.path[i])<origin.distanceTo(this.path[first]))first=i
    const nodes=[]
    let previous=origin
    for(const next of this.path.slice(first,last+1)){
      const corner=this.levelCorner(bot,previous,next)
      if(corner)nodes.push(corner)
      nodes.push(next)
      previous=next
    }
    let index=0, best=Infinity, advanced=this.now(), jumpedNode=-1
    const stop=()=>{
      bot.removeListener('physicsTick',tick)
      bot.removeListener('end',stop)
      bot.setControlState('forward',false)
      bot.setControlState('jump',false)
      this.terrainWalk=null
      this.leg=null
      this.ownsGoal=false
    }
    const blocked=(point, reason)=>{
      const foot=new Vec3(point.x,point.y,point.z).floored()
      for(const dy of [-1,0,1])this.blockedSteps.set(this.stepKey(foot.offset(0,dy,0)),this.now()+60000)
      this.lastObstacle={reason, step:foot.toArray(), feet:bot.entity.position.floored().toArray(),
        blocks:[-1,0,1].map(dy=>bot.blockAt?.(foot.offset(0,dy,0))?.name)}
      this.stalls++
      stop()
      this.surfaceRetry=this.now()+1000
      this.stepAround(bot)
    }
    const tick=()=>{
      const pos=bot.entity.position
      let p=nodes[index]
      while(p && horizontal(pos,p)<.28 && Math.abs(pos.y-p.y)<.62) {
        p=nodes[++index]; best=Infinity; advanced=this.now()
      }
      if(!p || horizontal(p,pos)>4.4){stop();return}
      const range=horizontal(pos,p)
      const rise=p.y-pos.y
      if (range<.16) {
        // A waypoint above or below the feet has no horizontal bearing. Wait for an airborne landing.
        bot.setControlState('forward',false)
        bot.setControlState('jump',false)
        if (bot.entity.onGround || this.now()-advanced>1800) blocked(p,'wrong elevation')
        return
      }
      if(range<best-.16){best=range;advanced=this.now()}
      if(this.now()-advanced>1500) { blocked(p,'no horizontal progress'); return }
      if(bot.entity.onGround && !bot.entity.isInWater) {
        const fraction=Math.min(1,.9/range)
        const x=Math.floor(pos.x+(p.x-pos.x)*fraction), z=Math.floor(pos.z+(p.z-pos.z)*fraction)
        const crossX=x!==Math.floor(pos.x), crossZ=z!==Math.floor(pos.z)
        if(bot.blockAt && (crossX || crossZ)) {
          const y=standingHeight(bot,x,z,pos.y)
          if(y===null || (x===Math.floor(p.x) && z===Math.floor(p.z) && Math.abs(y-p.y)>.6)) {
            blocked(new Vec3(x,pos.y,z),'obstructed landing'); return
          }
          if(crossX && crossZ && Math.abs(y-pos.y)<=.52 && !this.levelCorner(bot,pos,new Vec3(x+.5,y,z+.5))) {
            blocked(p,'obstructed corner'); return
          }
        } else if(bot.entity.isCollidedHorizontally && Math.abs(rise)<.12 && this.now()-advanced>150) {
          blocked(p,'horizontal collision'); return
        }
      }
      const yaw=Math.atan2(pos.x-p.x,pos.z-p.z)
      bot.look(yaw,0,true).catch(()=>{})
      bot.setControlState('forward',true)
      const jump=bot.entity.onGround && rise>(bot.physics?.stepHeight ?? .6) && rise<=1.25 && jumpedNode!==index
      if (jump) jumpedNode=index
      bot.setControlState('jump',Boolean(bot.entity.isInWater || jump))
    }
    // Follow the collision-checked surface one footfall at a time when the sprint controller cannot clear a ledge.
    bot.pathfinder.setGoal(null)
    bot.setControlState('sprint',false)
    this.leg=end
    this.terrainWalk=stop
    bot.on('physicsTick',tick)
    bot.once('end',stop)
    return true
  }

  approachElevation (bot, movement, target) {
    const pos=bot.entity.position, now=this.now()
    if (this.terrainWalk) return true
    if (this.cityRetry>now) return false
    if (!this.citySearch || this.citySearch.target.distanceTo(target)>1 ||
        horizontal(pos,this.citySearch.start)>3) {
      if(this.ownsGoal)bot.pathfinder.setGoal(null)
      this.ownsGoal=false
      this.leg=null
      this.roadLeg=false
      const goal=new goals.GoalNear(target.x,target.y,target.z,3)
      const generator=bot.pathfinder.getPathFromTo(movement,pos,goal,{timeout:8000,tickTimeout:32,searchRadius:500})
      this.citySearch={generator,start:pos.clone(),target}
    }
    this.detail=target.equals(this.finish) ? 'Finding a walkable approach at the elevation of the destination' : 'Following the surveyed hillside approach'
    const search=this.citySearch
    const result=search.generator.next().value?.result
    if (result?.status==='partial' && result.path.length<18)return true
    this.citySearch=null
    const path=result?.path
    if(!path?.length){this.cityRetry=now+2500;return false}
    const step=path[Math.min(21,path.length-1)]
    if(pos.distanceTo(step)<1.3){this.cityRetry=now+2500;return false}
    this.path=path
    return this.followSurface(bot,new Vec3(step.x,step.y,step.z))
  }

  hillsideTarget (position) {
    const course=this.route.hillsideApproach
    if(!course?.length || horizontal(position,this.finish)>145)return null
    const point=i=>new Vec3(...course[i])
    let index=this.memory.hillsideIndex
    if(!Number.isInteger(index)){
      if(position.y>this.finish.y-15)return null
      index=course.reduce((closest,_,i)=>position.distanceTo(point(i))<position.distanceTo(point(closest))?i:closest,0)
      if(position.distanceTo(point(index))>50)return null
    }
    while(index<course.length && position.distanceTo(point(index))<3.8)index++
    this.memory.hillsideIndex=index
    return index<course.length?point(index):this.finish
  }

  approachPillar (bot, movement, target) {
    const sameSite=this.pillarPlan?.target.equals(target)
    if(!sameSite){
      const start=bot.entity.position.clone()
      const goal=new goals.GoalNear(target.x,target.y,target.z,3)
      const traversal=Object.create(movement)
      traversal.exclusionAreasStep=[...(movement.exclusionAreasStep || []).filter(rule=>rule!==this.stepExclusion),
        block=>this.blockedSteps.has(this.stepKey(block.position))?6:0]
      const search=bot.pathfinder.getPathFromTo(traversal,start,goal,{timeout:6500,tickTimeout:16,searchRadius:480})
      const plan=this.pillarPlan={target:target.clone(),start,done:false}
      bot.pathfinder.setGoal(null)
      this.ownsGoal=false
      const advance=()=>{
        if(this.pillarPlan!==plan || bot.entity.position.distanceTo(start)>3)return
        try{
          const result=search.next().value?.result
          if(result?.status==='partial'){setTimeout(advance,2);return}
          plan.path=result?.status==='success'?result.path:null
        }catch{plan.path=null}
        plan.done=true
        plan.retryAt=this.now()+8000
      }
      advance()
    }
    const plan=this.pillarPlan
    const pos=bot.entity.position,now=this.now()
    if(!plan.done && pos.distanceTo(plan.start)>3){this.pillarPlan=null;return true}
    if(!plan.done){this.detail='Finding a walkable route to the city pillar';return true}
    if(!plan.path?.length){
      this.detail='Looking for an accessible route to the city pillar'
      if(this.now()>=plan.retryAt)this.pillarPlan=null
      return true
    }
    this.detail='Walking the route to the city pillar'
    if(plan.leg){
      if(pos.distanceTo(plan.leg)<2){
        plan.cursor=plan.next
        plan.leg=null
      }else{
        if(pos.distanceTo(plan.progress)>1.1){plan.progress=pos.clone();plan.moved=now}
        if(bot.pathfinder.goal===plan.goal && now-plan.moved<4500)return true
        plan.leg=null
        if(plan.fallback===plan.next){this.pillarPlan=null;return true}
        plan.fallback=plan.next
        this.path=plan.path.slice(plan.cursor || 0,plan.next+1)
        const end=this.path.at(-1)
        return this.followSurface(bot,new Vec3(end.x,end.y,end.z))
      }
    }
    let closest=plan.cursor || 0
    const limit=Math.min(plan.path.length,closest+18)
    for(let i=closest+1;i<limit;i++)if(pos.distanceTo(plan.path[i])<pos.distanceTo(plan.path[closest]))closest=i
    plan.cursor=closest
    if(pos.distanceTo(plan.path[closest])>6){this.pillarPlan=null;return true}
    if(closest===plan.path.length-1 && pos.distanceTo(plan.path[closest])<1.7){this.pillarPlan=null;return false}
    plan.next=Math.min(plan.path.length-1,closest+12)
    const node=plan.path[plan.next]
    this.leg=plan.leg=new Vec3(node.x,node.y,node.z)
    plan.progress=pos.clone()
    plan.moved=now
    this.goal=plan.goal=new goals.GoalNear(node.x,node.y,node.z,1)
    this.ownsGoal=true
    bot.pathfinder.setGoal(plan.goal)
    return true
  }

  stepAround (bot) {
    if (!bot.setControlState || !bot.look || !bot.blockAt || !bot.entity.onGround) return false
    const pos=bot.entity.position, base=pos.floored(), goal=this.via || this.finish
    const options=[]
    for (const [dx,dz] of [[1,0],[-1,0],[0,1],[0,-1]]) {
      const first=standingHeight(bot,base.x+dx,base.z+dz,pos.y)
      if (first===null) continue
      const y=standingHeight(bot,base.x+2*dx,base.z+2*dz,first)
      if (y===null) continue
      const end=new Vec3(base.x+.5+2*dx,y,base.z+.5+2*dz)
      const key=dx+','+dz
      const recently=this.escapes?.get(key)
      options.push({dx,dz,key,jump:first-pos.y>(bot.physics?.stepHeight ?? .6),score:horizontal(end,goal)+(recently!=null && this.now()-recently<45000 ? 20 : 0)})
    }
    if (!options.length) return false
    const best=options.sort((a,b)=>a.score-b.score)[0]
    this.escapes??=new Map()
    this.escapes.set(best.key,this.now())
    bot.pathfinder.setGoal(null)
    this.ownsGoal=false
    this.leg=null
    bot.look(Math.atan2(-best.dx,-best.dz),0,true).catch(()=>{})
    bot.setControlState('jump',best.jump)
    bot.setControlState('forward',true)
    const start=pos.clone()
    const tick=()=>{
      bot.setControlState('jump',false)
      const feet=bot.entity.position
      const advance=(feet.x-start.x)*best.dx+(feet.z-start.z)*best.dz
      const ahead=feet.offset(.8*best.dx,0,.8*best.dz).floored()
      if(advance>=1.6 || (bot.entity.onGround && standingHeight(bot,ahead.x,ahead.z,feet.y)===null)) this.endStep(bot)
    }
    this.footStep={tick,timer:setTimeout(()=>this.endStep(bot),650)}
    bot.on('physicsTick',tick)
    this.detail='Stepping around the obstruction'
    return true
  }

  roadTarget (pos) {
    const road=this.route.road
    if (!road || this.memory.arrived) return
    const dist=i=>Math.hypot(pos.x-road[i][0],pos.z-road[i][1])
    let index=this.memory.roadIndex
    if (!Number.isInteger(index) || index<0 || index>road.length || (index<road.length && dist(index)>100)) {
      index=road.reduce((best,_,i)=>dist(i)<dist(best)?i:best,0)
    }
    const stalledAtPoint=this.roadSince!=null && this.now()-this.roadSince>18000 && this.stalls>this.stallsAtRoadPoint
    while (index<road.length && dist(index)<(stalledAtPoint && index===this.memory.roadIndex ? 10 : 5)) index++
    if(index!==this.memory.roadIndex || this.roadSince==null) {
      this.roadSince=this.now()
      this.stallsAtRoadPoint=this.stalls
    }
    this.memory.roadIndex=index
    this.roadLeg=index<road.length
    if(this.roadLeg){
      this.detail=this.route.directions
      this.via=new Vec3(road[index][0],Math.floor(pos.y),road[index][1])
      const a=road[Math.max(0,index-1)], b=road[index], dx=b[0]-a[0], dz=b[1]-a[1]
      this.roadSection={x:a[0],z:a[1],dx,dz,lengthSquared:dx*dx+dz*dz}
    }
  }

  roadCost (pos) {
    if(!this.roadLeg || !this.roadSection) return 0
    const s=this.roadSection, x=pos.x-s.x, z=pos.z-s.z
    const fraction=Math.max(0,Math.min(1,(x*s.dx+z*s.dz)/(s.lengthSquared || 1)))
    // The movement engine charges this for both feet and head. Keep a usable detour cheaper than exhausting the search.
    return Math.min(6,Math.max(0,Math.hypot(x-fraction*s.dx,z-fraction*s.dz)-2.2))*.10
  }

  recoverPassage (bot) {
    const landing=this.memory.landing
    if(!landing || !this.checkpoint || !this.route.hub || this.roadSince==null ||
       this.now()-this.roadSince<45000 || this.stalls-this.stallsAtRoadPoint<4 ||
       this.now()-(this.memory.lastRecovery || 0)<15*60000 || horizontal(bot.entity.position,new Vec3(...landing))>105) return false
    // Rejoin the marked road using the player's ordinary return stone if stranded near the passage.
    this.memory.lastRecovery=this.now()
    this.save(true)
    this.checkpoint.busy=true
    this.state='returning to the passage'
    this.detail='Taking the Cloud Temple connection back to the marked road'
    bot.pathfinder.setGoal(null)
    this.ownsGoal=false
    this.leg=null
    this.checkpoint.personalMenu(bot).then(async ({window,rows})=>{
      const cloud=travelOption(rows,['Cloud Temple'])
      if(cloud==null){bot.closeWindow(window);return}
      await bot.clickWindow(cloud,0,0)
      const wait=require('node:timers/promises').setTimeout
      for(let i=0;i<28;i++){
        await wait(400)
        if(horizontal(bot.entity.position,new Vec3(...this.route.hub.entry))<this.route.hub.radius)break
      }
    }).catch(()=>{this.detail='The Cloud Temple connection was unavailable'}).finally(()=>{
      this.checkpoint.busy=false
      this.recent=[]
      this.blockedSteps.clear()
      this.roadSince=this.now()
    })
    return true
  }

  temple (bot) {
    const hub = this.route.hub
    const pos = bot.entity.position
    if (!hub || horizontal(pos, new Vec3(...hub.entry)) > hub.radius) {
      this.via = null
      return false
    }
    const entry = new Vec3(...hub.entry), hall = new Vec3(...hub.hall), pillar = new Vec3(...hub.pillar)
    // Enter through the public concourse. Approaching the beacon above or below the hall cannot activate it.
    this.via = pos.x > entry.x + 5 ? entry : pos.x > hall.x + 8 ? hall : pillar
    this.detail = 'Cloud Temple · ' + this.route.passage
    if (horizontal(pos, pillar) > 26) return false
    const blocks = [-2,-1,0,1,2].map(dy=>bot.blockAt(pillar.offset(0,dy,0))).filter(b=>b?.name==='amethyst_block')
    const visible = blocks.find(b=>pos.offset(0,1.62,0).distanceTo(b.position.offset(.5,.5,.5))<=4.4 && bot.canSeeBlock(b))
    if (!visible || !this.pillarLabel(bot, pillar)) return false
    if (this.ownsGoal) {bot.pathfinder.setGoal(null); this.ownsGoal=false; this.leg=null}
    this.state = 'at the travel pillar'
    if (this.pillarPending || this.retryAt>this.now()) return true
    this.pillarPending = true
    this.retryAt = this.now()+16000
    this.usePillar(bot,visible).catch(()=>{this.detail='Waiting for the travel pillar to respond'}).finally(()=>{this.pillarPending=false})
    return true
  }

  pillarLabel (bot, pillar) {
    return Object.values(bot.entities).some(e=>['armor_stand','text_display'].includes(e.name) &&
      horizontal(e.position,pillar)<1.6 && e.metadata?.some(m=>m && typeof m==='object' &&
        words(menuText(bot,m))===words(this.route.passage)))
  }

  async usePillar (bot, block) {
    const { setTimeout: wait } = require('node:timers/promises')
    const origin = bot.entity.position.clone()
    if (bot.currentWindow) return
    await bot.activateBlock(block)
    for (let i=0;i<15 && !bot.currentWindow;i++) {
      await wait(120)
      if (horizontal(origin,bot.entity.position)>100) { this.transitStart=origin;return }
    }
    const window=bot.currentWindow
    if (!window) return
    const title=menuText(bot,window.title)
    const menu=window.slots.slice(0,window.inventoryStart).flatMap((s,i)=>s?[{slot:i,name:menuText(bot,s.customName)||s.displayName,lore:(s.customLore||[]).map(c=>menuText(bot,c))}]:[])
    const slot=travelOption(menu,[this.route.passage,this.route.destination,this.route.realm.replace(/^Kingdom of /i,'')])
    if (slot===null) {
      this.detail='Travel menu: '+[title,...menu.filter(i=>i.name.trim() && !i.name.endsWith('Pane')).slice(0,4).map(i=>i.name)].join(' · ').slice(0,120)
      if (bot.currentWindow===window)bot.closeWindow(window)
      return
    }
    this.transitStart=origin
    this.detail='Taking '+this.route.passage
    await bot.clickWindow(slot,0,0)
  }

  walk (bot, movement, motor) {
    const measured = this.measure(bot)
    if (this.checkpoint?.busy) return true
    const needsPillar=this.memory.arrived && this.checkpoint && !this.memory.checkpoint?.verified && !this.memory.searchOutcome
    if (measured.remaining === null || (this.memory.arrived && !needsPillar)) {
      if (this.ownsGoal || this.footStep || this.terrainWalk || this.pillarPlan) this.pause(bot, this.memory.arrived ? 'Reached the city' : 'World changed')
      return false
    }
    if (!motor.journey_travel) {
      this.pause(bot, motor.source || motor.action)
      return false
    }
    if(this.footStep || this.terrainWalk)return true
    if(this.surfaceRetry>this.now())return true
    if (this.movement !== movement && movement.exclusionAreasStep) {
      this.movement=movement
      this.stepExclusion=block=>this.blockedSteps.has(this.stepKey(block.position)) ? 100 : this.roadCost(block.position)
      movement.exclusionAreasStep.push(this.stepExclusion)
    }
    // A cul-de-sac can leave every exit excluded. Expire the exclusions even while there is no active leg.
    for (const [key, expires] of this.blockedSteps) {
      if (expires <= this.now()) this.blockedSteps.delete(key)
    }
    if (needsPillar) {
      this.roadLeg=false
      const site=this.checkpoint.seek(bot)
      if(!site || this.checkpoint.busy) {
        if (this.ownsGoal) bot.pathfinder.setGoal(null)
        this.leg=null
        this.ownsGoal=false
        return true
      }
      this.via=site
      if(this.checkpoint.site && this.approachPillar(bot,movement,site))return true
    } else {
      this.roadLeg=false
      if (this.temple(bot)) return true
      if(!this.via){
        const position=bot.entity.position
        const hillside=this.hillsideTarget(position)
        if(hillside || (horizontal(position,this.finish)<115 && (Math.abs(position.y-this.finish.y)>10 || this.citySearch))){
          if(this.approachElevation(bot,movement,hillside || this.finish) || hillside)return true
        }
      }
      if (!this.via) this.roadTarget(bot.entity.position)
      if (!this.via || this.roadLeg) {
        if(this.recoverPassage(bot))return true
      }
    }
    const pos = bot.entity.position
    const now = this.now()
    if (this.leg && this.ownsGoal) {
      // Jumping against a ledge changes Y on every attempt without advancing along the route.
      if (horizontal(pos,this.lastPosition) > 1.25) {
        this.lastPosition = pos.clone()
        this.lastMoved = now
      }
      if (pos.distanceTo(this.leg) <= 2.4) {
        this.leg = null
      } else if (now - this.lastMoved < 5500 && bot.pathfinder.goal === this.goal) return true
      else {
        this.recent.push(this.leg)
        this.stalls++
        const next=(this.path || []).filter(n=>horizontal(n,pos)>.85).sort((a,b)=>horizontal(a,pos)-horizontal(b,pos))[0]
        if(next && horizontal(pos,next)<4){
          for(const dy of [-1,0,1])this.blockedSteps.set(this.stepKey(new Vec3(next.x,next.y+dy,next.z)),now+60000)
          const block=new Vec3(next.x,next.y,next.z).floored()
          this.lastObstacle={step:block.toArray(),feet:pos.floored().toArray(),blocks:[-1,0,1].map(dy=>bot.blockAt(block.offset(0,dy,0))?.name)}
        }
        this.escapeUntil=now+7000
        this.leg = null
        if(this.stalls>=2 && this.stepAround(bot))return true
      }
    }
    if (this.retryAt > now) return true
    const next = this.pickLeg(bot, movement)
    if (!next) {
      if (bot.pathfinder.goal === this.goal) bot.pathfinder.setGoal(null)
      this.state = 'finding a route'
      this.detail = 'Checking the terrain for another way through'
      this.retryAt = now + 2200
      if(this.stalls && this.stepAround(bot))return true
      return true
    }
    this.state = needsPillar ? 'finding a soulstone' : 'traveling'
    if (!this.via) this.detail = this.route.directions
    if(this.stalls>(this.stallsAtRoadPoint ?? 0) && this.followSurface(bot,next))return true
    this.leg = next
    this.goal = new goals.GoalNear(next.x, next.y, next.z, 1)
    this.ownsGoal = true
    this.lastPosition = pos.clone()
    this.lastMoved = now
    this.retryAt = 0
    this.recent.push(pos.clone())
    if (this.recent.length > 32) this.recent.splice(0, this.recent.length - 32)
    bot.pathfinder.setGoal(this.goal)
    return true
  }

  stepKey (p) {return [Math.floor(p.x),Math.floor(p.y),Math.floor(p.z)].join(',')}

  pickLeg (bot, movement) {
    const pos = bot.entity.position
    const toward = this.via || this.finish
    const distance = horizontal(pos, toward)
    const angle = Math.atan2(toward.z - pos.z, toward.x - pos.x)
    const escaping=this.escapeUntil>this.now()
    const stride = Math.min(escaping?6:20, Math.max(4, distance))
    if (!escaping && this.via && distance < 72) {
      const target = this.roadLeg ? new goals.GoalNearXZ(toward.x,toward.z,2) : new goals.GoalNear(toward.x,toward.y,toward.z,2)
      const { value } = bot.pathfinder.getPathFromTo(movement,pos,target,{timeout:150,tickTimeout:65,searchRadius:92}).next()
      const path = value.result.path
      const endpoint=path.at(-1)
      const approaching=endpoint && horizontal(endpoint,toward)<distance-2
      if (path.length>2 && (value.result.status==='success' || (value.result.status==='partial' && approaching))) {
        const step=path[Math.min(22,path.length-1)]
        this.path=path
        return new Vec3(step.x,step.y,step.z)
      }
    }
    let best, bestScore = -Infinity
    for (const offset of escaping?[60,-60,90,-90,125,-125,180,30,-30,0]:bearings) {
      const direction = angle + offset * Math.PI / 180
      const x = pos.x + stride * Math.cos(direction), z = pos.z + stride * Math.sin(direction)
      const target = !escaping && distance < 22 && offset === 0 && !this.roadLeg ? new goals.GoalNear(toward.x, toward.y, toward.z, this.via ? 2 : 5) : new goals.GoalNearXZ(x, z, escaping?0:2)
      // This independent generator never replaces the pathfinder's active search.
      const { value } = bot.pathfinder.getPathFromTo(movement, pos, target, { timeout: 28, tickTimeout: 28, searchRadius: 38 })
        .next()
      const path = value.result.path
      const endpoint = path.at(-1)
      if (!endpoint) continue
      const end = new Vec3(endpoint.x, endpoint.y, endpoint.z)
      if (horizontal(pos, end) < 2.5) continue
      const progress = distance - horizontal(end, toward)
      const backtrack = this.recent.reduce((n, previous) => n + Math.max(0, 7 - horizontal(end, previous)), 0)
      const ground = bot.blockAt(end.offset(0, -0.2, 0))
      const score = (escaping ? .25 : 1)*progress - 2.5 * backtrack - 0.12 * value.result.cost + (road.test(ground?.name) ? 2 : 0)
      if (score > bestScore) { best = end; bestScore = score; this.path=path }
      if (offset === 0 && value.result.status === 'success' && progress >= stride * 0.7 && backtrack === 0) break
    }
    return best
  }
}

module.exports = { RealmJourney, travelOption }
