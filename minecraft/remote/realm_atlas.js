'use strict'

const fs = require('node:fs')
const { setTimeout: wait } = require('node:timers/promises')
const { RealmJourney } = require('./realm_journey')
const { emeraldColumns } = require('./soulstone_checkpoint')

class RealmAtlas {
  constructor (routes, file, culture, now=Date.now) {
    this.file=file
    this.indexFile=file.replace(/\.json$/,'.atlas.json')
    this.now=now
    this.primary=routes[0].id
    this.data=fs.existsSync(this.indexFile)?JSON.parse(fs.readFileSync(this.indexFile,'utf8')):{}
    this.data.markers??={}
    this.data.tour??=true
    this.routes=new Map([...routes,...Object.values(this.data.markers)].map(r=>[r.id,r]))
    this.trips=new Map()
    const first=routes.find(r=>r.culture===culture) || routes[0]
    this.current=this.trip(this.routes.has(this.data.active)?this.data.active:first.id)
    this.scanAfter=0
    this.departAfter=0
  }

  trip (id) {
    if(!this.trips.has(id)){
      const route=this.routes.get(id)
      if(!route)throw Error('Unknown travel destination')
      const file=id===this.primary?this.file:this.file.replace(/\.json$/,'.'+id+'.json')
      const trip=new RealmJourney(route,file,this.now)
      trip.onColumns=columns=>this.recordColumns(columns,route.dimension)
      this.trips.set(id,trip)
    }
    return this.trips.get(id)
  }

  persist () {
    this.data.active=this.current.route.id
    fs.writeFileSync(this.indexFile+'.tmp',JSON.stringify(this.data))
    fs.renameSync(this.indexFile+'.tmp',this.indexFile)
  }

  save (force) { this.current.save(force) }

  async discoverRealms (bot) {
    const dimension=bot.game.dimension
    if(dimension!==this.current.route.dimension || this.data.directoryChecked>this.now()-86400000)return
    const controller=new AbortController()
    const ended=()=>controller.abort()
    bot.once('end',ended)
    try{
      const matches=await bot.tabComplete('/realm info ',false,false,3000)
      const names=[...new Set(matches.map(entry=>entry.match || entry).filter(name=>typeof name==='string' && /^[a-z0-9_]{2,48}$/.test(name)))]
      if(!names.length)return
      let resolved=0
      for(const name of names){
        if(controller.signal.aborted)return
        const known=[...this.routes.values()].find(r=>r.region===name)
        if(known && !this.data.markers[known.id]){resolved++;continue}
        const position=await readRealmMarker(bot,name,controller.signal)
        if(position){
          resolved++
          const id='realm-'+name
          const label=name.split('_').map(w=>w[0].toUpperCase()+w.slice(1)).join(' ')
          const route={id,region:name,destination:label,realm:'Azuras realm marker',dimension,
            position:position.xyz,horizontalMarker:!position.point,radius:18,registerCheckpoint:true}
          // A mapped region locates a search area. Only a physical pillar menu can establish a binding.
          this.routes.set(id,route);this.data.markers[id]=route;this.persist()
        }
        await wait(1400,undefined,{signal:controller.signal})
      }
      if(resolved){this.data.directoryChecked=this.now();this.persist()}
    }finally{bot.removeListener('end',ended)}
  }

  recordColumns (columns,dimension) {
    let changed=false
    for(const p of columns){
      const id='emerald-'+p.x+'-'+p.z
      if(this.routes.has(id) || [...this.routes.values()].some(r=>r.dimension===dimension &&
          r.nationPillar?.[0]===p.x && r.nationPillar[2]===p.z))continue
      const nearCity=[...this.routes.values()].find(r=>!r.columnOnly && r.dimension===dimension &&
        Math.hypot(p.x-r.position[0],p.z-r.position[2])<=200)
      const route={id,dimension,position:p.toArray(),nationPillar:p.toArray(),columnOnly:true,
        destination:'Emerald column at '+p.x+', '+p.z,realm:nearCity?.destination || 'Azuras',
        radius:12,registerCheckpoint:true}
      this.data.markers[id]=route
      this.routes.set(id,route)
      changed=true
    }
    if(changed)this.persist()
  }

  surveyAlongRoad (bot) {
    if(this.now()<this.scanAfter || bot.game.dimension!==this.current.route.dimension)return
    this.scanAfter=this.now()+12000
    const pos=bot.entity.position
    if(this.lastScan && pos.distanceTo(this.lastScan)<32)return
    this.lastScan=pos.clone()
    this.recordColumns(emeraldColumns(bot),bot.game.dimension)
  }

  addCity (name,x,z) {
    name=String(name || '').trim()
    if(!name || name.length>60 || /[\u0000-\u001f]/.test(name) ||
       ![x,z].every(n=>Number.isInteger(n) && Math.abs(n)<=30000000))throw Error('Enter a city name and integer map coordinates')
    const id='city-'+x+'-'+z
    const known=[...this.routes.values()].find(r=>r.position[0]===x && r.position[2]===z)
    if(known)return known.id
    this.data.markers[id]={id,destination:name,realm:'Azuras',dimension:this.current.route.dimension,
      position:[x,0,z],horizontalMarker:true,radius:18,registerCheckpoint:true}
    this.routes.set(id,this.data.markers[id])
    this.persist()
    return id
  }

  destinations () {
    return [...this.routes.keys()].map(id=>{
      const {route,memory}=this.trip(id)
      const saved=memory.checkpoint
      const duplicate=route.columnOnly && !saved?.verified && [...this.trips.values()].find(t=>t.route.id!==id && t.memory.checkpoint?.verified &&
        t.memory.checkpoint.position[0]===route.position[0] && t.memory.checkpoint.position[2]===route.position[2])
      return {id,name:saved?.label || route.destination,visited:Boolean(memory.arrived),verified:saved?.verified===true,
        number:saved?.number,position:saved?.position || memory.pillarPosition || route.position,outcome:memory.searchOutcome,duplicate:Boolean(duplicate)}
    }).filter(row=>!row.duplicate)
  }

  measure (bot) {
    return {...this.current.measure(bot),active_id:this.current.route.id,tour:this.data.tour,
      destinations:this.destinations()}
  }

  select (bot,id) {
    const next=this.trip(id)
    if(this.current.checkpoint?.busy)throw Error('Finish the current soulstone interaction first')
    this.current.pause(bot,'Changing destination')
    const movement=this.current.movement
    if(movement && this.current.stepExclusion){
      movement.exclusionAreasStep=movement.exclusionAreasStep.filter(rule=>rule!==this.current.stepExclusion)
      this.current.movement=null
    }
    this.current.save(true)
    this.current=next
    this.departAfter=0
    this.persist()
  }

  visit (bot,id) {
    this.select(bot,id)
    const trip=this.current
    this.data.tour=false
    this.persist()
    if(trip.memory.checkpoint?.verified)return trip.checkpoint.returnTo(bot)
    delete trip.memory.searchOutcome
    delete trip.memory.pillarIndex
    trip.checkpoint.searchIndex=undefined
    trip.checkpoint.failed.clear()
    trip.checkpoint.retryAt=0
    trip.checkpoint.site=null
    trip.checkpoint.note=''
    const stillHere=bot.game.dimension===trip.route.dimension && Math.hypot(bot.entity.position.x-trip.finish.x,bot.entity.position.z-trip.finish.z)<=trip.route.radius
    trip.memory.arrived=stillHere
    if(!stillHere)delete trip.memory.arrival
    trip.state=stillHere?'finding a soulstone':'traveling'
    trip.save(true)
  }

  setTour (enabled) {
    this.data.tour=enabled
    this.departAfter=0
    this.persist()
  }

  walk (bot,movement,motor) {
    this.surveyAlongRoad(bot)
    const trip=this.current
    if(this.data.tour && trip.memory.arrived && (trip.memory.checkpoint?.verified || trip.memory.searchOutcome) && !trip.checkpoint.busy){
      // Give the resident time to meet people before leaving a town or a saved pillar.
      if(!this.departAfter)this.departAfter=this.now()+60000
      if(this.now()>=this.departAfter && ['explore','observe','rest','notice'].includes(motor?.action)){
        const pos=bot.entity.position
        const distance=row=>Math.hypot(pos.x-row.position[0],pos.z-row.position[2])
        const candidates=this.destinations().filter(row=>row.id!==trip.route.id && !row.verified && !row.outcome)
        candidates.sort((a,b)=>distance(a)-distance(b))
        if(candidates.length)this.select(bot,candidates[0].id)
        else this.departAfter=this.now()+60000
      }
    }
    return this.current.walk(bot,movement,motor)
  }
}

function readRealmMarker (bot,name,signal) {
  return new Promise(resolve=>{
    let matched=false
    const abort=()=>done(null)
    const timer=setTimeout(abort,2400)
    function done(value){
      clearTimeout(timer);bot.removeListener('message',listen)
      signal.removeEventListener('abort',abort);resolve(value)
    }
    function listen(message,kind){
      if(kind!=='system')return
      for(const line of message.toString().replace(/§./g,'').split(/\r?\n/)){
        const header=/^Region:\s*([\w-]+)/i.exec(line)
        if(header)matched=header[1].toLowerCase()==='realm_'+name
        const bounds=matched && /^Bounds:\s*\(\s*(-?\d+),\s*(-?\d+),\s*(-?\d+)\s*\)\s*->\s*\(\s*(-?\d+),\s*(-?\d+),\s*(-?\d+)\s*\)/i.exec(line)
        if(!bounds)continue
        const [x,y,z,x2,y2,z2]=bounds.slice(1).map(Number)
        return done({xyz:[Math.round((x+x2)/2),Math.round((y+y2)/2),Math.round((z+z2)/2)],point:x===x2 && y===y2 && z===z2})
      }
    }
    if(signal.aborted){abort();return}
    signal.addEventListener('abort',abort,{once:true});bot.on('message',listen)
    bot.chat('/rg info realm_'+name)
  })
}

module.exports={RealmAtlas,readRealmMarker}
