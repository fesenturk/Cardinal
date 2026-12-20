'use strict'
const { test } = require('node:test')
const assert = require('node:assert/strict')
const fs = require('node:fs')
const path = require('node:path')
const os = require('node:os')
const { Vec3 } = require('vec3')
const { RealmJourney, travelOption } = require('./realm_journey')
const { SoulstoneCheckpoint,freeBinding } = require('./soulstone_checkpoint')

test('a journey yields for a speaker and measures its arrival on the correct surface across a reconnect', t => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'cardinal-trip-'))
  t.after(() => fs.rmSync(dir,{recursive:true,force:true}))
  const file = path.join(dir,'journey.json')
  const route = {id:'highland',position:[164,70,250],radius:8,dimension:'overworld',destination:'Hill town',realm:'Highlands'}
  const bot = {game:{dimension:'overworld'},entity:{position:new Vec3(50,68,250)},pathfinder:{setGoal(g){this.goal=g}}}
  const trip = new RealmJourney(route,file,()=>250000)
  trip.pickLeg=()=>new Vec3(70,68,250)
  assert.ok(trip.walk(bot,{}, {journey_travel:true}))
  const firstGoal=bot.pathfinder.goal
  bot.entity.position.x=55
  assert.ok(trip.walk(bot,{}, {journey_travel:true}))
  assert.equal(bot.pathfinder.goal, firstGoal)
  assert.equal(trip.walk(bot,{}, {action:'listen',source:'conversation'}),false)
  assert.equal(bot.pathfinder.goal,null)
  assert.equal(trip.measure(bot).state,'paused')
  assert.ok(trip.walk(bot,{}, {journey_travel:true}))
  bot.entity.position=new Vec3(164,14,250)
  assert.equal(trip.measure(bot).state,'traveling')
  bot.game.dimension='other-world'
  bot.entity.position=new Vec3(164,70,250)
  assert.equal(trip.measure(bot).remaining,null)
  bot.game.dimension='overworld'
  assert.equal(trip.measure(bot).state,'arrived')
  assert.deepEqual(new RealmJourney(route,file).measure(bot).arrival,[164,70,250])
})

test('a soul beacon menu uses a named travel option, and a landing needs a measured transfer', () => {
  const destinations=['Northeast Passage','Norland']
  assert.equal(travelOption([{slot:1,name:'Bind to Norland',lore:['Left-click to bind']},
    {slot:2,name:'Teleport',lore:['Left-click to teleport to Northeast Passage']},
    {slot:6,name:'Teleport',lore:['Left-click to teleport to West Mesa']}],destinations),2)
  assert.equal(travelOption([{slot:3,name:'Western Shore',lore:['Click to teleport']}],destinations),null)
  const trip = new RealmJourney({id:'north',dimension:'test',position:[200,20,-1800],radius:8})
  trip.transitStart = new Vec3(500,20,3000)
  const bot={game:{dimension:'test'},entity:{position:new Vec3(501,20,3001)}}
  assert.equal(trip.measure(bot).landing,undefined)
  bot.entity.position=new Vec3(1200,47,-900)
  assert.deepEqual(trip.measure(bot).landing,[1200,47,-900])
  assert.equal(trip.measure(bot).state,'traveling')
})

test('a checkpoint uses the first available binding and verifies it in the personal menu', async () => {
  const bound=(slot,name)=>({slot,name,lore:['Left-click to teleport to '+name]})
  const first=[bound(10,'Cloud Temple'),bound(11,'Previous home'),{slot:13,name:'LOCKED',lore:[]}]
  assert.deepEqual(freeBinding(first),{number:2,slot:12})
  assert.equal(freeBinding([...first,bound(12,'Other home')]),null)
  const trip={memory:{arrived:true},route:{checkpointNames:['Verdrgrad']},save(){this.saved=true}}
  const cp=new SoulstoneCheckpoint(trip)
  const reads=[first,[...first,bound(12,'Verdrgrad Gate')]]
  cp.personalMenu=async()=>({window:{},rows:reads.shift()})
  const commands=[], bot={closeWindow(){},lookAt:async()=>{},chat:c=>commands.push(c)}
  await cp.bind(bot,{position:new Vec3(210,78,-1850)})
  assert.deepEqual(commands,['/ss bind 2'])
  assert.equal(trip.memory.checkpoint.label,'Verdrgrad Gate')
  assert.equal(trip.memory.checkpoint.number,2)
  assert.equal(trip.saved,true)
  cp.personalMenu=async()=>({window:{},rows:[...first,bound(12,'Somewhere else')]})
  bot.pathfinder={setGoal(){}}
  await cp.returnTo(bot)
  assert.match(cp.status().status,/absent/)
})

test('jumping in place at a ledge does not reset the travel watchdog', () => {
  let now=0
  const trip=new RealmJourney({id:'walk',dimension:'world',position:[80,5,0],radius:3},null,()=>now)
  const bot={game:{dimension:'world'},entity:{position:new Vec3(10,5,0)},pathfinder:{setGoal(g){this.goal=g}},blockAt:()=>({name:'stone'})}
  const moves={exclusionAreasStep:[]}
  trip.pickLeg=()=>{trip.path=[new Vec3(11,5,0),new Vec3(12,5,0)];return new Vec3(20,5,0)}
  trip.walk(bot,moves,{journey_travel:true})
  for(let t=1;t<=7;t++){now=t*1000;bot.entity.position.y=5+t%2;trip.walk(bot,moves,{journey_travel:true})}
  assert.equal(trip.stalls,1)
  assert.equal(moves.exclusionAreasStep[0]({position:new Vec3(11,5,0)}),100)
})

test('blocked exits reopen even if a traveler has no active path', () => {
  let now=0
  const trip=new RealmJourney({id:'exit',dimension:'world',position:[20,5,0],radius:2},null,()=>now)
  const bot={game:{dimension:'world'},entity:{position:new Vec3(0,5,0)},pathfinder:{setGoal(g){this.goal=g}}}
  trip.blockedSteps.set('1,5,0',1000)
  trip.pickLeg=()=>trip.blockedSteps.size ? null : new Vec3(5,5,0)
  const moves={exclusionAreasStep:[]}
  trip.walk(bot,moves,{journey_travel:true})
  assert.equal(trip.state,'finding a route')
  now=3000
  trip.walk(bot,moves,{journey_travel:true})
  assert.equal(trip.state,'traveling')
})

test('a hillside footstep jumps to a measured raised block and releases the controls after arrival or conversation', () => {
  const {EventEmitter}=require('node:events')
  const bot=new EventEmitter(), controls={}
  bot.entity={position:new Vec3(1.5,10,2.5),onGround:true}
  bot.pathfinder={setGoal(){}}
  bot.look=async()=>{}
  bot.setControlState=(name,value)=>{controls[name]=value}
  const trip=new RealmJourney({id:'hill',position:[12,14,2],radius:2})
  const end=new Vec3(2.5,11,2.5)
  trip.path=[end]
  assert.ok(trip.followSurface(bot,end))
  bot.emit('physicsTick')
  assert.equal(controls.jump,true)
  bot.entity.position=end.clone()
  bot.emit('physicsTick')
  assert.equal(controls.forward,false)
  assert.equal(bot.listenerCount('physicsTick'),0)
  trip.followSurface(bot,end)
  trip.pause(bot,'conversation')
  assert.equal(bot.listenerCount('physicsTick'),0)
  assert.equal(controls.jump,false)
})

test('recovery walks across flat ground and slabs, jumps once for a block and stops at a wall', t => {
  const {EventEmitter}=require('node:events')
  const bot=new EventEmitter(), controls={}
  const trip=new RealmJourney({id:'recovery',position:[10,5,0],radius:1})
  let rise=0
  bot.entity={position:new Vec3(.5,5,.5),onGround:true}
  bot.pathfinder={setGoal(){}}
  bot.look=async()=>{}
  bot.setControlState=(key,value)=>{controls[key]=value}
  bot.blockAt=({x,y,z})=>{
    if (z!==0 || x<1 || x>2) return null
    const height=Math.min(1,5+rise-y)
    return height>0 ? {name:'stone',shapes:[[0,0,0,1,height,1]]} : {name:'air',shapes:[]}
  }
  t.after(()=>trip.endStep(bot))
  for (rise of [0,.5,1]) {
    assert.equal(trip.stepAround(bot),true)
    assert.equal(controls.forward,true)
    assert.equal(controls.jump,rise===1)
    bot.emit('physicsTick')
    assert.equal(controls.jump,false)
    trip.pause(bot,'interrupted')
    assert.equal(controls.forward,false)
    assert.equal(bot.listenerCount('physicsTick'),0)
  }
  rise=2
  assert.equal(trip.stepAround(bot),false)
  assert.equal(controls.forward,false)
})

test('contact with a wall never requests repeated jumps at a level waypoint', () => {
  const {EventEmitter}=require('node:events'), bot=new EventEmitter(), controls={}
  const trip=new RealmJourney({id:'collision',dimension:'world',position:[8,5,0],radius:1})
  bot.game={dimension:'world'}
  bot.entity={position:new Vec3(.5,5,.5),onGround:true,isCollidedHorizontally:true}
  bot.pathfinder={setGoal(){}}
  bot.look=async()=>{}
  bot.setControlState=(key,value)=>{controls[key]=value}
  trip.path=[new Vec3(1.5,5,.5)]
  assert.ok(trip.followSurface(bot,trip.path[0]))
  for(let i=0;i<5;i++){bot.emit('physicsTick');assert.equal(controls.jump,false)}
  bot.game.dimension='elsewhere'
  trip.walk(bot,{}, {journey_travel:true})
  assert.equal(controls.forward,false)
  assert.equal(bot.listenerCount('physicsTick'),0)
})

test('the Java 1.21.11 movement simulation clears flat ground, a slab and a full ledge', () => {
  const {Physics,PlayerState}=require('prismarine-physics')
  const {EventEmitter}=require('node:events')
  const version='1.21.11', data=require('minecraft-data')(version), Block=require('prismarine-block')(version)
  for (const rise of [0,.5,1]) {
    const world={getBlock(position){
      const at=position.floored()
      let name='air'
      if (at.y<5 || (at.x>=1 && at.y===5 && rise===1)) name='stone'
      else if (at.x>=1 && at.y===5 && rise===.5) name='stone_slab'
      const block=name==='stone_slab' ? Block.fromProperties(name,{type:'bottom',waterlogged:false},0) :
        Block.fromStateId(data.blocksByName[name].defaultState,0)
      block.position=at
      return block
    }}
    const bot=new EventEmitter(), controls={forward:false,back:false,left:false,right:false,jump:false,sprint:false,sneak:false}
    Object.assign(bot,{version,physics:Physics(data,world),blockAt:world.getBlock,inventory:{slots:[]},
      entity:{position:new Vec3(.5,5,.5),velocity:new Vec3(0,0,0),yaw:0,pitch:0,onGround:true,effects:{},attributes:{}},
      pathfinder:{setGoal(){}},jumpTicks:0,jumpQueued:false,fireworkRocketDuration:0})
    bot.look=async(yaw,pitch)=>{Object.assign(bot.entity,{yaw,pitch})}
    let jumps=0, tick=0
    bot.setControlState=(key,value)=>{if(key==='jump' && value && !controls.jump)jumps++;controls[key]=value}
    const trip=new RealmJourney({id:'course',position:[3.5,5+rise,.5],radius:1},null,()=>50*tick)
    trip.path=[1.5,2.5,3.5].map(x=>new Vec3(x,5+rise,.5))
    assert.ok(trip.followSurface(bot,trip.path.at(-1)))
    for (;tick<60;tick++){
      bot.emit('physicsTick')
      bot.physics.simulatePlayer(new PlayerState(bot,controls),world).apply(bot)
    }
    assert.ok(bot.entity.position.x>=3.2,'did not clear course with rise '+rise)
    assert.equal(bot.entity.position.y,5+rise)
    assert.equal(jumps,rise===1 ? 1 : 0)
    assert.equal(controls.forward,false)
  }
})

test('a new wall, a sealed diagonal and a vertical-only waypoint release the keys without spinning', () => {
  const {EventEmitter}=require('node:events')
  const version='1.21.11', data=require('minecraft-data')(version), Block=require('prismarine-block')(version)
  const air=Block.fromStateId(data.blocksByName.air.defaultState,0)
  const stone=Block.fromStateId(data.blocksByName.stone.defaultState,0)
  for (const [name,target] of [['wall',[1.5,5,.5]],['corner',[1.5,5,1.5]],['elevation',[.5,7,.5]]]) {
    let closed=name==='corner', turns=0, now=0
    const effects=[], bot=new EventEmitter(), controls={}
    bot.entity={position:new Vec3(.5,5,.5),onGround:true}
    bot.pathfinder={setGoal(){}}
    bot.setControlState=(key,value)=>{controls[key]=value; if(value)effects.push(key)}
    bot.look=async()=>{turns++}
    bot.blockAt=({x,y,z})=>{
      const neighbor=Math.abs(x)+Math.abs(z)===1
      return y<5 || (closed && neighbor && y<7) ? stone : air
    }
    const trip=new RealmJourney({id:name,dimension:'world',position:target,radius:.1},null,()=>now)
    trip.path=[new Vec3(...target)]
    assert.ok(trip.followSurface(bot,trip.path[0]))
    // Change the geometry after navigation started and before the next physics step.
    closed=true
    for(let i=0;i<40;i++){bot.emit('physicsTick');now+=50}
    assert.equal(trip.stalls,1,name)
    assert.equal(trip.lastObstacle.reason,{wall:'obstructed landing',corner:'obstructed corner',elevation:'wrong elevation'}[name])
    assert.equal(turns,0,name)
    assert.deepEqual(effects,[],name)
    assert.equal(controls.forward,false)
    assert.equal(bot.listenerCount('physicsTick'),0)
  }
})

test('a traveler under the bridge takes the graded approach and resumes it after a reconnect', () => {
  const route={id:'ridge',position:[5,80,0],hillsideApproach:[[5,12,0],[20,17,0],[25,28,0]]}
  const trip=new RealmJourney(route)
  assert.deepEqual(trip.hillsideTarget(new Vec3(5,12,0)).toArray(),[20,17,0])
  const resumed=new RealmJourney(route)
  Object.assign(resumed.memory,trip.memory)
  assert.deepEqual(resumed.hillsideTarget(new Vec3(20,17,0)).toArray(),[25,28,0])
  assert.deepEqual(resumed.hillsideTarget(new Vec3(25,28,0)).toArray(),route.position)
  assert.equal(new RealmJourney(route).hillsideTarget(new Vec3(6,79,0)),null)
})

test('a pillar across a wall waits for the complete public path including its detour', async () => {
  const trip=new RealmJourney({id:'pillar',position:[0,20,0]})
  const p=new Vec3(0,10,0), destination=new Vec3(4,20,0),last=new Vec3(3,20,0)
  const bot={entity:{position:p},pathfinder:{setGoal(g){this.goal=g},getPathFromTo:function *(){
    yield {result:{status:'partial',path:[new Vec3(2,10,0)]}}
    yield {result:{status:'success',path:[new Vec3(-1,10,0),last]}}
  }}}
  assert.equal(trip.approachPillar(bot,{},destination),true)
  assert.equal(bot.pathfinder.goal,null)
  await new Promise(resolve=>setTimeout(resolve,10))
  assert.ok(trip.approachPillar(bot,{},destination))
  assert.ok(trip.leg.equals(last))
  assert.equal(trip.pillarPlan.path[0].x,-1)
})

test('a narrow diagonal turns through the open square before crossing the corner of a raised block', () => {
  const trip=new RealmJourney({id:'bend',position:[12,30,4]})
  const cube=[0,0,0,1,1,1]
  const bot={blockAt:p=>({shapes:p.y===72 || (p.x===289 && p.z===-2084 && p.y===73)?[cube]:[]})}
  assert.deepEqual(trip.levelCorner(bot,new Vec3(288.5,73,-2083.5),new Vec3(289.5,73,-2084.5)).toArray(),[288.5,73,-2084.5])
})

test('the atlas keeps older bindings, persists an arbitrary city, and resumes the next trip for the same persona', t=>{
  const {RealmAtlas}=require('./realm_atlas')
  const dir=fs.mkdtempSync(path.join(os.tmpdir(),'cardinal-atlas-'))
  t.after(()=>fs.rmSync(dir,{recursive:true,force:true}))
  const file=path.join(dir,'traveller.json'),routes=[{id:'first',culture:'Test',destination:'First',realm:'North',position:[0,70,0],dimension:'world',radius:10,registerCheckpoint:true}]
  fs.writeFileSync(file,JSON.stringify({id:'first',arrived:true,checkpoint:{verified:true,label:'Old town',slot:12,number:2,position:[5,74,-8]}}))
  let now=86400010
  const atlas=new RealmAtlas(routes,file,'Test',()=>now)
  const bot={game:{dimension:'world'},entity:{position:new Vec3(1,70,1)},registry:{blocksByName:{emerald_block:{id:1}}},findBlocks:()=>[]}
  const city=atlas.addCity('Another town',80,-20)
  assert.equal(atlas.addCity('Duplicate pin',80,-20),city)
  atlas.recordColumns([new Vec3(120,70,20),new Vec3(120,71,20)],'world')
  assert.equal(atlas.destinations().length,3)
  assert.equal(atlas.destinations()[0].number,2)
  assert.deepEqual(atlas.destinations()[0].position,[5,74,-8])
  atlas.walk(bot,{}, {action:'observe'})
  now+=61000
  atlas.walk(bot,{}, {action:'observe'})
  assert.equal(atlas.current.route.id,city)
  const restored=new RealmAtlas(routes,file,'Test')
  assert.equal(restored.current.route.id,city)
  assert.equal(restored.destinations().find(r=>r.id==='first').verified,true)
  assert.equal(restored.destinations().find(r=>r.id===city).verified,false)
  assert.equal(restored.destinations().find(r=>r.id.startsWith('emerald')).visited,false)
})

test('a public realm marker accepts only bounds following its own region header',async()=>{
  const {readRealmMarker}=require('./realm_atlas')
  const bot=new (require('node:events').EventEmitter)()
  bot.chat=c=>{assert.equal(c,'/rg info realm_fenn')
    bot.emit('message','Region: realm_other\nBounds: (1,2,3) -> (1,2,3)','system')
    bot.emit('message','Region: realm_fenn\nBounds: (4,5,6) -> (4,5,6)','chat')
    bot.emit('message','Region: realm_fenn (type=cuboid, priority=0)','system')
    bot.emit('message','Bounds: (-14,72,31) -> (-14,72,31)','system')}
  assert.deepEqual(await readRealmMarker(bot,'fenn',new AbortController().signal),{xyz:[-14,72,31],point:true})
  assert.equal(bot.listenerCount('message'),0)
})

test('the pillar GUI binds an empty slot, checks the server label, and refuses a slot that changed',async()=>{
  const row=(slot,name)=>({slot,name,lore:['Left-click to teleport to '+name]})
  const menu=(title,items)=>{const slots=Array(36).fill(null);for(const [i,customName,...customLore] of items)slots[i]={customName,customLore};return {title,slots,inventoryStart:36}}
  for(const occupied of [false,true]){
    const trip={route:{},memory:{arrived:true},save(){}}, cp=new SoulstoneCheckpoint(trip)
    const before=[row(10,'Cloud Temple'),row(11,'Existing city')],clicks=[]
    const reads=[before,[...before,row(12,'Another city')]]
    cp.personalMenu=async()=>({window:{},rows:reads.shift()})
    const options=[[10,'Cloud Temple','You cannot override this slot']]
    if(occupied)options.push([12,'Another binding','Click to override'])
    const bot={closeWindow(){this.currentWindow=null},lookAt:async()=>{},waitForTicks:async()=>{},
      activateBlock:async function(){this.currentWindow=menu('Another City Pillar',[[13,'Pillar','Left-click to bind to this pillar']])},
      clickWindow:async function(slot){clicks.push(slot);this.currentWindow=slot===13?menu('Override Soulstone Menu',options):null}}
    const binding=cp.bind(bot,{position:new Vec3(-60,72,48)})
    if(occupied){
      await assert.rejects(binding,/still empty/);assert.deepEqual(clicks,[13]);assert.equal(trip.memory.checkpoint,undefined)
    }else{
      await binding;assert.deepEqual(clicks,[13,12]);assert.equal(trip.memory.checkpoint.label,'Another city');assert.equal(trip.memory.checkpoint.number,2)
    }
  }
})
