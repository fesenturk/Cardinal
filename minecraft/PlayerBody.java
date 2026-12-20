package local.cardinal;

import com.mojang.authlib.GameProfile;
import io.netty.channel.ChannelFutureListener;
import io.netty.channel.embedded.EmbeddedChannel;
import java.net.InetSocketAddress;
import java.nio.charset.StandardCharsets;
import java.util.List;
import java.util.ArrayDeque;
import java.util.Random;
import java.util.UUID;
import com.google.gson.JsonObject;
import net.minecraft.network.Connection;
import net.minecraft.network.protocol.Packet;
import net.minecraft.network.protocol.PacketFlow;
import net.minecraft.network.protocol.game.ClientboundPlayerInfoRemovePacket;
import net.minecraft.network.protocol.game.ClientboundPlayerInfoUpdatePacket;
import net.minecraft.server.level.ClientInformation;
import net.minecraft.server.level.ServerPlayer;
import net.minecraft.server.network.CommonListenerCookie;
import net.minecraft.server.network.ServerGamePacketListenerImpl;
import net.minecraft.world.entity.Entity.RemovalReason;
import net.minecraft.world.entity.MoverType;
import net.minecraft.world.phys.Vec3;
import org.bukkit.Bukkit;
import org.bukkit.Color;
import org.bukkit.Location;
import org.bukkit.Material;
import org.bukkit.craftbukkit.CraftWorld;
import org.bukkit.craftbukkit.entity.CraftPlayer;
import org.bukkit.entity.Player;
import org.bukkit.inventory.ItemStack;
import org.bukkit.inventory.meta.LeatherArmorMeta;
import org.bukkit.util.Vector;

/** A server-owned player entity. Human connections continue to use Mojang authentication. */
final class PlayerBody {
    private final class ResidentPlayer extends ServerPlayer {
        private int lastRemaining=-1;
        ResidentPlayer(net.minecraft.server.MinecraftServer server,net.minecraft.server.level.ServerLevel world,GameProfile profile){
            super(server,world,profile,ClientInformation.createDefault());
        }
        @Override public boolean canEat(boolean always){return super.canEat(always || socialTaste);}
        void tickHeldItem(){
            if(!isUsingItem()){lastRemaining=-1;return;}
            if(getUseItemRemainingTicks()==lastRemaining)updateUsingItem(getUseItem());
            lastRemaining=getUseItemRemainingTicks();
        }
    }
    private final ResidentPlayer handle;
    final TableFood table;
    final PlayerActions hands;
    private boolean socialTaste;
    private final EmbeddedChannel channel=new EmbeddedChannel();
    private final UUID id;
    private org.bukkit.Chunk ticket;
    private final Random motion;
    private float headYaw, torsoYaw, pitch, yawVelocity, pitchVelocity, gait;
    private float focusYaw, focusPitch, idleYaw, idlePitch, travelYaw;
    private double pace=.12, curiosity=.32, unease=.08, personalSpace=2.4, speed;
    private final Vector stride=new Vector();
    private Location soundTarget;
    private long attendUntil, nextGlance, nextWander, nodAt=-1000, dodgeUntil, nextSurvey;
    private float dodgeYaw, surveyYaw=Float.NaN;
    private Player watched;
    private String intent="observe";
    private boolean speaking;
    private final ArrayDeque<Location> route=new ArrayDeque<>();
    private Location heardAt,destination,routeTarget,estateStep;
    private double traveled;
    private long heardTick,seenTick,replan,requestId,progressTick;
    private String heardName="",goalName="",navState="idle";
    private double initialRange=-1,bestRange=-1,range=-1;
    private double gaitDistance,verticalTravel,landing;
    private long footfalls;
    private boolean inStride;

    PlayerBody(Location location){this(location,"Cardinal");}
    static UUID profileId(String displayName){
        // Vanilla 26.3 chooses one of 18 default skins by UUID. Index zero is slim Alex.
        UUID local;int n=0;
        do{local=UUID.nameUUIDFromBytes(("JET "+displayName+" resident/"+n++).getBytes(StandardCharsets.UTF_8));}
        while(Math.floorMod(local.hashCode(),18)!=0);
        return local;
    }
    PlayerBody(Location location,String displayName){
        var level=((CraftWorld)location.getWorld()).getHandle();
        var server=level.getServer();
        id=profileId(displayName);
        motion=new Random(id.getLeastSignificantBits()^level.getSeed());
        headYaw=torsoYaw=travelYaw=focusYaw=location.getYaw();
        var profile=new GameProfile(id,displayName);
        handle=new ResidentPlayer(server,level,profile);
        var connection=new Connection(PacketFlow.SERVERBOUND);
        connection.channel=channel;connection.address=new InetSocketAddress("127.0.0.1",0);
        handle.connection=new ServerGamePacketListenerImpl(server,connection,handle,CommonListenerCookie.createInitial(profile,false)){
            @Override public boolean hasClientLoaded(){return true;}
            @Override public void send(Packet<?> p){}
            @Override public void send(Packet<?> p,ChannelFutureListener listener){}
        };
        handle.isRealPlayer=false;
        handle.snapTo(location.getX(),location.getY(),location.getZ(),location.getYaw(),0);
        handle.setYHeadRot(location.getYaw());
        for(Player p:Bukkit.getOnlinePlayers())announce(p);
        level.addNewPlayer(handle);
        var b=player();
        b.addScoreboardTag("cardinal_player_body");b.setInvulnerable(false);
        var kit=b.getEquipment();
        kit.setChestplate(leather(Material.LEATHER_CHESTPLATE,0x74273F));
        kit.setLeggings(leather(Material.LEATHER_LEGGINGS,0x4B3842));
        kit.setBoots(leather(Material.LEATHER_BOOTS,0x4E3427));
        kit.setItemInMainHand(new ItemStack(Material.BOOK));
        table=new TableFood(this);
        hands=new PlayerActions(this,handle);
    }
    private ItemStack leather(Material type,int rgb){
        var item=new ItemStack(type);var meta=(LeatherArmorMeta)item.getItemMeta();meta.setColor(Color.fromRGB(rgb));item.setItemMeta(meta);return item;
    }
    Player player(){return handle.getBukkitEntity();}
    boolean inWater(){
        var feet=player().getLocation().add(0,.15,0).getBlock();
        return player().isInWater() || feet.getType()==Material.WATER || feet.getBlockData() instanceof org.bukkit.block.data.Waterlogged wet && wet.isWaterlogged();
    }
    void attend(Location point){attend(point,4);}
    void attend(Location point,int ticks){soundTarget=point.clone();attendUntil=now()+ticks;}
    boolean canReach(org.bukkit.block.Block block,org.bukkit.util.RayTraceResult hit){
        var pos=new net.minecraft.core.BlockPos(block.getX(),block.getY(),block.getZ());
        return handle.isWithinBlockInteractionRange(pos,0) &&
            hit.getHitPosition().distance(AvatarVision.eyes(player()).toVector())<=handle.blockInteractionRange();
    }
    boolean useCake(org.bukkit.block.Block b,org.bukkit.util.RayTraceResult hit,boolean taste){
        if(!canReach(b,hit) || !b.equals(hit.getHitBlock()) || b.getType()!=Material.CAKE || hit.getHitBlockFace()==null)return false;
        var at=hit.getHitPosition();var pos=new net.minecraft.core.BlockPos(b.getX(),b.getY(),b.getZ());
        var side=net.minecraft.core.Direction.valueOf(hit.getHitBlockFace().name());
        var ray=new net.minecraft.world.phys.BlockHitResult(new Vec3(at.getX(),at.getY(),at.getZ()),side,pos,false);
        var hand=net.minecraft.world.InteractionHand.MAIN_HAND;
        socialTaste=taste;
        try{
            var result=handle.gameMode.useItemOn(handle,handle.level(),handle.getItemInHand(hand),hand,ray);
            if(result.consumesAction())player().swingMainHand();
            return result.consumesAction();
        }finally{socialTaste=false;}
    }
    void announce(Player viewer){
        if(viewer.getUniqueId().equals(id))return;
        ((CraftPlayer)viewer).getHandle().connection.send(tabPacket());
    }
    private ClientboundPlayerInfoUpdatePacket tabPacket(){return ClientboundPlayerInfoUpdatePacket.createSinglePlayerInitializing(handle,true);}
    boolean tabListed(){
        var packet=tabPacket();
        return packet.actions().contains(ClientboundPlayerInfoUpdatePacket.Action.UPDATE_LISTED) &&
            packet.entries().stream().anyMatch(entry->entry.profileId().equals(id) && entry.listed() && entry.profile().name().equals("Cardinal"));
    }
    JsonObject wireRoster(){
        var buf=new net.minecraft.network.RegistryFriendlyByteBuf(io.netty.buffer.Unpooled.buffer(),handle.level().registryAccess());
        try{
            var codec=ClientboundPlayerInfoUpdatePacket.STREAM_CODEC;codec.encode(buf,tabPacket());int bytes=buf.readableBytes();
            var decoded=codec.decode(buf);var entry=decoded.entries().getFirst();var o=new JsonObject();
            o.addProperty("profile",entry.profile().name());o.addProperty("listed",entry.listed());o.addProperty("bytes",bytes);
            o.addProperty("add",decoded.actions().contains(ClientboundPlayerInfoUpdatePacket.Action.ADD_PLAYER));return o;
        }finally{buf.release();}
    }
    static float difference(float to,float from){return (float)Math.IEEEremainder(to-from,360);}
    private static Vector horizontal(float yaw){
        double a=Math.toRadians(yaw);return new Vector(-Math.sin(a),0,Math.cos(a));
    }
    private long now(){return player().getWorld().getGameTime();}
    private void lookAt(Location target){
        Location eye=player().getEyeLocation();
        Vector delta=target.toVector().subtract(eye.toVector());
        if(delta.lengthSquared()<.01)return;
        eye.setDirection(delta);focusYaw=eye.getYaw();focusPitch=Math.clamp(eye.getPitch(),-65f,82f);
    }
    float face(Location target){
        soundTarget=target.clone();attendUntil=now()+16;
        float old=headYaw;lookAt(target);rotate(false);
        return Math.abs(difference(headYaw,old));
    }
    void nod(){if(now()-nodAt>15)nodAt=now();}
    void rememberPoint(String name,Location at){heardAt=at.clone();heardName=name;heardTick=now();}
    void arrived(){
        route.clear();heardAt=destination=routeTarget=estateStep=soundTarget=null;
        watched=null;heardName=goalName="";requestId=attendUntil=dodgeUntil=nextSurvey=nextWander=0;
        headYaw=torsoYaw=travelYaw=focusYaw=player().getYaw();
        yawVelocity=pitchVelocity=0;surveyYaw=Float.NaN;
        intent="observe";navState="idle";stride.zero();inStride=false;speed=0;
        player().setVelocity(new Vector());
    }
    void intend(String action,Player target,double speed,double space,double interest,double tension,boolean talking,double turn,String name,long request){
        long tick=now();
        if(!intent.equals(action))dodgeUntil=0;
        if(request>0 && request!=requestId && (action.equals("approach") || action.equals("retreat")))LifeMechanics.riseForTravel(player());
        if(!name.equalsIgnoreCase(goalName) || request!=requestId){
            route.clear();routeTarget=null;estateStep=null;traveled=0;replan=0;destination=null;initialRange=bestRange=range=-1;progressTick=tick;navState="locating";
        }
        goalName=name;requestId=request;
        if(target!=null){destination=target.getLocation().clone();seenTick=tick;}
        else if(request>0 && heardAt!=null && name.equalsIgnoreCase(heardName) && tick-heardTick<1200 && (destination==null || heardTick>seenTick)){
            destination=heardAt.clone();seenTick=heardTick;
        }
        if(action.equals("explore") && (!intent.equals(action) || tick>=nextWander)){
            travelYaw=(intent.equals(action)?travelYaw:torsoYaw)+(float)(turn+motion.nextGaussian()*14);
            nextWander=tick+35+motion.nextInt(44);
        }
        intent=action;watched=target;pace=speed;personalSpace=space;curiosity=interest;unease=tension;
        if(talking && !speaking)nod();
        speaking=talking;
    }
    void guide(Location goal,Location step){
        var at=player().getLocation();
        if(step==null || goal==null || step.distanceSquared(at)>76 || Math.abs(step.getY()-at.getY())>5 || goal.distanceSquared(at)>90000){
            estateStep=null;destination=null;route.clear();return;
        }
        destination=goal;estateStep=step;seenTick=now();
    }
    private void rotate(boolean walking){
        float offset=difference(focusYaw,headYaw);
        float rate=(float)(7.5+2.8*curiosity+3.2*unease);
        float desired=Math.clamp(offset*.27f,-rate,rate);
        yawVelocity+=Math.clamp(desired-yawVelocity,-2.2f,2.2f);
        headYaw+=Math.abs(offset)<Math.abs(yawVelocity)?offset:yawVelocity;
        float pd=focusPitch-pitch;
        pitchVelocity+=Math.clamp(Math.clamp(pd*.26f,-5.5f,5.5f)-pitchVelocity,-1.35f,1.35f);
        pitch+=Math.abs(pd)<Math.abs(pitchVelocity)?pd:pitchVelocity;
        float separation=difference(headYaw,torsoYaw);
        float bodyGoal=walking && !intent.equals("retreat")?travelYaw:torsoYaw;
        if(Math.abs(separation)>(walking?58:32))bodyGoal=headYaw-Math.copySign(walking?24f:16f,separation);
        torsoYaw+=Math.clamp(difference(bodyGoal,torsoYaw)*.16f,-4.4f,4.4f);
        headYaw=torsoYaw+Math.clamp(difference(headYaw,torsoYaw),-72f,72f);
        headYaw=difference(headYaw,0);torsoYaw=difference(torsoYaw,0);
        handle.setYRot(torsoYaw);handle.setYBodyRot(torsoYaw);handle.setYHeadRot(headYaw);handle.setXRot(pitch);
    }
    private double sightDepth(Location eye,float yaw){
        var hit=eye.getWorld().rayTraceBlocks(eye,horizontal(yaw),7,org.bukkit.FluidCollisionMode.NEVER,true);
        return hit==null?7:hit.getHitPosition().distance(eye.toVector());
    }
    private float survey(Location eye,float yaw){
        double ahead=sightDepth(eye,yaw);
        if(ahead>=2.25)return yaw;
        float chosen=yaw;
        double best=ahead+.55;
        for(float turn:new float[]{30,-30,60,-60,90,-90,135,-135,180}){
            float bearing=yaw+turn;
            double center=sightDepth(eye,bearing);
            if(center<=ahead+.55)continue;
            double width=Math.min(sightDepth(eye,bearing-15),sightDepth(eye,bearing+15));
            double score=.73*center+.27*width-Math.abs(turn)*.004;
            if(score>best){best=score;chosen=bearing;}
        }
        return difference(chosen,0);
    }
    private void gaze(long tick,boolean looking,boolean walking){
        if(tick>=nextGlance){
            double range=looking?(speaking?3.5:5):12+curiosity*18;
            idleYaw=(float)(Math.clamp(motion.nextGaussian(),-1.5,1.5)*range);
            idlePitch=(float)((motion.nextDouble()-.4)*(looking?6:15));
            nextGlance=tick+18+motion.nextInt(looking?43:65);
        }
        if(tick<attendUntil && soundTarget!=null){lookAt(soundTarget);surveyYaw=Float.NaN;}
        else if(looking){
            lookAt(watched.getEyeLocation());
            focusYaw+=idleYaw;focusPitch+=idlePitch;
            surveyYaw=Float.NaN;
        }else if(walking){
            focusYaw=travelYaw+idleYaw*.30f;focusPitch=idlePitch;
            surveyYaw=Float.NaN;
        }else{
            if(!Float.isFinite(surveyYaw) || tick>=nextSurvey){
                surveyYaw=survey(player().getEyeLocation(),Float.isFinite(surveyYaw)?surveyYaw:headYaw);
                nextSurvey=tick+12;
            }
            focusYaw=surveyYaw+idleYaw;focusPitch=idlePitch+(intent.equals("rest")?6:1);
        }
        long since=tick-nodAt;
        if(since>=0 && since<12)focusPitch+=6f*(float)Math.sin(since*Math.PI/12.);
        rotate(walking);
    }
    private double groundRise(Location at,Vector dir){
        double dx=dir.getX()*.72,dz=dir.getZ()*.72;
        double rise=Footpath.floor(at.getWorld(),at.getX()+dx,at.getZ()+dz,at.getY())-at.getY();
        if(!Double.isFinite(rise))return Double.NaN;
        var box=handle.getBoundingBox().deflate(.002);
        var level=handle.level();
        double lift=Math.max(0,rise);
        if(!level.noCollision(handle,box.expandTowards(0,lift,0)) ||
            !level.noCollision(handle,box.move(0,lift,0).expandTowards(dx,0,dz)))return Double.NaN;
        return rise;
    }
    JsonObject navigation(){
        var o=new JsonObject();o.addProperty("request",requestId);o.addProperty("goal",goalName);o.addProperty("state",navState);
        o.addProperty("range",range);o.addProperty("progress",Math.max(0,initialRange-bestRange));o.addProperty("traveled",traveled);return o;
    }
    private Vector approach(Location at,long time){
        range=at.distance(destination);
        if(initialRange<0){initialRange=bestRange=range;progressTick=time;}
        if(range<bestRange-.07){bestRange=range;progressTick=time;}
        boolean level=Math.abs(at.getY()-destination.getY())<=.65;
        if(level && range<=personalSpace+.20){navState="arrived";route.clear();return new Vector();}
        Location towards=estateStep==null?destination:estateStep;
        if(estateStep!=null && at.distanceSquared(towards)<.21){navState=traveled>.18?"moving":"starting";return new Vector();}
        if(time>=replan || routeTarget==null || routeTarget.distanceSquared(towards)>.4){
            route.clear();route.addAll(Footpath.plan(at,towards,estateStep==null?personalSpace:.48));routeTarget=towards.clone();replan=time+24;
        }
        while(!route.isEmpty()){
            var next=route.peekFirst();
            if(Math.hypot(next.getX()-at.getX(),next.getZ()-at.getZ())>.24 || Math.abs(next.getY()-at.getY())>.65)break;
            route.removeFirst();
        }
        if(route.isEmpty() && (estateStep==null?(!level || range>personalSpace+1.25):at.distanceSquared(towards)>2.1)){navState="blocked";return new Vector();}
        Location next=route.isEmpty()?towards:route.peekFirst();
        Vector v=next.toVector().subtract(at.toVector()).setY(0);
        navState=time-progressTick>45?"blocked":traveled>.18?"moving":"starting";
        return v.lengthSquared()>.0001?v.normalize():new Vector();
    }
    JsonObject pose(){
        var o=new JsonObject();o.addProperty("head_yaw",headYaw);o.addProperty("body_yaw",torsoYaw);
        o.addProperty("pitch",pitch);o.addProperty("speed",speed);o.addProperty("stride",gait);return o;
    }
    JsonObject legs(){
        var o=new JsonObject();
        o.addProperty("grounded",handle.onGround());o.addProperty("striding",inStride);
        o.addProperty("vertical",verticalTravel);o.addProperty("landing",landing);
        o.addProperty("phase",Math.PI*gaitDistance/.68 % (2*Math.PI));o.addProperty("footfalls",footfalls);
        return o;
    }
    void tick(boolean active,org.bukkit.plugin.Plugin plugin){
        var p=player();var at=p.getLocation();
        var chunk=at.getChunk();
        if(!chunk.equals(ticket)){
            chunk.addPluginChunkTicket(plugin);
            if(ticket!=null && plugin instanceof CardinalBridge bridge)bridge.releaseBodyTicket(ticket);
            ticket=chunk;
        }
        long time=now();
        handle.tickHeldItem();
        hands.tick();
        String posture=LifeMechanics.posture(p);
        if(posture.equals("sleeping")||posture.equals("sitting")||posture.equals("lying")){
            if(posture.equals("sitting"))gaze(time,watched!=null && watched.isOnline() && AvatarVision.visible(p,watched),false);
            speed=0;inStride=false;stride.zero();return;
        }
        boolean usingTable=table.active() && active;
        if(usingTable)table.advance();
        boolean visible=watched!=null && watched.isOnline() && watched.getWorld()==p.getWorld() && AvatarVision.visible(p,watched);
        boolean engaged=visible && (intent.equals("listen") || intent.equals("approach") || intent.equals("notice") || intent.equals("retreat"));
        Vector direction=new Vector();double targetSpeed=0;
        if(visible){destination=watched.getLocation().clone();seenTick=time;}
        if(hands.busy()){
            if(hands.stride()){
                direction=horizontal(hands.heading());targetSpeed=p.isSprinting()?.21:p.isSneaking()?.065:.14;
            }else{
                var step=hands.handDirection();
                if(step!=null){direction=step;targetSpeed=pace;}
            }
        }else if(usingTable){
            Location step=table.step();
            if(step!=null){
                direction=step.toVector().subtract(at.toVector()).setY(0);
                if(direction.lengthSquared()>.01){direction.normalize();targetSpeed=pace;}
            }
        }else if(active && intent.equals("approach") && destination!=null && (visible || (requestId>0 && time-seenTick<1200))){
            direction=approach(at,time);
            if(direction.lengthSquared()>.01)targetSpeed=pace*Math.clamp((range-personalSpace+.35)/1.15,.43,1.);
        }else if(active && engaged && intent.equals("retreat")){
            direction=watched.getLocation().toVector().subtract(at.toVector()).setY(0);
            double distance=direction.length();
            if(distance>.01)direction.multiply(1/distance);
            direction.multiply(-1);targetSpeed=distance<personalSpace+2?pace*1.15:0;
        }else if(active && intent.equals("retreat") && unease>.20){
            // A bodily startle also has a direction when there is no visible actor.
            // The usual footing, obstacle and drop checks below apply to this step.
            direction=horizontal(torsoYaw).multiply(-1);
            targetSpeed=pace*Math.clamp(unease,.35,.85);
        }else if(active && intent.equals("explore")){
            direction=horizontal(travelYaw);targetSpeed=pace;
        }else if(intent.equals("approach"))navState="no_target";
        else if(requestId==0)navState="idle";
        double rise=0;
        if(posture.equals("crawling"))targetSpeed=Math.min(.065,targetSpeed);
        if(targetSpeed>0 && !hands.swimming()){
            if(time<dodgeUntil)direction=horizontal(dodgeYaw);
            rise=groundRise(at,direction);
            if(!Double.isFinite(rise)){
                boolean pass=false;
                for(float angle:new float[]{35,-35,70,-70,105,-105,145,-145,180}){
                    Vector alternative=direction.clone().rotateAroundY(Math.toRadians(angle));
                    double candidate=groundRise(at,alternative);
                    if(Double.isFinite(candidate)){
                        direction=alternative;rise=candidate;dodgeYaw=at.clone().setDirection(alternative).getYaw();
                        dodgeUntil=time+12;pass=true;break;
                    }
                }
                if(!pass){targetSpeed=0;stride.zero();rise=0;}
            }
            if(!intent.equals("retreat") && targetSpeed>0 && direction.lengthSquared()>.1)
                travelYaw=at.clone().setDirection(direction).getYaw();
        }
        Vector wish=direction.multiply(targetSpeed);
        Vector change=wish.clone().subtract(stride);
        if(change.lengthSquared()>.015*.015)change.normalize().multiply(.015);
        stride.add(change);
        if(stride.lengthSquared()<.000004)stride.zero();
        if(stride.lengthSquared()>.00001 && !hands.swimming() && !Double.isFinite(groundRise(at,stride.clone().normalize())))stride.zero();
        gaze(time,engaged,stride.lengthSquared()>.0001);
        Vec3 ext=handle.getDeltaMovement();
        double dy=handle.onGround() && ext.y()<=0?-.08:Math.max(-1.8,(ext.y()-.08)*.98);
        if(hands.swimming() && inWater())dy=.045;
        if(targetSpeed>.03 && rise>.55 && handle.onGround())dy=.42;
        Vec3 velocity=new Vec3(stride.getX()+ext.x(),dy,stride.getZ()+ext.z());
        boolean wasGrounded=handle.onGround();
        handle.move(MoverType.SELF,velocity);
        handle.setDeltaMovement(ext.x()*.55,handle.onGround()?0:dy,ext.z()*.55);
        speed=Math.hypot(handle.getX()-at.getX(),handle.getZ()-at.getZ());
        if(active && requestId>0 && targetSpeed>.01 && speed>.008){traveled+=speed;if(estateStep!=null)progressTick=time;}
        verticalTravel=handle.getY()-at.getY();
        landing*=.86;
        if(!wasGrounded && handle.onGround())landing=Math.max(landing,Math.min(1.,Math.max(0.,-dy)/.65));
        inStride=active && handle.onGround() && targetSpeed>.01 && speed>.008;
        if(inStride){gaitDistance+=speed;footfalls=(long)Math.floor(gaitDistance/.68);}
        handle.walkAnimation.update((float)Math.min(1,speed*5),.4f,1f);
        gait=handle.walkAnimation.position();
    }
    void close(){
        LifeMechanics.stand(player());
        for(Player p:Bukkit.getOnlinePlayers())((CraftPlayer)p).getHandle().connection.send(new ClientboundPlayerInfoRemovePacket(List.of(id)));
        handle.level().removePlayerImmediately(handle,RemovalReason.DISCARDED);
        channel.finishAndReleaseAll();
    }
}
