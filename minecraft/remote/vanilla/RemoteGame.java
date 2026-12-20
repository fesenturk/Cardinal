package local.cardinal.multiplayer;

import com.google.gson.*;
import java.io.*;
import java.lang.reflect.Field;
import java.nio.charset.StandardCharsets;
import java.util.*;
import java.util.concurrent.ArrayBlockingQueue;
import java.util.concurrent.atomic.AtomicBoolean;
import net.minecraft.client.Minecraft;
import net.minecraft.client.gui.components.ChatComponent;
import net.minecraft.client.gui.screens.DisconnectedScreen;
import net.minecraft.client.main.Main;
import net.minecraft.client.multiplayer.chat.GuiMessage;
import net.minecraft.client.player.LocalPlayer;
import net.minecraft.core.BlockPos;
import net.minecraft.core.registries.BuiltInRegistries;
import net.minecraft.network.chat.Component;
import net.minecraft.network.chat.contents.PlainTextContents;
import net.minecraft.network.chat.contents.TranslatableContents;
import net.minecraft.world.level.LightLayer;
import net.minecraft.world.level.ClipContext;
import net.minecraft.world.phys.BlockHitResult;
import net.minecraft.world.phys.HitResult;
import net.minecraft.world.phys.Vec3;
import org.lwjgl.sdl.SDLVideo;

/** Private multiplayer client. Game input and observations share the render thread. */
public final class RemoteGame {
    private static final Gson json = new Gson();
    private static final PrintWriter pipe = new PrintWriter(new BufferedWriter(new OutputStreamWriter(
            new FileOutputStream(FileDescriptor.out), StandardCharsets.UTF_8)), true);
    private static final ArrayBlockingQueue<JsonObject> inputs = new ArrayBlockingQueue<>(128);
    private static final AtomicBoolean scheduled = new AtomicBoolean();
    private static final Map<GuiMessage, Boolean> seen = new IdentityHashMap<>();
    private static final Field chatHistory;
    static {
        try {
            chatHistory = ChatComponent.class.getDeclaredField("allMessages");
            chatHistory.setAccessible(true);
        } catch (ReflectiveOperationException e) { throw new ExceptionInInitializerError(e); }
    }
    private static volatile boolean stopping;
    private static boolean hidden, joined;
    private static JsonObject movement = new JsonObject();
    private static final Hands hands = new Hands();
    private static final Eyes eyes = new Eyes();
    private static long nextFrame, motorTime, request;
    private static double walked, initialRange, initialWalk;
    private static Vec3 position;
    private static Vec3 jointPoint;
    private static long jointUntil;
    private static String travelMode="";
    private static float travelYaw;
    private static boolean travelOpen;
    private static long holdHeadingUntil, nextJump;
    private static float idleHeading=Float.NaN;
    private static long nextIdleSurvey;

    static void emit(JsonObject event) {
        pipe.println("CARDINAL_GAME " + json.toJson(event));
    }
    static JsonObject obj(Object... pairs) {
        JsonObject o = new JsonObject();
        for (int i=0; i<pairs.length; i+=2) o.add((String)pairs[i], json.toJsonTree(pairs[i+1]));
        return o;
    }
    static String str(JsonObject o, String key) { return o.has(key) ? o.get(key).getAsString() : ""; }
    static long num(JsonObject o, String key) { return o.has(key) ? o.get(key).getAsLong() : 0; }
    static String material(net.minecraft.world.level.block.Block block) { return BuiltInRegistries.BLOCK.getKey(block).getPath(); }

    public static void main(String[] options) throws Exception {
        BufferedReader in = new BufferedReader(new InputStreamReader(System.in, StandardCharsets.UTF_8));
        JsonObject login = JsonParser.parseString(in.readLine()).getAsJsonObject();
        String[] args;
        if (login.has("transport")) {
            args = TalonNetwork.from(login).configure(options);
        } else {
            var fixture = OfflineFixture.from(login);
            args = fixture.gameArgs(options);
            fixture.pinNetwork();
        }
        Thread control = new Thread(() -> {
            try {
                String line;
                while ((line=in.readLine()) != null) inputs.put(JsonParser.parseString(line).getAsJsonObject());
            } catch (Exception ignored) { } finally { stopping=true; }
        }, "Cardinal manager inputs");
        control.setDaemon(true); control.start();
        Thread clock = new Thread(() -> {
            try {
                while (true) {
                    Thread.sleep(70);
                    Minecraft mc=Minecraft.getInstance();
                    if (mc!=null && mc.getWindow()!=null && scheduled.compareAndSet(false,true))
                        mc.execute(() -> {
                            try { update(mc); }
                            catch (Exception e) { emit(obj("type","error","message","Vanilla player input failed: "+e.getClass().getSimpleName()+": "+e.getMessage())); stopping=true; }
                            finally { scheduled.set(false); }
                        });
                }
            } catch (InterruptedException ignored) { }
        }, "Cardinal player clock");
        clock.setDaemon(true); clock.start();
        Main.main(args);
    }

    private static void update(Minecraft mc) throws Exception {
        if (stopping) { mc.stop(); return; }
        if (!hidden) { mc.options.pauseOnLostFocus=false; SDLVideo.SDL_HideWindow(mc.getWindow().handle()); hidden=true; }
        if (mc.gui.screen() instanceof DisconnectedScreen screen) {
            emit(obj("type","error","message",screen.getNarrationMessage().getString())); stopping=true; return;
        }
        if (mc.player==null || mc.level==null || mc.getConnection()==null) {
            return;
        }
        var p=mc.player;
        // Wait for spawn coordinates and loaded terrain, including after changing dimensions.
        if (!mc.level.hasChunk(p.getBlockX()>>4,p.getBlockZ()>>4)) return;
        if (p.isDeadOrDying()) { if (p.deathTime>=20) p.respawn(); return; }
        var now=System.currentTimeMillis();
        JsonObject command;
        while ((command=inputs.poll())!=null) {
            switch(str(command,"type")) {
                case "motor" -> { movement=command.getAsJsonObject("command"); motorTime=now; }
                case "glance" -> {
                    var at=command.getAsJsonArray("position");
                    if(at!=null && at.size()==3){jointPoint=new Vec3(at.get(0).getAsDouble()+.5,at.get(1).getAsDouble()+.5,at.get(2).getAsDouble()+.5);jointUntil=now+2400;}
                }
                case "hand" -> hands.use(mc,command.getAsJsonObject("command"));
                case "whisper" -> {
                    String text=str(command,"text");
                    var target=mc.getConnection().getPlayerInfoIgnoreCase(str(command,"to"));
                    if (target!=null && text.length()<=210 && text.chars().noneMatch(Character::isISOControl))
                        mc.getConnection().sendCommand(privateCommand(str(command,"command"))+" "+target.getProfile().name()+" "+text);
                }
                case "chat" -> {
                    String text=str(command,"text");
                    if (!text.isBlank() && text.length()<=256 && text.chars().noneMatch(Character::isISOControl))
                        mc.getConnection().sendChat(text);
                }
                default -> { }
            }
        }
        String action=now-motorTime<1800 ? str(movement,"action") : "rest";
        String target=str(movement,"target");
        var info=target.isEmpty() ? null : mc.getConnection().getPlayerInfoIgnoreCase(target);
        var other=info==null ? null : mc.level.getPlayerByUUID(info.getProfile().id());
        boolean targeted=other!=null && other!=p;
        double range=targeted ? p.distanceTo(other) : -1;
        double space=Math.clamp(num(movement,"space"),1,6);
        boolean towards=targeted && action.equals("approach") && range>space;
        boolean away=targeted && action.equals("retreat") && range<9;
        boolean attending=now<jointUntil && jointPoint!=null;
        Vec3 focus=attending?jointPoint:null;
        if(focus==null && now-motorTime<1800 && movement.has("look_point")){
            var at=movement.getAsJsonArray("look_point");
            if(at.size()==3)focus=new Vec3(at.get(0).getAsDouble(),at.get(1).getAsDouble(),at.get(2).getAsDouble());
        }
        boolean traveling=towards || away || action.equals("explore");
        boolean walk=false;
        if (traveling) {
            float bearing=p.getYRot();
            if (towards || away) {
                Vec3 delta=other.position().subtract(p.position());
                bearing=(float)Math.toDegrees(Math.atan2(-delta.x,delta.z))+(away?180:0);
            }
            walk=travel(mc,p,action,action.equals("explore") ? -1 : other.getId(),bearing,now);
        } else {
            travelMode="";
            travelOpen=false;
            mc.options.keyUp.setDown(false);
            mc.options.keyJump.setDown(false);
        }
        boolean socialFocus=targeted && Set.of("listen","notice","observe","approach").contains(action);
        if (!traveling && (focus!=null || socialFocus)) {
            Vec3 d=(focus!=null?focus:other.getEyePosition()).subtract(p.getEyePosition());
            float yaw=(float)Math.toDegrees(Math.atan2(-d.x,d.z))+(away?180:0);
            float step=Math.clamp(net.minecraft.util.Mth.wrapDegrees(yaw-p.getYRot()),-18f,18f);
            p.setYRot(p.getYRot()+step); p.setYHeadRot(p.getYRot());
            p.setXRot((float)-Math.toDegrees(Math.atan2(d.y,Math.hypot(d.x,d.z))));
        }
        if (!traveling && !socialFocus && focus==null && !p.isUsingItem() && !p.isSleeping() && mc.gui.screen()==null)
            lookIntoRoom(mc,p,now);
        else {idleHeading=Float.NaN;nextIdleSurvey=0;}
        if (now<nextFrame) return;
        nextFrame=now+300;
        double step=position==null ? 0 : p.position().distanceTo(position);
        if (step<8) walked+=step;
        position=p.position();
        if (request!=num(movement,"walk_request")) {request=num(movement,"walk_request");initialRange=range;initialWalk=walked;}
        JsonObject frame=observe(mc,p,step);
        frame.add("navigation",obj("request",request,"goal",targeted?target:"","range",range,
            "state",targeted&&range<=space+.5?"arrived":walk&&step>.01?"walking":"idle",
            "progress",targeted?Math.max(0,initialRange-range):0,"traveled",Math.max(0,walked-initialWalk)));
        frame.add("player_action",hands.observe(mc));
        eyes.capture(mc,frame,now);
        JsonObject peers=new JsonObject();
        for (var member:mc.getConnection().getOnlinePlayers()) {
            var profile=member.getProfile();
            var display=member.getTabListDisplayName();
            peers.add(profile.name(),obj("username",profile.name(),"uuid",profile.id(),"displayName",display==null?profile.name():display.getString()));
        }
        emit(obj("type","frame","frame",frame,"peers",peers,"name",p.getGameProfile().name(),"uuid",p.getUUID(),
            "dimension",mc.level.dimension().identifier().toString()));
        readChat(mc);
        joined=true;
    }

    // Sweep the player's full body through the next step and require support at the landing.
    private static double stepHeight(Minecraft mc, LocalPlayer p, float yaw) {
        double radians=Math.toRadians(yaw), dx=-Math.sin(radians)*.9, dz=Math.cos(radians)*.9;
        var toe=BlockPos.containing(p.getX()+dx,p.getY(),p.getZ()+dz);
        if (!mc.level.hasChunk(toe.getX()>>4,toe.getZ()>>4)) return Double.NaN;
        var start=p.getBoundingBox().deflate(.001);
        var ahead=start.move(dx,0,dz);
        // Get exact collision surfaces so carpets, stairs and slabs use their actual top face.
        var support=new net.minecraft.world.phys.AABB(ahead.minX,p.getY()-1.01,ahead.minZ,ahead.maxX,p.getY()+1.01,ahead.maxZ);
        var heights=new TreeSet<Double>();
        for (var shape:mc.level.getBlockCollisions(p,support)) {
            for (var face:shape.toAabbs()) {
                if (!support.intersects(face)) continue;
                double height=face.maxY-p.getY();
                if (height>=-1.001 && height<=1.001) heights.add(height);
            }
        }
        for (double height:heights.descendingSet()) {
            double lift=Math.max(0,height);
            if (mc.level.noCollision(p,start.expandTowards(0,lift,0))
                    && mc.level.noCollision(p,start.move(0,lift,0).expandTowards(dx,0,dz))
                    && mc.level.noCollision(p,ahead.move(0,height,0))) return height;
        }
        return Double.NaN;
    }

    private static final float[] travelTurns={0,90,-90,180};

    private static double sightDepth(Minecraft mc,LocalPlayer p,float yaw,float pitch) {
        var eye=p.getEyePosition();
        var end=eye.add(Vec3.directionFromRotation(pitch,yaw).scale(7));
        var block=BlockPos.containing(end);
        if(!mc.level.hasChunk(block.getX()>>4,block.getZ()>>4))return 0;
        var hit=mc.level.clip(new ClipContext(eye,end,ClipContext.Block.COLLIDER,ClipContext.Fluid.NONE,p));
        return hit.getType()==HitResult.Type.MISS?7:hit.getLocation().distanceTo(eye);
    }

    private static final float[] surveyTurns={0,30,-30,60,-60,90,-90,135,-135,180};

    private static void lookIntoRoom(Minecraft mc,LocalPlayer p,long now) {
        if(!Float.isFinite(idleHeading) && now>=nextIdleSurvey){
            nextIdleSurvey=now+600;
            float facing=p.getYRot();
            double best=sightDepth(mc,p,facing,p.getXRot())+.55;
            if(best<2.8){
                for(float turn:surveyTurns){
                    float yaw=facing+turn;
                    double depth=sightDepth(mc,p,yaw,0);
                    if(depth<=best)continue;
                    double side=Math.min(sightDepth(mc,p,yaw-15,0),sightDepth(mc,p,yaw+15,0));
                    double score=.73*depth+.27*side-Math.abs(turn)*.004;
                    if(score>best){best=score;idleHeading=yaw;}
                }
            }
        }
        if(Float.isFinite(idleHeading)){
            float delta=net.minecraft.util.Mth.wrapDegrees(idleHeading-p.getYRot());
            p.setYRot(p.getYRot()+Math.clamp(delta,-18f,18f));
            p.setYHeadRot(p.getYRot());
            float pitch=p.getXRot();
            p.setXRot(pitch-Math.clamp(pitch,-8f,8f));
            if(Math.abs(delta)<=18 && Math.abs(pitch)<=8)idleHeading=Float.NaN;
        }
    }

    private static boolean travel(Minecraft mc, LocalPlayer p, String action, int target, float bearing, long now) {
        String mode=action+"/"+target;
        if (!mode.equals(travelMode)) {
            travelMode=mode;
            travelYaw=bearing;
            travelOpen=false;
            holdHeadingUntil=0;
        }
        boolean swimming=p.isInWater();
        double height=0;
        if (p.onGround() || swimming) {
            boolean hold=now<holdHeadingUntil;
            if (!hold || travelOpen) {
                float preferred=hold || action.equals("explore") ? travelYaw : bearing;
                travelOpen=false;
                for (float turn:travelTurns) {
                    float yaw=net.minecraft.util.Mth.wrapDegrees(preferred+turn);
                    height=swimming ? 0 : stepHeight(mc,p,yaw);
                    if (!Double.isFinite(height)) continue;
                    travelYaw=yaw;
                    travelOpen=true;
                    if (turn!=0) holdHeadingUntil=now+900;
                    break;
                }
                if (!travelOpen) holdHeadingUntil=now+750;
            }
        }
        boolean forward=false, jump=false;
        if (travelOpen) {
            float delta=net.minecraft.util.Mth.wrapDegrees(travelYaw-p.getYRot());
            p.setYRot(p.getYRot()+Math.clamp(delta,-18f,18f));
            p.setYHeadRot(p.getYRot());
            forward=Math.abs(delta)<=18;
            jump=forward && (swimming || p.onGround() && height>p.maxUpStep()+.001 && now>=nextJump);
            if (jump && !swimming) nextJump=now+450;
        }
        mc.options.keyUp.setDown(forward);
        mc.options.keyJump.setDown(jump);
        return forward;
    }

    private static JsonObject observe(Minecraft mc,LocalPlayer p,double step) {
        var level=mc.level; var eye=BlockPos.containing(p.getEyePosition());
        String under=material(level.getBlockState(p.getOnPos()).getBlock());
        var hit=p.pick(12,1,false);
        String ahead=hit instanceof BlockHitResult b && hit.getType()==HitResult.Type.BLOCK ? material(level.getBlockState(b.getBlockPos()).getBlock()) : "";
        JsonArray avatars=new JsonArray();
        var near=level.players().stream().filter(v -> v!=p && !v.isSpectator() && p.distanceToSqr(v)<=256 &&
            p.hasLineOfSight(v) && p.getLookAngle().dot(v.getEyePosition().subtract(p.getEyePosition()).normalize())>.39)
            .sorted(Comparator.comparingDouble(v->p.distanceToSqr(v))).toList();
        for (var v:near.stream().limit(4).toList()) {
            String name=v.getGameProfile().name();
            var avatar=obj("name",name,"id",v.getUUID(),"distance",p.distanceTo(v),"detail","clear","skin_pending",true,
                "facing_resident",v.getLookAngle().dot(p.getEyePosition().subtract(v.getEyePosition()).normalize())>.94,
                "gear",obj("main hand",Hands.label(v.getMainHandItem())),"skin",new JsonObject());
            var theirHit=v.pick(7,1,false);
            if(theirHit instanceof BlockHitResult seen && seen.getType()==HitResult.Type.BLOCK && p.distanceToSqr(v)<=100){
                var at=seen.getBlockPos();avatar.add("looking_at",obj("kind",material(level.getBlockState(at).getBlock()),"position",List.of(at.getX(),at.getY(),at.getZ())));
            }
            avatars.add(avatar);
        }
        var blocks=new JsonArray();List<Integer> fix=List.of();
        if(hit instanceof BlockHitResult center && center.getType()==HitResult.Type.BLOCK){
            var at=center.getBlockPos();fix=List.of(at.getX(),at.getY(),at.getZ());blocks.add(obj("kind",ahead,"position",fix));
        }
        return obj("sight_blocks",blocks,"fixation",fix,"audible_ids",level.players().stream().filter(v->v!=p && !v.isSpectator() && p.distanceToSqr(v)<=100).map(v->v.getUUID().toString()).toList(),
            "body_type","player","version",net.minecraft.SharedConstants.getCurrentVersion().name(),"x",p.getX(),"y",p.getY(),"z",p.getZ(),
            "place",level.getBiome(p.blockPosition()).unwrapKey().map(k->k.identifier().getPath().replace('_',' ')).orElse("outdoors"),
            "day",level.isBrightOutside(),"rain",level.isRaining(),"mara",false,"health",p.getHealth(),"food",p.getFoodData().getFoodLevel(),
            "underfoot",under,"ahead",ahead,"light",Math.max(level.getBrightness(LightLayer.BLOCK,eye),level.getBrightness(LightLayer.SKY,eye)),
            "wet",p.isInWater(),"sheltered",!level.canSeeSky(eye),"players",near.size(),"avatars",avatars,"tab_listed",true,
            "within_earshot",level.players().stream().filter(v->v!=p && !v.isSpectator() && p.distanceToSqr(v)<=100).count(),
            "surroundings",List.of(under,ahead),"pose",obj("head_yaw",p.getYRot(),"body_yaw",p.yBodyRot,"pitch",p.getXRot(),
                "speed",p.getDeltaMovement().horizontalDistance(),"stride",Math.min(1,step)),
            "legs",obj("grounded",p.onGround(),"striding",step>.025 && step<8,"vertical",p.getDeltaMovement().y,"landing",0,
                "phase",walked%(2*Math.PI),"footfalls",(long)(walked/.65)));
    }

    static String privateCommand(String requested) {
        return "/msg".equals(requested) ? "msg" : "tell";
    }

    static Component chatEnvelope(Component message) {
        for (int i=0; i<8 && message.getContents() instanceof PlainTextContents literal &&
                literal.text().isEmpty() && message.getSiblings().size()==1; i++) {
            message=message.getSiblings().getFirst();
        }
        return message;
    }

    @SuppressWarnings("unchecked")
    private static void readChat(Minecraft mc) throws IllegalAccessException {
        // Use the vanilla GUI's structured message components, including whisper direction, without parsing rendered text.
        List<GuiMessage> messages=(List<GuiMessage>)chatHistory.get(mc.gui.hud.getChat());
        for (var m:messages.reversed()) {
            if (seen.put(m,true)!=null || !joined) continue;
            Component c=chatEnvelope(m.content());
            if (!(c.getContents() instanceof TranslatableContents t)) {
                if (m.signature()==null) {
                    String rendered=m.content().getString();
                    if (!rendered.isBlank() && rendered.length()<=650) emit(obj("type","systemLine","text",rendered));
                }
                continue;
            }
            String key=t.getKey();
            if (!Set.of("chat.type.text","commands.message.display.incoming","commands.message.display.outgoing").contains(key) || t.getArgs().length!=2) continue;
            String name=plain(t.getArgs()[0]), text=plain(t.getArgs()[1]);
            var member=mc.getConnection().getPlayerInfoIgnoreCase(name);
            if (member==null) continue;
            UUID source=key.endsWith(".outgoing") ? mc.player.getUUID() : member.getProfile().id();
            if (m.signature()!=null) {
                var log=mc.getReportingContext().chatLog();
                for (int n=log.end();n>=log.start();n--) {
                    if (log.lookup(n) instanceof net.minecraft.client.multiplayer.chat.LoggedChatMessage.Player row &&
                            m.signature().equals(row.message().signature())) {source=row.profileId();break;}
                }
            }
            emit(obj("type","message","key",key,"name",name,"text",text,"uuid",source));
        }
        seen.keySet().removeIf(m->messages.stream().noneMatch(current->current==m));
    }
    private static String plain(Object part) {return part instanceof Component c ? c.getString() : String.valueOf(part);}
}
