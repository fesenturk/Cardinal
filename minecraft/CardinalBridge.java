package local.cardinal;

import com.google.gson.Gson;
import com.google.gson.JsonArray;
import com.google.gson.JsonObject;
import com.google.gson.JsonParser;
import java.io.IOException;
import java.net.URI;
import java.net.http.HttpClient;
import java.net.http.HttpRequest;
import java.net.http.HttpResponse;
import java.nio.file.Files;
import java.nio.file.Path;
import java.time.Duration;
import java.util.ArrayDeque;
import java.util.HashMap;
import java.util.Map;
import java.util.Set;
import java.util.UUID;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.atomic.AtomicBoolean;
import org.bukkit.Bukkit;
import org.bukkit.Chunk;
import org.bukkit.GameEvent;
import org.bukkit.Sound;
import org.bukkit.FluidCollisionMode;
import org.bukkit.Location;
import org.bukkit.World;
import org.bukkit.attribute.Attribute;
import org.bukkit.command.Command;
import org.bukkit.command.CommandSender;
import org.bukkit.entity.Entity;
import org.bukkit.entity.EntityType;
import org.bukkit.entity.LivingEntity;
import org.bukkit.entity.Mob;
import org.bukkit.entity.Mannequin;
import org.bukkit.entity.Player;
import org.bukkit.entity.Villager;
import org.bukkit.Material;
import org.bukkit.event.EventHandler;
import org.bukkit.event.EventPriority;
import org.bukkit.event.Listener;
import org.bukkit.event.entity.EntityDamageEvent;
import org.bukkit.event.world.GenericGameEvent;
import org.bukkit.event.player.PlayerJoinEvent;
import io.papermc.paper.event.player.PlayerTrackEntityEvent;
import org.bukkit.inventory.ItemStack;
import org.bukkit.inventory.meta.LeatherArmorMeta;
import org.bukkit.potion.PotionEffect;
import org.bukkit.potion.PotionEffectType;
import io.papermc.paper.event.player.AsyncChatEvent;
import net.kyori.adventure.text.Component;
import net.kyori.adventure.text.serializer.plain.PlainTextComponentSerializer;
import org.bukkit.plugin.java.JavaPlugin;
import org.bukkit.util.Vector;

public final class CardinalBridge extends JavaPlugin implements Listener {
    private static final String BASE="http://127.0.0.1:"+Integer.getInteger("cardinal.controller.port",8084)+"/minecraft/";
    private final Gson gson=new Gson();
    private final AvatarVision vision=new AvatarVision();
    private final String session=UUID.randomUUID().toString();
    private final HttpClient http=HttpClient.newBuilder().connectTimeout(Duration.ofSeconds(2)).build();
    private final ExecutorService events=Executors.newSingleThreadExecutor();
    private final ExecutorService conversation=Executors.newSingleThreadExecutor();
    private final java.util.Map<UUID,Long> addressing=new java.util.HashMap<>();
    private volatile RoleplayChat roleplay=new RoleplayChat(RoleplayChat.Profile.OFF);
    private final java.util.LinkedHashMap<String,RoleplayChat> turnScenes=new java.util.LinkedHashMap<>();
    private Path roleplayMode,roleplayActive;
    private boolean reportingMissedSpeech;
    private final AtomicBoolean framePending=new AtomicBoolean();
    private final ArrayDeque<String> spoken=new ArrayDeque<>();
    private String key;
    private World world;
    private Location home;
    private ResidentTravel travel;
    private long travelRevision;
    private Villager npc,mara;
    private PlayerBody playerActor;
    private PlayerBody trialGuest;
    private LivingEntity trialTarget;
    private Location trialAnchor,trialLook;
    private long walkUntil,reflexUntil,lastDecision;
    private String lastIntent="observe";
    private UUID bound;
    private long ack, lastFailure, lastBodyTick;
    private long lastBite=-40;
    private UUID biting;
    private boolean connected;
    private Path probeFile;
    private boolean testingSound;
    private final Map<String,Long> lastHeard=new HashMap<>();
    private static final Set<String> AUDIBLE=Set.of("step","splash","block_open","block_close","block_place","block_destroy","note_block_play");
    private String previewId="",previewText="";
    private long previewStart,previewRefresh;
    private int previewUpdates;

    @Override public void onEnable(){
        try { key=Files.readString(getDataFolder().toPath().resolve("bridge.key")).trim(); }
        catch (IOException error){ throw new IllegalStateException("The local bridge key is missing",error); }
        probeFile=getDataFolder().toPath().resolve("verify.once");
        roleplayMode=getDataFolder().toPath().resolve("roleplay.mode");
        roleplayActive=getDataFolder().toPath().resolve("roleplay.active");
        refreshRoleplay();
        Bukkit.getScheduler().runTaskTimer(this,this::refreshRoleplay,20,20);
        if(getConfig().contains("bound")) bound=UUID.fromString(getConfig().getString("bound"));
        getServer().getPluginManager().registerEvents(this,this);
        Bukkit.getScheduler().runTask(this,()->{
            world=Bukkit.getWorlds().getFirst();
            travel=new ResidentTravel(this,world);
            getServer().getPluginManager().registerEvents(travel,this);
            Location spawn=world.getSpawnLocation();
            int x=spawn.getBlockX()+3,z=spawn.getBlockZ();
            home=solidGround(x,z);
            home.getChunk().addPluginChunkTicket(this);
            npc=resident("cardinal_resident","Cardinal",0);
            mara=resident("cardinal_mara","Mara",2);
            if(bound==null)createPlayerBody();
            Bukkit.getScheduler().runTaskTimer(this,this::heartbeat,1,4);
            Bukkit.getScheduler().runTaskTimer(this,()->{
                if(playerActor!=null && bound==null && playerActor.player().isValid()){
                    playerActor.tick(world.getGameTime()<walkUntil && world.getGameTime()>=reflexUntil,this);
                    witnessed.tick(playerActor);
                    if(trialAnchor!=null){
                        var actor=playerActor.player();
                        if(actor.getLocation().distanceSquared(trialAnchor)>.10)actor.teleport(trialAnchor);
                        playerActor.attend(trialLook);
                    }
                }
            },1,1);
            getLogger().info("Cardinal and Mara at "+home.getBlockX()+" "+home.getBlockY()+" "+home.getBlockZ());
        });
    }
    @Override public void onDisable(){
        try { if(roleplayActive!=null) Files.deleteIfExists(roleplayActive); } catch(IOException e){getLogger().fine(e.toString());}
        if(eyeFeed!=null)eyeFeed.close();
        if(trialGuest!=null)trialGuest.close();
        if(playerActor!=null){
            getConfig().set("player_body.location",playerActor.player().getLocation());
            getConfig().set("player_body.health",playerActor.player().getHealth());
            getConfig().set("player_body.food",playerActor.player().getFoodLevel());
            getConfig().set("player_body.saturation",playerActor.player().getSaturation());
            getConfig().set("player_body.last_taste",playerActor.table.lastTaste());
            saveItems();
            playerActor.close();playerActor=null;
        }
        if(npc!=null && npc.isValid())getConfig().set("cardinal_resident.location",npc.getLocation());
        if(mara!=null && mara.isValid())getConfig().set("cardinal_mara.location",mara.getLocation());
        saveConfig();events.shutdownNow();conversation.shutdownNow();
    }

    private void createPlayerBody(){
        Location stored=getConfig().getLocation("player_body.location");
        Location at=stored!=null?stored:residentHome();
        if(!npc.getScoreboardTags().contains("cardinal_archived")){
            getConfig().set("player_body.location",at);
            npc.setAI(false);npc.setSilent(true);npc.setInvulnerable(true);npc.setGravity(false);
            npc.setCollidable(false);npc.setInvisible(true);npc.setCustomNameVisible(false);
            npc.addScoreboardTag("cardinal_archived");npc.teleport(at.clone().add(0,35,0));
            getConfig().set("cardinal_resident.location",npc.getLocation());saveConfig();
        }
        playerActor=new PlayerBody(at);double hp=getConfig().getDouble("player_body.health",20);
        if(hp>0)playerActor.player().setHealth(Math.min(20,hp));
        playerActor.player().setFoodLevel(Math.clamp(getConfig().getInt("player_body.food",20),0,20));
        playerActor.player().setSaturation((float)Math.clamp(getConfig().getDouble("player_body.saturation",5),0,20));
        playerActor.table.restoreTaste(getConfig().getLong("player_body.last_taste",-100000));
        var items=getConfig().getList("player_body.inventory");
        if(items!=null && items.size()==playerActor.player().getInventory().getContents().length){
            var contents=new ItemStack[items.size()];
            for(int i=0;i<contents.length;i++)if(items.get(i) instanceof ItemStack stack)contents[i]=stack;
            playerActor.player().getInventory().setContents(contents);
            playerActor.player().getInventory().setHeldItemSlot(Math.clamp(getConfig().getInt("player_body.slot",0),0,8));
        }
        getLogger().info("Cardinal player body type="+playerActor.player().getType()+" profile="+playerActor.player().getUniqueId()+" control=resident");
    }
    private void saveItems(){
        if(playerActor==null)return;
        var inv=playerActor.player().getInventory();getConfig().set("player_body.inventory",java.util.Arrays.asList(inv.getContents()));
        getConfig().set("player_body.slot",inv.getHeldItemSlot());
    }

    private Location residentHome(){
        Location foyer=travel==null?null:ResidentTravel.landing(travel.mansion,false);
        return foyer!=null?foyer:home.clone();
    }

    private void reviveBody(){
        if(bound!=null || playerActor!=null && !playerActor.player().isDead() && playerActor.player().isValid())return;
        if(playerActor!=null){var previous=playerActor.player().getChunk();playerActor.close();playerActor=null;releaseBodyTicket(previous);}
        travelRevision++;
        getConfig().set("player_body.health",20);
        getConfig().set("player_body.location",residentHome());
        createPlayerBody();
    }

    private boolean summonBody(Location beside){
        Location at=ResidentTravel.landing(beside,true);
        if(at==null)return false;
        reviveBody();
        LivingEntity actor=body();
        if(actor==null || actor.isDead())return false;
        if(playerActor!=null)LifeMechanics.stand(playerActor.player());
        if(!actor.teleport(at))return false;
        travelRevision++;
        actor.setFallDistance(0);
        if(playerActor!=null){
            playerActor.arrived();walkUntil=reflexUntil=0;
            getConfig().set("player_body.location",actor.getLocation());saveConfig();
        }
        return true;
    }

    private void recoverHome(Player player){
        if(travel==null || travel.mansion==null)return;
        if(!travel.go(player,travel.mansion,false,"the mansion foyer"))return;
        if(!summonBody(player.getLocation())){player.sendMessage("Cardinal could not land beside you. Try /cardinal here on open ground.");}
        getConfig().set("travel.returns."+player.getUniqueId(),null);saveConfig();
        getLogger().info("Mansion return completed for "+player.getName());
    }

    @EventHandler public void joined(PlayerJoinEvent e){
        Player viewer=e.getPlayer();
        if(getConfig().getBoolean("travel.returns."+viewer.getUniqueId()))
            Bukkit.getScheduler().runTaskLater(this,()->{if(viewer.isOnline())recoverHome(viewer);},4);
        Bukkit.getScheduler().runTaskLater(this,()->{if(playerActor!=null && viewer.isOnline()){playerActor.announce(viewer);
            getLogger().info("Roster delivered to "+viewer.getName()+" listed="+playerActor.tabListed());}},2);
    }
    @EventHandler public void tracking(PlayerTrackEntityEvent e){
        if(playerActor!=null && e.getEntity().getUniqueId().equals(playerActor.player().getUniqueId())){
            Player viewer=e.getPlayer();playerActor.announce(viewer);
            Bukkit.getScheduler().runTask(this,()->{if(playerActor!=null && viewer.isOnline())playerActor.announce(viewer);});
        }
    }
    @EventHandler public void untracked(io.papermc.paper.event.player.PlayerUntrackEntityEvent e){
        if(playerActor!=null && e.getEntity().getUniqueId().equals(playerActor.player().getUniqueId())){
            Player viewer=e.getPlayer();
            Bukkit.getScheduler().runTask(this,()->{if(playerActor!=null && viewer.isOnline())playerActor.announce(viewer);});
        }
    }

    private Location solidGround(int x,int z){
        for(int d=0;d<=32;d++)
            for(int dx=-d;dx<=d;dx++)for(int dz=-d;dz<=d;dz++){
                if(Math.max(Math.abs(dx),Math.abs(dz))!=d)continue;
                int xx=x+dx,zz=z+dz,y=world.getHighestBlockYAt(xx,zz);
                Material floor=world.getBlockAt(xx,y,zz).getType();
                if(floor.isSolid() && !floor.name().endsWith("_LEAVES") && floor!=Material.POWDER_SNOW)
                    return new Location(world,xx+.5,y+1.,zz+.5);
            }
        return new Location(world,x+.5,world.getHighestBlockYAt(x,z)+1.,z+.5);
    }

    private Villager resident(String tag,String name,int shift){
        String saved=getConfig().getString(tag+".id");
        if(saved!=null){
            Location loc=getConfig().getLocation(tag+".location");
            if(loc!=null){
                Chunk last=loc.getChunk();
                last.getEntities();
                if(world.getEntity(UUID.fromString(saved))==null){
                    for(int dx=-1;dx<=1;dx++)for(int dz=-1;dz<=1;dz++)
                        world.getChunkAt(last.getX()+dx,last.getZ()+dz).getEntities();
                }
            }
            Entity existing=world.getEntity(UUID.fromString(saved));
            if(existing instanceof Villager v && v.isValid()){
                v.getChunk().addPluginChunkTicket(this); return v;
            }
        }
        Location at=solidGround(home.getBlockX()+shift,home.getBlockZ());
        Villager v=world.spawn(at,Villager.class,e->{
            e.customName(Component.text(name)); e.setCustomNameVisible(true); e.setPersistent(true);
            e.setRemoveWhenFarAway(false); e.addScoreboardTag(tag);
        });
        getConfig().set(tag+".id",v.getUniqueId().toString());
        getConfig().set(tag+".location",v.getLocation());
        saveConfig();
        return v;
    }
    private LivingEntity body(){return bound==null?(playerActor==null?null:playerActor.player()):Bukkit.getPlayer(bound);}
    void releaseBodyTicket(Chunk c){
        if(!c.equals(home.getChunk()) && (npc==null || !c.equals(npc.getChunk())) && (mara==null || !c.equals(mara.getChunk())))
            c.removePluginChunkTicket(this);
    }
    private void track(String tag,Villager entity){
        if(entity==null || !entity.isValid())return;
        Location current=entity.getLocation(),before=getConfig().getLocation(tag+".location");
        if(before!=null && before.getChunk().getChunkKey()==current.getChunk().getChunkKey())return;
        current.getChunk().addPluginChunkTicket(this);
        getConfig().set(tag+".location",current);saveConfig();
        if(before!=null){
            Chunk old=before.getChunk();
            if(!old.equals(home.getChunk()) && (npc==null || !old.equals(npc.getChunk())) &&
               (mara==null || !old.equals(mara.getChunk())))old.removePluginChunkTicket(this);
        }
    }
    private JsonObject envelope(){
        JsonObject o=new JsonObject();
        o.addProperty("session",session);o.addProperty("world_id",world.getUID().toString());o.addProperty("tick",world.getGameTime());
        return o;
    }
    private HttpRequest request(String path,JsonObject o){
        return HttpRequest.newBuilder(URI.create(BASE+path)).header("X-Cardinal-Bridge",key)
            .header("Content-Type","application/json").timeout(Duration.ofSeconds(4))
            .POST(HttpRequest.BodyPublishers.ofString(gson.toJson(o))).build();
    }
    private void mainThread(Runnable work){
        if(isEnabled())Bukkit.getScheduler().runTask(this,work);
    }
    private final ResidentRetina retina=new ResidentRetina();
    private final WitnessedBlocks witnessed=new WitnessedBlocks();
    @org.bukkit.event.EventHandler(priority=org.bukkit.event.EventPriority.MONITOR,ignoreCancelled=true)
    public void seePlacement(org.bukkit.event.block.BlockPlaceEvent event){
        if(playerActor==null || bound!=null)return;
        witnessed.placed(playerActor.player(),event.getPlayer(),event.getBlockPlaced(),event.getBlockAgainst());
    }
    private ResidentCameraFeed eyeFeed;
    private void heartbeat(){
        if(npc==null || npc.isDead())npc=resident("cardinal_resident","Cardinal",0);
        if(mara==null || mara.isDead())mara=resident("cardinal_mara","Mara",2);
        if(bound==null && playerActor!=null && playerActor.player().isDead())reviveBody();
        LivingEntity b=body();
        if(b==null || !b.isValid() || !framePending.compareAndSet(false,true))return;
        World world=b.getWorld();
        long capturedTravel=travelRevision;
        if(world.getGameTime()-lastBodyTick>=100){track("cardinal_resident",npc);track("cardinal_mara",mara);lastBodyTick=world.getGameTime();}
        Location loc=b.getLocation();
        if(!Boolean.getBoolean("cardinal.bodyTrial") && Integer.getInteger("cardinal.controller.port",8084)==8084){
            if(eyeFeed==null)eyeFeed=new ResidentCameraFeed(Path.of("..","eye-client","feed").toAbsolutePath().normalize(),session);
            eyeFeed.publish(b,world.getGameTime());
        }
        JsonObject o=envelope();
        var retinal=retina.sample(b,world.getGameTime());if(retinal!=null)o.add("retina",retinal);
        o.addProperty("version",Bukkit.getMinecraftVersion());
        if(roleplay.profile!=RoleplayChat.Profile.OFF)o.addProperty("roleplay_profile",roleplay.profile.name().toLowerCase(java.util.Locale.ROOT));
        o.addProperty("place",world.getBiome(loc).getKey().getKey().replace('_',' '));
        o.addProperty("body",bound==null?"Cardinal (player)":b.getName());
        o.addProperty("body_type",b.getType().getKey().getKey());o.addProperty("heading",b.getYaw());
        if(playerActor!=null && b==playerActor.player()){
            witnessed.collect(playerActor.player(),o);
            o.add("pose",playerActor.pose());o.add("navigation",playerActor.navigation());o.add("legs",playerActor.legs());
            o.add("life",LifeMechanics.senses(playerActor.player()));
            o.add("objects",playerActor.table.objects());o.add("table_action",playerActor.table.report());
            var searchable=new JsonArray();searchable.add(Material.CAKE.getKey().getKey());o.add("searchable_food",searchable);
            o.add("player_action",playerActor.hands.report());o.add("opportunities",playerActor.hands.opportunities());o.addProperty("tab_listed",playerActor.tabListed());
        }
        o.addProperty("x",loc.getX());o.addProperty("y",loc.getY());o.addProperty("z",loc.getZ());
        o.addProperty("day",world.isDayTime());o.addProperty("rain",world.hasStorm());
        var feet=loc.getBlock();
        double heat=feet.getTemperature();
        boolean sheltered=world.getHighestBlockYAt(loc.getBlockX(),loc.getBlockZ())>loc.getBlockY();
        Location eye=AvatarVision.eyes(b);
        var gazeHit=world.rayTraceBlocks(eye,eye.getDirection(),8,FluidCollisionMode.NEVER,true);
        var ahead=gazeHit==null?null:gazeHit.getHitBlock();
        o.addProperty("underfoot",loc.clone().subtract(0,.15,0).getBlock().getType().getKey().getKey().replace('_',' '));
        o.addProperty("ahead",ahead==null?"":ahead.getType().getKey().getKey().replace('_',' '));
        o.addProperty("light",feet.getLightLevel());o.addProperty("biome_heat",heat);
        o.addProperty("wet",b.isInWaterOrRain() || playerActor!=null && b==playerActor.player() && playerActor.inWater());o.addProperty("sheltered",sheltered);
        o.addProperty("precipitation",!sheltered && world.hasStorm() && heat<.15?"snow":b.isInRain()?"rain":"none");
        o.addProperty("mara",AvatarVision.visible(b,mara));
        JsonArray avatars=new JsonArray(),scene=new JsonArray();
        var audible=new JsonArray();
        for(Player p:world.getPlayers()){
            if(p!=b && p.isOnline() && p.getGameMode()!=org.bukkit.GameMode.SPECTATOR && b.getLocation().distanceSquared(p.getLocation())<=100)audible.add(p.getUniqueId().toString());
            var seen=vision.inspect(b,p,p.getName());if(seen!=null)avatars.add(seen);
        }
        o.add("avatars",avatars);o.add("audible_ids",audible);o.addProperty("players",avatars.size());
        for(int side:new int[]{-1,1}){
            Vector ray=eye.getDirection().rotateAroundY(Math.toRadians(-38*side));
            var hit=world.rayTraceBlocks(eye,ray,10,FluidCollisionMode.ALWAYS,true);
            if(hit!=null && hit.getHitBlock()!=null){
                String material=hit.getHitBlock().getType().getKey().getKey().replace('_',' ');
                long dist=Math.round(hit.getHitPosition().distance(b.getEyeLocation().toVector()));
                scene.add((side<0?"To your left":"To your right")+" you see "+material+" about "+dist+" blocks away");
            }
        }
        for(var entity:b.getNearbyEntities(10,5,10)){
            if(scene.size()>=5)break;
            if(entity==mara || entity instanceof Player || !(entity instanceof LivingEntity living) || !AvatarVision.visible(b,living))continue;
            scene.add("You see a "+entity.getType().getKey().getKey().replace('_',' ')+" nearby");
        }
        o.add("surroundings",scene);
        o.addProperty("health",b.getHealth());o.addProperty("food",b instanceof Player p?p.getFoodLevel():20);o.addProperty("ack",ack);
        http.sendAsync(request("frame",o),HttpResponse.BodyHandlers.ofString()).whenComplete((reply,error)->mainThread(()->{
            framePending.set(false);
            if(error!=null || reply.statusCode()!=200){
                connected=false;
                if(System.currentTimeMillis()-lastFailure>30000){getLogger().warning("Controller unavailable; will reconnect");lastFailure=System.currentTimeMillis();}
                return;
            }
            if(!connected)getLogger().info("Local PyTorch controller connected");
            connected=true;
            JsonObject response=JsonParser.parseString(reply.body()).getAsJsonObject();
            JsonArray cmds=response.getAsJsonArray("commands");
            for(var entry:cmds){
                JsonObject c=entry.getAsJsonObject();long seq=c.get("seq").getAsLong();
                if(seq<=ack)continue;
                String words=c.get("text").getAsString();
                LivingEntity current=body();
                if(current==null)break;
                if(c.has("notice") && c.get("notice").getAsBoolean()){
                    Player direct=recipient(c,current);
                    if(direct!=null)direct.sendMessage(Component.text("[Cardinal controller] "+words));
                    getLogger().info("Chat delivery notice: "+words);
                }else{
                    Player direct=recipient(c,current);
                    String turn=c.has("turn") && !c.get("turn").isJsonNull()?c.get("turn").getAsString():"";
                    boolean directed=c.has("recipient") && !c.get("recipient").isJsonNull();
                    String audience=c.has("channel")?c.get("channel").getAsString():"";
                    if(!broadcast(current,direct,words,turn,directed,audience)){
                        if(!reportingMissedSpeech){
                            reportingMissedSpeech=true;
                            JsonObject missed=envelope();missed.add("id",c.get("id"));missed.addProperty("seq",seq);
                            missed.addProperty("reason","The scene changed or the listener is outside this channel's range.");
                            http.sendAsync(request("undelivered",missed),HttpResponse.BodyHandlers.ofString())
                                .whenComplete((r,err)->mainThread(()->reportingMissedSpeech=false));
                        }
                        break;
                    }
                    if(c.has("turn"))witnessed.spoke(c.get("turn").getAsString());
                    if(audience.equals("whisper"))getLogger().info("Private reply delivered turn="+turn+" recipient="+direct.getUniqueId());
                    else getLogger().info("Cardinal spoke: "+words);
                    if(c.has("turn"))getLogger().info("Chat reply id="+c.get("turn").getAsString()+" seq="+seq);
                    if(c.has("id") && c.get("id").getAsString().equals(previewId))
                        getLogger().info("Speech delivery id="+previewId+" partial-updates="+previewUpdates+" preview-to-final-ms="+(System.currentTimeMillis()-previewStart));
                    spoken.addLast(words);if(spoken.size()>3)spoken.removeFirst();
                }
                ack=seq;
            }
            showPreview(response.getAsJsonObject("speech"));
            if(travelRevision!=capturedTravel || body()!=b || b.getWorld()!=world)return;
            witnessed.watch(response.getAsJsonArray("watch_sites"));
            if(response.has("motor") && response.get("motor").isJsonObject())applyIntent(response.getAsJsonObject("motor"));
            if(playerActor!=null && bound==null && response.has("table") && response.get("table").isJsonObject()){
                var meal=response.getAsJsonObject("table");var pos=meal.getAsJsonArray("position");
                org.bukkit.block.Block selected=null;
                if(pos!=null && pos.size()==3){
                    var at=new Location(world,pos.get(0).getAsInt()+.5,pos.get(1).getAsInt()+.25,pos.get(2).getAsInt()+.5);
                    if(at.distanceSquared(playerActor.player().getEyeLocation())<=Footpath.LOCAL_RANGE*Footpath.LOCAL_RANGE
                        && world.isChunkLoaded(at.getBlockX()>>4,at.getBlockZ()>>4))selected=at.getBlock();
                }
                playerActor.table.request(meal.get("id").getAsLong(),meal.get("action").getAsString(),selected,
                    meal.has("target_source")?meal.get("target_source").getAsString():"remembered",pos!=null);
            }
            if(playerActor!=null && bound==null && response.has("hands"))playerActor.hands.request(response.getAsJsonObject("hands"));
            if(Files.exists(probeFile)){
                try {Files.delete(probeFile);trial();} catch(IOException e){getLogger().warning(e.toString());}
            }
        }));
    }

    private void refreshRoleplay(){
        try{
            String mode=Files.exists(roleplayMode)?Files.readString(roleplayMode).strip():"off";
            var profile=RoleplayChat.Profile.valueOf(mode.toUpperCase(java.util.Locale.ROOT));
            if(profile!=roleplay.profile || !Files.exists(roleplayActive)){
                roleplay=new RoleplayChat(profile);
                Files.writeString(roleplayActive,profile.name().toLowerCase(java.util.Locale.ROOT));
            }
        }catch(IOException | IllegalArgumentException e){getLogger().warning("Cannot read roleplay profile: "+e.getMessage());}
    }
    private Player recipient(JsonObject command,LivingEntity source){
        if(!command.has("recipient") || command.get("recipient").isJsonNull())return null;
        UUID id=UUID.fromString(command.get("recipient").getAsString());
        Player online=Bukkit.getPlayer(id);
        if(online!=null)return online;
        return source.getWorld().getEntity(id) instanceof Player local && local.isValid()?local:null;
    }
    private boolean inEarshot(LivingEntity source,LivingEntity listener,RoleplayChat.Channel channel){
        if(channel.global())return true;
        if(source.getWorld()!=listener.getWorld())return false;
        int range=roleplay.range(channel);
        if(source.getLocation().distanceSquared(listener.getLocation())>(double)range*range)return false;
        if(roleplay.profile!=RoleplayChat.Profile.LOTC || (channel!=RoleplayChat.Channel.QUIET && channel!=RoleplayChat.Channel.WHISPER) || source==listener)return true;
        var eye=source.getEyeLocation();var delta=listener.getEyeLocation().toVector().subtract(eye.toVector());
        double distance=delta.length();
        return distance<.05 || source.getWorld().rayTraceBlocks(eye,delta.normalize(),distance,FluidCollisionMode.NEVER,true)==null;
    }
    private boolean broadcast(LivingEntity source,Player direct,String words,String turn,boolean directed,String audience){
        var scene=turnScenes.getOrDefault(turn,roleplay);
        if("whisper".equals(audience) || scene.reply(turn)==RoleplayChat.Channel.DIRECT){
            if(!directed || direct==null)return false;
            direct.sendMessage(Component.text("[DM] "+source.getName()+" → you: "+words));
            return true;
        }
        if(scene!=roleplay)return false;
        if(("looc".equals(audience) || "ooc".equals(audience)) && !audience.equals(scene.reply(turn).coordinationChannel()))return false;
        if(scene.profile!=RoleplayChat.Profile.OFF){
            var channel=scene.reply(turn);
            if(directed && (direct==null || !inEarshot(source,direct,channel)))return false;
            Component line=Component.text(new RoleplayChat.Line(channel,words,false,null).displayed(source.getName()));
            if(direct!=null)direct.sendMessage(line);
            for(Player p:Bukkit.getOnlinePlayers())if(p!=direct && inEarshot(source,p,channel))p.sendMessage(line);
            return true;
        }
        Component message=Component.text("<Cardinal> "+words);
        if(direct!=null)direct.sendMessage(message);
        for(Player p:Bukkit.getOnlinePlayers())if(p!=direct && p.getWorld()==source.getWorld() && source.getLocation().distanceSquared(p.getLocation())<32*32)p.sendMessage(message);
        return true;
    }

    private void applyIntent(JsonObject m){
        if(playerActor==null || bound!=null || !m.has("seq"))return;
        long seq=m.get("seq").getAsLong(),now=world.getGameTime();if(seq==lastDecision)return;lastDecision=seq;
        String action=m.get("action").getAsString();
        var b=playerActor.player();
        Player target=m.has("target")?Bukkit.getPlayerExact(m.get("target").getAsString()):null;
        if(target!=null && !AvatarVision.visible(b,target))target=null;
        walkUntil=now+26;
        if(m.has("look_point")){
            var a=m.getAsJsonArray("look_point");
            var goal=new Location(b.getWorld(),a.get(0).getAsDouble(),a.get(1).getAsDouble(),a.get(2).getAsDouble());
            if(goal.distanceSquared(b.getLocation())<=90000){
                playerActor.attend(goal,24);
                if(action.equals("approach")){
                    var feet=goal.clone();feet.setY(b.getY());playerActor.rememberPoint("remembered:site",feet);
                }
            }
        }
        if(action.equals("approach") && m.get("target").getAsString().equals("sensed:water")){
            var source=playerActor.hands.water.remembered(b);
            if(source!=null)playerActor.rememberPoint("sensed:water",source);
        }
        playerActor.intend(action,target,m.get("pace").getAsDouble(),m.get("space").getAsDouble(),
            m.get("look").getAsDouble(),m.get("tension").getAsDouble(),m.get("speaking").getAsBoolean(),m.get("turn").getAsDouble(),
            m.get("target").getAsString(),m.has("walk_request")?m.get("walk_request").getAsLong():0L);
        if(action.equals("approach") && m.get("target").getAsString().startsWith("estate:")){
            JsonObject r=m.getAsJsonObject("estate_route");
            playerActor.guide(point(r,"goal"),point(r,"step"));
        }
        if(!lastIntent.equals(action)){getLogger().info("Resident motor "+action+" source="+m.get("source"));lastIntent=action;}
    }

    private Location point(JsonObject route,String field){
        if(route==null || !route.has(field))return null;
        var p=route.getAsJsonArray(field);if(p.size()!=3)return null;
        double x=p.get(0).getAsDouble(),y=p.get(1).getAsDouble(),z=p.get(2).getAsDouble();
        return Double.isFinite(x) && Double.isFinite(y) && Double.isFinite(z)?new Location(world,x,y,z):null;
    }

    private void showPreview(JsonObject speech){
        LivingEntity b=body();if(b==null)return;
        // Private channels are rendered once the final line and its audience are known.
        if(roleplay.profile!=RoleplayChat.Profile.OFF)return;
        if(speech!=null && speech.has("channel") && !speech.get("channel").isJsonNull() && "whisper".equals(speech.get("channel").getAsString()))return;
        if(speech!=null && speech.has("turn") && !speech.get("turn").isJsonNull()){
            String turn=speech.get("turn").getAsString();
            var scene=turnScenes.get(turn);
            if(scene!=null && scene.reply(turn).coordinationChannel()!=null)return;
        }
        String words=speech!=null && speech.has("text")?speech.get("text").getAsString():"";
        String id=words.isEmpty()?"":speech.get("id").getAsString();
        long now=System.currentTimeMillis();
        if(!id.equals(previewId)){
            previewId=id;previewStart=now;previewUpdates=0;
        }
        if(words.equals(previewText) && (words.isEmpty() || now-previewRefresh<1200))return;
        if(!words.equals(previewText))previewUpdates++;
        previewText=words;previewRefresh=now;
        Component bar=words.isEmpty()?Component.empty():Component.text("Cardinal · "+words);
        for(Player p:b.getWorld().getPlayers())
            if(p.getLocation().distanceSquared(b.getLocation())<24*24)p.sendActionBar(bar);
        if(speech!=null && speech.has("has_words") && speech.get("has_words").getAsBoolean() && speech.has("turn") && !speech.get("turn").isJsonNull())
            witnessed.preview(speech.get("turn").getAsString());
    }

    private String direction(Location listener,Vector delta){
        Vector f=listener.getDirection().setY(0);
        double ahead=f.getX()*delta.getX()+f.getZ()*delta.getZ();
        double right=f.getX()*delta.getZ()-f.getZ()*delta.getX();
        if(Math.hypot(ahead,right)<.4)return "nearby";
        if(Math.abs(ahead)>=Math.abs(right))return ahead>=0?"ahead":"behind";
        return right>=0?"to the right":"to the left";
    }

    private float face(Mob mob,Location source){
        Location eye=mob.getEyeLocation();Vector delta=source.toVector().subtract(eye.toVector());
        if(delta.lengthSquared()<.01)return 0;
        float before=mob.getYaw(),want=eye.clone().setDirection(delta).getYaw();
        float diff=(float)Math.IEEEremainder(want-before,360);
        mob.setRotation(before+Math.clamp(diff,-35f,35f),mob.getPitch());
        mob.lookAt(source,35f,25f);
        return (float)Math.abs(Math.IEEEremainder(mob.getYaw()-before,360));
    }

    @EventHandler(priority=EventPriority.HIGHEST,ignoreCancelled=true)
    public void roleplayChat(AsyncChatEvent e){
        var scene=roleplay;
        if(scene.profile==RoleplayChat.Profile.OFF)return;
        String text=PlainTextComponentSerializer.plainText().serialize(e.message());
        Player speaker=e.getPlayer();
        e.setCancelled(true);
        Runnable receive=()->{if(scene==roleplay && speaker.isValid())roleplayInput(speaker,text);};
        if(Bukkit.isPrimaryThread())receive.run();else mainThread(receive);
    }
    @EventHandler
    public void roleplayLeave(org.bukkit.event.player.PlayerQuitEvent e){roleplay.leave(e.getPlayer().getUniqueId());}
    @EventHandler(priority=EventPriority.HIGHEST,ignoreCancelled=true)
    public void residentChatCommand(org.bukkit.event.player.PlayerCommandPreprocessEvent e){
        if(playerActor!=null && bound==null && playerActor.player()!=e.getPlayer()){
            String text=RoleplayChat.directText(e.getMessage(),playerActor.player().getName());
            if(text!=null){
                e.setCancelled(true);
                hearPlayer(e.getPlayer(),text,RoleplayChat.Channel.DIRECT);
                return;
            }
        }
        if(roleplay.profile!=RoleplayChat.Profile.LOTC)return;
        String[] words=e.getMessage().trim().split("\\s+");
        if(words.length!=4 || !words[0].equalsIgnoreCase("/chat") || !words[1].equalsIgnoreCase("settings") || !words[2].equalsIgnoreCase("emotestyle"))return;
        e.setCancelled(true);
        e.getPlayer().sendMessage(Component.text(roleplay.setStyle(e.getPlayer().getUniqueId(),words[3])));
    }
    private void roleplayInput(Player speaker,String text){
        var line=roleplay.accept(speaker.getUniqueId(),text);
        if(line.feedback()!=null){speaker.sendMessage(Component.text(line.feedback()));return;}
        var displayed=Component.text(line.displayed(speaker.getName()));
        for(Player p:Bukkit.getOnlinePlayers())if(inEarshot(speaker,p,line.channel()))p.sendMessage(displayed);
        LivingEntity resident=body();
        if(resident!=null && resident!=speaker && inEarshot(speaker,resident,line.channel())){
            if(!line.channel().inCharacter()){
                var channel=line.channel();
                boolean alone=!channel.global() && Bukkit.getOnlinePlayers().stream().noneMatch(
                    p->p!=resident && p!=speaker && inEarshot(speaker,p,channel));
                if(!roleplay.receivesOoc(speaker.getUniqueId(),line,resident.getName(),alone,world.getGameTime()))return;
            }
            String perceived=line.emote()?"*"+(line.channel()==RoleplayChat.Channel.CONTEXT?"":speaker.getName()+" ")+line.words()+"*":line.words();
            hearPlayer(speaker,perceived,line.channel());
        }
    }
    @EventHandler(priority=EventPriority.MONITOR,ignoreCancelled=true)
    public void sound(GenericGameEvent event){
        if(!Bukkit.isPrimaryThread())return;
        LivingEntity b=body();
        if(!connected || b==null || b==event.getEntity() || event.getWorld()!=b.getWorld())return;
        String kind=event.getEvent().getKey().getKey();
        if(!AUDIBLE.contains(kind) || (kind.equals("step") && !(event.getEntity() instanceof Player)))return;
        Location src=event.getLocation().clone().add(.5,.5,.5),eye=AvatarVision.eyes(b);
        Vector delta=src.toVector().subtract(eye.toVector());double distance=delta.length();
        if(distance>Math.min(16,event.getRadius()) || distance<.05)return;
        long tick=world.getGameTime();
        if(!testingSound && tick-lastHeard.getOrDefault(kind,-100L)<(kind.equals("step")?12:6))return;
        lastHeard.put(kind,tick);
        boolean muffled=distance>1 && b.getWorld().rayTraceBlocks(eye,delta.clone().normalize(),distance-.9,FluidCollisionMode.NEVER,true)!=null;
        JsonObject data=envelope();data.addProperty("kind",kind);data.addProperty("direction",direction(eye,delta));
        data.addProperty("distance",distance);data.addProperty("muffled",muffled);
        long start=System.nanoTime();boolean trial=testingSound;
        http.sendAsync(request("sound",data),HttpResponse.BodyHandlers.ofString()).whenComplete((reply,error)->mainThread(()->{
            if(error!=null || reply.statusCode()!=200 || !b.isValid() || body()!=b)return;
            var result=JsonParser.parseString(reply.body()).getAsJsonObject();
            long ms=(System.nanoTime()-start)/1000000;
            boolean turn=result.get("orient").getAsBoolean() && ms<1000 && (b instanceof Mob || (playerActor!=null && b==playerActor.player()));
            float degrees=turn?(b instanceof Mob mob?face(mob,src):playerActor.face(src)):0;
            if(trial)getLogger().info("Chime trial attention="+result.get("attention")+" orient="+turn+" yaw-change="+degrees+" event-to-turn-ms="+ms);
        }));
    }
    @EventHandler(priority=EventPriority.MONITOR,ignoreCancelled=true)
    public void damage(EntityDamageEvent e){
        boolean probe=e.getEntity().getScoreboardTags().contains("cardinal_trial");
        if(!(e.getEntity() instanceof LivingEntity target) || (!probe && (body()==null || !target.getUniqueId().equals(body().getUniqueId()))) || e.getFinalDamage()<=0)return;
        Entity attacker=e.getDamageSource().getCausingEntity();
        String type=e.getDamageSource().getDamageType().getKey().getKey();
        String cause="other";
        if(e.getCause()==EntityDamageEvent.DamageCause.FALL)cause="fall";
        else if(target.getUniqueId().equals(biting) || type.contains("bite") || (e.getCause()==EntityDamageEvent.DamageCause.ENTITY_ATTACK && attacker!=null
            && (attacker.getType()==EntityType.WOLF || attacker.getType()==EntityType.FOX)))cause="bite";
        else if(type.equals("player_attack") || type.equals("mob_attack") || e.getCause()==EntityDamageEvent.DamageCause.ENTITY_ATTACK || e.getCause()==EntityDamageEvent.DamageCause.ENTITY_SWEEP_ATTACK)cause="hit";
        JsonObject o=envelope();o.addProperty("id",UUID.randomUUID().toString());
        if(attacker instanceof Player p){o.addProperty("recipient",p.getUniqueId().toString());o.addProperty("actor",p.getName());}
        o.addProperty("cause",cause);o.addProperty("amount",e.getFinalDamage());
        o.addProperty("capacity",target.getAttribute(Attribute.MAX_HEALTH).getValue());
        Location from=attacker==null?null:attacker.getLocation().clone();
        long start=System.nanoTime();
        events.execute(()->{
            for(int i=0;i<3 && isEnabled();i++){
                try{
                    var res=http.send(request(probe?"probe":"damage",o),HttpResponse.BodyHandlers.ofString());
                    if(res.statusCode()!=200)continue;
                    var result=JsonParser.parseString(res.body()).getAsJsonObject();
                    mainThread(()->{
                        double latency=(System.nanoTime()-start)/1e6;
                        String motor=result.get("reflex").getAsString();
                        boolean applied=false;
                        if(target.isValid() && !target.isDead() && latency<1500 && !motor.equals("none")){
                            if(motor.equals("brace")){
                                if(target instanceof Mob mob)mob.getPathfinder().stopPathfinding();
                                Vector v=target.getVelocity();target.setVelocity(new Vector(v.getX()*.25,Math.min(0,v.getY()),v.getZ()*.25));
                            } else {
                                Vector away=from!=null && from.getWorld()==target.getWorld()?target.getLocation().toVector().subtract(from.toVector()):target.getLocation().getDirection().multiply(-1);
                                away.setY(0);if(away.lengthSquared()<.001)away.setX(1);
                                target.setVelocity(away.normalize().multiply(.30).setY(.16));
                            }
                            applied=true;
                        }
                        if(!probe && !motor.equals("none")){
                            target.playHurtAnimation(target.getYaw());
                            reflexUntil=world.getGameTime()+30;
                        }
                        getLogger().info((probe?"ISOLATED gravity trial ":"Resident injury ")+o.get("cause")+" input="+result.get("input")
                            +" neural="+result.get("distress_after")+" motor="+motor+" applied="+applied+" event-to-action-ms="+Math.round(latency));
                        if(probe && target.isValid())target.remove();
                    });
                    return;
                }catch(InterruptedException ex){Thread.currentThread().interrupt();return;}
                catch(IOException ex){if(i==2)getLogger().warning("Injury delivery failed: "+ex.getMessage());}
            }
        });
    }
    private void trial(){
        if(Boolean.getBoolean("cardinal.hillTrial") && Integer.getInteger("cardinal.controller.port",8084)==8184){
            hillTrial();return;
        }
        visionTrial();
        LivingEntity listener=body();
        if(listener!=null && connected){
            Location at=AvatarVision.eyes(listener);Vector f=at.getDirection().setY(0);
            if(f.lengthSquared()<.01)f.setZ(1);
            f.normalize();at.add(f.getZ()*3,0,-f.getX()*3);
            world.playSound(at,Sound.BLOCK_NOTE_BLOCK_BELL,.8f,1f);
            testingSound=true;
            try {world.sendGameEvent(null,GameEvent.NOTE_BLOCK_PLAY,at.toVector());}
            finally {testingSound=false;}
        }
        Location p=solidGround(home.getBlockX()-2,home.getBlockZ()+2).add(0,6,0);
        Villager test=world.spawn(p,Villager.class,v->{v.addScoreboardTag("cardinal_trial");v.setPersistent(false);});
        Bukkit.getScheduler().runTaskLater(this,()->{if(test.isValid())test.remove();},220);
    }

    private void hillTrial(){
        if(playerActor==null)return;
        int x=home.getBlockX()+12,y=home.getBlockY()+18,z=home.getBlockZ()+12;
        for(int dx=-4;dx<=9;dx++)for(int dz=-3;dz<=3;dz++){
            if(Boolean.getBoolean("cardinal.cliffTrial") && dx>=1 && dx<=3){
                for(int h=0;h<=2;h++)world.getBlockAt(x+dx,y+h,z+dz).setType(Material.AIR,false);
                continue;
            }
            world.getBlockAt(x+dx,y,z+dz).setType(Material.DIRT,false);
            world.getBlockAt(x+dx,y+1,z+dz).setType(dx<=0?Material.DIRT:Material.SNOW,false);
            world.getBlockAt(x+dx,y+2,z+dz).setType(dx<=0?Material.SNOW:Material.AIR,false);
        }
        Location start=new Location(world,x-1.5,y+2.01,z+.5),goal=new Location(world,x+6.5,y+1,z+.5);
        playerActor.player().teleport(start);
        Bukkit.getScheduler().runTaskLater(this,()->{
            playerActor.rememberPoint("TrialWalker",goal);
            JsonObject data=envelope();data.addProperty("speaker","TrialWalker");data.addProperty("text",System.getProperty("cardinal.trialSpeech","come here"));
            http.sendAsync(request("hear",data),HttpResponse.BodyHandlers.discarding());
        },12);
        getLogger().info("Snow ledge fixture at "+start+" with local voice at "+goal);
    }
    private void fixture(String[] args){
        if(playerActor==null || args.length<2)return;
        Player p=playerActor.player();
        int x=40,y=72,z=40;
        if(args[1].equals("study")){
            if(args.length<3)return;
            String mode=args[2];
            if(mode.equals("demo") || mode.equals("practice")){
                int cx=mode.equals("demo")?48:64;
                for(int dx=-4;dx<=4;dx++)for(int dz=-2;dz<=6;dz++)for(int dy=-1;dy<=3;dy++)
                    world.getBlockAt(cx+dx,y+dy,z+dz).setType(dy==-1?Material.SMOOTH_STONE:Material.AIR,false);
                for(int dx=-1;dx<=(mode.equals("demo")?0:1);dx++)
                    world.getBlockAt(cx+dx,y,z+3).setType(mode.equals("demo")?Material.SPRUCE_PLANKS:Material.BIRCH_PLANKS,false);
                p.getInventory().setItem(5,new ItemStack(Material.RED_CARPET,8));
                if(mode.equals("demo"))world.getBlockAt(cx,y+1,z+3).setType(Material.LANTERN,false);
                trialAnchor=new Location(world,cx+.5,y,z+.5,0,13);p.teleport(trialAnchor);
                trialLook=new Location(world,cx+.5,y+(mode.equals("demo")?1.28:.78),z+3.5);return;
            }
            if(mode.equals("move")){
                world.getBlockAt(48,y+1,z+3).setType(Material.AIR,false);world.getBlockAt(47,y+1,z+3).setType(Material.LANTERN,false);return;
            }
            if(mode.equals("away") || mode.equals("look")){
                trialLook=new Location(world,48.5,y+1.28,mode.equals("away")?z-4.:z+3.5);return;
            }
            if(mode.equals("clear")){
                world.getBlockAt(47,y+1,z+3).setType(Material.AIR,false);return;
            }
            if(mode.equals("show")){
                int dx=Integer.parseInt(args[3]);
                var teacher=new PlayerBody(new Location(world,48+dx+.5,y,z+1.4,0,17),"StudyVisitor");
                try{
                    teacher.player().getInventory().setItem(0,new ItemStack(Material.RED_CARPET,3));
                    var hand=new JsonObject();hand.addProperty("id",1);hand.addProperty("verb","place");hand.addProperty("arg","red_carpet");
                    hand.add("placement",WitnessedBlocks.position(world.getBlockAt(48+dx,y+1,z+3)));
                    teacher.hands.request(hand);
                    getLogger().info("Witness trial teacher placement "+teacher.hands.report());
                }finally{teacher.close();}return;
            }
            if(mode.equals("gaze")){trialAnchor=null;return;}
            if(mode.equals("say")){
                var data=envelope();String words=String.join(" ",java.util.Arrays.copyOfRange(args,4,args.length));
                data.addProperty("speaker","StudyVisitor");data.addProperty("recipient",PlayerBody.profileId("StudyVisitor").toString());
                data.addProperty("text",words);int bx=Integer.parseInt(args[3]);var at=new Location(world,bx+.5,y+.8,z+3.5);
                var eye=AvatarVision.eyes(p);addGesture(data,UUID.randomUUID().toString(),eye,at.toVector().subtract(eye.toVector()).normalize(),p);
                sendChat(data,null);return;
            }
        }
        if(args[1].equals("chairapproach")){
            p.teleport(new Location(world,x+.5,y+.01,z+.5));return;
        }
        if(args[1].equals("everyday")){
            var inv=p.getInventory();
            world.getBlockAt(x-3,y,z).setType(Material.SPRUCE_STAIRS,false);
            world.getBlockAt(x+3,y,z+2).setType(Material.BIRCH_STAIRS,false);
            inv.setItem(6,new ItemStack(Material.HONEY_BOTTLE,2));
            var drink=new ItemStack(Material.HONEY_BOTTLE);
            drink.setData(io.papermc.paper.datacomponent.DataComponentTypes.CUSTOM_NAME,Component.text("Tea"));
            var note=new ItemStack(Material.WRITTEN_BOOK);
            var meta=(org.bukkit.inventory.meta.BookMeta)note.getItemMeta();
            meta.title(Component.text("Pocket Almanac"));meta.author(Component.text("Nora"));
            meta.addPages(Component.text("The brass key is in the blue vase."),Component.text("The tide turns at noon."));
            note.setItemMeta(meta);
            var pencil=new ItemStack(Material.AMETHYST_SHARD,3);
            pencil.setData(io.papermc.paper.datacomponent.DataComponentTypes.CUSTOM_NAME,Component.text("Violet Pencil"));
            var at=p.getLocation();
            for(var stack:java.util.List.of(drink,note,pencil)){
                var drop=world.dropItem(stack==pencil?new Location(world,x+.5,y+.1,z-4.5):at.clone().add(.55,.1,0),stack);
                drop.setVelocity(new Vector());drop.setPickupDelay(12);
            }
            return;
        }
        if(args[1].equals("travel")){
            if(travel.mansion==null)throw new IllegalStateException("Missing trial mansion waypoint");
            Location foyer=travel.mansion, suite=new Location(world,16396.5,57.063,16428.5);
            var guest=new PlayerBody(suite,"HomeGuest");Player visitor=guest.player();
            visitor.removeScoreboardTag("cardinal_player_body");
            visitor.addAttachment(this,"cardinal.travel.summon",true);
            var result=new JsonObject();String prefix="travel.players."+visitor.getUniqueId();
            var diagnostics=new JsonObject();
            diagnostics.addProperty("home_command",String.valueOf(Bukkit.getPluginCommand("home")));
            diagnostics.addProperty("foyer_landing",String.valueOf(ResidentTravel.landing(foyer,false)));
            diagnostics.addProperty("suite_landing",String.valueOf(ResidentTravel.landing(suite,false)));
            diagnostics.addProperty("floor_height",String.valueOf(Footpath.floor(world,foyer.getX(),foyer.getZ(),foyer.getY())));
            diagnostics.addProperty("floor_block",foyer.clone().subtract(0,1,0).getBlock().getType().toString());
            diagnostics.addProperty("feet_block",foyer.getBlock().getType().toString());
            getLogger().info("TRAVEL_LANDINGS "+diagnostics);
            getConfig().set(prefix,null);
            new org.bukkit.scheduler.BukkitRunnable(){
                int step=0;
                @Override public void run(){
                    switch(step++){
                        case 0 -> Bukkit.dispatchCommand(visitor,"home");
                        case 1 -> {result.addProperty("first_home_foyer",visitor.getLocation().distance(foyer)<1.5);visitor.teleport(suite);}
                        case 2 -> {Bukkit.dispatchCommand(visitor,"sethome");Bukkit.dispatchCommand(visitor,"mansion");}
                        case 3 -> {result.addProperty("mansion_foyer",visitor.getLocation().distance(foyer)<1.5);Bukkit.dispatchCommand(visitor,"back");}
                        case 4 -> {result.addProperty("back_to_suite",visitor.getLocation().distance(suite)<1.5);Bukkit.dispatchCommand(visitor,"mansion");}
                        case 5 -> Bukkit.dispatchCommand(visitor,"home");
                        case 6 -> {
                            result.addProperty("custom_home_suite",visitor.getLocation().distance(suite)<1.5);
                            var disk=org.bukkit.configuration.file.YamlConfiguration.loadConfiguration(new java.io.File(getDataFolder(),"config.yml"));
                            var saved=disk.getLocation(prefix+".home");result.addProperty("home_on_disk",saved!=null && saved.distance(suite)<1.5);
                            Bukkit.dispatchCommand(visitor,"cardinal here");
                        }
                        case 7 -> {result.addProperty("summon_distance",p.getLocation().distance(visitor.getLocation()));p.setHealth(0);}
                        case 8 -> { /* Allow native death and respawn to complete. */ }
                        case 9 -> {
                            var restored=body();
                            result.addProperty("respawn_foyer",restored!=null && !restored.isDead() && restored.getLocation().distance(foyer)<4);
                            Bukkit.dispatchCommand(Bukkit.getConsoleSender(),"minecraft:execute as @e[name=HomeGuest,limit=1] at @s run function cardinal_palace:here");
                        }
                        default -> {
                            var restored=body();
                            result.addProperty("map_summon",restored!=null && restored.getLocation().distance(visitor.getLocation())<1.5);
                            getLogger().info("TRAVEL_TRIAL "+result);guest.close();cancel();
                        }
                    }
                }
            }.runTaskTimer(this,1,8);
            return;
        }
        if(args[1].equals("waterbottle")){
            var bottle=new ItemStack(Material.POTION);
            var potion=(org.bukkit.inventory.meta.PotionMeta)bottle.getItemMeta();
            potion.setBasePotionType(org.bukkit.potion.PotionType.WATER);bottle.setItemMeta(potion);
            p.getInventory().setItem(6,bottle);return;
        }
        if(args[1].equals("opportunity") && args.length==3){
            if(trialGuest!=null){trialGuest.close();trialGuest=null;}
            else if(trialTarget!=null && trialTarget.isValid())trialTarget.remove();
            trialTarget=null;trialAnchor=null;trialLook=null;
            if(args[2].equals("clear"))return;
            if(!java.util.List.of("block","sheep","player").contains(args[2]))return;
            int tx=x+12;
            for(int dx=-4;dx<=4;dx++)for(int dz=-4;dz<=5;dz++){
                world.getBlockAt(tx+dx,y-1,z+dz).setType(Material.SMOOTH_QUARTZ,false);
                for(int h=0;h<5;h++)world.getBlockAt(tx+dx,y+h,z+dz).setType(Material.AIR,false);
            }
            trialAnchor=new Location(world,tx+.5,y,z+.5,0,0);p.teleport(trialAnchor);
            var spot=new Location(world,tx+.5,y,z+2.6);
            if(args[2].equals("block")){world.getBlockAt(tx,y+1,z+2).setType(Material.DIRT,false);trialLook=spot.clone().add(0,1.45,0);}
            else{
                if(args[2].equals("player")){trialGuest=new PlayerBody(spot,"MotorGuest");trialTarget=trialGuest.player();}
                else trialTarget=world.spawn(spot,org.bukkit.entity.Sheep.class,e->{e.setAdult();e.setAI(false);});
                trialLook=trialTarget.getEyeLocation();
            }
            playerActor.attend(trialLook);return;
        }
        if(args[1].equals("hall")){
            p.teleport(new Location(world,16504.5,57.05,16412.5,-90,0));return;
        }
        if(args[1].equals("report")){
            var o=new JsonObject();o.addProperty("tab_listed",playerActor.tabListed());
            var at=p.getLocation();var position=new JsonArray();
            position.add(at.getX());position.add(at.getY());position.add(at.getZ());o.add("position",position);
            if(trialAnchor!=null){
                o.addProperty("target_block",world.getBlockAt(x+12,y+1,z+2).getType().getKey().getKey());
                if(trialTarget!=null){o.addProperty("target_type",trialTarget.getType().getKey().getKey());o.addProperty("target_health",trialTarget.getHealth());}
            }
            o.add("tab_packet",playerActor.wireRoster());
            o.addProperty("cake",world.getBlockAt(x,y+1,z+2).getBlockData().getAsString());
            o.addProperty("decoy",world.getBlockAt(x+2,y+1,z+2).getBlockData().getAsString());
            o.addProperty("slices",p.getStatistic(org.bukkit.Statistic.CAKE_SLICES_EATEN));
            o.addProperty("bread_used",p.getStatistic(org.bukkit.Statistic.USE_ITEM,Material.BREAD));
            o.addProperty("mine",world.getBlockAt(x-1,y,z+2).getBlockData().getAsString());
            o.addProperty("placed",world.getBlockAt(x+1,y,z+2).getBlockData().getAsString());
            var settings=new JsonArray();for(int bx=63;bx<=65;bx++)settings.add(world.getBlockAt(bx,y+1,z+3).getType().getKey().getKey());
            o.add("study_settings",settings);
            o.addProperty("lever",world.getBlockAt(x-2,y,z+1).getBlockData().getAsString());
            o.addProperty("food",p.getFoodLevel());o.add("action",playerActor.hands.report());
            o.addProperty("asleep",p.isSleeping());o.addProperty("boots",p.getInventory().getBoots()==null?"":p.getInventory().getBoots().getType().name());
            try{Files.writeString(getDataFolder().toPath().resolve("body-probe.json"),o.toString());}
            catch(IOException ex){throw new IllegalStateException(ex);}return;
        }
        if(args[1].equals("say") && args.length>=4){
            String words=String.join(" ",java.util.Arrays.copyOfRange(args,3,args.length));
            Location point=switch(args[2]){
                case "chair" -> new Location(world,x+3.5,y+.4,z+2.5);
                case "mine" -> new Location(world,x-.5,y+.75,z+2.5);
                case "place" -> new Location(world,x+1.5,y-.01,z+2.5);
                case "lever" -> new Location(world,x-1.5,y+.25,z+1.5);
                case "chest" -> new Location(world,x+2.5,y+.45,z+.5);
                case "bed" -> new Location(world,x+1.5,y+.35,z-1.5);
                case "sheep" -> new Location(world,x-1.5,y+.6,z-.5);
                default -> new Location(world,x+.5,y+1.25,z+2.5);
            };
            String gesture=UUID.randomUUID().toString();
            var eye=AvatarVision.eyes(p);
            if(args[2].equals("offered"))eye=new Location(world,x+.55,y+2.2,z+3.62);
            var delta=point.toVector().subtract(eye.toVector());
            JsonObject data=envelope();data.addProperty("speaker","TableGuest");data.addProperty("text",words);
            if(!args[2].equals("aside") && !args[2].equals("none"))addGesture(data,gesture,eye,delta.normalize(),p);
            sendChat(data,null);return;
        }
        if(args[1].equals("decoy")){
            world.getBlockAt(x+2,y,z+2).setType(Material.DARK_OAK_PLANKS,false);
            world.getBlockAt(x+2,y+1,z+2).setType(Material.CAKE,false);return;
        }
        if(args[1].equals("stepback")){
            p.teleport(new Location(world,x+.5,y+.01,z-6.5,0,8));return;
        }
        if(args[1].equals("occlude") || args[1].equals("clear")){
            boolean hide=args[1].equals("occlude");
            for(int h=0;h<4;h++)for(int dx=-4;dx<=4;dx++)world.getBlockAt(x+dx,y+h,z+1).setType(hide?Material.STONE:Material.AIR,false);return;
        }
        if(args[1].equals("satiety")){p.setFoodLevel(Integer.parseInt(args[2]));playerActor.table.restoreTaste(-100000);return;}
        if(args[1].equals("pool")){
            for(int dx=-4;dx<=4;dx++)for(int dz=-4;dz<=4;dz++)for(int h=0;h<=1;h++)world.getBlockAt(x+dx,y+h,z+dz).setType(Material.WATER,false);
            p.teleport(new Location(world,x+.5,y+.12,z+.5));return;
        }
        if(args[1].equals("sheep")){
            for(var entity:world.getNearbyEntities(new Location(world,x,y,z),5,4,5))if(entity.getScoreboardTags().contains("ability_sheep"))entity.remove();
            world.spawn(new Location(world,x-1.5,y,z-.5),org.bukkit.entity.Sheep.class,e->{e.setAI(false);e.setAdult();e.addScoreboardTag("ability_sheep");});return;
        }
        if(args[1].equals("last")){
            var b=world.getBlockAt(x,y+1,z+2);var cake=(org.bukkit.block.data.type.Cake)Material.CAKE.createBlockData();
            cake.setBites(6);b.setBlockData(cake,false);return;
        }
        if(!args[1].equals("setup") && !args[1].equals("distant"))return;
        for(int dx=-5;dx<=5;dx++)for(int dz=-7;dz<=5;dz++){
            world.getBlockAt(x+dx,y-1,z+dz).setType(Material.SMOOTH_QUARTZ,false);
            for(int h=0;h<=4;h++)world.getBlockAt(x+dx,y+h,z+dz).setType(Material.AIR,false);
            world.getBlockAt(x+dx,y+5,z+dz).setType(Material.SEA_LANTERN,false);
        }
        world.getBlockAt(x,y,z+2).setType(Material.DARK_OAK_PLANKS,false);
        world.getBlockAt(x,y+1,z+2).setType(Material.CAKE,false);
        world.getBlockAt(x-1,y,z+2).setType(Material.DIRT,false);
        world.getBlockAt(x-2,y,z+1).setBlockData(Bukkit.createBlockData("minecraft:lever[face=floor,facing=north,powered=false]"),false);
        var chest=world.getBlockAt(x+2,y,z);chest.setType(Material.CHEST,false);
        var store=((org.bukkit.block.Chest)chest.getState()).getBlockInventory();store.clear();store.addItem(new ItemStack(Material.APPLE,2));
        world.getBlockAt(x+1,y,z-2).setBlockData(Bukkit.createBlockData("minecraft:red_bed[facing=north,part=foot]"),false);
        world.getBlockAt(x+1,y,z-3).setBlockData(Bukkit.createBlockData("minecraft:red_bed[facing=north,part=head]"),false);
        p.getInventory().clear();p.getInventory().setItem(0,new ItemStack(Material.BOOK));
        p.getInventory().setItem(1,new ItemStack(Material.COBBLESTONE,3));p.getInventory().setItem(2,new ItemStack(Material.OAK_LOG,2));
        p.getInventory().setItem(3,new ItemStack(Material.BREAD,2));p.getInventory().setHeldItemSlot(0);
        p.getInventory().setItem(4,new ItemStack(Material.LEATHER_BOOTS));p.getInventory().setItem(5,new ItemStack(Material.SHEARS));
        p.setFoodLevel(14);p.setSaturation(0);playerActor.table.restoreTaste(-100000);
        p.teleport(new Location(world,x+.5,y+.01,z+(args[1].equals("distant")?-3.5:.5),0,10));
        Location cake=new Location(world,x+.5,y+1.3,z+2.5);
        for(int i=1;i<=22;i++)Bukkit.getScheduler().runTaskLater(this,()->playerActor.attend(cake),i);
    }

    private void sampleView(JsonArray cases,String label,Villager observer,Mannequin target){
        JsonObject c=new JsonObject();c.addProperty("case",label);JsonArray avatars=new JsonArray();
        JsonObject seen=vision.inspect(observer,target,"TrialVisitor");if(seen!=null)avatars.add(seen);
        c.add("avatars",avatars);cases.add(c);
    }

    private void visionTrial(){
        Location base=home.clone().add(0,16,0);int y=base.getBlockY();
        if(y+3>=world.getMaxHeight())return;
        for(int z=0;z<=4;z++)for(int h=0;h<3;h++)if(!base.clone().add(0,h,z).getBlock().isEmpty())return;
        Villager eye=world.spawn(base,Villager.class,v->{v.setAI(false);v.setGravity(false);v.setPersistent(false);});
        Mannequin target=world.spawn(base.clone().add(0,0,4),Mannequin.class,v->{v.setGravity(false);v.setPersistent(false);});
        JsonArray cases=new JsonArray();
        var wall=java.util.stream.IntStream.range(0,3).mapToObj(h->base.clone().add(0,h,2).getBlock()).toList();
        try{
            eye.addPotionEffect(new PotionEffect(PotionEffectType.NIGHT_VISION,100,0));eye.setRotation(0,0);
            var tunic=new ItemStack(Material.LEATHER_CHESTPLATE);var meta=(LeatherArmorMeta)tunic.getItemMeta();
            meta.setColor(org.bukkit.Color.RED);tunic.setItemMeta(meta);target.getEquipment().setChestplate(tunic);
            target.getEquipment().setItemInMainHand(new ItemStack(Material.LANTERN));
            sampleView(cases,"red",eye,target);sampleView(cases,"repeat",eye,target);
            meta.setColor(org.bukkit.Color.BLUE);tunic.setItemMeta(meta);target.getEquipment().setChestplate(tunic);
            sampleView(cases,"blue",eye,target);
            for(var block:wall)block.setType(Material.STONE,false);
            sampleView(cases,"wall",eye,target);
            for(var block:wall)block.setType(Material.AIR,false);
            eye.setRotation(180,0);sampleView(cases,"behind",eye,target);
        }finally{
            for(var block:wall)if(block.getType()==Material.STONE)block.setType(Material.AIR,false);
            eye.remove();target.remove();
        }
        JsonObject data=envelope();data.add("cases",cases);
        http.sendAsync(request("vision-probe",data),HttpResponse.BodyHandlers.ofString()).whenComplete((res,err)->mainThread(()->{
            if(err!=null || res.statusCode()!=200){getLogger().warning("Vision trial failed: "+(err==null?res.statusCode():err.getMessage()));return;}
            try {Files.writeString(getDataFolder().toPath().resolve("vision-trial.json"),res.body());}
            catch(IOException ex){getLogger().warning(ex.getMessage());}
            getLogger().info("Vision trial recorded "+cases.size()+" real observer/target frames");
        }));
    }
    @EventHandler(priority=EventPriority.MONITOR,ignoreCancelled=true)
    public void chat(AsyncChatEvent e){
        String words=PlainTextComponentSerializer.plainText().serialize(e.message());
        Player who=e.getPlayer();
        mainThread(()->{
            LivingEntity b=body();
            String residentName=b==null?"Cardinal":b.getName();
            boolean named=java.util.regex.Pattern.compile("^@?"+java.util.regex.Pattern.quote(residentName)+"(?:[ ,:!?].*|$)",java.util.regex.Pattern.CASE_INSENSITIVE).matcher(words).matches();
            if(b==who)return;
            if(b==null){if(named)who.sendMessage("Cardinal's body is reconnecting.");return;}
            long now=world.getGameTime();
            addressing.values().removeIf(expiry->expiry<now);
            boolean nearby=b.getWorld()==who.getWorld() && b.getLocation().distanceSquared(who.getLocation())<=32*32;
            boolean onlyVisitor=b.getWorld()==who.getWorld() && Bukkit.getOnlinePlayers().stream().noneMatch(other->other!=who && other!=b && other.getWorld()==who.getWorld());
            if(!named && !nearby && !onlyVisitor && !addressing.containsKey(who.getUniqueId()))return;
            addressing.put(who.getUniqueId(),now+6000);
            hearPlayer(who,words);
        });
    }
    private void hearPlayer(Player who,String words){
        hearPlayer(who,words,RoleplayChat.Channel.IC);
    }
    private void hearPlayer(Player who,String words,RoleplayChat.Channel volume){
        LivingEntity b=body();if(b==null){who.sendMessage("Cardinal is reconnecting.");return;}
        boolean physical=volume.coordinationChannel()==null;
        if(physical && b.getWorld()==who.getWorld() && b.getLocation().distanceSquared(who.getLocation())<32*32){
            if(b instanceof Mob mob)face(mob,who.getEyeLocation());else if(playerActor!=null && b==playerActor.player()){
                playerActor.rememberPoint(who.getName(),who.getLocation());playerActor.face(who.getEyeLocation());playerActor.nod();
            }
            walkUntil=0;
        }
        JsonObject data=envelope();data.addProperty("text",words);data.addProperty("speaker",who.getName());data.addProperty("recipient",who.getUniqueId().toString());
        if(!physical)data.addProperty("channel",volume.coordinationChannel());
        if(physical && playerActor!=null && b==playerActor.player() && who.getWorld()==b.getWorld() && who.getLocation().distanceSquared(b.getLocation())<=32*32){
            String gesture=UUID.randomUUID().toString();Location eye=who.getEyeLocation();
            addGesture(data,gesture,eye,eye.getDirection(),who);
        }
        String turn=sendChat(data,who);
        if(turnScenes.size()>=512)turnScenes.remove(turnScenes.keySet().iterator().next());
        turnScenes.put(turn,roleplay);
        roleplay.remember(turn,volume);
    }
    private String sendChat(JsonObject data,Player who){
        String event=UUID.randomUUID().toString();data.addProperty("event_id",event);
        if(data.has("gesture"))witnessed.associate(data.get("gesture").getAsString(),event);
        conversation.submit(()->{
            for(int attempt=0;attempt<4;attempt++){
                try{
                    var response=http.send(request("hear",data),HttpResponse.BodyHandlers.ofString());
                    if(response.statusCode()==200){
                        var receipt=JsonParser.parseString(response.body()).getAsJsonObject();
                        int position=receipt.has("position")?receipt.get("position").getAsInt():1;
                        getLogger().info("Chat accepted id="+event+" queue="+position);
                        mainThread(()->{if(who!=null && who.isOnline())who.sendActionBar(Component.text(position>1?"Cardinal heard you. Queued turn "+position+".":"Cardinal heard you."));});
                        return;
                    }
                }catch(IOException error){/* A retry uses the identical event ID. */}
                catch(InterruptedException error){Thread.currentThread().interrupt();return;}
                try{Thread.sleep(400L*(attempt+1));}catch(InterruptedException error){Thread.currentThread().interrupt();return;}
            }
            getLogger().warning("Chat could not be delivered id="+event);
            mainThread(()->{if(who!=null && who.isOnline())who.sendMessage(Component.text("[Cardinal controller] Your message could not be delivered. Please try again."));});
        });
        return event;
    }
    private void addGesture(JsonObject data,String id,Location eye,Vector direction,Entity speaker){
        playerActor.hands.remember(id,eye,direction,speaker);data.addProperty("gesture",id);
        String observed=playerActor.hands.pointedHandle(id);
        if(observed!=null)data.addProperty("pointed_handle",observed);
        String words=data.has("text")?data.get("text").getAsString():"";
        boolean directs=words.matches("(?i).*(?:\\b(?:look|there|here|this|that|pointing|watch|over there)\\b|!anchor|!practice).*");
        Location indicated=playerActor.hands.pointedAt(id);
        if(indicated!=null && (directs || speaker instanceof Player p && p.isSneaking())){
            witnessed.point(id,indicated);data.addProperty("orient_gesture",true);
        }
        var cake=playerActor.hands.pointedCake(id);
        if(cake!=null){
            var point=new JsonArray();point.add(cake.getX());point.add(cake.getY());point.add(cake.getZ());
            var target=new JsonObject();target.addProperty("kind",cake.getType().getKey().getKey());target.add("position",point);data.add("pointed_target",target);
        }
    }
    @Override public boolean onCommand(CommandSender sender,Command command,String label,String[] args){
        if(!command.getName().equalsIgnoreCase("cardinal")){
            if(travel==null){sender.sendMessage("The world is starting.");return true;}
            if(sender instanceof Player p && args.length==0)return travel.command(p,command.getName());
            sender.sendMessage("Use /"+command.getName()+" in game with no arguments.");return true;
        }
        String verb=args.length>0?args[0]:"status";
        if(verb.equals("fixture") && sender instanceof org.bukkit.command.ConsoleCommandSender && Boolean.getBoolean("cardinal.bodyTrial") && Integer.getInteger("cardinal.controller.port",8084)==8184){
            fixture(args);return true;
        }
        if(verb.equals("roleplay")){
            if(args.length==1){sender.sendMessage("Mansion roleplay profile: "+roleplay.profile.name().toLowerCase(java.util.Locale.ROOT));return true;}
            if(!sender.isOp() || args.length!=2 || !Set.of("lotc","fables","off").contains(args[1])){sender.sendMessage("An operator can use /cardinal roleplay lotc|fables|off.");return true;}
            try{Files.writeString(roleplayMode,args[1]);refreshRoleplay();sender.sendMessage("Mansion roleplay profile: "+args[1]);}
            catch(IOException e){sender.sendMessage("Could not save the mansion roleplay profile.");}
            return true;
        }
        if(verb.equals("say") && sender instanceof Player p && args.length>1){
            String text=String.join(" ",java.util.Arrays.copyOfRange(args,1,args.length));
            if(roleplay.profile==RoleplayChat.Profile.OFF)hearPlayer(p,text);else roleplayInput(p,text);
            return true;
        }
        if(verb.equals("visit") && sender instanceof Player p){
            if(travel!=null && body()!=null)travel.go(p,body().getLocation(),true,"Cardinal");
            else p.sendMessage("Cardinal is reconnecting.");return true;
        }
        if(verb.equals("here") || verb.equals("summon")){
            if(!sender.hasPermission("cardinal.travel.summon")){sender.sendMessage("You need permission to summon Cardinal.");return true;}
            if(!(sender instanceof Player p)){sender.sendMessage("Run /cardinal here as the player Cardinal should join.");return true;}
            boolean moved=travel!=null && summonBody(p.getLocation());
            sender.sendMessage(moved?"Cardinal is beside you.":"Cardinal couldn't land here. Stand on open ground and try again.");return true;
        }
        if(verb.equals("recoverhome") && args.length==2 && sender instanceof org.bukkit.command.ConsoleCommandSender){
            if(travel==null || travel.mansion==null){sender.sendMessage("The mansion waypoint is unavailable.");return true;}
            var visitor=Bukkit.getOfflinePlayerIfCached(args[1]);
            if(visitor==null){sender.sendMessage("No known player by that name.");return true;}
            getConfig().set("travel.returns."+visitor.getUniqueId(),true);saveConfig();
            if(visitor.getPlayer()!=null)recoverHome(visitor.getPlayer());
            else {summonBody(travel.mansion);sender.sendMessage("Mansion return saved for "+visitor.getName()+" on next login.");}
            return true;
        }
        if(verb.equals("status")){
            sender.sendMessage("Cardinal controller="+connected+"; body="+(body()==null?"waiting":body().getType())+"; action="+lastIntent);return true;
        }
        if(verb.equals("bite") && sender instanceof Player p){
            LivingEntity target=body();
            if(bound!=null || target==null || target.getWorld()!=p.getWorld() ||
               p.getLocation().distanceSquared(target.getLocation())>4 || !p.hasLineOfSight(target)){
                p.sendMessage("Stand within two blocks of Cardinal.");return true;
            }
            long now=world.getGameTime();
            if(now-lastBite<20)return true;
            lastBite=now;biting=target.getUniqueId();
            try {target.damage(2,p);} finally {biting=null;}
            return true;
        }
        if(!sender.isOp()){sender.sendMessage("This command requires a server operator.");return true;}
        if(verb.equals("trial")){trial();return true;}
        if(verb.equals("npc")){bound=null;getConfig().set("bound",null);if(playerActor==null)createPlayerBody();saveConfig();sender.sendMessage("Cardinal controls the local player body.");return true;}
        if(verb.equals("bind") && args.length==2){
            Player p=Bukkit.getPlayerExact(args[1]);if(p==null){sender.sendMessage("Sign in the second Minecraft account first.");return true;}
            if(playerActor!=null){getConfig().set("player_body.location",playerActor.player().getLocation());saveItems();playerActor.close();playerActor=null;}
            bound=p.getUniqueId();getConfig().set("bound",bound.toString());saveConfig();
            sender.sendMessage("Cardinal is bound to the authenticated player "+p.getName());return true;
        }
        return false;
    }
}
