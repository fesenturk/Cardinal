package local.cardinal;

import com.google.gson.JsonArray;
import com.google.gson.JsonObject;
import java.util.ArrayDeque;
import java.util.LinkedHashMap;
import org.bukkit.FluidCollisionMode;
import org.bukkit.Location;
import org.bukkit.block.Block;
import org.bukkit.block.data.Directional;
import org.bukkit.entity.Player;
import org.bukkit.util.Vector;

/** Block evidence from the resident's eye. Asked-about empty sites also require a clear ray. */
final class WitnessedBlocks {
    private JsonArray watch=new JsonArray();
    private final ArrayDeque<JsonObject> demos=new ArrayDeque<>();
    private long sequence;
    private String gesture="",turn="";
    private Location point;
    private long began,oriented=-1,firstWords=-1,delivered=-1;

    static JsonArray position(Block b){
        var a=new JsonArray();a.add(b.getX());a.add(b.getY());a.add(b.getZ());return a;
    }
    static JsonObject sample(Block b){
        var out=new JsonObject();out.add("position",position(b));out.addProperty("kind",b.getType().isAir()?"air":b.getType().getKey().getKey());
        if(b.getBlockData() instanceof Directional d)out.addProperty("facing",d.getFacing().name().toLowerCase(java.util.Locale.ROOT));
        return out;
    }
    static boolean visible(Location eye, Block block){
        if(eye.getWorld()!=block.getWorld())return false;
        var origin=eye.toVector();var bounds=block.getBoundingBox();
        var center=block.getType().isAir()?block.getLocation().add(.5,.5,.5).toVector():bounds.getCenter();
        double radius=block.getType().isAir()?.28:bounds.getHeight()*.28;
        for(double height:new double[]{0,-radius,radius}){
            var ray=center.clone().add(new Vector(0,height,0)).subtract(origin);
            double distance=ray.length();
            if(distance<.01 || distance>12 || eye.getDirection().dot(ray.clone().normalize())<.78)continue;
            var hit=eye.getWorld().rayTraceBlocks(eye,ray,distance+.015,FluidCollisionMode.NEVER,false);
            if(hit!=null && block.equals(hit.getHitBlock()) || block.getType().isAir() && (hit==null || hit.getHitPosition().distance(origin)>=distance))return true;
        }
        return false;
    }
    void watch(JsonArray requested){watch=requested==null?new JsonArray():requested;}
    void collect(Player actor, JsonObject frame){
        var eye=AvatarVision.eyes(actor);var world=eye.getWorld();var direction=eye.getDirection();
        var right=new Vector(-Math.cos(Math.toRadians(eye.getYaw())),0,-Math.sin(Math.toRadians(eye.getYaw())));
        var up=right.clone().crossProduct(direction);
        var seen=new LinkedHashMap<Block,JsonObject>();
        for(var data:watch){
            var a=data.getAsJsonArray();if(a.size()!=3 || seen.size()>=8)continue;
            int x=a.get(0).getAsInt(),y=a.get(1).getAsInt(),z=a.get(2).getAsInt();
            if(Math.abs(x-eye.getX())>13 || Math.abs(z-eye.getZ())>13 || y<world.getMinHeight() || y>=world.getMaxHeight())continue;
            Block b=world.getBlockAt(x,y,z);if(visible(eye,b))seen.put(b,sample(b));
        }
        for(int y=-2;y<=2;y++)for(int x=-4;x<=4;x++){
            var ray=direction.clone().add(right.clone().multiply(.17*x)).add(up.clone().multiply(.21*y));
            var hit=world.rayTraceBlocks(eye,ray,12,FluidCollisionMode.NEVER,false);
            if(hit==null || hit.getHitBlock()==null)continue;
            Block b=hit.getHitBlock();seen.computeIfAbsent(b,WitnessedBlocks::sample);
            if(x==0 && y==0)frame.add("fixation",position(b));
        }
        var rows=new JsonArray();seen.values().forEach(rows::add);frame.add("sight_blocks",rows);
        var events=new JsonArray();demos.forEach(events::add);frame.add("demonstrations",events);
        if(!gesture.isEmpty()){
            var result=new JsonObject();result.addProperty("id",gesture);result.addProperty("orient_ms",oriented);
            result.addProperty("first_words_ms",firstWords);result.addProperty("speech_ms",delivered);
            frame.add("aim_feedback",result);
        }
    }
    void placed(Player actor, Player teacher, Block b, Block support){
        if(actor==teacher || !actor.canSee(teacher) || !visible(AvatarVision.eyes(actor),b))return;
        var event=sample(b);event.addProperty("teacher",teacher.getUniqueId().toString());
        event.addProperty("tick",b.getWorld().getGameTime());event.addProperty("sequence",++sequence);
        event.add("support",position(support));event.addProperty("support_kind",support.getType().getKey().getKey());
        if(demos.size()==32)demos.removeFirst();demos.add(event);
    }
    void point(String id,Location location){
        gesture=id;point=location;began=System.nanoTime();oriented=firstWords=delivered=-1;turn="";
    }
    void associate(String id,String event){if(gesture.equals(id))turn=event;}
    void preview(String event){if(!turn.isEmpty() && turn.equals(event) && firstWords<0)firstWords=(System.nanoTime()-began)/1_000_000;}
    void spoke(String event){
        if(!turn.isEmpty() && turn.equals(event) && delivered<0){delivered=(System.nanoTime()-began)/1_000_000;if(firstWords<0)firstWords=delivered;}
    }
    void tick(PlayerBody actor){
        if(point==null || actor.player().getWorld()!=point.getWorld() || (System.nanoTime()-began)>2_500_000_000L)return;
        var eye=AvatarVision.eyes(actor.player());var direction=point.toVector().subtract(eye.toVector());
        actor.attend(point);
        if(oriented<0 && direction.lengthSquared()>.001 && eye.getDirection().angle(direction)<Math.toRadians(11))oriented=(System.nanoTime()-began)/1_000_000;
    }
}
