package local.cardinal;

import com.google.gson.JsonArray;
import com.google.gson.JsonObject;
import java.util.ArrayList;
import java.util.Comparator;
import java.util.List;
import org.bukkit.FluidCollisionMode;
import org.bukkit.Location;
import org.bukkit.Material;
import org.bukkit.block.Block;
import org.bukkit.block.data.type.Cake;
import org.bukkit.entity.Player;
import org.bukkit.potion.PotionEffectType;
import org.bukkit.util.RayTraceResult;
import org.bukkit.util.Vector;

/** Visually acquire a placed cake, then use it through the player's normal block interaction. */
final class TableFood {
    private final PlayerBody body;
    private final List<Block> nearby=new ArrayList<>();
    private Block focus;
    private Location surveyed,walkingTo;
    private final java.util.ArrayDeque<Location> path=new java.util.ArrayDeque<>();
    private long nextSurvey,started,request,lastTaste=-100000,nextPath,travelTicks;
    private float searchYaw;
    private boolean active;
    private String action="",status="idle";
    private int before=-1,after=-1,foodBefore,foodAfter;
    private int statBefore,statAfter;
    private boolean used;
    private String targetSource="";

    TableFood(PlayerBody body){this.body=body;}
    private Player player(){return body.player();}
    private long now(){return player().getWorld().getGameTime();}
    private RayTraceResult sight(Block block,boolean checkAngle){
        if(block==null || block.getType()!=Material.CAKE)return null;
        Location eye=AvatarVision.eyes(player());if(block.getWorld()!=eye.getWorld())return null;
        var box=block.getBoundingBox();
        for(double[] sample:new double[][]{{.5,.84,.5},{.5,.42,.5},{.15,.9,.15},{.85,.9,.15},{.15,.9,.85},{.85,.9,.85}}){
            Vector point=new Vector(box.getMinX()+sample[0]*box.getWidthX(),box.getMinY()+sample[1]*box.getHeight(),box.getMinZ()+sample[2]*box.getWidthZ());
            Vector ray=point.subtract(eye.toVector());double distance=ray.length();
            if(distance<.01 || distance>7 || (distance>3.5 && block.getLightLevel()<4 && !player().hasPotionEffect(PotionEffectType.NIGHT_VISION)))continue;
            ray.multiply(1/distance);
            if(checkAngle && eye.getDirection().dot(ray)<.29)continue;
            var hit=block.getWorld().rayTraceBlocks(eye,ray,distance+.12,FluidCollisionMode.NEVER,false);
            if(hit!=null && block.equals(hit.getHitBlock()))return hit;
        }
        return null;
    }
    private List<Block> visible(){
        Location at=player().getLocation();var world=at.getWorld();
        if(surveyed==null || surveyed.getWorld()!=world || at.distanceSquared(surveyed)>1 || now()>=nextSurvey){
            nearby.clear();surveyed=at.clone();nextSurvey=now()+10;
            for(int x=at.getBlockX()-7;x<=at.getBlockX()+7;x++)for(int z=at.getBlockZ()-7;z<=at.getBlockZ()+7;z++){
                if(!world.isChunkLoaded(x>>4,z>>4))continue;
                for(int y=Math.max(world.getMinHeight(),at.getBlockY()-3);y<=Math.min(world.getMaxHeight()-1,at.getBlockY()+4);y++){
                    Block b=world.getBlockAt(x,y,z);if(b.getType()==Material.CAKE)nearby.add(b);
                }
            }
        }
        var result=new ArrayList<Block>();
        for(Block b:nearby)if(sight(b,true)!=null)result.add(b);
        result.sort(Comparator.comparingDouble(b->b.getBoundingBox().getCenter().distanceSquared(AvatarVision.eyes(player()).toVector())));
        return result;
    }
    JsonArray objects(){
        var objects=new JsonArray();
        for(Block b:visible()){
            var o=new JsonObject();o.addProperty("kind","cake");o.addProperty("x",b.getX());o.addProperty("y",b.getY());o.addProperty("z",b.getZ());
            o.addProperty("bites",((Cake)b.getBlockData()).getBites());o.addProperty("support",b.getRelative(0,-1,0).getType().getKey().getKey());
            o.addProperty("distance",b.getBoundingBox().getCenter().distance(AvatarVision.eyes(player()).toVector()));
            objects.add(o);if(objects.size()==4)break;
        }
        return objects;
    }
    void request(long id,String task,Block selected,String source,boolean specified){
        if(id<=request || !(task.equals("look") || task.equals("eat") || task.equals("cancel")))return;
        request=id;action=task;started=now();focus=null;walkingTo=null;path.clear();nextPath=0;
        before=after=-1;foodBefore=foodAfter=player().getFoodLevel();searchYaw=AvatarVision.eyes(player()).getYaw();
        used=false;statBefore=statAfter=player().getStatistic(org.bukkit.Statistic.CAKE_SLICES_EATEN);
        active=!task.equals("cancel");status=active?"looking":"cancelled";
        if(active)focus=selected;
        travelTicks=selected!=null && task.equals("eat")?(long)Math.ceil(player().getLocation().distance(selected.getLocation())*9):0;
        targetSource=selected!=null?source:focus==null?"scan":"sight";
        if(active && specified && selected==null){focus=null;finish("out_of_reach");}
    }
    boolean active(){return active;}
    long lastTaste(){return lastTaste;}
    void restoreTaste(long tick){if(tick<=now())lastTaste=tick;}
    private void finish(String result){status=result;active=false;walkingTo=null;path.clear();}
    private Location point(){return focus.getBoundingBox().getCenter().toLocation(player().getWorld());}
    private boolean canInspectSpot(Location spot){
        Location eye=AvatarVision.eyes(player());
        Vector ray=spot.toVector().subtract(eye.toVector());double distance=ray.length();
        if(distance<.01 || distance>7 || (distance>3.5 && focus.getLightLevel()<4 && !player().hasPotionEffect(PotionEffectType.NIGHT_VISION)))return false;
        ray.multiply(1/distance);
        if(eye.getDirection().dot(ray)<.29)return false;
        var hit=focus.getWorld().rayTraceBlocks(eye,ray,distance,FluidCollisionMode.NEVER,false);
        return hit==null || focus.equals(hit.getHitBlock());
    }
    void advance(){
        if(!active)return;
        long age=now()-started;
        if(age>180+travelTicks){finish("out_of_reach");return;}
        if(focus==null){
            var seen=visible();
            if(seen.size()>1){finish("ambiguous");return;}
            if(!seen.isEmpty())focus=seen.getFirst();
        }
        if(focus==null){
            if(age>88){finish("unseen");return;}
            var eye=AvatarVision.eyes(player());eye.setYaw(searchYaw+4.75f*age);
            eye.setPitch(34f+(float)(10*Math.sin(age*Math.PI/36)));body.attend(eye.clone().add(eye.getDirection().multiply(4)));return;
        }
        // A witnessed location can outlast the seven-block visual field. Walk
        // toward that location, then acquire the object again before using it.
        Location remembered=focus.getLocation().add(.5,.25,.5);
        if(action.equals("eat") && AvatarVision.eyes(player()).distanceSquared(remembered)>6.75*6.75){
            body.attend(remembered);approach();return;
        }
        if(focus.getType()!=Material.CAKE){
            body.attend(remembered);
            if(canInspectSpot(remembered))finish("gone");
            else if(age>95+travelTicks)finish("unseen");
            return;
        }
        body.attend(point());
        var hit=sight(focus,true);
        if(hit==null){walkingTo=null;if(age>95+travelTicks)finish("unseen");return;}
        if(action.equals("look")){before=after=((Cake)focus.getBlockData()).getBites();finish("seen");return;}
        if(!body.canReach(focus,hit)){
            approach();return;
        }
        walkingTo=null;
        if(age<6 || AvatarVision.eyes(player()).getDirection().dot(point().toVector().subtract(AvatarVision.eyes(player()).toVector()).normalize())<.86)return;
        foodBefore=player().getFoodLevel();
        if(foodBefore==20 && now()-lastTaste<1200){finish("full");return;}
        before=((Cake)focus.getBlockData()).getBites();
        statBefore=player().getStatistic(org.bukkit.Statistic.CAKE_SLICES_EATEN);
        used=body.useCake(focus,hit,foodBefore==20);
        statAfter=player().getStatistic(org.bukkit.Statistic.CAKE_SLICES_EATEN);
        foodAfter=player().getFoodLevel();
        after=focus.getType()==Material.CAKE?((Cake)focus.getBlockData()).getBites():focus.isEmpty()?7:-1;
        if(used && after==before+1){
            lastTaste=now();finish("ate");
            var eye=AvatarVision.eyes(player());var mouth=eye.clone().add(eye.getDirection().multiply(.28)).subtract(0,.14,0);
            var world=mouth.getWorld();
            world.playSound(mouth,org.bukkit.Sound.ENTITY_GENERIC_EAT,.72f,1.08f);
            world.spawnParticle(org.bukkit.Particle.ITEM,mouth,8,.09,.055,.09,.025,new org.bukkit.inventory.ItemStack(Material.CAKE));
        }else finish("declined");
    }
    private void approach(){
        status="approaching";
        Location at=player().getLocation();
        if(now()>=nextPath){
            nextPath=now()+18;path.clear();
            var choices=new ArrayList<Location>();
            for(int dx=-1;dx<=1;dx++)for(int dz=-1;dz<=1;dz++){
                if(dx==0 && dz==0)continue;
                double x=focus.getX()+dx+.5,z=focus.getZ()+dz+.5;
                double y=Footpath.floor(at.getWorld(),x,z,at.getY());
                if(Double.isFinite(y))choices.add(new Location(at.getWorld(),x,y,z));
            }
            choices.sort(Comparator.comparingDouble(at::distanceSquared));
            for(Location spot:choices){path.addAll(Footpath.plan(at,spot,.48));if(!path.isEmpty())break;}
        }
        while(!path.isEmpty() && path.peekFirst().distanceSquared(at)<.24)path.removeFirst();
        walkingTo=path.peekFirst();
    }
    Location step(){return walkingTo;}
    JsonObject report(){
        var o=new JsonObject();o.addProperty("request",request);o.addProperty("action",action);o.addProperty("state",status);
        o.addProperty("bites_before",before);o.addProperty("bites_after",after);o.addProperty("food_before",foodBefore);o.addProperty("food_after",foodAfter);
        o.addProperty("used",used);o.addProperty("stat_delta",statAfter-statBefore);o.addProperty("target_source",targetSource);
        if(focus!=null){o.addProperty("x",focus.getX());o.addProperty("y",focus.getY());o.addProperty("z",focus.getZ());}
        return o;
    }
}
