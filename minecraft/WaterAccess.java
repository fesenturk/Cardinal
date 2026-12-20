package local.cardinal;

import com.google.gson.JsonObject;
import org.bukkit.FluidCollisionMode;
import org.bukkit.Location;
import org.bukkit.Material;
import org.bukkit.block.Block;
import org.bukkit.entity.Player;
import org.bukkit.inventory.ItemStack;
import org.bukkit.inventory.meta.PotionMeta;
import org.bukkit.potion.PotionType;

/** Hydration affordances sensed by this resident in loaded terrain. */
final class WaterAccess {
    private Block source;
    private long seen=-1000, surveyed=-1000;
    static boolean potable(ItemStack stack){
        return stack!=null && stack.getType()==Material.POTION
            && stack.getItemMeta() instanceof PotionMeta meta && meta.getBasePotionType()==PotionType.WATER
            && !meta.hasCustomEffects();
    }
    static int bottleSlot(Player player){
        var items=player.getInventory().getStorageContents();
        for(int i=0;i<items.length;i++)if(potable(items[i]))return i;
        return -1;
    }
    private boolean water(Block b){
        return b!=null && (b.getType()==Material.WATER || b.getType()==Material.WATER_CAULDRON);
    }
    private Location surface(Block b){return b.getLocation().add(.5,.75,.5);}
    Location remembered(Player p){
        if(source==null || source.getWorld()!=p.getWorld() || p.getWorld().getGameTime()-seen>600
                || !source.getWorld().isChunkLoaded(source.getX()>>4,source.getZ()>>4) || !water(source))return null;
        return surface(source);
    }
    Block reachable(Player p){
        Location at=remembered(p);if(at==null)return null;
        var eye=AvatarVision.eyes(p);
        var ray=at.toVector().subtract(eye.toVector());
        if(ray.lengthSquared()>3.6*3.6 || ray.lengthSquared()<.01)return null;
        var hit=p.getWorld().rayTraceBlocks(eye,ray.clone().normalize(),ray.length()+.15,FluidCollisionMode.ALWAYS,false);
        return hit!=null && source.equals(hit.getHitBlock())?source:null;
    }
    JsonObject sense(Player p){
        long now=p.getWorld().getGameTime();
        var eye=AvatarVision.eyes(p);
        if(now-surveyed>=12){
            surveyed=now;
            Block nearest=null;double distance=Double.POSITIVE_INFINITY;
            for(int pitch:new int[]{-15,5,22,38,56,72})for(int yaw=-65;yaw<=65;yaw+=13){
                var look=eye.clone();look.setPitch(Math.clamp(look.getPitch()+pitch,-89,89));look.setYaw(look.getYaw()+yaw);
                var hit=p.getWorld().rayTraceBlocks(eye,look.getDirection(),16,FluidCollisionMode.ALWAYS,false);
                if(hit==null || !water(hit.getHitBlock()))continue;
                double d=eye.distanceSquared(surface(hit.getHitBlock()));
                if(d<distance){nearest=hit.getHitBlock();distance=d;}
            }
            if(nearest!=null){source=nearest;seen=now;}
        }
        var out=new JsonObject();
        out.addProperty("bottle",bottleSlot(p)>=0);
        out.addProperty("remembered",remembered(p)!=null);out.addProperty("reachable",reachable(p)!=null);
        return out;
    }
    boolean sip(Player p){
        var block=reachable(p);if(block==null)return false;
        if(block.getBlockData() instanceof org.bukkit.block.data.Levelled level && block.getType()==Material.WATER_CAULDRON){
            if(level.getLevel()>1){level.setLevel(level.getLevel()-1);block.setBlockData(level);}
            else block.setType(Material.CAULDRON);
        }
        p.swingMainHand();
        p.getWorld().playSound(p.getLocation(),org.bukkit.Sound.ENTITY_GENERIC_DRINK,1f,1f);
        return true;
    }
}
