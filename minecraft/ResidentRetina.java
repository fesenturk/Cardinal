package local.cardinal;

import com.google.gson.JsonObject;
import java.util.Base64;
import java.util.List;
import org.bukkit.FluidCollisionMode;
import org.bukkit.Location;
import org.bukkit.entity.Entity;
import org.bukkit.entity.LivingEntity;
import org.bukkit.entity.Player;
import org.bukkit.util.Vector;

/** A small optical sensor at the resident's eyes. The nearest block occludes more distant entities. */
final class ResidentRetina {
    static final int WIDTH=24, HEIGHT=16, RANGE=24;
    private long lastTick=Long.MIN_VALUE;

    JsonObject sample(LivingEntity resident,long tick){
        if(lastTick!=Long.MIN_VALUE && tick>=lastTick && tick-lastTick<20)return null;
        lastTick=tick;
        Location eye=AvatarVision.eyes(resident);
        var world=eye.getWorld();
        List<Entity> entities=world.getNearbyEntities(eye,RANGE,RANGE,RANGE).stream()
            .filter(e->e!=resident && e.isValid() && (!(e instanceof Player guest)
                || guest.getGameMode()!=org.bukkit.GameMode.SPECTATOR && (!(resident instanceof Player observer)||observer.canSee(guest))))
            .toList();
        byte[] rgb=render(eye,entities);
        var out=new JsonObject();out.addProperty("width",WIDTH);out.addProperty("height",HEIGHT);out.addProperty("tick",tick);
        out.addProperty("yaw",eye.getYaw());out.addProperty("pitch",eye.getPitch());out.addProperty("horizontal_fov",76);
        out.addProperty("rgb",Base64.getEncoder().encodeToString(rgb));return out;
    }

    static byte[] render(Location eye,List<Entity> entities){
        var world=eye.getWorld();
        Vector forward=eye.getDirection().normalize(), origin=eye.toVector();
        double yaw=Math.toRadians(eye.getYaw()), lens=Math.tan(Math.toRadians(38));
        Vector right=new Vector(-Math.cos(yaw),0,-Math.sin(yaw)),up=right.clone().crossProduct(forward);
        var boxes=entities.stream().map(Entity::getBoundingBox).toList();
        boolean sky=eye.getBlock().getLightFromSky()>4;
        boolean day=world.getTime()<12500 || world.getTime()>23500;
        byte[] rgb=new byte[WIDTH*HEIGHT*3];
        for(int y=0;y<HEIGHT;y++)for(int x=0;x<WIDTH;x++){
            Vector ray=forward.clone().add(right.clone().multiply((2*(x+.5)/WIDTH-1)*lens))
                .add(up.clone().multiply((1-2*(y+.5)/HEIGHT)*lens*HEIGHT/WIDTH)).normalize();
            var hit=world.rayTraceBlocks(eye,ray,RANGE,FluidCollisionMode.ALWAYS,false);
            double nearest=RANGE;
            int color=sky && ray.getY()>-.15?(day?(world.hasStorm()?0x8695A3:0x7DB8E5):0x212C50):0x29313A;
            double shading=1.;
            if(hit!=null && hit.getHitBlock()!=null){
                var block=hit.getHitBlock();nearest=hit.getHitPosition().distance(origin);
                color=block.getBlockData().getMapColor().asRGB();
                var face=hit.getHitBlockFace();
                int light=face==null?block.getLightLevel():block.getRelative(face).getLightLevel();
                double normal=face==null?1.:face.getModY()>0?1.:face.getModX()!=0?.87:.78;
                shading=(.27+.73*light/15.)*normal;
            }
            for(int i=0;i<entities.size();i++){
                var intersection=boxes.get(i).rayTrace(origin,ray,nearest);
                if(intersection!=null){
                    nearest=intersection.getHitPosition().distance(origin);
                    color=entities.get(i) instanceof LivingEntity?0xAA826D:0xA7A6A2;
                    shading=.55+.45*entities.get(i).getLocation().getBlock().getLightLevel()/15.;
                }
            }
            int off=(y*WIDTH+x)*3;
            for(int k=0;k<3;k++)rgb[off+k]=(byte)Math.round(((color>>(16-k*8))&255)*shading);
        }
        return rgb;
    }
}
