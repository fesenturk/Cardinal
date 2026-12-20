package local.cardinal;

import com.google.gson.*;
import io.netty.buffer.Unpooled;
import java.io.*;
import java.nio.file.*;
import java.util.*;
import java.util.concurrent.*;
import net.minecraft.network.RegistryFriendlyByteBuf;
import net.minecraft.network.protocol.game.*;
import org.bukkit.Location;
import org.bukkit.craftbukkit.CraftWorld;
import org.bukkit.craftbukkit.entity.CraftEntity;
import org.bukkit.entity.*;

/** Publishes the resident's own vanilla geometry, light and visible entities to the local renderer. */
final class ResidentCameraFeed implements AutoCloseable {
    private final Path folder;
    private final String session;
    private final ExecutorService disk=Executors.newSingleThreadExecutor();
    private final Map<String,Long> revisions=new HashMap<>();
    private volatile boolean pending;
    private volatile boolean retryFiles;
    private String dimension="";
    private long latest=-1;
    ResidentCameraFeed(Path dir,String id){folder=dir;session=id;}
    private static void store(Path target,byte[] bytes)throws IOException{
        Path temp=target.resolveSibling(target.getFileName()+".tmp");
        Files.write(temp,bytes);
        // Windows readers can briefly hold the old pose or chunk across replacement.
        for(int attempt=0;;attempt++){
            try{
                Files.move(temp,target,StandardCopyOption.REPLACE_EXISTING,StandardCopyOption.ATOMIC_MOVE);
                return;
            }catch(AccessDeniedException busy){
                if(attempt==4)throw busy;
                try{Thread.sleep(4L<<attempt);}
                catch(InterruptedException interrupted){
                    Thread.currentThread().interrupt();
                    throw new IOException("Interrupted while publishing "+target.getFileName(),interrupted);
                }
            }
        }
    }
    public void close(){disk.shutdown();}
    void publish(LivingEntity subject,long tick){
        if(pending || tick-latest<4 && tick>=latest || !Files.isDirectory(folder))return;
        var eye=AvatarVision.eyes(subject);
        var world=eye.getWorld();
        String nextDimension=world.getKey().toString();
        if(retryFiles || !dimension.equals(nextDimension)){revisions.clear();dimension=nextDimension;retryFiles=false;}
        var level=((CraftWorld)world).getHandle();
        int cx=eye.getBlockX()>>4,cz=eye.getBlockZ()>>4;
        var pose=new JsonObject();
        var xyz=new JsonArray();xyz.add(eye.getX());xyz.add(eye.getY());xyz.add(eye.getZ());
        pose.add("eye",xyz);pose.addProperty("session",session);pose.addProperty("tick",tick);
        pose.addProperty("yaw",eye.getYaw());pose.addProperty("pitch",eye.getPitch());
        pose.addProperty("dimension",nextDimension);pose.addProperty("time",world.getTime());pose.addProperty("rain",world.hasStorm());
        pose.addProperty("thunder",world.isThundering());pose.addProperty("source","live Paper eye");
        var chunks=new JsonArray();
        Map<String,byte[]> changed=new HashMap<>();
        // Refresh the closest chunk first, and never load or generate a chunk in the live world.
        for(int ring=0;ring<=3;ring++)for(int dx=-ring;dx<=ring;dx++)for(int dz=-ring;dz<=ring;dz++){
            if(Math.max(Math.abs(dx),Math.abs(dz))!=ring)continue;
            int x=cx+dx,z=cz+dz;String key="chunk_"+x+"_"+z+".bin";
            Long prior=revisions.get(key);long interval=40L+ring*35L;
            if((prior==null || tick-prior>=interval || tick<prior) && changed.size()<2){
                var chunk=level.getChunkSource().getChunkNow(x,z);
                if(chunk!=null){
                    var pkt=new ClientboundLevelChunkWithLightPacket(chunk,level.getLightEngine(),null,null);
                    var buf=new RegistryFriendlyByteBuf(Unpooled.buffer(),level.registryAccess());
                    try{ClientboundLevelChunkWithLightPacket.STREAM_CODEC.encode(buf,pkt);
                        byte[] bytes=new byte[buf.readableBytes()];buf.readBytes(bytes);changed.put(key,bytes);
                    }finally{buf.release();}
                    prior=tick;
                }
            }
            if(prior!=null){var row=new JsonArray();row.add(x);row.add(z);row.add(prior);chunks.add(row);}
        }
        revisions.entrySet().removeIf(e->tick-e.getValue()>600 || tick<e.getValue());
        pose.add("chunks",chunks);
        var actors=new JsonArray();
        for(var entity:world.getNearbyEntities(eye,40,24,40)){
            if(entity==subject || !entity.isValid() || entity instanceof LivingEntity living && living.isInvisible())continue;
            if(entity instanceof Player player && (player.getGameMode()==org.bukkit.GameMode.SPECTATOR ||
                subject instanceof Player viewer && !viewer.canSee(player)))continue;
            var handle=((CraftEntity)entity).getHandle();
            var tracker=handle.moonrise$getTrackedEntity();
            if(tracker==null || actors.size()>=64)continue;
            var row=new JsonObject();row.addProperty("id",entity.getEntityId());
            row.addProperty("uuid",entity.getUniqueId().toString());
            var loc=entity.getLocation();
            var p=new JsonArray();p.add(loc.getX());p.add(loc.getY());p.add(loc.getZ());p.add(loc.getYaw());p.add(loc.getPitch());
            row.add("pose",p);row.addProperty("head",handle.getYHeadRot());
            var buf=new RegistryFriendlyByteBuf(Unpooled.buffer(),level.registryAccess());
            try{
                if(entity instanceof Player player){
                    var serverPlayer=((org.bukkit.craftbukkit.entity.CraftPlayer)player).getHandle();
                    ClientboundPlayerInfoUpdatePacket.STREAM_CODEC.encode(buf,
                        ClientboundPlayerInfoUpdatePacket.createPlayerInitializing(List.of(serverPlayer)));
                    row.addProperty("player",packed(buf));
                }
                var add=handle.getAddEntityPacket(tracker.serverEntity);
                if(!(add instanceof ClientboundAddEntityPacket spawn))continue;
                ClientboundAddEntityPacket.STREAM_CODEC.encode(buf,spawn);row.addProperty("spawn",packed(buf));
                var values=handle.getEntityData().getNonDefaultValues();
                if(values!=null){ClientboundSetEntityDataPacket.STREAM_CODEC.encode(buf,
                    new ClientboundSetEntityDataPacket(handle.getId(),values));row.addProperty("data",packed(buf));}
                if(handle instanceof net.minecraft.world.entity.LivingEntity living){
                    var items=new ArrayList<com.mojang.datafixers.util.Pair<net.minecraft.world.entity.EquipmentSlot,net.minecraft.world.item.ItemStack>>();
                    for(var slot:net.minecraft.world.entity.EquipmentSlot.values()){
                        var item=living.getItemBySlot(slot);
                        if(!item.isEmpty())items.add(com.mojang.datafixers.util.Pair.of(slot,item));
                    }
                    if(!items.isEmpty()){ClientboundSetEquipmentPacket.STREAM_CODEC.encode(buf,new ClientboundSetEquipmentPacket(handle.getId(),items));row.addProperty("gear",packed(buf));}
                }
            }finally{buf.release();}
            actors.add(row);
        }
        pose.add("actors",actors);pending=true;latest=tick;
        // Only this thread mutates revisions. Publish packets before advertising their revision.
        for(String name:changed.keySet())revisions.put(name,tick);
        disk.execute(()->{boolean chunksPublished=false;try{
            for(var e:changed.entrySet())store(folder.resolve(e.getKey()),e.getValue());
            chunksPublished=true;
            store(folder.resolve("pose.json"),pose.toString().getBytes(java.nio.charset.StandardCharsets.UTF_8));
        }catch(IOException ex){retryFiles=!chunksPublished;org.bukkit.Bukkit.getLogger().warning("Cardinal eye feed: "+ex.getMessage());}
        finally{pending=false;}});
    }
    private static String packed(RegistryFriendlyByteBuf buf){
        byte[] bytes=new byte[buf.readableBytes()];buf.readBytes(bytes);buf.clear();
        return Base64.getEncoder().encodeToString(bytes);
    }
}
