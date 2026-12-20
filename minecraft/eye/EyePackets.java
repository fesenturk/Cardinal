package local.cardinal.eye;

import com.google.gson.JsonObject;
import io.netty.buffer.Unpooled;
import net.minecraft.client.Minecraft;
import net.minecraft.network.RegistryFriendlyByteBuf;
import net.minecraft.network.protocol.game.ClientboundLevelChunkWithLightPacket;
import net.minecraft.network.protocol.game.*;
import net.minecraft.world.entity.Entity;
import java.nio.file.*;
import java.util.*;

/** Live Paper chunk and light packets replace the local world snapshot around the camera. */
final class EyePackets {
    private final Map<Path,Long> seen=new HashMap<>();
    private final Set<Integer> actors=new HashSet<>();
    private String session="";
    private int visibleChunks;
    int count(){return visibleChunks;}
    boolean centerReady(Path io,double x,double z){return seen.containsKey(io.resolve("chunk_"+(int)Math.floor(x/16)+"_"+(int)Math.floor(z/16)+".bin"));}
    void apply(Minecraft mc,Path io,JsonObject pose) throws Exception{
        String which=pose.get("session").getAsString()+"/"+(pose.has("dimension")?pose.get("dimension").getAsString():"minecraft:overworld");
        if(!session.equals(which)){
            for(int id:actors)mc.level.removeEntity(id,Entity.RemovalReason.DISCARDED);
            seen.clear();actors.clear();session=which;
        }
        if(!pose.has("chunks"))return;
        if(pose.has("time")){
            var clock=mc.level.registryAccess().lookupOrThrow(net.minecraft.core.registries.Registries.WORLD_CLOCK)
                .getOrThrow(net.minecraft.world.clock.WorldClocks.OVERWORLD);
            mc.level.clockManager().handleUpdates(mc.level.getGameTime(),Map.of(clock,new net.minecraft.world.clock.ClockNetworkState(pose.get("time").getAsLong(),0f,1f)));
        }
        mc.level.setRainLevel(pose.get("rain").getAsBoolean()?1f:0f);
        mc.level.setThunderLevel(pose.get("thunder").getAsBoolean()?1f:0f);
        updateActors(mc,pose);
        int budget=3;Set<Path> current=new HashSet<>();
        for(var entry:pose.getAsJsonArray("chunks")){
            var chunk=entry.getAsJsonArray();
            int x=chunk.get(0).getAsInt(),z=chunk.get(1).getAsInt();
            long stamp=chunk.get(2).getAsLong();
            Path file=io.resolve("chunk_"+x+"_"+z+".bin");
            current.add(file);
            if(budget==0 || seen.getOrDefault(file,-1L)==stamp || !Files.isRegularFile(file))continue;
            var buf=new RegistryFriendlyByteBuf(Unpooled.wrappedBuffer(Files.readAllBytes(file)),mc.level.registryAccess());
            try{
                var packet=ClientboundLevelChunkWithLightPacket.STREAM_CODEC.decode(buf);
                if(packet.x()!=x || packet.z()!=z)continue;
                mc.getConnection().handleLevelChunkWithLight(packet);
                seen.put(file,stamp);
            }finally{buf.release();}
            budget--;
        }
        seen.keySet().retainAll(current);visibleChunks=seen.size();
    }
    void updateActors(Minecraft mc,JsonObject pose){
        if(!pose.has("actors"))return;
        Set<Integer> current=new HashSet<>();
        for(var entry:pose.getAsJsonArray("actors")){
            var row=entry.getAsJsonObject();
            // The integrated server allocates positive IDs independently of Paper.
            // Keep every mirrored packet in a separate client-only ID range.
            int paperId=row.get("id").getAsInt();
            if(paperId<0)continue;
            int id=~paperId;
            current.add(id);
            Entity entity=mc.level.getEntity(id);
            if(entity==null || !entity.getUUID().toString().equals(row.get("uuid").getAsString())){
                if(entity!=null)mc.level.removeEntity(id,Entity.RemovalReason.DISCARDED);
                if(row.has("player"))packet(mc,row,"player",ClientboundPlayerInfoUpdatePacket.STREAM_CODEC).handle(mc.getConnection());
                var spawn=packet(mc,row,"spawn",ClientboundAddEntityPacket.STREAM_CODEC);
                if(spawn.getId()!=paperId)continue;
                new ClientboundAddEntityPacket(id,spawn.getUUID(),spawn.getX(),spawn.getY(),spawn.getZ(),
                    spawn.getXRot(),spawn.getYRot(),spawn.getType(),spawn.getData(),spawn.getMovement(),
                    spawn.getYHeadRot()).handle(mc.getConnection());
                entity=mc.level.getEntity(id);
            }
            if(entity==null)continue;
            if(row.has("data")){
                var data=packet(mc,row,"data",ClientboundSetEntityDataPacket.STREAM_CODEC);
                if(data.id()==paperId)new ClientboundSetEntityDataPacket(id,data.packedItems()).handle(mc.getConnection());
            }
            if(entity instanceof net.minecraft.world.entity.LivingEntity creature){
                for(var slot:net.minecraft.world.entity.EquipmentSlot.values())
                    if(!creature.getItemBySlot(slot).isEmpty())creature.setItemSlot(slot,net.minecraft.world.item.ItemStack.EMPTY);
            }
            if(row.has("gear")){
                var gear=packet(mc,row,"gear",ClientboundSetEquipmentPacket.STREAM_CODEC);
                if(gear.getEntity()==paperId)new ClientboundSetEquipmentPacket(id,gear.getSlots()).handle(mc.getConnection());
            }
            var p=row.getAsJsonArray("pose");
            entity.snapTo(p.get(0).getAsDouble(),p.get(1).getAsDouble(),p.get(2).getAsDouble(),p.get(3).getAsFloat(),p.get(4).getAsFloat());
            entity.setYHeadRot(row.get("head").getAsFloat());entity.setOldPosAndRot();
        }
        for(int id:actors)if(!current.contains(id))mc.level.removeEntity(id,Entity.RemovalReason.DISCARDED);
        actors.clear();actors.addAll(current);
        // Suppress locally simulated wildlife. Game entities in the optic field come from Paper.
        List<Integer> extra=new ArrayList<>();
        for(var e:mc.level.entitiesForRendering())if(e!=mc.player&&!actors.contains(e.getId()))extra.add(e.getId());
        for(int id:extra)mc.level.removeEntity(id,Entity.RemovalReason.DISCARDED);
    }
    private static <P extends net.minecraft.network.protocol.Packet<ClientGamePacketListener>> P packet(
            Minecraft mc,JsonObject row,String name,net.minecraft.network.codec.StreamCodec<? super RegistryFriendlyByteBuf,P> codec){
        var buf=new RegistryFriendlyByteBuf(Unpooled.wrappedBuffer(Base64.getDecoder().decode(row.get(name).getAsString())),mc.level.registryAccess());
        try{return codec.decode(buf);}finally{buf.release();}
    }
}
