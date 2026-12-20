package local.cardinal.eye;

import com.google.gson.JsonObject;
import com.google.gson.JsonParser;
import java.io.*;
import java.nio.file.*;
import java.util.Set;
import java.util.concurrent.atomic.AtomicBoolean;
import net.minecraft.client.CameraType;
import net.minecraft.client.Minecraft;
import net.minecraft.client.Screenshot;
import net.minecraft.client.main.Main;
import net.minecraft.world.level.GameType;
import org.lwjgl.sdl.SDLVideo;

/** A render-only camera in its own local world. It never connects a player to the live server. */
public final class VanillaEye {
    private static final Path io=Path.of(System.getProperty("cardinal.eye"));
    private static final AtomicBoolean acquiring=new AtomicBoolean(), scheduled=new AtomicBoolean();
    private static boolean hidden;
    private static long lastCapture, lastNotice;
    private static final EyePackets mirror=new EyePackets();

    public static void main(String[] arguments){
        Thread observer=new Thread(()->{
            while(true){
                try{
                    Thread.sleep(130);
                    Minecraft mc=Minecraft.getInstance();
                    if(mc!=null && mc.getWindow()!=null && scheduled.compareAndSet(false,true))
                        mc.execute(()->{try{update(mc);}catch(Exception e){notice(e.toString());}finally{scheduled.set(false);}});
                }catch(Exception ex){notice(ex.toString());}
            }
        },"Cardinal framebuffer");
        observer.setDaemon(true);
        observer.start();
        Main.main(arguments);
    }
    private static void notice(String text){
        if(System.currentTimeMillis()-lastNotice>5000){System.out.println("[Cardinal Eye] "+text);lastNotice=System.currentTimeMillis();}
    }
    private static void update(Minecraft mc) throws Exception{
        if(!hidden){
            mc.options.pauseOnLostFocus=false;
            SDLVideo.SDL_HideWindow(mc.getWindow().handle());
            hidden=true;
        }
        if(Files.exists(io.resolve("stop"))){mc.stop();return;}
        if(mc.level==null || mc.player==null || mc.getSingleplayerServer()==null){
            if(mc.gui.screen() instanceof net.minecraft.client.gui.screens.DisconnectedScreen){
                notice("Camera disconnected. Restarting the isolated renderer.");mc.stop();return;
            }
            notice("Loading separate render world. "+mc.gui.screen());return;
        }
        var posePath=io.resolve("pose.json");
        if(!Files.isRegularFile(posePath) || System.currentTimeMillis()-Files.getLastModifiedTime(posePath).toMillis()>5000)return;
        JsonObject pose=JsonParser.parseString(Files.readString(posePath)).getAsJsonObject();
        var pos=pose.getAsJsonArray("eye");
        double x=pos.get(0).getAsDouble(), eye=pos.get(1).getAsDouble(), z=pos.get(2).getAsDouble();
        float yaw=pose.get("yaw").getAsFloat(), pitch=pose.get("pitch").getAsFloat();
        var level=mc.getSingleplayerServer();
        var uuid=mc.player.getUUID();
        level.execute(()->{
            var actor=level.getPlayerList().getPlayer(uuid);
            if(actor==null)return;
            if(!actor.isSpectator())actor.setGameMode(GameType.SPECTATOR);
            double y=eye-actor.getEyeHeight();
            if(actor.distanceToSqr(x,y,z)>.01)
                actor.teleportTo((net.minecraft.server.level.ServerLevel)actor.level(),x,y,z,Set.of(),yaw,pitch,false);
        });
        mc.options.setCameraType(CameraType.FIRST_PERSON);
        mc.options.fov().set(70);
        if(!mc.gui.hud.isHidden())mc.gui.hud.toggle();
        if(!mc.player.isSpectator() || !mc.level.hasChunk((int)Math.floor(x/16),(int)Math.floor(z/16)))return;
        mc.player.snapTo(x,eye-mc.player.getEyeHeight(),z,yaw,pitch);
        mc.player.setOldPosAndRot();mc.player.setYHeadRot(yaw);
        mirror.apply(mc,io,pose);
        if(!mirror.centerReady(io,x,z))return;
        var cam=mc.gameRenderer.mainCamera();
        double error=cam.position().distanceTo(new net.minecraft.world.phys.Vec3(x,eye,z));
        float yawError=Math.abs(net.minecraft.util.Mth.wrapDegrees(cam.yRot()-yaw));
        if(error>.16 || yawError>2 || Math.abs(cam.xRot()-pitch)>2 || mc.gui.screen()!=null || mc.gui.overlay()!=null)return;
        if(System.currentTimeMillis()-lastCapture<650 || !acquiring.compareAndSet(false,true))return;
        lastCapture=System.currentTimeMillis();
        pose.addProperty("camera_position_error",error);
        pose.addProperty("camera_yaw_error",yawError);
        pose.addProperty("mirrored_chunks",mirror.count());
        pose.addProperty("captured_ms",lastCapture);
        var scene=pose.toString().getBytes(java.nio.charset.StandardCharsets.UTF_8);
        Screenshot.takeScreenshot(mc.gameRenderer.mainRenderTarget(),image->{
            try(image){
                Path temp=io.resolve("current.frame.tmp");
                try(var out=new DataOutputStream(new BufferedOutputStream(Files.newOutputStream(temp)))){
                    out.writeInt(scene.length);out.write(scene);out.writeInt(image.getWidth());out.writeInt(image.getHeight());
                    int[] colors=image.getPixels();
                    byte[] row=new byte[image.getWidth()*3];
                    for(int rowIndex=0;rowIndex<image.getHeight();rowIndex++){
                        for(int column=0;column<image.getWidth();column++){
                            int color=colors[rowIndex*image.getWidth()+column], i=3*column;
                            row[i]=(byte)(color>>>16);row[i+1]=(byte)(color>>>8);row[i+2]=(byte)color;
                        }
                        out.write(row);
                    }
                }
                // A Windows reader can hold the previous frame across an atomic rename.
                // Keep the complete old frame visible until the new one can replace it.
                for(int attempt=0;;attempt++){
                    try{
                        Files.move(temp,io.resolve("current.frame"),StandardCopyOption.REPLACE_EXISTING,StandardCopyOption.ATOMIC_MOVE);
                        break;
                    }catch(AccessDeniedException busy){
                        if(attempt==4)throw busy;
                        Thread.sleep(4L<<attempt);
                    }
                }
            }catch(Exception e){notice(e.toString());}
            finally{acquiring.set(false);}
        });
    }
}
