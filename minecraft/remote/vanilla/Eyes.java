package local.cardinal.multiplayer;

import com.google.gson.JsonObject;
import java.awt.image.BufferedImage;
import java.io.ByteArrayOutputStream;
import java.io.IOException;
import java.util.Base64;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.concurrent.atomic.AtomicReference;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import javax.imageio.ImageIO;
import net.minecraft.client.Minecraft;
import net.minecraft.client.Screenshot;
import static local.cardinal.multiplayer.RemoteGame.obj;

/** Both retinal signals come from the actual first-person framebuffer. */
final class Eyes {
    private final AtomicBoolean capturing=new AtomicBoolean();
    private final AtomicReference<JsonObject> latest=new AtomicReference<>();
    private final ExecutorService encoder=Executors.newSingleThreadExecutor(task->{
        Thread thread=new Thread(task,"Cardinal lossless eye encoder");thread.setDaemon(true);return thread;
    });
    private long last;
    void capture(Minecraft mc, JsonObject frame,long now) {
        JsonObject ready=latest.getAndSet(null);
        if (ready!=null && now-ready.get("exposure").getAsLong()<1600) ready.entrySet().forEach(e->frame.add(e.getKey(),e.getValue()));
        if (now-last<1000 || mc.gui.screen()!=null || mc.gui.overlay()!=null || !capturing.compareAndSet(false,true)) return;
        last=now;
        float yaw=mc.player.getYRot(), pitch=mc.player.getXRot();
        double x=mc.player.getX(), y=mc.player.getEyeY(), z=mc.player.getZ();
        if (!mc.gui.hud.isHidden()) mc.gui.hud.toggle();
        Screenshot.takeScreenshot(mc.gameRenderer.mainRenderTarget(),image->{
            try(image) {
                int w=image.getWidth(),h=image.getHeight();
                if (w<24 || h<16 || w*h>2073600) {capturing.set(false);return;}
                int[] pixels=image.getPixels();
                encoder.execute(()->{
                    try {
                        latest.set(encode(pixels,w,h,yaw,pitch,new double[]{x,y,z},now));
                    } catch (Exception ex) {
                        System.err.println("Camera encoding: "+ex.getMessage());
                    } finally {
                        capturing.set(false);
                    }
                });
            } catch (Exception ex) {capturing.set(false);System.err.println("Framebuffer capture: "+ex.getMessage());}
        });
    }

    private static JsonObject encode(int[] pixels,int width,int height,float yaw,float pitch,double[] eye,long now) throws IOException {
        byte[] retina=new byte[24*16*3];
        for (int row=0;row<16;row++) for (int col=0;col<24;col++) {
            int color=pixels[((2*row+1)*height/32)*width+(2*col+1)*width/48];
            int offset=(row*24+col)*3;
            retina[offset]=(byte)(color>>>16);retina[offset+1]=(byte)(color>>>8);retina[offset+2]=(byte)color;
        }
        var rgb=new BufferedImage(width,height,BufferedImage.TYPE_INT_RGB);
        rgb.setRGB(0,0,width,height,pixels,0,width);
        var out=new ByteArrayOutputStream();
        if (!ImageIO.write(rgb,"png",out)) throw new IOException("No PNG encoder available");
        JsonObject capture=obj("exposure",now,"retina",obj("width",24,"height",16,"yaw",yaw,"pitch",pitch,
            "rgb",Base64.getEncoder().encodeToString(retina)));
        if (out.size()<=7*1024*1024) capture.add("eye_png",obj("data",Base64.getEncoder().encodeToString(out.toByteArray()),
            "yaw",yaw,"pitch",pitch,"eye",eye));
        return capture;
    }
}
