package local.cardinal;

import com.destroystokyo.paper.ClientOption;
import com.destroystokyo.paper.SkinParts;
import com.google.gson.JsonObject;
import java.awt.image.BufferedImage;
import java.io.ByteArrayInputStream;
import java.net.URI;
import java.net.URL;
import java.net.http.HttpClient;
import java.net.http.HttpRequest;
import java.net.http.HttpResponse;
import java.nio.ByteBuffer;
import java.time.Duration;
import java.util.HashMap;
import java.util.LinkedHashMap;
import java.util.Map;
import java.util.concurrent.CompletableFuture;
import javax.imageio.ImageIO;
import org.bukkit.FluidCollisionMode;
import org.bukkit.Location;
import org.bukkit.entity.LivingEntity;
import org.bukkit.entity.Player;
import org.bukkit.craftbukkit.entity.CraftPlayer;
import org.bukkit.inventory.ItemStack;
import org.bukkit.inventory.meta.ArmorMeta;
import org.bukkit.inventory.meta.LeatherArmorMeta;
import org.bukkit.util.Vector;
import org.bukkit.potion.PotionEffectType;

final class AvatarVision {
    private final HttpClient http=HttpClient.newBuilder().connectTimeout(Duration.ofSeconds(4)).build();
    private record Cached(long created,CompletableFuture<BufferedImage> image){}
    private final Map<String,Cached> skins=new LinkedHashMap<>();

    static Location eyes(LivingEntity observer){
        var eye=observer.getEyeLocation();
        if(observer instanceof CraftPlayer p && observer.getScoreboardTags().contains("cardinal_player_body"))
            eye.setYaw(p.getHandle().getYHeadRot());
        return eye;
    }
    static boolean visible(LivingEntity eye,LivingEntity target){
        if(eye.getUniqueId().equals(target.getUniqueId()) || eye.getWorld()!=target.getWorld() || target.isInvisible())return false;
        if(target instanceof Player p && (p.getGameMode()==org.bukkit.GameMode.SPECTATOR || (eye instanceof Player viewer && !viewer.canSee(p))))return false;
        Location start=eyes(eye);
        for(double height:new double[]{target.getEyeHeight(),target.getHeight()*.55}){
            Vector v=target.getLocation().add(0,height,0).toVector().subtract(start.toVector());
            double d=v.length();if(d<.05)return true;
            if(d>14 || start.getDirection().dot(v.clone().normalize())<.53)continue;
            if(eye.getWorld().rayTraceBlocks(start,v.clone().normalize(),Math.max(.01,d-.08),FluidCollisionMode.NEVER,true)==null)return true;
        }
        return false;
    }

    JsonObject inspect(LivingEntity eye,LivingEntity actor,String name){
        if(!visible(eye,actor))return null;
        JsonObject out=new JsonObject(),gear=new JsonObject(),skin=new JsonObject();
        double distance=eye.getLocation().distance(actor.getLocation());
        out.addProperty("distance",distance);
        if(!eye.hasPotionEffect(PotionEffectType.NIGHT_VISION) && actor.getEyeLocation().getBlock().getLightLevel()<4 && distance>3){
            out.addProperty("detail","silhouette");return out;
        }
        out.addProperty("detail","clear");out.addProperty("name",name);out.addProperty("id",actor.getUniqueId().toString());
        var eq=actor.getEquipment();
        if(eq!=null){
            item(gear,"head",eq.getHelmet());item(gear,"chest",eq.getChestplate());item(gear,"legs",eq.getLeggings());
            item(gear,"feet",eq.getBoots());item(gear,"main hand",eq.getItemInMainHand());item(gear,"off hand",eq.getItemInOffHand());
        }
        Vector towardEye=eye.getLocation().toVector().subtract(actor.getLocation().toVector()).setY(0);
        Vector facing=actor.getLocation().getDirection().setY(0);
        int face=1;
        if(towardEye.lengthSquared()>.001 && facing.lengthSquared()>.001){
            towardEye.normalize();facing.normalize();
            double cos=facing.dot(towardEye);
            face=cos>.55?1:cos<-.55?3:(facing.getX()*towardEye.getZ()-facing.getZ()*towardEye.getX()>0?0:2);
        }
        out.addProperty("surface",new String[]{"right","front","left","back"}[face]);
        if(actor instanceof Player p){
            var profile=p.getPlayerProfile().getTextures();
            BufferedImage image=texture(profile.getSkin());
            if(image!=null){
                SkinParts parts=p.getClientOption(ClientOption.SKIN_PARTS);
                boolean modern=image.getHeight()==64;
                if(!gear.has("head") && parts.hasHatsEnabled())region(skin,"head layer",image,face,0,0,32,0,8,8,8,true,true);
                if(!gear.has("chest"))region(skin,"top",image,face,16,16,16,32,8,4,12,modern&&parts.hasJacketEnabled(),false);
                if(!gear.has("legs"))region(skin,"trousers",image,face,0,16,0,32,4,4,12,modern&&parts.hasRightPantsEnabled(),false);
            }
            out.addProperty("skin_pending",image==null);
        }
        out.add("gear",gear);out.add("skin",skin);return out;
    }

    private BufferedImage texture(URL url){
        if(url==null || !"textures.minecraft.net".equalsIgnoreCase(url.getHost()) ||
                !url.getPath().matches("/texture/[0-9a-fA-F]{32,64}"))return null;
        String path=url.getPath();long now=System.currentTimeMillis();
        Cached c=skins.get(path);
        if(c!=null && (!c.image.isDone() || c.image.getNow(null)!=null || now-c.created<60000))return c.image.getNow(null);
        if(skins.size()>=32 && !skins.containsKey(path))skins.remove(skins.keySet().iterator().next());
        var request=HttpRequest.newBuilder(URI.create("https://textures.minecraft.net"+path)).timeout(Duration.ofSeconds(6)).build();
        var job=http.sendAsync(request,HttpResponse.BodyHandlers.ofInputStream()).thenApplyAsync(response->{
            try(var stream=response.body()){
                if(response.statusCode()!=200)return null;
                byte[] bytes=stream.readNBytes(131073);
                if(bytes.length<24 || bytes.length>131072 || ByteBuffer.wrap(bytes).getInt(16)!=64)return null;
                int height=ByteBuffer.wrap(bytes).getInt(20);
                if(height!=64 && height!=32)return null;
                return ImageIO.read(new ByteArrayInputStream(bytes));
            }catch(java.io.IOException ex){return null;}
        }).exceptionally(ex->null);
        skins.put(path,new Cached(now,job));return null;
    }

    static void region(JsonObject dest,String label,BufferedImage img,int face,int u,int v,int ou,int ov,
                       int width,int depth,int height,boolean overlay,boolean overlayOnly){
        int x=new int[]{0,depth,depth+width,2*depth+width}[face],w=(face%2==0)?depth:width;
        Map<String,Integer> counts=new HashMap<>();int count=0;
        for(int j=0;j<height;j++)for(int i=0;i<w;i++){
            int rgb=img.getRGB(u+x+i,v+depth+j);
            int over=overlay?img.getRGB(ou+x+i,ov+depth+j):0;
            if((over>>>24)>=128)rgb=over;else if(overlayOnly)continue;
            if((rgb>>>24)<128)continue;
            counts.merge(color(rgb),1,Integer::sum);count++;
        }
        if(count<w*height/6 || counts.isEmpty())return;
        var order=counts.entrySet().stream().sorted(Map.Entry.<String,Integer>comparingByValue().reversed().thenComparing(Map.Entry::getKey)).toList();
        String text=order.getFirst().getKey();
        if(order.size()>1 && order.get(1).getValue()>=count*.25)text+=" and "+order.get(1).getKey();
        dest.addProperty(label,text);
    }

    static String color(int value){
        float[] hsb=java.awt.Color.RGBtoHSB((value>>16)&255,(value>>8)&255,value&255,null);
        float h=hsb[0]*360,s=hsb[1],b=hsb[2];
        if(b<.17)return "black";if(s<.15)return b>.84?"white":b<.34?"charcoal":"gray";
        if(h<15||h>=345)return "red";if(h<47)return b<.63?"brown":"orange";
        if(h<69)return "yellow";if(h<158)return "green";if(h<194)return "teal";
        if(h<257)return "blue";if(h<305)return "purple";return "pink";
    }

    private static void item(JsonObject dest,String slot,ItemStack stack){
        if(stack==null || stack.getType().isAir())return;
        String text=stack.getType().getKey().getKey().replace('_',' ').replace("leather chestplate","leather tunic");
        var meta=stack.getItemMeta();
        if(meta instanceof LeatherArmorMeta dyed)text=color(dyed.getColor().asRGB())+" "+text;
        if(meta instanceof ArmorMeta armor && armor.hasTrim()){
            var trim=armor.getTrim();
            text+=" with "+org.bukkit.Registry.TRIM_MATERIAL.getKeyOrThrow(trim.getMaterial()).getKey()+" "+org.bukkit.Registry.TRIM_PATTERN.getKeyOrThrow(trim.getPattern()).getKey()+" trim";
        }
        dest.addProperty(slot,text.replace('_',' '));
    }
}
