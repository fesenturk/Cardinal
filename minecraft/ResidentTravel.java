package local.cardinal;

import java.nio.file.Files;
import java.util.Locale;
import org.bukkit.Location;
import org.bukkit.World;
import org.bukkit.entity.Player;
import org.bukkit.event.EventHandler;
import org.bukkit.event.EventPriority;
import org.bukkit.event.Listener;
import org.bukkit.event.player.PlayerTeleportEvent;

/** Resolve the installed estate and personal homes against the actual collision surfaces. */
final class ResidentTravel implements Listener {
    private final CardinalBridge plugin;
    final Location mansion;

    ResidentTravel(CardinalBridge plugin, World world) {
        this.plugin=plugin;
        var folder=world.getWorldFolder().toPath().toAbsolutePath().normalize();
        var container=plugin.getServer().getWorldContainer().toPath().toAbsolutePath().normalize();
        var relative=java.nio.file.Path.of("datapacks/cardinal_house/data/cardinal_palace/function/foyer.mcfunction");
        var route=folder.resolve(relative);
        while(!Files.isRegularFile(route) && folder.startsWith(container) && !folder.equals(container)){
            folder=folder.getParent();route=folder.resolve(relative);
        }
        Location waypoint=null;
        if(Files.isRegularFile(route))try {
            for(String line:Files.readAllLines(route)) {
                String[] parts=line.strip().split("\\s+");
                if(parts.length>=5 && parts[0].equals("tp") && parts[1].equals("@s")) {
                    waypoint=new Location(world,Double.parseDouble(parts[2]),Double.parseDouble(parts[3]),Double.parseDouble(parts[4]),
                            parts.length>5?Float.parseFloat(parts[5]):0,parts.length>6?Float.parseFloat(parts[6]):0);
                    waypoint.checkFinite();
                    break;
                }
            }
        }catch(Exception e){plugin.getLogger().warning("Could not read the installed mansion waypoint: "+e.getMessage());}
        mansion=waypoint;
        if(waypoint!=null)plugin.getLogger().info("Mansion home loaded from "+route);
        else plugin.getLogger().info("No mansion waypoint found for "+world.getWorldFolder());
    }

    static Location landing(Location at, boolean beside) {
        if(at==null || !at.isWorldLoaded())return null;
        World w=at.getWorld();
        for(int radius=beside?1:0;radius<=3;radius++) {
            for(int dx=-radius;dx<=radius;dx++)for(int dz=-radius;dz<=radius;dz++) {
                if(Math.max(Math.abs(dx),Math.abs(dz))!=radius)continue;
                double x=radius==0?at.getX():at.getBlockX()+dx+.5;
                double z=radius==0?at.getZ():at.getBlockZ()+dz+.5;
                Location candidate=new Location(w,x,at.getY(),z,at.getYaw(),at.getPitch());
                if(!w.getWorldBorder().isInside(candidate))continue;
                candidate.getChunk().load();
                double y=Footpath.floor(w,x,z,at.getY());
                if(!Double.isFinite(y))continue;
                candidate.setY(y+.003);
                var space=new org.bukkit.util.BoundingBox(x-.3,y+.003,z-.3,x+.3,y+1.803,z+.3);
                if(!w.hasCollisionsIn(space))return candidate;
            }
        }
        return null;
    }

    private String path(Player p,String key){return "travel.players."+p.getUniqueId()+"."+key;}

    @EventHandler(priority=EventPriority.MONITOR,ignoreCancelled=true)
    public void moved(PlayerTeleportEvent event) {
        Player p=event.getPlayer();
        if(p.getScoreboardTags().contains("cardinal_player_body"))return;
        Location from=event.getFrom(),to=event.getTo();
        if(to==null || (from.getWorld()==to.getWorld() && from.distanceSquared(to)<4))return;
        plugin.getConfig().set(path(p,"back"),from);
        plugin.saveConfig();
    }

    boolean go(Player p,Location around,boolean beside,String label) {
        Location to=landing(around,beside);
        if(to==null){p.sendMessage("Couldn't find safe footing at "+label+".");return false;}
        if(!p.teleport(to)){p.sendMessage("The teleport to "+label+" was cancelled.");return false;}
        p.setFallDistance(0);
        p.sendMessage("Arrived at "+label+".");
        return true;
    }

    boolean command(Player p,String command) {
        String name=command.toLowerCase(Locale.ROOT);
        if(name.equals("sethome")) {
            Location here=landing(p.getLocation(),false);
            if(here==null){p.sendMessage("Stand on safe ground to set your home.");return true;}
            plugin.getConfig().set(path(p,"home"),here);
            plugin.saveConfig();p.sendMessage("Your home is set. Use /home to return.");return true;
        }
        Location to=null;
        if(name.equals("back") || name.equals("home")) {
            String key=path(p,name);
            if(plugin.getConfig().contains(key))try {to=plugin.getConfig().getLocation(key);}
            catch(IllegalArgumentException e){p.sendMessage("That saved world is unavailable.");return true;}
        }
        if(to==null && name.equals("back")){p.sendMessage("There is no previous teleport to return to yet.");return true;}
        boolean estate=to==null;
        if(estate)to=mansion;
        if(to==null){p.sendMessage("There is no mansion waypoint in this world. Use /sethome to save a home.");return true;}
        go(p,to,false,estate?"the mansion foyer":name.equals("back")?"your previous location":"your home");
        return true;
    }
}
