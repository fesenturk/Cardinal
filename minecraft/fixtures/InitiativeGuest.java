package local.cardinal.fixture;

import org.bukkit.Bukkit;
import org.bukkit.command.Command;
import org.bukkit.command.CommandSender;
import org.bukkit.command.ConsoleCommandSender;
import org.bukkit.entity.Player;
import org.bukkit.plugin.java.JavaPlugin;

/** Test-only input device for the server-owned guest on the isolated Paper research fixture. */
public final class InitiativeGuest extends JavaPlugin {
    @Override public boolean onCommand(CommandSender sender, Command command, String label, String[] args) {
        if (!(sender instanceof ConsoleCommandSender) || !Boolean.getBoolean("cardinal.bodyTrial")
                || Integer.getInteger("cardinal.controller.port", 0) != 8184 || Bukkit.getPort() != 25566) return false;
        for (var world : Bukkit.getWorlds()) {
            for (Player player : world.getPlayers()) {
                if (player.getName().equals("MotorGuest")) {
                    if (command.getName().equals("trialguestchat")) {
                        String words=String.join(" ",args);
                        if(words.startsWith("/")){
                            var event=new org.bukkit.event.player.PlayerCommandPreprocessEvent(player,words);
                            Bukkit.getPluginManager().callEvent(event);
                            getLogger().info("Private command event intercepted="+event.isCancelled()+" input="+words);
                            return true;
                        }
                        var text=net.kyori.adventure.text.Component.text(words);
                        var event=new io.papermc.paper.event.player.AsyncChatEvent(false,player,
                            new java.util.HashSet<>(Bukkit.getOnlinePlayers()),io.papermc.paper.chat.ChatRenderer.defaultRenderer(),
                            text,text,net.kyori.adventure.chat.SignedMessage.system(words,text));
                        Bukkit.getPluginManager().callEvent(event);
                        getLogger().info("Private chat event intercepted="+event.isCancelled()+" input="+words);
                        return true;
                    }
                    if (command.getName().equals("trialguestnear") || command.getName().equals("trialguestfar")) {
                        var resident=world.getPlayers().stream().filter(p->p.getName().equals("Cardinal")).findFirst();
                        if(resident.isEmpty())return false;
                        var at=resident.get().getLocation();
                        var towards=player.getLocation().toVector().subtract(at.toVector()).setY(0);
                        if(towards.lengthSquared()<.01)towards.setX(1);
                        boolean near=command.getName().equals("trialguestnear");
                        boolean moved=player.teleport(at.clone().add(towards.normalize().multiply(near?.85:12)));
                        getLogger().info("Placed fixture partner "+(near?"in reach":"beyond whisper range")+": "+moved);
                        return moved;
                    }
                    getLogger().info("Private guest dispatch id=" + player.getUniqueId());
                    return Bukkit.dispatchCommand(player, "cardinal say " + String.join(" ", args));
                }
            }
        }
        return false;
    }
}
