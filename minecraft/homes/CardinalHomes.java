package local.cardinal.homes;

import org.bukkit.plugin.java.JavaPlugin;

/** Register the player travel commands alongside the resident's landmark and landing service. */
public final class CardinalHomes extends JavaPlugin {
    @Override public void onEnable() {
        var bridge=(JavaPlugin)getServer().getPluginManager().getPlugin("CardinalBridge");
        for(String name:new String[]{"home","sethome","mansion","back"})getCommand(name).setExecutor(bridge);
    }
}
