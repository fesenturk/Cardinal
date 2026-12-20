package local.cardinal;

import com.google.gson.JsonObject;
import dev.geco.gsit.api.GSitAPI;
import dev.geco.gsit.model.CrawlType;
import dev.geco.gsit.model.PoseType;
import dev.geco.gsit.model.StopReason;
import org.bukkit.Bukkit;
import org.bukkit.FluidCollisionMode;
import org.bukkit.block.Block;
import org.bukkit.block.BlockFace;
import org.bukkit.block.data.Bisected;
import org.bukkit.block.data.type.Stairs;
import org.bukkit.entity.Player;
import tr.alperendemir.seasons.Seasons;
import tr.alperendemir.seasons.temperature.TemperatureCalculator;

final class LifeMechanics {
    private static class LocalClimate {
        static final TemperatureCalculator calculator=new TemperatureCalculator();
        static long nextSample=-1;
        static double celsius;
    }
    static boolean posesAvailable() {
        return Bukkit.getPluginManager().isPluginEnabled("GSit");
    }

    static String posture(Player player) {
        if (player.isSleeping()) return "sleeping";
        if (posesAvailable()) {
            if (GSitAPI.isEntitySitting(player)) return "sitting";
            if (GSitAPI.isPlayerPosing(player)) return "lying";
            if (GSitAPI.isPlayerCrawling(player)) return "crawling";
        }
        return player.isSneaking() ? "crouching" : "standing";
    }

    static boolean stand(Player player) {
        if (posesAvailable()) {
            var seat = GSitAPI.getSeatByEntity(player);
            if (seat != null) GSitAPI.removeSeat(seat, StopReason.GET_UP);
            var pose = GSitAPI.getPoseByPlayer(player);
            if (pose != null) GSitAPI.removePose(pose, StopReason.GET_UP);
            var crawl = GSitAPI.getCrawlByPlayer(player);
            if (crawl != null) GSitAPI.stopCrawl(crawl, StopReason.GET_UP);
        }
        player.setSneaking(false);
        return posture(player).equals("standing");
    }

    static boolean assume(Player player, String verb) {
        if (verb.equals("stand")) return stand(player);
        String target = switch (verb) {
            case "sit" -> "sitting"; case "lie" -> "lying"; case "crawl" -> "crawling"; default -> "standing";
        };
        if (posture(player).equals(target)) return true;
        if (!posesAvailable() || !stand(player)) return false;
        var support = player.getLocation().subtract(0, .18, 0).getBlock();
        switch (verb) {
            case "sit" -> GSitAPI.createSeat(support, player);
            case "lie" -> GSitAPI.createPose(support, player, PoseType.LAY);
            case "crawl" -> GSitAPI.startCrawl(player, CrawlType.COMMAND);
            default -> { }
        }
        return posture(player).equals(target);
    }

    static boolean chair(Block block) {
        return block != null && block.getBlockData() instanceof Stairs stairs
            && stairs.getHalf() == Bisected.Half.BOTTOM && block.getRelative(BlockFace.UP).isPassable();
    }

    static boolean canSeeSeat(Player player, Block block) {
        var eye = AvatarVision.eyes(player);
        if (eye.getWorld() != block.getWorld()) return false;
        var direction = block.getLocation().add(.5, .65, .5).toVector().subtract(eye.toVector());
        if (direction.lengthSquared() < .01) return true;
        var hit = eye.getWorld().rayTraceBlocks(eye, direction, direction.length(), FluidCollisionMode.NEVER, true);
        return hit == null || block.equals(hit.getHitBlock());
    }

    static Block findSeat(Player player, Block pointing) {
        if (chair(pointing) && pointing.getWorld() == player.getWorld() && pointing.getLocation().distanceSquared(player.getLocation()) <= 100)
            return pointing;
        var at = player.getLocation();
        Block best = null;
        double distance = 64;
        for (int dx = -7; dx <= 7; dx++) for (int dz = -7; dz <= 7; dz++) for (int dy = -2; dy <= 2; dy++) {
            int x = at.getBlockX() + dx, z = at.getBlockZ() + dz;
            if (!at.getWorld().isChunkLoaded(x >> 4, z >> 4)) continue;
            var candidate = at.getWorld().getBlockAt(x, at.getBlockY() + dy, z);
            double next = at.distanceSquared(candidate.getLocation().add(.5, .5, .5));
            if (next < distance && chair(candidate) && canSeeSeat(player, candidate)
                && (!posesAvailable() || GSitAPI.getSeatsByBlock(candidate).isEmpty() || seatedAt(player, candidate))) {
                best = candidate;
                distance = next;
            }
        }
        return best;
    }

    static boolean seatedAt(Player player, Block block) {
        if (!posesAvailable()) return false;
        var seat = GSitAPI.getSeatByEntity(player);
        return seat != null && block.equals(seat.getBlock()) && player.isInsideVehicle();
    }

    static boolean sitAt(Player player, Block block) {
        if (seatedAt(player, block)) return true;
        if (!posesAvailable() || !chair(block) || !GSitAPI.getSeatsByBlock(block).isEmpty() || !stand(player)) return false;
        var stairs = (Stairs)block.getBlockData();
        float yaw = (float)Math.toDegrees(Math.atan2(stairs.getFacing().getModX(), -stairs.getFacing().getModZ()));
        GSitAPI.createSeat(block, player, true, yaw, true);
        return seatedAt(player, block);
    }

    static boolean riseForTravel(Player player) {
        String current=posture(player);
        return !(current.equals("sitting") || current.equals("lying")) || stand(player);
    }

    static JsonObject senses(Player player) {
        var reading = new JsonObject();
        reading.addProperty("posture", posture(player));
        reading.addProperty("postures_available", posesAvailable());
        if (Bukkit.getPluginManager().isPluginEnabled("Seasons")) {
            var seasons=Seasons.getInstance();
            reading.addProperty("season", seasons.getSeasonManager().getCurrentSeason().name().toLowerCase(java.util.Locale.ROOT));
            double degrees=seasons.getTemperatureAPI().getPlayerTemperature(player);
            if (!Double.isFinite(degrees)) {
                long tick=player.getWorld().getGameTime();
                if (tick>=LocalClimate.nextSample || tick+40<LocalClimate.nextSample) {
                    LocalClimate.celsius=LocalClimate.calculator.calculateTemperature(player);
                    LocalClimate.nextSample=tick+40;
                }
                degrees=LocalClimate.celsius;
                reading.addProperty("temperature_source","Seasons environmental calculation");
            }
            if (Double.isFinite(degrees)) reading.addProperty("temperature_c", degrees);
        }
        return reading;
    }
}
