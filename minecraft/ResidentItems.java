package local.cardinal;

import com.google.gson.JsonArray;
import com.google.gson.JsonObject;
import io.papermc.paper.datacomponent.DataComponentTypes;
import java.util.Comparator;
import java.util.List;
import net.kyori.adventure.text.Component;
import net.kyori.adventure.text.serializer.plain.PlainTextComponentSerializer;
import org.bukkit.FluidCollisionMode;
import org.bukkit.Material;
import org.bukkit.entity.Item;
import org.bukkit.entity.Player;
import org.bukkit.inventory.ItemStack;
import org.bukkit.inventory.meta.BookMeta;
import org.bukkit.inventory.meta.WritableBookMeta;

/** Observations from real stacks. The public label and the engine material serve different purposes. */
final class ResidentItems {
    static String plain(Component value) {
        return value == null ? "" : PlainTextComponentSerializer.plainText().serialize(value);
    }

    static String limit(String value, int size) {
        return value.length() <= size ? value : value.substring(0, size);
    }

    static String label(ItemStack stack) {
        var custom = stack.getData(DataComponentTypes.CUSTOM_NAME);
        if (custom != null && !plain(custom).isBlank()) return limit(plain(custom), 128);
        var book = stack.getData(DataComponentTypes.WRITTEN_BOOK_CONTENT);
        if (book != null && !book.title().raw().isBlank()) return limit(book.title().raw(), 128);
        if (stack.isDataOverridden(DataComponentTypes.ITEM_NAME)) {
            var name = plain(stack.getData(DataComponentTypes.ITEM_NAME));
            if (!name.isBlank()) return limit(name, 128);
        }
        return stack.getType().getKey().getKey().replace('_', ' ');
    }

    static JsonObject describe(ItemStack stack) {
        var result = new JsonObject();
        result.addProperty("name", label(stack));
        result.addProperty("material", stack.getType().getKey().getKey());
        result.addProperty("amount", stack.getAmount());
        var use = stack.getData(DataComponentTypes.CONSUMABLE);
        result.addProperty("consumable", use != null);
        if (use != null) result.addProperty("use_animation", use.animation().name().toLowerCase(java.util.Locale.ROOT));
        result.addProperty("equippable", stack.hasData(DataComponentTypes.EQUIPPABLE));
        result.addProperty("placeable", stack.getType().isBlock());
        var lore = stack.getData(DataComponentTypes.LORE);
        if (lore != null && !lore.lines().isEmpty()) {
            var lines = new JsonArray();
            lore.lines().stream().limit(6).forEach(line -> lines.add(limit(plain(line), 200)));
            result.add("lore", lines);
        }
        var written = stack.getData(DataComponentTypes.WRITTEN_BOOK_CONTENT);
        var writable = stack.getData(DataComponentTypes.WRITABLE_BOOK_CONTENT);
        if (written != null) {
            result.addProperty("title", limit(written.title().raw(), 128));
            result.addProperty("author", limit(written.author(), 100));
            result.addProperty("pages", written.pages().size());
        } else if (writable != null) result.addProperty("pages", writable.pages().size());
        return result;
    }

    static String page(ItemStack stack, int index) {
        var meta = stack.getItemMeta();
        if (!(meta instanceof WritableBookMeta book) || index < 1 || index > book.getPageCount()) return null;
        return stack.getType() == Material.WRITTEN_BOOK && meta instanceof BookMeta signed
            ? plain(signed.page(index)) : book.getPage(index);
    }

    static JsonArray inventory(Player player) {
        var slots = new JsonArray();
        var contents = player.getInventory().getContents();
        for (int slot = 0; slot < contents.length; slot++) {
            var stack = contents[slot];
            if (stack == null || stack.getType().isAir()) continue;
            var row = describe(stack);
            row.addProperty("slot", slot);
            slots.add(row);
        }
        return slots;
    }

    static int count(Player player, ItemStack stack) {
        int total = 0;
        for (var item : player.getInventory().getContents())
            if (item != null && item.isSimilar(stack)) total += item.getAmount();
        return total;
    }

    static boolean visible(Player player, Item drop) {
        if (!drop.isValid() || drop.getWorld() != player.getWorld()) return false;
        var eye = AvatarVision.eyes(player);
        var ray = drop.getBoundingBox().getCenter().subtract(eye.toVector());
        return ray.lengthSquared() < .01 || eye.getWorld().rayTraceBlocks(eye, ray, Math.max(.01, ray.length() - .1),
            FluidCollisionMode.NEVER, true) == null;
    }

    static List<Item> nearby(Player player) {
        return player.getLocation().getNearbyEntitiesByType(Item.class, 8, 4, 8).stream()
            .filter(drop -> visible(player, drop))
            .sorted(Comparator.comparingDouble(drop -> drop.getLocation().distanceSquared(player.getLocation())))
            .limit(12).toList();
    }

    static JsonArray ground(Player player) {
        var result = new JsonArray();
        for (var drop : nearby(player)) {
            var row = describe(drop.getItemStack());
            row.addProperty("id", drop.getUniqueId().toString());
            row.addProperty("distance", drop.getLocation().distance(player.getLocation()));
            result.add(row);
        }
        return result;
    }
}
