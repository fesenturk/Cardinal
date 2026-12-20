package local.cardinal.multiplayer;

import com.google.gson.*;
import net.minecraft.client.Minecraft;
import net.minecraft.core.component.DataComponents;
import net.minecraft.core.registries.BuiltInRegistries;
import net.minecraft.world.InteractionHand;
import net.minecraft.world.inventory.ContainerInput;
import net.minecraft.world.item.ItemStack;
import static local.cardinal.multiplayer.RemoteGame.*;

final class Hands {
    private long request, started;
    private String verb="", status="idle", detail="";
    private ItemStack before=ItemStack.EMPTY;
    static String label(ItemStack item) {return item.isEmpty()?"":item.getHoverName().getString();}
    private static String id(ItemStack item) {return BuiltInRegistries.ITEM.getKey(item.getItem()).getPath();}

    void use(Minecraft mc,JsonObject command) {
        long next=num(command,"id");
        if (next<=0 || next==request || status.equals("busy")) return;
        request=next; verb=str(command,"verb"); detail=""; status="done";
        var p=mc.player; var inv=p.getInventory();
        if (verb.equals("cancel") || verb.equals("stand") || verb.equals("sneak")) {
            mc.options.keyShift.setDown(verb.equals("sneak")); mc.options.keyUse.setDown(false); return;
        }
        if (!verb.equals("hold") && !verb.equals("consume") && !verb.equals("usehand")) {status="failed";detail="Unavailable on this body";return;}
        String arg=str(command,"arg");
        int slot=command.has("item_slot") ? command.get("item_slot").getAsInt() : inv.getSelectedSlot();
        if (!command.has("item_slot") && !arg.isBlank()) {
            slot=-1;
            for (int i=0;i<36;i++) if (arg.equalsIgnoreCase(label(inv.getItem(i))) || arg.equalsIgnoreCase(id(inv.getItem(i)))) {slot=i;break;}
        }
        if (slot<0 || slot>=36 || inv.getItem(slot).isEmpty()) {status="failed";detail="Item unavailable";return;}
        before=inv.getItem(slot).copy(); detail=label(before);
        if (slot<9) inv.setSelectedSlot(slot);
        else if (p.containerMenu==p.inventoryMenu) mc.gameMode.handleContainerInput(p.inventoryMenu.containerId,slot,inv.getSelectedSlot(),ContainerInput.SWAP,p);
        else {status="failed";detail="Close the open container first";return;}
        if (verb.equals("hold")) return;
        if (verb.equals("consume") && !before.has(DataComponents.CONSUMABLE)) {status="failed"; detail="This item cannot be consumed";return;}
        mc.gameMode.useItem(p,InteractionHand.MAIN_HAND);
        if (verb.equals("consume")) {status="busy"; started=System.currentTimeMillis(); mc.options.keyUse.setDown(true);}
    }
    JsonObject observe(Minecraft mc) {
        var p=mc.player; var inv=p.getInventory();
        if (status.equals("busy")) {
            ItemStack held=p.getMainHandItem();
            if (held.getCount()<before.getCount() || held.getItem()!=before.getItem()) {
                status="done";mc.options.keyUse.setDown(false);
            } else if (System.currentTimeMillis()-started>6500) {status="failed";detail="Consumption unconfirmed";mc.options.keyUse.setDown(false);}
        }
        JsonArray items=new JsonArray();
        for (int i=0;i<36;i++) {
            ItemStack item=inv.getItem(i);
            if (!item.isEmpty()) items.add(obj("name",label(item),"material",id(item),"amount",item.getCount(),"slot",i,
                "consumable",item.has(DataComponents.CONSUMABLE)));
        }
        return obj("items",items,"held",label(p.getMainHandItem()),"hotbar",inv.getSelectedSlot()+1,"sneaking",p.isShiftKeyDown(),
            "request",request,"state",status,"verb",verb,"detail",detail);
    }
}
