package local.cardinal;

import com.google.gson.JsonObject;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import net.minecraft.core.BlockPos;
import net.minecraft.core.Direction;
import net.minecraft.core.registries.Registries;
import net.minecraft.network.protocol.game.ServerboundPlayerActionPacket.Action;
import net.minecraft.resources.Identifier;
import net.minecraft.resources.ResourceKey;
import net.minecraft.server.level.ServerPlayer;
import net.minecraft.world.InteractionHand;
import net.minecraft.world.inventory.ContainerInput;
import net.minecraft.world.inventory.RecipeBookMenu;
import net.minecraft.world.phys.BlockHitResult;
import net.minecraft.world.phys.Vec3;
import org.bukkit.FluidCollisionMode;
import org.bukkit.Location;
import org.bukkit.Material;
import org.bukkit.block.Block;
import org.bukkit.block.BlockFace;
import org.bukkit.craftbukkit.entity.CraftEntity;
import org.bukkit.entity.Entity;
import org.bukkit.entity.Item;
import org.bukkit.entity.Player;
import org.bukkit.inventory.ItemStack;
import org.bukkit.util.Vector;

/** Survival input for the resident. Capture the pointing gesture with the spoken turn. */
final class PlayerActions {
    private record Gesture(Block block,Material original,BlockFace face,Vector point,Entity entity,long time){}
    private final Map<String,Gesture> gestures=new LinkedHashMap<>();
    private final Map<String,Gesture> perceived=new LinkedHashMap<>();
    private final PlayerBody body;
    private final ServerPlayer handle;
    private final InteractionHand hand=InteractionHand.MAIN_HAND;
    private long id,start,duration;
    private String verb="",state="idle",detail="",arg="",op="";
    private Location origin,look;
    private Gesture target;
    private int initialCount,initialUse,finalCount,finalUse,quantity;
    private Item dropGoal;
    private Block seatGoal;
    private ItemStack usedStack;
    private JsonObject itemReceipt;
    private final Map<String,JsonObject> pickups = new LinkedHashMap<>();
    private JsonObject lastPickup;
    private final java.util.ArrayDeque<Location> handRoute = new java.util.ArrayDeque<>();
    private Location routeGoal;
    private long nextRoute;
    final WaterAccess water=new WaterAccess();
    private float angle;
    PlayerActions(PlayerBody body,ServerPlayer handle){this.body=body;this.handle=handle;}
    private Player p(){return body.player();}
    private long now(){return p().getWorld().getGameTime();}
    private String key(Material mat){return mat.getKey().getKey();}
    private void end(String s){state=s;}
    private void done(String d){detail=d;end("done");}
    com.google.gson.JsonArray opportunities(){
        var options=new com.google.gson.JsonArray();perceived.clear();
        var eye=AvatarVision.eyes(p());var world=eye.getWorld();var view=eye.getDirection();
        var blockHit=world.rayTraceBlocks(eye,view,handle.blockInteractionRange(),FluidCollisionMode.NEVER,false);
        if(blockHit!=null && blockHit.getHitBlock()!=null && blockHit.getHitBlockFace()!=null){
            Block b=blockHit.getHitBlock();
            if(b.getType().getHardness()>=0 && body.canReach(b,blockHit)){
                String tag=blockHandle(b);
                perceived.put(tag,new Gesture(b,b.getType(),blockHit.getHitBlockFace(),blockHit.getHitPosition(),null,now()));
                var o=new JsonObject();o.addProperty("kind","block");o.addProperty("name",key(b.getType()));o.addProperty("handle",tag);options.add(o);
            }
        }
        var nearby=new java.util.ArrayList<>(p().getNearbyEntities(4.5,4.5,4.5));
        nearby.sort(java.util.Comparator.comparingDouble(e->e.getLocation().distanceSquared(eye)));
        for(Entity e:nearby){
            if(e==p() || !(e instanceof org.bukkit.entity.LivingEntity || e instanceof org.bukkit.entity.Vehicle || e instanceof org.bukkit.entity.Hanging))continue;
            if(e instanceof Player q && (q.getGameMode()==org.bukkit.GameMode.SPECTATOR || !p().canSee(q)))continue;
            var center=e.getBoundingBox().getCenter();var ray=center.clone().subtract(eye.toVector());double range=ray.length();
            if(range<.02 || ray.clone().normalize().dot(view)<.35 || world.rayTraceBlocks(eye,ray,range-.01,FluidCollisionMode.NEVER,true)!=null)continue;
            if(!handle.isWithinAttackRange(handle.getMainHandItem(),((CraftEntity)e).getHandle().getBoundingBox(),0))continue;
            String tag="e:"+e.getUniqueId();perceived.put(tag,new Gesture(null,null,null,center,e,now()));
            var o=new JsonObject();o.addProperty("kind","entity");o.addProperty("name",e.getType().getKey().getKey());o.addProperty("handle",tag);options.add(o);
            if(options.size()>=3)break;
        }
        return options;
    }
    void remember(String token,Location eye,Vector direction,Entity speaker){
        var world=eye.getWorld();Entity resident=p();
        var hit=world.rayTrace(eye,direction,7,FluidCollisionMode.NEVER,false,.08,e->e!=speaker && e!=resident);
        if(hit==null)return;
        Block b=hit.getHitBlock();
        if(gestures.size()>=48)gestures.remove(gestures.keySet().iterator().next());
        gestures.put(token,new Gesture(b,b==null?null:b.getType(),hit.getHitBlockFace(),hit.getHitPosition(),hit.getHitEntity(),now()));
    }
    private org.bukkit.util.RayTraceResult reachable(){
        if(target==null || target.block==null || target.block.getWorld()!=p().getWorld())return null;
        var eye=AvatarVision.eyes(p());Vector ray=target.point.clone().subtract(eye.toVector());
        if(ray.lengthSquared()<.001 || ray.length()>handle.blockInteractionRange()+.1)return null;
        var hit=eye.getWorld().rayTraceBlocks(eye,ray,ray.length()+.10,FluidCollisionMode.NEVER,false);
        return hit!=null && target.block.equals(hit.getHitBlock()) && body.canReach(target.block,hit)?hit:null;
    }
    Block pointedCake(String token){
        var g=gestures.get(token);
        if(g==null || g.block==null || now()-g.time>4)return null;
        return g.original==Material.CAKE && g.block.getType()==Material.CAKE?g.block:null;
    }
    Location pointedAt(String token){
        var g=gestures.get(token);return g==null?null:g.point.toLocation(p().getWorld());
    }
    private String blockHandle(Block b){
        return "b:"+b.getWorld().getUID()+":"+b.getX()+":"+b.getY()+":"+b.getZ()+":"+key(b.getType());
    }
    String pointedHandle(String token){
        var g=gestures.get(token);
        if(g==null || now()-g.time>4)return null;
        if(g.entity!=null)return "e:"+g.entity.getUniqueId();
        return g.block==null?null:blockHandle(g.block);
    }
    private BlockPos pos(){return new BlockPos(target.block.getX(),target.block.getY(),target.block.getZ());}
    private Direction side(){return Direction.valueOf(target.face.name());}
    private int count(Material mat){
        int n=0;for(var i:p().getInventory().getStorageContents())if(i!=null && i.getType()==mat)n+=i.getAmount();return n;
    }
    private boolean matches(Material mat,String s){
        String name=key(mat);s=s.replace(' ','_');
        return name.equals(s) || name.endsWith("_"+s) || (s.endsWith("_block") && name.equals(s.substring(0,s.length()-6)));
    }
    private Material material(String s){
        var m=Material.matchMaterial(s.replace(' ','_').toUpperCase(java.util.Locale.ROOT));
        if(m==null && s.endsWith("s"))m=Material.matchMaterial(s.substring(0,s.length()-1).replace(' ','_').toUpperCase(java.util.Locale.ROOT));
        return m;
    }
    private boolean select(String name,boolean block){
        var inv=p().getInventory();int held=inv.getHeldItemSlot();
        for(int k=-1;k<inv.getSize();k++){
            int slot=k<0?held:k;var item=inv.getItem(slot);
            if(item==null || item.getType().isAir() || (block && !item.getType().isBlock()))continue;
            if(!(name.equals("block") || name.equals("item") || name.equals("this") || name.equals("it") || name.equals("that")) && !ResidentItems.label(item).equalsIgnoreCase(name) && !matches(item.getType(),name))continue;
            selectSlot(slot);
            return true;
        }
        return false;
    }
    private void selectSlot(int slot){
        var inv=p().getInventory();
        if(slot<9){inv.setHeldItemSlot(slot);return;}
        int held=inv.getHeldItemSlot();
        var old=inv.getItem(held);inv.setItem(held,inv.getItem(slot));inv.setItem(slot,old);
    }
    private boolean selectObserved(JsonObject command){
        if(!command.has("item_slot"))return arg.isBlank() || select(arg,false);
        var inventory=p().getInventory();
        int slot=command.get("item_slot").getAsInt();
        if(slot<0 || slot>=inventory.getSize())return false;
        var stack=inventory.getItem(slot);
        if(stack==null || !ResidentItems.label(stack).equals(arg)
            || !command.has("material") || !key(stack.getType()).equals(command.get("material").getAsString()))return false;
        selectSlot(slot);return true;
    }

    private void collectTouching(){
        var player=p();
        if(player.isDead() || !player.getCanPickupItems() || player.getGameMode()==org.bukkit.GameMode.SPECTATOR)return;
        var contact=player.getBoundingBox().expand(1.,.5,1.);
        for(Entity entity:player.getWorld().getNearbyEntities(contact, e->e instanceof Item)){
            var drop=(Item)entity;
            if(drop.getPickupDelay()>0 || !ResidentItems.visible(player,drop))continue;
            var stack=drop.getItemStack().clone();
            int before=ResidentItems.count(player,stack);
            ((net.minecraft.world.entity.item.ItemEntity)((CraftEntity)drop).getHandle()).playerTouch(handle);
            int gained=ResidentItems.count(player,stack)-before;
            if(gained<=0)continue;
            var entry=ResidentItems.describe(stack);
            entry.addProperty("amount",gained);entry.addProperty("tick",now());
            String uuid=drop.getUniqueId().toString();entry.addProperty("id",uuid);
            pickups.put(uuid,entry);lastPickup=entry;
            if(pickups.size()>24)pickups.remove(pickups.keySet().iterator().next());
        }
    }

    private void startPickup(JsonObject command){
        String uuid=command.has("drop_id")?command.get("drop_id").getAsString():"";
        if(uuid.isEmpty() && target!=null && target.entity instanceof Item item)uuid=item.getUniqueId().toString();
        var recorded=pickups.get(uuid);
        if(recorded!=null){itemReceipt=recorded;done(recorded.get("name").getAsString());return;}
        for(var item:ResidentItems.nearby(p())){
            if(!uuid.isEmpty() && !item.getUniqueId().toString().equals(uuid))continue;
            if(!arg.isEmpty() && !ResidentItems.label(item.getItemStack()).equalsIgnoreCase(arg))continue;
            dropGoal=item;break;
        }
        if(dropGoal==null){end("no_target");return;}
        if(!LifeMechanics.riseForTravel(p()))end("blocked");
    }

    private boolean usePointedItem(){
        if(target==null)return false;
        if(target.entity instanceof Item)return false;
        if(target.entity!=null && target.entity.isValid() && target.entity.getWorld()==p().getWorld()){
            var entity=((CraftEntity)target.entity).getHandle();
            if(handle.isWithinEntityInteractionRange(entity,0) && p().hasLineOfSight(target.entity)){
                return handle.interactOn(entity,hand,new Vec3(0,target.entity.getHeight()*.5,0)).consumesAction();
            }
        }else if(target.block!=null && target.block.getType()==target.original){
            var hit=reachable();
            if(hit!=null && hit.getHitBlockFace()!=null){
                var point=hit.getHitPosition();
                var touch=new BlockHitResult(new Vec3(point.getX(),point.getY(),point.getZ()),
                    Direction.valueOf(hit.getHitBlockFace().name()),pos(),false);
                return handle.gameMode.useItemOn(handle,handle.level(),handle.getItemInHand(hand),hand,touch).consumesAction();
            }
        }
        return false;
    }

    Vector handDirection(){
        if(!busy())return null;
        Location goal=dropGoal!=null && dropGoal.isValid()?dropGoal.getLocation()
            :seatGoal!=null?seatGoal.getLocation().add(.5,.5,.5):null;
        if(goal==null)return null;
        Location at=p().getLocation();
        if(now()>=nextRoute || routeGoal==null || routeGoal.distanceSquared(goal)>.35){
            handRoute.clear();handRoute.addAll(Footpath.plan(at,goal,seatGoal==null?.75:1.5));
            routeGoal=goal.clone();nextRoute=now()+18;
        }
        while(!handRoute.isEmpty() && handRoute.peek().distanceSquared(at)<.20)handRoute.removeFirst();
        if(handRoute.isEmpty() && at.distanceSquared(goal)>5.)return null;
        var direction=(handRoute.isEmpty()?goal:handRoute.peek()).toVector().subtract(at.toVector()).setY(0);
        return direction.lengthSquared()>.015?direction.normalize():null;
    }
    private String inventory(){
        Map<String,Integer> amounts=new LinkedHashMap<>();
        for(var item:p().getInventory().getContents())if(item!=null && !item.getType().isAir())amounts.merge(ResidentItems.label(item),item.getAmount(),Integer::sum);
        return String.join(", ",amounts.entrySet().stream().limit(12).map(e->e.getValue()+" "+e.getKey()).toList());
    }
    private void useBlock(){
        var hit=reachable();if(hit==null){end("reach");return;}
        Block block=target.block;var mat=block.getType();
        if(mat!=target.original){end("wrong_target");return;}
        if(!verb.equals("place") && !(arg.isEmpty() || arg.equals("block") || arg.equals("it") || arg.equals("this") || arg.equals("that") || matches(mat,arg))){
            end("wrong_target");return;
        }
        if(block.getBlockData() instanceof org.bukkit.block.data.Openable door && !op.isEmpty() && door.isOpen()==op.equals("open")){
            end(door.isOpen()?"already_open":"already_closed");return;
        }
        if(verb.equals("use") && op.equals("close") && block.getState() instanceof org.bukkit.inventory.InventoryHolder){
            if(handle.containerMenu==handle.inventoryMenu){end("already_closed");return;}
            handle.closeContainer();done(key(mat));return;
        }
        if(verb.equals("mine")){
            if(!handle.level().mayInteract(handle,pos())){end("blocked");return;}
            double speed=handle.level().getBlockState(pos()).getDestroyProgress(handle,handle.level(),pos());
            if(speed<=0 || 1/speed>600){end("blocked");return;}
            duration=(int)Math.ceil(1/speed)+2;detail=key(mat);
            handle.gameMode.handleBlockBreakAction(pos(),Action.START_DESTROY_BLOCK,side(),p().getWorld().getMaxHeight(),0);
            p().swingMainHand();
            if(block.getType()!=mat)done(detail);
            return;
        }
        if(verb.equals("place") && !select(arg,true)){end("no_item");return;}
        BlockFace face=hit.getHitBlockFace();if(face==null || (verb.equals("place") && face!=target.face)){end("reach");return;}
        var hitPoint=hit.getHitPosition();var nms=new BlockHitResult(new Vec3(hitPoint.getX(),hitPoint.getY(),hitPoint.getZ()),Direction.valueOf(face.name()),pos(),false);
        Block neighbor=block.getRelative(face);var before=neighbor.getBlockData().getAsString();var support=block.getBlockData().getAsString();
        String selected=key(p().getInventory().getItemInMainHand().getType());
        boolean sneak=p().isSneaking();
        if(verb.equals("place"))p().setSneaking(true);
        boolean accepted;
        try{accepted=handle.gameMode.useItemOn(handle,handle.level(),handle.getItemInHand(hand),hand,nms).consumesAction();}
        finally{if(verb.equals("place"))p().setSneaking(sneak);}
        if(accepted)p().swingMainHand();
        if(verb.equals("place")){
            if(accepted && (!before.equals(neighbor.getBlockData().getAsString()) || !support.equals(block.getBlockData().getAsString())))done(selected);
            else end("no_change");
        }else if(verb.equals("sleep")){if(p().isSleeping())done("bed");else end("no_change");}
        else if(accepted)done(key(mat));else end("no_change");
    }
    private void useEntity(){
        if(target==null || target.entity==null || !target.entity.isValid()){end("no_target");return;}
        Entity e=target.entity;var n=((CraftEntity)e).getHandle();
        var eye=AvatarVision.eyes(p());
        Vector ray=e.getBoundingBox().getCenter().subtract(eye.toVector());double d=ray.length();
        if(e.getWorld()!=p().getWorld() || d<.01 || !handle.isWithinEntityInteractionRange(n,0) || eye.getWorld().rayTraceBlocks(eye,ray,d-.05,FluidCollisionMode.NEVER,true)!=null){end("reach");return;}
        String name=e.getType().getKey().getKey();
        if(!List.of("it","that","this","mob","animal","villager","me","player").contains(arg) && !name.equals(arg.replace(' ','_')) && !e.getName().equalsIgnoreCase(arg)){end("wrong_target");return;}
        if(arg.equals("villager") && !name.equals("villager") || (arg.equals("player") || arg.equals("me")) && !(e instanceof Player)){end("wrong_target");return;}
        if(verb.equals("attack")){
            if(!handle.isWithinAttackRange(handle.getMainHandItem(),n.getBoundingBox(),0)){end("reach");return;}
            double before=e instanceof org.bukkit.entity.LivingEntity l?l.getHealth()+l.getAbsorptionAmount():0;
            handle.attack(n);p().swingMainHand();
            if(e.isDead() || !e.isValid() || e instanceof org.bukkit.entity.LivingEntity l && l.getHealth()+l.getAbsorptionAmount()<before)done(name);else end("no_change");
        }else{
            boolean wool=e instanceof org.bukkit.entity.Sheep sheep && !sheep.isSheared();
            if(handle.interactOn(n,hand,new Vec3(0,e.getHeight()*.5,0)).consumesAction()){
                p().swingMainHand();done(wool && e instanceof org.bukkit.entity.Sheep sheep && sheep.isSheared()?"sheared_sheep":name);
            }else end("no_change");
        }
    }
    private void transfer(){
        var m=material(arg);if(m==null){end("no_item");return;}
        var view=p().getOpenInventory();
        if(handle.containerMenu==handle.inventoryMenu || view.getTopInventory().getLocation()==null){end("menu");return;}
        int top=view.getTopInventory().getSize(),before=count(m);
        for(int i=verb.equals("take")?0:top;i<(verb.equals("take")?top:view.countSlots());i++){
            var item=view.getItem(i);if(item==null || item.getType()!=m)continue;
            var menu=handle.containerMenu;
            if(quantity>=item.getAmount()){menu.clicked(i,0,ContainerInput.QUICK_MOVE,handle);}
            else{
                if(!menu.getCarried().isEmpty()){end("blocked");return;}
                var source=menu.getSlot(i).getItem();int dst=-1;
                for(int j=verb.equals("take")?top:0;j<(verb.equals("take")?view.countSlots():top);j++){
                    var slot=menu.getSlot(j);var stored=view.getItem(j);
                    if(slot.mayPlace(source) && (stored==null || stored.getType().isAir() || (stored.isSimilar(item) && stored.getAmount()+quantity<=stored.getMaxStackSize()))){dst=j;break;}
                }
                if(dst<0){end("no_room");return;}
                menu.clicked(i,0,ContainerInput.PICKUP,handle);
                for(int k=0;k<quantity && !menu.getCarried().isEmpty();k++)menu.clicked(dst,1,ContainerInput.PICKUP,handle);
                if(!menu.getCarried().isEmpty())menu.clicked(i,0,ContainerInput.PICKUP,handle);
            }
            int moved=Math.abs(count(m)-before);if(moved>0)done(moved+" "+key(m));else end("no_room");return;
        }
        end("no_item");
    }
    private void craft(){
        var m=material(arg);if(m==null){end("ingredients");return;}
        if(!(handle.containerMenu instanceof RecipeBookMenu menu) ||
            !(menu instanceof net.minecraft.world.inventory.InventoryMenu || menu instanceof net.minecraft.world.inventory.CraftingMenu)){end("menu");return;}
        var manager=handle.level().getServer().getRecipeManager();
        for(var recipe:org.bukkit.Bukkit.getRecipesFor(new ItemStack(m))){
            if(!(recipe instanceof org.bukkit.Keyed keyed))continue;
            var entry=manager.byKey(ResourceKey.create(Registries.RECIPE,Identifier.parse(keyed.getKey().toString()))).orElse(null);
            if(entry==null || !(entry.value() instanceof net.minecraft.world.item.crafting.CraftingRecipe))continue;
            menu.handlePlacement(false,false,entry,handle.level(),handle.getInventory());
            var output=p().getOpenInventory().getItem(0);
            if(output==null || output.getType()!=m)continue;
            int before=count(m);menu.clicked(0,0,ContainerInput.QUICK_MOVE,handle);int made=count(m)-before;
            if(made>0)done(made+" "+key(m));else end("no_room");return;
        }
        end("ingredients");
    }
    void request(JsonObject command){
        long token=command.get("id").getAsLong();if(token<=id)return;
        if(state.equals("busy") && verb.equals("mine") && target!=null)handle.gameMode.handleBlockBreakAction(pos(),Action.ABORT_DESTROY_BLOCK,side(),p().getWorld().getMaxHeight(),0);
        if(verb.equals("sprint"))p().setSprinting(false);
        if(busy() && usedStack!=null && handle.isUsingItem())handle.releaseUsingItem();
        dropGoal=null;seatGoal=null;handRoute.clear();routeGoal=null;usedStack=null;itemReceipt=null;
        initialCount=finalCount=initialUse=finalUse=0;
        id=token;start=now();verb=command.get("verb").getAsString();arg=command.has("arg")?command.get("arg").getAsString():"";
        op=command.has("op")?command.get("op").getAsString():"";
        quantity=command.has("count")?Math.clamp(command.get("count").getAsInt(),1,64):64;
        state="busy";detail="";origin=p().getLocation().clone();look=null;angle=AvatarVision.eyes(p()).getYaw();duration=0;
        String tokenKey=command.has("gesture")?command.get("gesture").getAsString():"";
        target=gestures.remove(tokenKey);
        if(verb.equals("place") && command.has("placement")){
            var coords=command.getAsJsonArray("placement");if(coords.size()!=3){end("wrong_target");return;}
            var at=new Location(p().getWorld(),coords.get(0).getAsInt()+.5,coords.get(1).getAsInt()+.5,coords.get(2).getAsInt()+.5);
            var eye=AvatarVision.eyes(p());
            if(at.distanceSquared(eye)>22 || !at.getBlock().getType().isAir()){end("blocked");return;}
            Block support=at.getBlock().getRelative(BlockFace.DOWN);
            for(double x:new double[]{.5,.25,.75})for(double z:new double[]{.5,.25,.75}){
                var surface=support.getWorld().rayTraceBlocks(support.getLocation().add(x,1.001,z),new Vector(0,-1,0),1.05,FluidCollisionMode.NEVER,false);
                if(surface==null || !support.equals(surface.getHitBlock()))continue;
                var aim=surface.getHitPosition().clone().subtract(new Vector(0,.001,0)).subtract(eye.toVector());
                var hit=eye.getWorld().rayTraceBlocks(eye,aim,handle.blockInteractionRange(),FluidCollisionMode.NEVER,false);
                if(hit!=null && support.equals(hit.getHitBlock()) && hit.getHitBlockFace()==BlockFace.UP)
                    target=new Gesture(support,support.getType(),BlockFace.UP,hit.getHitPosition(),null,now());
            }
            if(target==null){end("reach");return;}
        }
        if(command.has("observed_target")){
            tokenKey=command.get("observed_target").getAsString();target=perceived.get(tokenKey);
            if(target==null){end("no_target");return;}
        }
        if(target!=null && now()-target.time>1200)target=null;
        var inv=p().getInventory();
        if(command.has("tool") && !select(command.get("tool").getAsString(),false)){end("no_item");return;}
        switch(verb){
            case "drink" -> {
                int slot=WaterAccess.bottleSlot(p());
                if(slot>=0){
                    int held=inv.getHeldItemSlot();
                    if(slot<9)inv.setHeldItemSlot(slot);
                    else{var old=inv.getItem(held);inv.setItem(held,inv.getItem(slot));inv.setItem(slot,old);}
                    detail="water_bottle";initialCount=count(Material.POTION);finalCount=initialCount;
                    initialUse=p().getStatistic(org.bukkit.Statistic.USE_ITEM,Material.POTION);finalUse=initialUse;
                    if(!handle.gameMode.useItem(handle,handle.level(),handle.getItemInHand(hand),hand).consumesAction())end("no_change");
                }else if(water.reachable(p())!=null){detail="water_source";look=water.remembered(p());}
                else end("no_water");
            }
            case "cancel" -> end("cancelled");
            case "mine","place","use","sleep","attack","interact" -> {
                if(target==null && tokenKey.isEmpty()){
                    var eye=AvatarVision.eyes(p());remember("self",eye,eye.getDirection(),p());target=gestures.remove("self");
                }
                if(target==null){end("no_target");return;}
                look=target.point.toLocation(p().getWorld());body.attend(look);
                if(verb.equals("attack") || verb.equals("interact"))useEntity();
                else if(target.block==null)end("wrong_target");else useBlock();
            }
            case "jump" -> {if(!handle.onGround())end("blocked");else{handle.jumpFromGround();duration=8;}}
            case "sprint","forward","back","left","right","swim" -> {
                if(!LifeMechanics.riseForTravel(p())){end("blocked");return;}
                if(verb.equals("swim") && !body.inWater()){end("no_water");return;}
                if(verb.equals("swim"))p().setSwimming(true);
                if(verb.equals("sprint"))p().setSprinting(true);
                angle+=switch(verb){case "back"->180;case "left"->-90;case "right"->90;default->0;};duration=17;
            }
            case "turnleft","turnright","turnback" -> {angle+=verb.equals("turnback")?180:verb.equals("turnleft")?-80:80;duration=35;}
            case "sit" -> {
                seatGoal=LifeMechanics.findSeat(p(),target==null?null:target.block);
                if(seatGoal==null){
                    if(arg.equals("chair"))end("no_target");
                    else if(LifeMechanics.assume(p(),verb))done("sitting");else end("no_change");
                }else if(LifeMechanics.seatedAt(p(),seatGoal))done("sitting");
                else if(!LifeMechanics.riseForTravel(p()))end("blocked");
            }
            case "lie","crawl","stand" -> {
                if(LifeMechanics.assume(p(),verb))done(LifeMechanics.posture(p()));else end("no_change");
            }
            case "crouch" -> {LifeMechanics.stand(p());p().setSneaking(true);if(p().isSneaking())done("crouching");else end("no_change");}
            case "swing" -> {p().swingMainHand();done("");}
            case "inventory" -> done(inventory());
            case "slot" -> {int slot=Integer.parseInt(arg);if(slot<1 || slot>9){end("no_item");return;}inv.setHeldItemSlot(slot-1);done(Integer.toString(slot));}
            case "hold" -> {if(selectObserved(command)){itemReceipt=ResidentItems.describe(inv.getItemInMainHand());done(itemReceipt.get("name").getAsString());}else end("no_item");}
            case "read" -> {
                if(!selectObserved(command)){end("no_item");return;}
                var stack=inv.getItemInMainHand();if(stack.getType().isAir()){end("no_item");return;}
                int page=command.has("page")?command.get("page").getAsInt():1;
                itemReceipt=ResidentItems.describe(stack);
                if(itemReceipt.has("pages") && itemReceipt.get("pages").getAsInt()>0){
                    String text=ResidentItems.page(stack,page);
                    if(text==null){end("no_page");return;}
                    itemReceipt.addProperty("page",page);itemReceipt.addProperty("text",ResidentItems.limit(text,4096));
                }
                done(itemReceipt.get("name").getAsString());
            }
            case "swap" -> {var a=inv.getItemInMainHand();inv.setItemInMainHand(inv.getItemInOffHand());inv.setItemInOffHand(a);done("");}
            case "drop" -> {if(!select(arg,false)){end("no_item");return;}String name=key(inv.getItemInMainHand().getType());if(handle.drop(false))done(name);else end("no_change");}
            case "pickup" -> startPickup(command);
            case "close" -> {if(handle.containerMenu==handle.inventoryMenu)end("menu");else{handle.closeContainer();done("");}}
            case "take","store" -> transfer();
            case "craft" -> craft();
            case "release" -> {if(handle.isUsingItem()){handle.releaseUsingItem();done("");}else end("no_change");}
            case "usehand","eatheld","equip" -> {
                if(!selectObserved(command)){end("no_item");return;}
                var mat=inv.getItemInMainHand().getType();if(mat.isAir()){end("no_item");return;}
                if(verb.equals("eatheld") && !handle.getMainHandItem().has(net.minecraft.core.component.DataComponents.CONSUMABLE)){end("no_item");return;}
                if(verb.equals("equip") && !handle.getMainHandItem().has(net.minecraft.core.component.DataComponents.EQUIPPABLE)){end("no_item");return;}
                itemReceipt=ResidentItems.describe(inv.getItemInMainHand());detail=key(mat);
                if(verb.equals("usehand") && usePointedItem() && !handle.isUsingItem()){
                    p().swingMainHand();done(detail);return;
                }
                if(!verb.equals("equip") && handle.getMainHandItem().has(net.minecraft.core.component.DataComponents.CONSUMABLE)){
                    usedStack=inv.getItemInMainHand().clone();initialCount=ResidentItems.count(p(),usedStack);finalCount=initialCount;
                    initialUse=p().getStatistic(org.bukkit.Statistic.USE_ITEM,mat);finalUse=initialUse;
                }
                if(!handle.isUsingItem() && !handle.gameMode.useItem(handle,handle.level(),handle.getItemInHand(hand),hand).consumesAction()){end("no_change");return;}
                if(usedStack!=null)duration=Math.max(65,handle.getUseItemRemainingTicks()+25);
                else if(verb.equals("equip") && !(java.util.Arrays.stream(inv.getArmorContents()).anyMatch(i->i!=null && i.getType()==mat)))end("no_change");
                else done(detail);
            }
            case "wake" -> {if(!p().isSleeping()){end("no_change");return;}handle.stopSleepInBed(true,true);done("");}
            case "dismount" -> {if(p().leaveVehicle())done("");else end("no_change");}
            default -> end("no_change");
        }
    }
    boolean busy(){return state.equals("busy");}
    boolean stride(){return busy() && List.of("forward","back","left","right","sprint","swim").contains(verb);}
    float heading(){return angle;}
    boolean swimming(){return stride() && verb.equals("swim");}
    void tick(){
        collectTouching();
        if(!busy())return;
        long age=now()-start;
        if(look!=null)body.attend(look);
        if(verb.equals("pickup") && dropGoal!=null){
            var record=pickups.get(dropGoal.getUniqueId().toString());
            if(record!=null){itemReceipt=record;done(record.get("name").getAsString());}
            else if(!dropGoal.isValid())end("target_gone");
            else if(age>140)end("not_collected");
            else body.attend(dropGoal.getLocation());
        }else if(verb.equals("sit") && seatGoal!=null){
            if(!LifeMechanics.chair(seatGoal)){end("wrong_target");return;}
            var center=seatGoal.getLocation().add(.5,.5,.5);
            if(p().getLocation().distanceSquared(center)<=3.25 && LifeMechanics.canSeeSeat(p(),seatGoal)){
                if(LifeMechanics.sitAt(p(),seatGoal))done("sitting");else end("seat_unavailable");
            }else if(age>140)end("out_of_reach");else body.attend(center);
        }else if(verb.equals("drink")){
            if(detail.equals("water_source")){
                if(age>=12){if(water.sip(p()))done("water_source");else end("out_of_reach");}
            }else{
                finalCount=count(Material.POTION);finalUse=p().getStatistic(org.bukkit.Statistic.USE_ITEM,Material.POTION);
                if(finalUse>initialUse && finalCount==initialCount-1)done("water_bottle");
                else if(age>65)end("no_change");
            }
        }else if(verb.equals("mine")){
            if(target.block.getType()!=target.original){done(detail);return;}
            if(reachable()==null || age>duration+18){handle.gameMode.handleBlockBreakAction(pos(),Action.ABORT_DESTROY_BLOCK,side(),p().getWorld().getMaxHeight(),0);end("blocked");return;}
            if(age%5==0)p().swingMainHand();
            if(age==duration || age==duration+5)handle.gameMode.handleBlockBreakAction(pos(),Action.STOP_DESTROY_BLOCK,side(),p().getWorld().getMaxHeight(),0);
        }else if(verb.equals("jump")){
            if(p().getLocation().getY()>origin.getY()+.12)done("");else if(age>=duration)end("blocked");
        }else if(stride() && age>=duration){
            if(verb.equals("sprint"))p().setSprinting(false);
            if(verb.equals("swim"))p().setSwimming(false);
            if(p().getLocation().distanceSquared(origin)>.35)done("");else end("blocked");
        }else if(verb.startsWith("turn")){
            Location eye=AvatarVision.eyes(p());var aim=eye.clone();aim.setYaw(angle);aim.setPitch(0);body.attend(eye.add(aim.getDirection().multiply(4)));
            if(Math.abs(PlayerBody.difference(angle,AvatarVision.eyes(p()).getYaw()))<12)done("");else if(age>duration)end("blocked");
        }else if(usedStack!=null){
            finalCount=ResidentItems.count(p(),usedStack);finalUse=p().getStatistic(org.bukkit.Statistic.USE_ITEM,usedStack.getType());
            if(finalCount==initialCount-1 && finalUse>initialUse)done(detail);else if(age>duration)end("no_change");
        }
    }
    JsonObject report(){
        var o=new JsonObject();o.addProperty("request",id);o.addProperty("verb",verb);o.addProperty("state",state);o.addProperty("detail",detail);
        o.add("items",ResidentItems.inventory(p()));o.add("ground_items",ResidentItems.ground(p()));
        if(itemReceipt!=null)o.add("item",itemReceipt);
        if(lastPickup!=null)o.add("last_pickup",lastPickup);
        if(seatGoal!=null && LifeMechanics.seatedAt(p(),seatGoal)){
            var position=new com.google.gson.JsonArray();position.add(seatGoal.getX());position.add(seatGoal.getY());position.add(seatGoal.getZ());o.add("seat",position);
        }
        o.addProperty("held",key(p().getInventory().getItemInMainHand().getType()));o.addProperty("hotbar",p().getInventory().getHeldItemSlot()+1);
        var edible=new java.util.LinkedHashSet<String>();
        o.add("water_access",water.sense(p()));
        for(var stack:p().getInventory().getStorageContents()){
            if(stack!=null && stack.hasData(io.papermc.paper.datacomponent.DataComponentTypes.CONSUMABLE))edible.add(key(stack.getType()));
        }
        var consumables=new com.google.gson.JsonArray();for(String name:edible)consumables.add(name);o.add("consumables",consumables);
        if(usedStack!=null || (verb.equals("drink") && detail.equals("water_bottle"))){o.addProperty("count_before",initialCount);o.addProperty("count_after",finalCount);o.addProperty("stat_delta",finalUse-initialUse);}
        o.addProperty("sneaking",p().isSneaking());o.addProperty("menu",p().getOpenInventory().getType().name());return o;
    }
}
