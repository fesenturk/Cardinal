package local.cardinal;

import java.io.*;
import java.nio.file.*;
import java.util.List;
import java.util.Random;
import org.bukkit.*;
import org.bukkit.plugin.java.JavaPlugin;

/** Runs exclusively in the isolated optics lab. One seed constructs one physical room. */
public final class RoomCamera extends JavaPlugin {
    private static final Material[] WALLS={Material.BRICKS,Material.SMOOTH_SANDSTONE,Material.QUARTZ_BLOCK,
        Material.SPRUCE_PLANKS,Material.RED_TERRACOTTA,Material.MOSSY_STONE_BRICKS,Material.PRISMARINE};
    private static final Material[] FURNITURE={Material.BOOKSHELF,Material.BARREL,Material.HAY_BLOCK,
        Material.FURNACE,Material.MOSS_BLOCK,Material.OAK_PLANKS,Material.RED_WOOL,Material.BLUE_WOOL};
    private static final int COUNT=64, PAIRS=64;
    private int room;
    private final boolean search=Boolean.getBoolean("cardinal.searchLab");
    private final boolean motion=Boolean.getBoolean("cardinal.motionLab");
    private DataOutputStream output;

    @Override public void onEnable(){
        try{
            output=new DataOutputStream(new BufferedOutputStream(Files.newOutputStream(Path.of("views.partial"))));
        }catch(IOException ex){throw new UncheckedIOException(ex);}
        getServer().getScheduler().runTaskTimer(this,()->{
            try{
                if(room==COUNT){
                    output.close();
                    Files.move(Path.of("views.partial"),Path.of(motion?"motion.bin":search?"search.bin":"views.bin"),StandardCopyOption.REPLACE_EXISTING);
                    getServer().getPluginManager().disablePlugin(this);
                    getServer().shutdown();
                    return;
                }
                capture(getServer().getWorlds().getFirst(),room++);
            }catch(Exception ex){getLogger().severe(ex.toString());getServer().shutdown();}
        },30L,3L);
    }

    private void capture(World world,int id)throws IOException{
        if(motion){motionRoom(world,id);return;}
        if(search){searchRoom(world,id);return;}
        Random rng=new Random(834621L+104729L*id);
        int ox=(id%8)*40, oz=(id/8)*40, y0=100, w=10+rng.nextInt(8), d=11+rng.nextInt(8), h=5+rng.nextInt(3);
        Material wall=WALLS[rng.nextInt(WALLS.length)],accent=WALLS[rng.nextInt(WALLS.length)];
        Material floor=WALLS[rng.nextInt(WALLS.length)];
        for(int x=0;x<=w;x++)for(int z=0;z<=d;z++)for(int y=0;y<=h;y++){
            Material block=null;
            if(y==0)block=floor;
            else if(y==h)block=(x%4==1&&z%4==1)?Material.SEA_LANTERN:Material.SMOOTH_QUARTZ;
            else if(x==0||z==0||x==w||z==d)block=(y==3&&((x+2*z+id)%5<2))?Material.SEA_LANTERN:(y==2?accent:wall);
            if(block!=null)world.getBlockAt(ox+x,y0+y,oz+z).setType(block,false);
        }
        for(int i=0;i<18;i++){
            int x=1+rng.nextInt(w-1),z=1+rng.nextInt(d-1);
            if(Math.abs(x-w*.5)<3&&Math.abs(z-d*.5)<3)continue;
            Material item=FURNITURE[rng.nextInt(FURNITURE.length)];
            int height=1+rng.nextInt(3);
            for(int y=1;y<=height;y++)world.getBlockAt(ox+x,y0+y,oz+z).setType(item,false);
        }
        for(int i=0;i<PAIRS;i++){
            float yaw=rng.nextFloat()*360-180, pitch=rng.nextFloat()*32-12;
            float turn=new float[]{-30,-15,15,30}[i%4];
            Location eye=new Location(world,ox+w*.5+rng.nextDouble()*2-1,y0+2.62,oz+d*.5+rng.nextDouble()*2-1,yaw,pitch);
            Location next=eye.clone();next.setYaw(yaw+turn);
            output.writeByte(id);output.writeFloat(turn);
            output.write(ResidentRetina.render(eye,List.of()));
            output.write(ResidentRetina.render(next,List.of()));
        }
    }
    private void motionRoom(World world,int id)throws IOException{
        int family=Integer.getInteger("cardinal.motionFamily",0);
        Random rng=new Random(7002541L+id*43013L+family*109739L);
        int x=(id%8)*32,z=(id/8)*32,y=130;
        for(int dx=-9;dx<=9;dx++)for(int dz=-2;dz<=11;dz++)for(int dy=0;dy<=5;dy++){
            boolean boundary=dy==0||dy==5||Math.abs(dx)==9||dz==-2||dz==11;
            int pattern=family==0?dx/3+dy+id+dz/5:family==1?dx/2+2*dy-id+dz/3:
                    dx/(2+family%3)+dy*(1+family%4)+id*(family+1)+dz/(3+family%3);
            Material tile=boundary?WALLS[Math.floorMod(pattern,WALLS.length)]:Material.AIR;
            if(family!=0 && dy==1 && Math.abs(dx)==7 && (id+dz)%4==0)tile=FURNITURE[Math.floorMod(id+dx,FURNITURE.length)];
            if(dy==5&&dx%4==0&&dz%4==0)tile=Material.SEA_LANTERN;
            world.getBlockAt(x+dx,y+dy,z+dz).setType(tile,false);
        }
        for(int i=0;i<16;i++){
            int center=rng.nextInt(3)-1,depth=4+rng.nextInt(3),height=1+rng.nextInt(2);
            int velocity=i%2==0?-1:1, push=(i/2)%3-1;
            float turn=new float[]{-15,0,15,0}[(i/2+id)%4];
            Location eye=new Location(world,x+.5,y+2.2,z+.5,rng.nextFloat()*8-4,rng.nextFloat()*4-2);
            Location next=eye.clone();next.setYaw(eye.getYaw()+turn);
            Material prop=FURNITURE[rng.nextInt(FURNITURE.length)];
            int[] positions={center-velocity,center,center,center+velocity+push};
            output.writeByte(id);output.writeFloat(turn);output.writeByte(push);
            for(int t=0;t<positions.length;t++){
                var block=world.getBlockAt(x+positions[t],y+height,z+depth);
                block.setType(prop,false);
                output.write(ResidentRetina.render(t<2?eye:next,List.of()));
                block.setType(Material.AIR,false);
            }
        }
    }
    private void searchRoom(World world,int id)throws IOException{
        var rng=new Random(14695981L+id*29761L);
        int x=(id%8)*32,z=(id/8)*32,y=120;
        var eye=new Location(world,x+.5,y+2.5,z+.5,0,0);
        for(int dx=-9;dx<=9;dx++)for(int dz=-2;dz<=11;dz++)for(int dy=0;dy<=5;dy++){
            Material mat=dy==0||dy==5||Math.abs(dx)==9||dz==-2||dz==11 ?
                    WALLS[Math.floorMod(dx/3+id+dz/5,WALLS.length)] : Material.AIR;
            if(dz==10 && dy<=2 && rng.nextDouble()<.38)mat=FURNITURE[rng.nextInt(FURNITURE.length)];
            world.getBlockAt(x+dx,y+dy,z+dz).setType(mat,false);
        }
        var old=world.getBlockAt(x,y+2,z+7);
        int[] angles={-30,-15,15,30};
        List<Integer> order=new java.util.ArrayList<>(List.of(0,1,2,3));
        java.util.Collections.shuffle(order,rng);
        for(int destination:order){
            old.setType(Material.LANTERN,false);
            var fixed=eye.clone();fixed.setPitch(1.6f);
            byte[] cue=ResidentRetina.render(fixed,List.of());old.setType(Material.AIR,false);
            int dx=(int)Math.round(-7*Math.tan(Math.toRadians(angles[destination])));
            var moved=world.getBlockAt(x+dx,y+2,z+7);moved.setType(Material.LANTERN,false);
            output.writeByte(id);output.writeByte(destination);output.write(cue);
            output.write(ResidentRetina.render(fixed,List.of()));
            for(int angle:angles){
                var look=fixed.clone();look.setYaw(angle);output.write(ResidentRetina.render(look,List.of()));
            }
            moved.setType(Material.AIR,false);
        }
    }
}
