package local.cardinal;

import java.util.ArrayDeque;
import java.util.Comparator;
import java.util.HashMap;
import java.util.PriorityQueue;
import org.bukkit.FluidCollisionMode;
import org.bukkit.Location;
import org.bukkit.World;
import org.bukkit.util.Vector;

/** Short routes in loaded terrain. Heights are real collision surfaces at the player's feet. */
final class Footpath {
    static final int LOCAL_RANGE = 23;
    private static final double CLIMB=1.15, DROP=2.15;
    private record Cell(int x,int y16,int z){}
    private record Node(Cell cell,double cost,double score){}
    private static final int[][] DIR={{1,0},{-1,0},{0,1},{0,-1}};
    private static Cell cell(int x,double y,int z){return new Cell(x,(int)Math.round(y*16),z);}
    private static double altitude(Cell c){return c.y16/16.;}
    private static double distance(Cell a,Location b){return Math.hypot(a.x+.5-b.getX(),a.z+.5-b.getZ());}

    static double floor(World w,double x,double z,double fromY){
        if(!w.isChunkLoaded(((int)Math.floor(x))>>4,((int)Math.floor(z))>>4))return Double.NaN;
        var from=new Location(w,x,fromY+CLIMB+.07,z);
        var hit=w.rayTraceBlocks(from,new Vector(0,-1,0),CLIMB+DROP+.14,FluidCollisionMode.NEVER,true);
        if(hit==null)return Double.NaN;
        double y=hit.getHitPosition().getY();
        if(y-fromY>CLIMB+.002 || fromY-y>DROP+.002)return Double.NaN;
        var hazard=hit.getHitBlock();
        if(hazard!=null && switch(hazard.getType()){case LAVA,MAGMA_BLOCK,CACTUS,CAMPFIRE,SOUL_CAMPFIRE,POWDER_SNOW -> true;default -> false;})return Double.NaN;
        var feet=new Location(w,x,y+.025,z);
        if(switch(feet.getBlock().getType()){case LAVA,WATER,POWDER_SNOW,FIRE,SOUL_FIRE -> true;default -> false;})return Double.NaN;
        if(w.rayTraceBlocks(feet,new Vector(0,1,0),1.77,FluidCollisionMode.NEVER,true)!=null)return Double.NaN;
        return y;
    }

    static ArrayDeque<Location> plan(Location start,Location target,double space){
        var route=new ArrayDeque<Location>();var world=start.getWorld();
        if(world!=target.getWorld())return route;
        var first=cell(start.getBlockX(),start.getY(),start.getBlockZ());
        var open=new PriorityQueue<Node>(Comparator.comparingDouble(Node::score));
        var costs=new HashMap<Cell,Double>();var parent=new HashMap<Cell,Cell>();
        open.add(new Node(first,0,distance(first,target)));costs.put(first,0.);
        for(int visits=0;!open.isEmpty() && visits<260;){
            Node node=open.remove();Cell here=node.cell;
            if(node.cost>costs.getOrDefault(here,Double.MAX_VALUE))continue;
            visits++;
            if(distance(here,target)<=Math.max(.72,space-.26) && Math.abs(altitude(here)-target.getY())<=.65){
                for(Cell c=here;!c.equals(first);c=parent.get(c))route.addFirst(new Location(world,c.x+.5,altitude(c),c.z+.5));
                return route;
            }
            for(int[] delta:DIR){
                int x=here.x+delta[0],z=here.z+delta[1];
                if(Math.abs(x-first.x)>LOCAL_RANGE || Math.abs(z-first.z)>LOCAL_RANGE)continue;
                double y=floor(world,x+.5,z+.5,altitude(here));if(!Double.isFinite(y))continue;
                Cell next=cell(x,y,z);double cost=node.cost+1+.42*Math.abs(y-altitude(here));
                if(cost>=costs.getOrDefault(next,Double.MAX_VALUE))continue;
                costs.put(next,cost);parent.put(next,here);
                open.add(new Node(next,cost,cost+Math.max(0,distance(next,target)-space)+.25*Math.abs(y-target.getY())));
            }
        }
        return route;
    }
}
