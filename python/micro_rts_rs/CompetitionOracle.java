// SPDX-License-Identifier: GPL-3.0-only
// Test-only oracle. The Rust engine never launches Java during training.
import java.io.*;
import java.nio.charset.StandardCharsets;
import java.security.MessageDigest;
import com.eclipsesource.json.*;
import rts.*;
import rts.units.*;
import ai.core.AI;
import ai.abstraction.WorkerRush;
import ai.abstraction.LightRush;
import ai.abstraction.HeavyRush;
import ai.rai.GameStateWrapper;
import util.Pair;

public final class CompetitionOracle {
    static UnitTypeTable UTT;
    static GameState gs;
    static AI[] bots = new AI[2];
    static AI makeBot(String name) throws Exception {
        if(name.equals("mayari"))name="class:mayariBot.mayari";
        if(name.equals("tma"))name="class:ai.tma.TMA";
        if(name.startsWith("class:"))return Class.forName(name.substring(6)).asSubclass(AI.class).getConstructor(UnitTypeTable.class).newInstance(UTT);
        if(name.isEmpty()||name.equals("random"))return null;
        if(name.equals("worker"))return new WorkerRush(UTT);
        if(name.equals("light"))return new LightRush(UTT);
        if(name.equals("heavy"))return new HeavyRush(UTT);
        throw new IllegalArgumentException("Unknown opponent: "+name);
    }
    static JsonArray flat(int[][][] array) {
        JsonArray result = new JsonArray();
        for (int[][] plane : array) for (int[] row : plane) for (int n : row) result.add(n);
        return result;
    }
    static JsonObject snapshot() throws Exception {
        StringWriter writer = new StringWriter(); gs.toJSON(writer);
        return new JsonObject().add("nextUnitId", Unit.next_ID).add("gameState", Json.parse(writer.toString()));
    }
    static String simulationState() throws Exception {StringWriter writer=new StringWriter();gs.toJSON(writer);return writer.toString();}
    static JsonObject frame(boolean rai,boolean compact) throws Exception {
        JsonArray views = new JsonArray();
        GameStateWrapper wrapper = new GameStateWrapper(gs);
        for (int player=0; player<2; player++) {
            int h=gs.getPhysicalGameState().getHeight(), w=gs.getPhysicalGameState().getWidth();
            int[][][] planes=gs.getVectorObservation(player);
            int[][][] masks;
            if (rai) {
                // Match the sparse-array projection used by the published RAI adapter.
                planes=new int[6][h][w]; byte[] array=wrapper.getArrayObservation(player);
                for (int i=0;i<array.length;i+=14) for(int f=0;f<5;f++) planes[f][Byte.toUnsignedInt(array[i])][Byte.toUnsignedInt(array[i+1])]=Byte.toUnsignedInt(array[i+2+f]);
                for (int y=0;y<h;y++) for(int x=0;x<w;x++) planes[5][y][x]=gs.getPhysicalGameState().getTerrain(x,y);
                masks=wrapper.getMasks(player);
            } else {
                masks=new int[h][w][79];
                for (Unit u:gs.getPhysicalGameState().getUnits()) if(u.getPlayer()==player && gs.getActionAssignment(u)==null) {
                    masks[u.getY()][u.getX()][0]=1;
                    UnitAction.getValidActionArray(u,gs,UTT,masks[u.getY()][u.getX()],7,1);
                }
            }
            if(compact) {
                MessageDigest digest=MessageDigest.getInstance("SHA-256");
                byte[] bytes=new byte[6*h*w*4+h*w*79];int index=0;
                for(int[][] plane:planes)for(int[] row:plane)for(int v:row) {bytes[index++]=(byte)(v>>>24);bytes[index++]=(byte)(v>>>16);bytes[index++]=(byte)(v>>>8);bytes[index++]=(byte)v;}
                for(int[][] row:masks)for(int[] cell:row)for(int v:cell)bytes[index++]=(byte)v;
                StringBuilder hex=new StringBuilder();String digits="0123456789abcdef";
                for(byte b:digest.digest(bytes))hex.append(digits.charAt((b&255)>>>4)).append(digits.charAt(b&15));
                views.add(new JsonObject().add("sha256",hex.toString()));
            } else views.add(new JsonObject().add("planes",flat(planes)).add("mask",flat(masks)));
        }
        return new JsonObject().add("snapshot",snapshot()).add("tick",gs.getTime()).add("terminal",gs.gameover()).add("winner",gs.winner()).add("views",views);
    }
    static PlayerAction vector(JsonArray rows,int player) {
        int[][] orders=new int[rows.size()][8];
        for(int i=0;i<rows.size();i++) for(int f=0;f<8;f++) orders[i][f]=rows.get(i).asArray().get(f).asInt();
        PlayerAction pa=PlayerAction.fromVectorAction(orders,gs,UTT,player,7);
        pa.fillWithNones(gs,player,1); return pa;
    }
    static JsonArray actions(PlayerAction pa) throws Exception {
        JsonArray result=new JsonArray();
        for(Pair<Unit,UnitAction> pair:pa.getActions()) {
            StringWriter writer=new StringWriter(); pair.m_b.toJSON(writer);
            result.add(new JsonObject().add("ID",pair.m_a.getID()).add("time",gs.getTime()).add("action",Json.parse(writer.toString())));
        }
        return result;
    }
    static final class Command {long id;UnitAction action;Command(JsonObject value) {id=value.getLong("ID",-1);action=UnitAction.fromJSON(value.get("action").asObject(),UTT);}}
    static Command[][][] prepareReplay(JsonArray trace) {
        Command[][][] result=new Command[trace.size()][2][];
        for(int step=0;step<trace.size();step++)for(int p=0;p<2;p++) {
            JsonArray seat=trace.get(step).asArray().get(p).asArray();result[step][p]=new Command[seat.size()];
            for(int i=0;i<seat.size();i++)result[step][p][i]=new Command(seat.get(i).asObject());
        }
        return result;
    }
    static PlayerAction exact(Command[] seat) {
        PlayerAction pa=new PlayerAction();
        for(Command a:seat)pa.addUnitAction(gs.getUnit(a.id),new UnitAction(a.action));
        return pa;
    }
    static void replay(GameState initial,long nextID,Command[][][] trace,int repeats) {
        for(int i=0;i<repeats;i++) {
            gs=initial.clone();Unit.next_ID=nextID;
            for(Command[][] seats:trace) {
                PlayerAction p0=exact(seats[0]),p1=exact(seats[1]);
                gs.issueSafe(p0);gs.issueSafe(p1);gs.cycle();
            }
        }
    }
    public static void main(String[] args) throws Exception {
        PrintStream protocol=new PrintStream(new FileOutputStream(FileDescriptor.out),true,"UTF-8");
        System.setOut(System.err);
        UTT = new UnitTypeTable(2, 1);
        BufferedReader input=new BufferedReader(new InputStreamReader(System.in,StandardCharsets.UTF_8));
        for(String line;(line=input.readLine())!=null;) {
            JsonObject request=Json.parse(line).asObject(); String cmd=request.getString("cmd","");
            boolean rai=request.getBoolean("rai",false);
            JsonArray issued=null;
            long decisionReservedUnitIds=0,decisionNextUnitId=0;
            if(cmd.equals("reset")) {
                Unit.next_ID=0;
                gs=new GameState(PhysicalGameState.load(request.getString("map",args[0]),UTT),UTT);
                String bot=request.getString("bot","");
                for(int p=0;p<2;p++) {
                    bots[p]=makeBot(request.get("bots")==null?bot:request.get("bots").asArray().get(p).asString());
                    if(bots[p]!=null) {bots[p].reset(UTT);bots[p].preGameAnalysis(gs,0);}
                }
            } else if(cmd.equals("load")) {
                JsonObject state=request.get("snapshot").asObject();
                gs=GameState.fromJSON(state.get("gameState").toString(),UTT); Unit.next_ID=state.getLong("nextUnitId",0);
            } else if(cmd.equals("step")) {
                JsonArray orders=request.get("orders").asArray(); PlayerAction[] pa=new PlayerAction[2];
                int botSeat=request.getInt("botSeat",-1);
                String beforeDecision=simulationState();long allocatorBeforeDecision=Unit.next_ID;
                for(int p=0;p<2;p++) pa[p]=(p==botSeat||request.getBoolean("aiSeats",false))?bots[p].getAction(p,gs):vector(orders.get(p).asArray(),p);
                if(!beforeDecision.equals(simulationState()))throw new IllegalStateException("Agent mutated the live game state during getAction");
                decisionNextUnitId=Unit.next_ID;decisionReservedUnitIds=decisionNextUnitId-allocatorBeforeDecision;
                if(decisionReservedUnitIds<0)throw new IllegalStateException("Agent moved the unit allocator backwards");
                issued=new JsonArray().add(actions(pa[0])).add(actions(pa[1]));
                gs.issueSafe(pa[0]);gs.issueSafe(pa[1]);gs.cycle();
            } else if(cmd.equals("benchmark")) {
                GameState initial=gs.clone();long nextID=Unit.next_ID;
                Command[][][] trace=prepareReplay(request.get("trace").asArray());int repeats=request.getInt("repeats",100);
                replay(initial,nextID,trace,100);long start=System.nanoTime();replay(initial,nextID,trace,repeats);
                protocol.println(new JsonObject().add("seconds",(System.nanoTime()-start)*1e-9).add("snapshot",snapshot()));continue;
            } else if(cmd.equals("policy")) {
                int player=request.getInt("player",0);
                float[][] logits=(float[][])bots[player].getClass().getMethod("logits",int.class,GameState.class).invoke(bots[player],player,gs);
                int[][] choices=(int[][])bots[player].getClass().getMethod("choices",int.class,GameState.class).invoke(bots[player],player,gs);
                JsonArray jsLogits=new JsonArray(),jsChoices=new JsonArray();
                for(float[] row:logits) {JsonArray arr=new JsonArray();for(float v:row)arr.add(v);jsLogits.add(arr);}
                for(int[] row:choices) {JsonArray arr=new JsonArray();for(int v:row)arr.add(v);jsChoices.add(arr);}
                protocol.println(new JsonObject().add("logits",jsLogits).add("choices",jsChoices));continue;
            } else if(!cmd.equals("observe")) throw new IllegalArgumentException(cmd);
            JsonObject response=frame(rai,request.getBoolean("compact",false));
            if(issued!=null) response.add("issued",issued).add("decisionReservedUnitIds",decisionReservedUnitIds).add("decisionNextUnitId",decisionNextUnitId);
            protocol.println(response.toString());
        }
    }
}
