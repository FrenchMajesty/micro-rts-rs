import java.io.BufferedInputStream;
import java.io.BufferedOutputStream;
import java.io.DataInputStream;
import java.io.DataOutputStream;
import java.io.FileDescriptor;
import java.io.FileOutputStream;
import java.io.StringWriter;
import java.nio.charset.StandardCharsets;
import ai.core.AI;
import ai.reward.AttackRewardFunction;
import ai.reward.ProduceBuildingRewardFunction;
import ai.reward.ProduceCombatUnitRewardFunction;
import ai.reward.ProduceWorkerRewardFunction;
import ai.reward.ResourceGatherRewardFunction;
import ai.reward.RewardFunctionInterface;
import ai.reward.WinLossRewardFunction;
import rts.PlayerAction;
import rts.units.Unit;
import rts.units.UnitTypeTable;
import tests.JNIGridnetClientSelfPlay;

/** Keeps the upstream JVM outside the Python process. */
public final class GridNetBridge {
    interface SeatWriter {
        void write(DataOutputStream output, JNIGridnetClientSelfPlay client, int player)
                throws Exception;
    }

    private static int[][] readOrders(DataInputStream input) throws Exception {
        int[][] orders = new int[input.readInt()][8];
        for (int[] order : orders) {
            for (int index = 0; index < order.length; index++) {
                order[index] = input.readInt();
            }
        }
        return orders;
    }

    static void writeSeat(DataOutputStream output, int[][][] observation, int[][][] mask)
            throws Exception {
        for (int[][] plane : observation) {
            for (int[] row : plane) {
                for (int value : row) {
                    output.writeInt(value);
                }
            }
        }
        for (int[][] row : mask) {
            for (int[] cell : row) {
                for (int value : cell) {
                    output.writeByte(value);
                }
            }
        }
    }

    private static void writeState(DataOutputStream output, JNIGridnetClientSelfPlay client,
            SeatWriter writer) throws Exception {
        boolean terminal = client.gs.gameover();
        output.writeInt(client.gs.getTime());
        output.writeBoolean(terminal);
        output.writeByte(terminal ? client.gs.winner() : -1);
        for (int player = 0; player < 2; player++) {
            writer.write(output, client, player);
        }
        output.flush();
    }

    private static void writeSnapshot(DataOutputStream output, JNIGridnetClientSelfPlay client)
            throws Exception {
        StringWriter state = new StringWriter();
        state.write("{\"nextUnitId\":" + Unit.next_ID + ",\"gameState\":");
        client.gs.toJSON(state);
        state.write("}");
        byte[] bytes = state.toString().getBytes(StandardCharsets.UTF_8);
        output.writeInt(bytes.length);
        output.write(bytes);
        output.flush();
    }

    static void run(String[] args, SeatWriter writer) throws Exception {
        run(args, writer, -1, null);
    }

    static void run(String[] args, SeatWriter writer, int policySeat, String botClass)
            throws Exception {
        DataInputStream input = new DataInputStream(new BufferedInputStream(System.in));
        DataOutputStream output = new DataOutputStream(
                new BufferedOutputStream(new FileOutputStream(FileDescriptor.out)));
        System.setOut(System.err);
        UnitTypeTable unitTypes = new UnitTypeTable();
        JNIGridnetClientSelfPlay client = new JNIGridnetClientSelfPlay(
                new RewardFunctionInterface[] {
                    new WinLossRewardFunction(), new ResourceGatherRewardFunction(),
                    new ProduceWorkerRewardFunction(), new ProduceBuildingRewardFunction(),
                    new AttackRewardFunction(), new ProduceCombatUnitRewardFunction()
                },
                "", args[0], unitTypes, false);
        try {
            int command;
            AI bot = null;
            while ((command = input.read()) != -1) {
                if (command == 'r') {
                    client.reset();
                    if (botClass != null) {
                        // TMA keeps match-specific state and its reset() is empty.
                        bot = Class.forName(botClass).asSubclass(AI.class)
                                .getConstructor(UnitTypeTable.class).newInstance(unitTypes);
                        bot.reset(unitTypes);
                        bot.preGameAnalysis(client.gs, 0);
                    }
                } else if (command == 's') {
                    int[][][] orders = { readOrders(input), readOrders(input) };
                    if (bot == null) {
                        client.gameStep(orders[0], orders[1]);
                    } else {
                        PlayerAction[] actions = new PlayerAction[2];
                        actions[policySeat] = client.ais[policySeat].getAction(
                                policySeat, client.gs, orders[policySeat]);
                        actions[1 - policySeat] = bot.getAction(1 - policySeat, client.gs);
                        // Both agents choose on the same tick before either action is issued.
                        client.gs.issueSafe(actions[0]);
                        client.gs.issueSafe(actions[1]);
                        if (client.gs.cycle()) {
                            bot.gameOver(client.gs.winner());
                        }
                    }
                } else if (command == 'j') {
                    writeSnapshot(output, client);
                    continue;
                } else {
                    throw new IllegalArgumentException("Unknown GridNet bridge command " + command);
                }
                writeState(output, client, writer);
            }
        } finally {
            client.close();
        }
    }

    static void writeGridNetSeat(DataOutputStream output, JNIGridnetClientSelfPlay client,
            int player) throws Exception {
        writeSeat(output, client.gs.getVectorObservation(player), client.getMasks(player));
    }

    public static void main(String[] args) throws Exception {
        run(args, GridNetBridge::writeGridNetSeat);
    }
}
