import ai.rai.GameStateWrapper;
import java.io.DataOutputStream;
import tests.JNIGridnetClientSelfPlay;

/** Read the competition bot's exact observation and mask from the Java game. */
public final class RaiGridNetBridge {
    private static void writeSeat(DataOutputStream output, JNIGridnetClientSelfPlay client,
            int player) throws Exception {
        GameStateWrapper view = new GameStateWrapper(client.gs);
        int height = client.pgs.getHeight();
        int width = client.pgs.getWidth();

        // The DoubleCone checkpoint uses the six paper features from each sparse
        // observation. Later records, such as reserved positions, replace earlier ones.
        int[][][] planes = new int[6][height][width];
        byte[] units = view.getArrayObservation(player);
        for (int offset = 0; offset < units.length;
                offset += GameStateWrapper.numArrayObservationFeatureMaps) {
            int y = units[offset];
            int x = units[offset + 1];
            for (int feature = 0; feature < 5; feature++) {
                planes[feature][y][x] = units[offset + 2 + feature];
            }
        }
        byte[] terrain = view.getTerrain();
        for (int y = 0; y < height; y++) {
            for (int x = 0; x < width; x++) {
                planes[5][y][x] = 1 - terrain[y * width + x];
            }
        }

        // The same factor masks as the sparse binary view sent by RAISocketAI,
        // with an initial bit marking each idle, player-owned unit.
        GridNetBridge.writeSeat(output, planes, view.getMasks(player));
    }

    public static void main(String[] args) throws Exception {
        int raiSeat = args.length > 1 ? Integer.parseInt(args[1]) : -1;
        String botClass = args.length > 2 ? args[2] : null;
        GridNetBridge.run(args, (output, client, player) -> {
            if (raiSeat == -1 || raiSeat == player) {
                writeSeat(output, client, player);
            } else {
                GridNetBridge.writeGridNetSeat(output, client, player);
            }
        }, raiSeat, botClass);
    }
}
