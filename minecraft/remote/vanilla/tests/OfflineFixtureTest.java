package local.cardinal.multiplayer;

import com.google.gson.JsonObject;
import java.net.ProxySelector;
import java.net.URI;
import java.nio.charset.StandardCharsets;
import java.util.*;
import net.minecraft.client.multiplayer.resolver.*;

public final class OfflineFixtureTest {
    private static void rejected(Runnable operation) {
        try { operation.run(); }
        catch (IllegalArgumentException expected) { return; }
        throw new AssertionError("Unexpectedly allowed fixture input");
    }

    public static void main(String[] args) throws Exception {
        String account = "TestActor";
        var id = UUID.nameUUIDFromBytes(("OfflinePlayer:" + account).getBytes(StandardCharsets.UTF_8));
        JsonObject login = new JsonObject();
        login.addProperty("account", account);
        login.addProperty("uuid", id.toString());
        login.addProperty("token", "0");
        for (String address : List.of("test.invalid:25565", "192.0.2.1:25565", "127.0.0.1:65536",
                "127.0.0.1", "127.0.0.1:0", "localhost:25565", "127.0.0.1.example:25565")) {
            login.addProperty("address", address);
            rejected(() -> OfflineFixture.from(login));
        }
        login.addProperty("address", "127.0.0.1:25565");
        login.addProperty("token", "dummy-but-not-a-fixture-token");
        rejected(() -> OfflineFixture.from(login));
        login.addProperty("token", "0");
        login.addProperty("uuid", UUID.randomUUID().toString());
        rejected(() -> OfflineFixture.from(login));
        login.addProperty("uuid", id.toString());
        var fixture = OfflineFixture.from(login);
        rejected(() -> fixture.gameArgs(new String[] {"--quickPlayMultiplayer", "test.invalid"}));
        rejected(() -> fixture.gameArgs(new String[] {"--gameDir", "--username"}));
        rejected(() -> fixture.gameArgs(new String[] {"--accessToken", "dummy"}));
        rejected(() -> fixture.gameArgs(new String[] {"--width", "300", "--width", "600"}));
        var normal = List.of(fixture.gameArgs(new String[] {"--width", "800"}));
        if (!normal.contains("127.0.0.1:25565") || !normal.contains("TestActor")) throw new AssertionError(normal);
        fixture.pinNetwork();
        var resolver = ServerNameResolver.DEFAULT;
        var allowed = resolver.resolveAddress(new ServerAddress("127.0.0.1", 25565)).orElseThrow();
        if (!allowed.asInetSocketAddress().getAddress().isLoopbackAddress()) throw new AssertionError();
        for (String address : List.of("127.0.0.1:25566", "test.invalid:25565", "192.0.2.1:25565")) {
            if (resolver.resolveAddress(ServerAddress.parseString(address)).isPresent()) throw new AssertionError(address);
        }
        var proxy = ProxySelector.getDefault().select(URI.create("https://example.invalid")).getFirst();
        if (!((java.net.InetSocketAddress)proxy.address()).getAddress().isLoopbackAddress()) throw new AssertionError();
        System.out.println("Passed offline identity, launch, game transfer, and HTTP route checks.");
    }
}
