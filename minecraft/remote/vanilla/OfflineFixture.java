package local.cardinal.multiplayer;

import com.google.gson.JsonObject;
import java.io.IOException;
import java.net.*;
import java.nio.charset.StandardCharsets;
import java.nio.file.*;
import java.util.*;
import net.minecraft.client.multiplayer.resolver.*;

/** Disposable identity for the local game fixture. */
record OfflineFixture(String account, UUID uuid, int port) {
    private static final Set<String> GAME_OPTIONS = Set.of("--version", "--gameDir", "--assetsDir",
            "--assetIndex", "--versionType", "--width", "--height");

    static OfflineFixture from(JsonObject login) {
        String account = login.get("account").getAsString();
        String address = login.get("address").getAsString();
        if (!account.matches("[A-Za-z0-9_]{1,16}") || !address.matches("127\\.0\\.0\\.1:[1-9][0-9]{0,4}")
                || !"0".equals(login.get("token").getAsString())) {
            throw new IllegalArgumentException("Only an offline loopback fixture is available on this machine.");
        }
        int port = Integer.parseInt(address.substring(address.indexOf(':') + 1));
        UUID uuid = UUID.nameUUIDFromBytes(("OfflinePlayer:" + account).getBytes(StandardCharsets.UTF_8));
        if (port > 65535 || !uuid.toString().equalsIgnoreCase(login.get("uuid").getAsString())) {
            throw new IllegalArgumentException("Invalid offline fixture port or identity.");
        }
        return new OfflineFixture(account, uuid, port);
    }

    String[] gameArgs(String[] options) {
        return gameArgs(options, account, uuid, "0", "127.0.0.1:" + port);
    }

    static String[] gameArgs(String[] options, String account, UUID uuid, String token, String target) {
        var args = new ArrayList<String>();
        var seen = new HashSet<String>();
        for (int i = 0; i < options.length; i += 2) {
            if (!GAME_OPTIONS.contains(options[i]) || !seen.add(options[i]) || i + 1 >= options.length
                    || options[i + 1].startsWith("-")) {
                throw new IllegalArgumentException("Unknown or malformed offline game option.");
            }
            Collections.addAll(args, options[i], options[i + 1]);
        }
        Collections.addAll(args, "--username", account, "--uuid", uuid.toString().replace("-", ""),
                "--accessToken", token, "--quickPlayMultiplayer", target);
        return args.toArray(String[]::new);
    }

    void pinNetwork() throws IOException, ReflectiveOperationException {
        InetAddress loopback = pinGame("127.0.0.1", port, port);
        var unavailable = new Proxy(Proxy.Type.HTTP, new InetSocketAddress(loopback, 0));
        pinHttpProxy(unavailable);
    }

    static void pinHttpProxy(Proxy proxy) {
        ProxySelector.setDefault(new ProxySelector() {
            public List<Proxy> select(URI uri) { return List.of(proxy); }
            public void connectFailed(URI uri, SocketAddress address, IOException error) {}
        });
    }

    static InetAddress pinGame(String host, int remotePort, int localPort) throws IOException, ReflectiveOperationException {
        String hosts = System.getProperty("jdk.net.hosts.file", "");
        if (hosts.isEmpty() || !Files.readAllLines(Path.of(hosts)).equals(List.of("127.0.0.1 localhost", "::1 localhost"))) {
            throw new IOException("The offline fixture requires its dedicated local hosts file.");
        }
        InetAddress loopback = InetAddress.getByAddress("127.0.0.1", new byte[]{127, 0, 0, 1});
        // Vanilla uses this resolver for initial joins and for server-requested transfers.
        // Pin it before Main starts. If a game update changes it, startup fails closed.
        // Vanilla also writes the resolved label into its initial protocol handshake.
        var labelledLoopback = InetAddress.getByAddress(host, loopback.getAddress());
        var target = ResolvedServerAddress.from(new InetSocketAddress(labelledLoopback, localPort));
        ServerAddressResolver pinned = requested -> requested.getHost().equals(host) && requested.getPort() == remotePort
                ? Optional.of(target) : Optional.empty();
        var resolver = ServerNameResolver.class.getDeclaredField("resolver");
        var redirect = ServerNameResolver.class.getDeclaredField("redirectHandler");
        resolver.setAccessible(true);
        redirect.setAccessible(true);
        resolver.set(ServerNameResolver.DEFAULT, pinned);
        redirect.set(ServerNameResolver.DEFAULT, ServerRedirectHandler.EMPTY);
        return loopback;
    }
}
