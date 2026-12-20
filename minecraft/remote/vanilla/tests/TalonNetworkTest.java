package local.cardinal.multiplayer;

import com.google.gson.JsonObject;
import com.mojang.authlib.minecraft.client.MinecraftClient;
import java.io.*;
import java.net.*;
import java.nio.charset.StandardCharsets;
import java.util.*;
import java.util.concurrent.*;
import net.minecraft.client.multiplayer.resolver.*;

/** Exercise vanilla resolution and the installed authlib's explicit NO_PROXY using a loopback mock. */
public final class TalonNetworkTest {
    public static void main(String[] args) throws Exception {
        var local = InetAddress.getByAddress(new byte[]{127,0,0,1});
        try (var service = new ServerSocket(0, 8, local); var game = new ServerSocket(0, 8, local)) {
            String nonce = "a".repeat(64);
            var login = new JsonObject();
            login.addProperty("account", "TestActor");
            login.addProperty("uuid", UUID.randomUUID().toString());
            login.addProperty("token", "test-only");
            login.addProperty("transport", "proton_talon");
            login.addProperty("address", "talonworld.xyz:25888");
            login.addProperty("gamePort", game.getLocalPort());
            login.addProperty("proxyPort", service.getLocalPort());
            login.addProperty("proxyToken", nonce);
            var opts = List.of(TalonNetwork.from(login).configure(new String[]{"--width","800"}));
            if (!opts.contains("talonworld.xyz:25888")) throw new AssertionError("Missing fixed handshake host");
            var resolver = ServerNameResolver.DEFAULT;
            var target = resolver.resolveAddress(ServerAddress.parseString("talonworld.xyz:25888")).orElseThrow().asInetSocketAddress();
            if (!target.getAddress().equals(local) || target.getPort()!=game.getLocalPort()
                    || !"talonworld.xyz".equals(target.getHostName())) throw new AssertionError(target);
            for (String other : List.of("talonworld.xyz:25565","127.0.0.1:25565","192.0.2.1:25888","example.invalid:25888")) {
                if (resolver.resolveAddress(ServerAddress.parseString(other)).isPresent()) throw new AssertionError(other);
            }
            for (String other : List.of("http://127.0.0.1/test","https://example.invalid/test","https://192.0.2.1/test")) {
                try { URI.create(other).toURL().openConnection(Proxy.NO_PROXY); throw new AssertionError(other); }
                catch (IOException expected) {}
            }
            service.setSoTimeout(5000);
            var attempts = CompletableFuture.runAsync(() -> {
                try {
                    boolean hasCredential = false;
                    for (int attempt=0; attempt<2; attempt++) {
                        try (var socket = service.accept()) {
                            socket.setSoTimeout(5000);
                            var reader = new BufferedReader(new InputStreamReader(socket.getInputStream(), StandardCharsets.US_ASCII));
                            String first = reader.readLine();
                            if (!"CONNECT sessionserver.mojang.com:443 HTTP/1.1".equals(first)) throw new AssertionError(first);
                            String credentials = "Proxy-Authorization: Basic " +
                                    Base64.getEncoder().encodeToString(("cardinal:"+nonce).getBytes(StandardCharsets.UTF_8));
                            String line;
                            while ((line=reader.readLine())!=null && !line.isEmpty()) {
                                if (line.equalsIgnoreCase(credentials)) hasCredential=true;
                            }
                            String response = hasCredential ? "HTTP/1.1 403 Forbidden" :
                                    "HTTP/1.1 407 Proxy Authentication Required\r\nProxy-Authenticate: Basic realm=\"Cardinal\"";
                            socket.getOutputStream().write((response+"\r\nContent-Length: 0\r\nConnection: close\r\n\r\n").getBytes(StandardCharsets.US_ASCII));
                            if (hasCredential) break;
                        }
                    }
                    if (!hasCredential) throw new AssertionError("Authlib did not authenticate to its private proxy");
                } catch (IOException e) { throw new UncheckedIOException(e); }
            });
            var client = MinecraftClient.unauthenticated(Proxy.NO_PROXY);
            RuntimeException serviceFailure;
            try {
                client.get(URI.create("https://sessionserver.mojang.com/session/minecraft/join").toURL(), String.class);
                throw new AssertionError("Dummy proxy did not reject session");
            } catch (RuntimeException expected) { serviceFailure = expected; }
            try { attempts.get(12, TimeUnit.SECONDS); }
            catch (Exception error) { error.addSuppressed(serviceFailure); throw error; }
            System.out.println("Talon resolution, transfer denial, and native authlib proxy authentication verified on loopback.");
        }
    }
}
