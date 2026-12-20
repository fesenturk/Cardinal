package local.cardinal.multiplayer;

import com.google.gson.JsonObject;
import java.io.IOException;
import java.net.*;
import java.util.*;

/** Networking for one native Talon session. All supplied ports belong to its local tunnel child. */
record TalonNetwork(String account, UUID uuid, String token, int gamePort, int proxyPort, String proxyToken) {
    static final String HOST = "talonworld.xyz";
    static final int PORT = 25888;
    private static final Set<String> SERVICES = Set.of("discovery.minecraftservices.com",
            "api.minecraftservices.com", "sessionserver.mojang.com");

    static TalonNetwork from(JsonObject login) {
        if (!"proton_talon".equals(RemoteGame.str(login, "transport"))
                || !(HOST + ":" + PORT).equals(RemoteGame.str(login, "address"))) {
            throw new IllegalArgumentException("Unknown Talon destination.");
        }
        var session = new TalonNetwork(RemoteGame.str(login,"account"), UUID.fromString(RemoteGame.str(login,"uuid")),
                RemoteGame.str(login,"token"), login.get("gamePort").getAsInt(), login.get("proxyPort").getAsInt(),
                RemoteGame.str(login,"proxyToken"));
        if (!session.account.matches("[A-Za-z0-9_]{1,16}") || session.token.isBlank() || session.token.equals("0")
                || session.gamePort < 1 || session.gamePort > 65535 || session.proxyPort < 1 || session.proxyPort > 65535
                || session.gamePort == session.proxyPort || !session.proxyToken.matches("[a-f0-9]{64}")) {
            throw new IllegalArgumentException("Invalid private Talon transport.");
        }
        return session;
    }

    @Override public String toString() { return "Private Talon session"; }

    String[] configure(String[] options) throws IOException, ReflectiveOperationException {
        String[] args = OfflineFixture.gameArgs(options, account, uuid, token, HOST + ":" + PORT);
        InetAddress loopback = OfflineFixture.pinGame(HOST, PORT, gamePort);
        var proxy = new Proxy(Proxy.Type.HTTP, new InetSocketAddress(loopback, proxyPort));
        System.setProperty("jdk.http.auth.tunneling.disabledSchemes", "");
        OfflineFixture.pinHttpProxy(proxy);
        Authenticator.setDefault(new Authenticator() {
            @Override protected PasswordAuthentication getPasswordAuthentication() {
                if (getRequestorType() != RequestorType.PROXY || getRequestingPort() != proxyPort
                        || !"127.0.0.1".equals(getRequestingHost())) return null;
                return new PasswordAuthentication("cardinal", proxyToken.toCharArray());
            }
        });
        pinServiceConnections(proxy);
        return args;
    }

    // authlib passes an explicit NO_PROXY to URL.openConnection. Override that path as well as the default.
    @SuppressWarnings("deprecation")
    private static void pinServiceConnections(Proxy proxy) throws MalformedURLException {
        URL builtinHttps = URI.create("https://api.minecraftservices.com").toURL();
        var handler = new URLStreamHandler() {
            @Override protected URLConnection openConnection(URL url) throws IOException {
                return openConnection(url, proxy);
            }
            @Override protected URLConnection openConnection(URL url, Proxy ignored) throws IOException {
                if (!"https".equals(url.getProtocol()) || url.getUserInfo() != null
                        || (url.getPort() != -1 && url.getPort() != 443) || !SERVICES.contains(url.getHost())) {
                    throw new IOException("Service unavailable on this private connection.");
                }
                // Using the original URL as the same-protocol context retains the original JDK handler.
                return new URL(builtinHttps, url.toExternalForm()).openConnection(proxy);
            }
        };
        URL.setURLStreamHandlerFactory(protocol ->
                "http".equals(protocol) || "https".equals(protocol) ? handler : null);
    }
}
