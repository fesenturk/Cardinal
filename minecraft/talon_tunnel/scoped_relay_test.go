package main

import (
	"context"
	"errors"
	"net"
	"net/http"
	"net/http/httptest"
	"testing"
)

func TestDiscordAndTalonRelaySeparation(t *testing.T) {
	var dials []string
	// Stop at the dial boundary. A 502 plus the recorded destination proves the
	// request passed the scope check without making an external connection.
	dial := func(_ context.Context, network, address string) (net.Conn, error) {
		dials = append(dials, network+" "+address)
		return nil, errors.New("offline fixture")
	}
	talon, err := startScopedRelays(context.Background(), dial, false)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(talon.Close)
	discord, err := startScopedRelays(context.Background(), dial, true)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(discord.Close)
	if discord.game != nil || discord.ready().GamePort != 0 || talon.ready().GamePort == 0 {
		t.Fatal("unexpected game listener for a service scope")
	}
	if discord.token == talon.token || discord.ready().ProxyPort == talon.ready().ProxyPort {
		t.Fatal("service scopes share a listener or credential")
	}
	for _, tc := range []struct {
		scope        *relays
		target, auth string
		status       int
	}{
		{discord, "discord.com:443", discord.auth, 502},
		{discord, "gateway.discord.gg:443", discord.auth, 502},
		{discord, "gateway-us-east1-b.discord.gg:443", discord.auth, 502},
		{discord, "gateway.discord.gg.example.org:443", discord.auth, 403},
		{discord, "gateway-a.b.discord.gg:443", discord.auth, 403},
		{discord, "gateway.discord.gg:80", discord.auth, 403},
		{talon, "gateway.discord.gg:443", talon.auth, 403},
		{talon, "gateway-us-east1-b.discord.gg:443", talon.auth, 403},
		{talon, "api.minecraftservices.com:443", talon.auth, 502},
		{discord, "discord.com:443", talon.auth, 407},
		{talon, "api.minecraftservices.com:443", discord.auth, 407},
		{discord, "api.minecraftservices.com:443", discord.auth, 403},
		{discord, talonAddress, discord.auth, 403},
		{talon, "discord.com:443", talon.auth, 403},
		{discord, "discord.com:80", discord.auth, 403},
		{discord, "example.org:443", discord.auth, 403},
	} {
		previous := len(dials)
		req := httptest.NewRequest(http.MethodConnect, tc.target, nil)
		req.Header.Set("Proxy-Authorization", tc.auth)
		out := httptest.NewRecorder()
		tc.scope.connect(out, req)
		if out.Code != tc.status {
			t.Fatalf("CONNECT %s: got %d, want %d", tc.target, out.Code, tc.status)
		}
		if tc.status == 502 {
			if len(dials) != previous+1 || dials[previous] != "tcp "+tc.target {
				t.Fatalf("did not dial expected destination %s", tc.target)
			}
		} else if len(dials) != previous {
			t.Fatalf("rejected request for %s attempted a dial", tc.target)
		}
	}
}
