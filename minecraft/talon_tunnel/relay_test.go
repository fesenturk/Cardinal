package main

import (
	"bufio"
	"bytes"
	"context"
	"encoding/base64"
	"fmt"
	"io"
	"net"
	"net/http"
	"net/url"
	"strings"
	"testing"
	"time"
)

func sampleProfile() string {
	key := base64.StdEncoding.EncodeToString(bytes.Repeat([]byte{12}, 32))
	return "[Interface]\nPrivateKey = " + key + "\nAddress = 10.2.0.2/32\nDNS = 10.2.0.1\n[Peer]\nPublicKey = " + key + "\nEndpoint = 192.0.2.22:51820\nAllowedIPs = 0.0.0.0/0, ::/0\nPersistentKeepalive=25\n"
}

func TestProtonProfile(t *testing.T) {
	p, err := parseProfile(sampleProfile())
	if err != nil || len(p.dns) != 1 || !strings.Contains(p.ipc, "endpoint=192.0.2.22:51820\n") {
		t.Fatalf("profile: %v", err)
	}
	for _, bad := range []string{
		strings.Replace(sampleProfile(), "192.0.2.22", "server.example", 1),
		strings.Replace(sampleProfile(), "192.0.2.22", "127.0.0.1", 1),
		strings.Replace(sampleProfile(), "10.2.0.1", "dns.example", 1),
		sampleProfile() + "PreUp = command\n",
		sampleProfile() + "[Peer]\n",
		strings.Replace(sampleProfile(), "0.0.0.0/0", "0.0.0.0/123", 1),
	} {
		if _, err := parseProfile(bad); err == nil {
			t.Fatal("accepted a malformed or unsafe profile")
		}
	}
}

func TestRelaysAcceptOnlyFixedDestinations(t *testing.T) {
	calls := make(chan string, 8)
	dial := func(_ context.Context, network, addr string) (net.Conn, error) {
		calls <- network + " " + addr
		a, b := net.Pipe()
		go func() { defer b.Close(); _, _ = io.Copy(b, b) }()
		return a, nil
	}
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	r, err := startRelays(ctx, dial)
	if err != nil {
		t.Fatal(err)
	}
	defer r.Close()
	checkCall := func(want string) {
		t.Helper()
		select {
		case actual := <-calls:
			if actual != want {
				t.Fatalf("dial=%s; want %s", actual, want)
			}
		case <-time.After(time.Second):
			t.Fatal("missing tunnel dial")
		}
	}
	game, err := net.DialTimeout("tcp", r.game.Addr().String(), time.Second)
	if err != nil {
		t.Fatal(err)
	}
	defer game.Close()
	game.SetDeadline(time.Now().Add(2 * time.Second))
	request := append([]byte{21, 0, 0x89, 0x06, 14}, []byte("talonworld.xyz")...)
	request = append(request, 0x23, 0x45, 2)
	game.Write(append(request, []byte("game")...))
	data := make([]byte, len(request)+4)
	_, err = io.ReadFull(game, data)
	expected := append([]byte(nil), request...)
	expected[len(expected)-3], expected[len(expected)-2] = 0x65, 0x20
	if err != nil || !bytes.Equal(data, append(expected, []byte("game")...)) {
		t.Fatal("game traffic failed", err)
	}
	checkCall("tcp " + talonAddress)
	tests := []struct {
		method, target, auth string
		status               int
	}{
		{"CONNECT", "sessionserver.mojang.com:443", "", 407},
		{"CONNECT", "mc.lotc.co:443", r.auth, 403},
		{"CONNECT", "sessionserver.mojang.com:25565", r.auth, 403},
		{"CONNECT", "sessionserver.mojang.com.example.org:443", r.auth, 403},
		{"CONNECT", "127.0.0.1:443", r.auth, 403},
		{"GET", "https://api.minecraftservices.com", r.auth, 403},
		{"CONNECT", "sessionserver.mojang.com:443", r.auth, 200},
	}
	for _, test := range tests {
		c, err := net.DialTimeout("tcp", r.proxy.Addr().String(), time.Second)
		if err != nil {
			t.Fatal(err)
		}
		c.SetDeadline(time.Now().Add(2 * time.Second))
		headerHost := strings.TrimPrefix(test.target, "https://")
		fmt.Fprintf(c, "%s %s HTTP/1.1\r\nHost: %s\r\nProxy-Authorization: %s\r\n\r\n", test.method, test.target, headerHost, test.auth)
		reader := bufio.NewReader(c)
		resp, err := http.ReadResponse(reader, &http.Request{Method: test.method, URL: &url.URL{}})
		if err != nil || resp.StatusCode != test.status {
			c.Close()
			t.Fatalf("%s %s: %v (%v)", test.method, test.target, resp, err)
		}
		if test.status == 200 {
			checkCall("tcp " + test.target)
			c.Write([]byte("tls"))
			b := make([]byte, 3)
			_, err = io.ReadFull(reader, b)
			if err != nil || string(b) != "tls" {
				t.Fatal("CONNECT payload failed", err)
			}
		} else {
			select {
			case <-calls:
				t.Fatal("denied target caused upstream network attempt")
			default:
			}
		}
		resp.Body.Close()
		c.Close()
	}
	r.Close()
	if _, err := net.DialTimeout("tcp", r.game.Addr().String(), time.Second); err == nil {
		t.Fatal("game listener survived shutdown")
	}
}
