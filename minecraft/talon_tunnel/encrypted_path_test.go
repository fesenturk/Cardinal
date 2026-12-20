package main

import (
	"bytes"
	"context"
	"crypto/ecdh"
	"crypto/rand"
	"encoding/binary"
	"fmt"
	"io"
	"net"
	"net/netip"
	"strings"
	"testing"
	"time"

	"golang.org/x/net/dns/dnsmessage"
)

// Exercise both real WireGuard devices on one machine. The fake DNS and game
// services exist only inside the second device's private network stack.
func TestGameAndDNSAcrossEncryptedTunnel(t *testing.T) {
	clientKey, err := ecdh.X25519().GenerateKey(rand.Reader)
	if err != nil {
		t.Fatal(err)
	}
	serverKey, err := ecdh.X25519().GenerateKey(rand.Reader)
	if err != nil {
		t.Fatal(err)
	}
	clientIP := netip.MustParseAddr("198.51.100.17")
	serverIP := netip.MustParseAddr("192.0.2.42")
	serverNet, serverDevice, err := openTunnel(&profile{
		addresses: []netip.Addr{serverIP}, mtu: 1420,
		ipc: fmt.Sprintf("private_key=%x\nlisten_port=0\npublic_key=%x\nallowed_ip=%s/32\n",
			serverKey.Bytes(), clientKey.PublicKey().Bytes(), clientIP),
	})
	if err != nil {
		t.Fatal(err)
	}
	defer serverDevice.Close()
	state, err := serverDevice.IpcGet()
	if err != nil {
		t.Fatal(err)
	}
	var peerPort uint16
	for _, line := range strings.Split(state, "\n") {
		if strings.HasPrefix(line, "listen_port=") {
			if _, err := fmt.Sscanf(line, "listen_port=%d", &peerPort); err != nil {
				t.Fatal(err)
			}
		}
	}
	if peerPort == 0 {
		t.Fatal("WireGuard did not open its ephemeral UDP port")
	}
	dnsSocket, err := serverNet.ListenUDP(&net.UDPAddr{IP: serverIP.AsSlice(), Port: 53})
	if err != nil {
		t.Fatal(err)
	}
	defer dnsSocket.Close()
	resolved := make(chan string, 8)
	go serveTalonDNS(dnsSocket, serverIP.As4(), resolved)

	game, err := serverNet.ListenTCP(&net.TCPAddr{IP: serverIP.AsSlice(), Port: 25888})
	if err != nil {
		t.Fatal(err)
	}
	defer game.Close()
	// A Java status handshake for protocol 777, followed by a status request.
	handshake := append([]byte{21, 0, 0x89, 0x06, 14}, []byte("talonworld.xyz")...)
	handshake = append(handshake, 0x65, 0x20, 1)
	request := []byte{1, 0}
	statusJSON := []byte(`{"version":{"name":"fixture","protocol":777},"players":{"online":0,"max":1},"description":"Talon fixture"}`)
	body := binary.AppendUvarint([]byte{0}, uint64(len(statusJSON)))
	body = append(body, statusJSON...)
	statusReply := append(binary.AppendUvarint(nil, uint64(len(body))), body...)
	observed := make(chan string, 1)
	go func() {
		c, acceptErr := game.Accept()
		if acceptErr != nil {
			return
		}
		defer c.Close()
		_ = c.SetDeadline(time.Now().Add(5 * time.Second))
		expected := append(bytes.Clone(handshake), request...)
		buf := make([]byte, len(expected))
		if _, err := io.ReadFull(c, buf); err != nil || !bytes.Equal(buf, expected) {
			return
		}
		observed <- c.RemoteAddr().(*net.TCPAddr).IP.String()
		_, _ = c.Write(statusReply)
	}()

	clientNet, clientDevice, err := openTunnel(&profile{
		addresses: []netip.Addr{clientIP}, dns: []netip.Addr{serverIP}, mtu: 1420,
		ipc: fmt.Sprintf("private_key=%x\npublic_key=%x\nendpoint=127.0.0.1:%d\nallowed_ip=%s/32\n",
			clientKey.Bytes(), serverKey.PublicKey().Bytes(), peerPort, serverIP),
	})
	if err != nil {
		t.Fatal(err)
	}
	defer clientDevice.Close()
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	r, err := startRelays(ctx, clientNet.DialContext)
	if err != nil {
		t.Fatal(err)
	}
	defer r.Close()
	relay := net.JoinHostPort("127.0.0.1", fmt.Sprint(r.ready().GamePort))
	c, err := net.DialTimeout("tcp", relay, 2*time.Second)
	if err != nil {
		t.Fatal(err)
	}
	defer c.Close()
	_ = c.SetDeadline(time.Now().Add(8 * time.Second))
	outgoing := bytes.Clone(handshake)
	binary.BigEndian.PutUint16(outgoing[len(outgoing)-3:], uint16(r.ready().GamePort))
	if _, err := c.Write(append(outgoing, request...)); err != nil {
		t.Fatal(err)
	}
	buf := make([]byte, len(statusReply))
	if _, err := io.ReadFull(c, buf); err != nil || !bytes.Equal(buf, statusReply) {
		t.Fatalf("game response through encrypted relay: %q (%v)", buf, err)
	}
	select {
	case name := <-resolved:
		if name != "talonworld.xyz." {
			t.Fatalf("unexpected DNS name %q", name)
		}
	default:
		t.Fatal("the fixture DNS server received no question")
	}
	if from := <-observed; from != clientIP.String() {
		t.Fatalf("game saw %s", from)
	}
	if err := serverDevice.Down(); err != nil {
		t.Fatal(err)
	}
	downCtx, stop := context.WithTimeout(context.Background(), 500*time.Millisecond)
	defer stop()
	if leaked, err := clientNet.DialContext(downCtx, "tcp", net.JoinHostPort(serverIP.String(), "25888")); err == nil {
		leaked.Close()
		t.Fatal("game dial succeeded after the peer was taken down")
	}
}

func serveTalonDNS(socket net.PacketConn, address [4]byte, resolved chan<- string) {
	buf := make([]byte, 2048)
	for {
		n, peer, err := socket.ReadFrom(buf)
		if err != nil {
			return
		}
		var query dnsmessage.Message
		if query.Unpack(buf[:n]) != nil || len(query.Questions) != 1 {
			continue
		}
		q := query.Questions[0]
		reply := dnsmessage.Message{Header: dnsmessage.Header{ID: query.ID, Response: true, RecursionAvailable: true}, Questions: query.Questions}
		if q.Name.String() == "talonworld.xyz." && q.Type == dnsmessage.TypeA {
			reply.Answers = []dnsmessage.Resource{{Header: dnsmessage.ResourceHeader{Name: q.Name, Type: q.Type, Class: q.Class, TTL: 1}, Body: &dnsmessage.AResource{A: address}}}
			select {
			case resolved <- q.Name.String():
			default:
			}
		}
		data, err := reply.Pack()
		if err == nil {
			_, _ = socket.WriteTo(data, peer)
		}
	}
}
