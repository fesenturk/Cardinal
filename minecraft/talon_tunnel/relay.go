package main

import (
	"bufio"
	"bytes"
	"context"
	"crypto/rand"
	"crypto/subtle"
	"encoding/base64"
	"encoding/binary"
	"encoding/hex"
	"errors"
	"io"
	"net"
	"net/http"
	"regexp"
	"strings"
	"sync"
	"time"
)

const talonAddress = "talonworld.xyz:25888"

var discordRegion = regexp.MustCompile(`^gateway-[a-z0-9]+(-[a-z0-9]+)*\.discord\.gg$`)

var loginHosts = map[string]bool{
	"login.live.com": true, "login.microsoftonline.com": true,
	"device.auth.xboxlive.com": true, "title.auth.xboxlive.com": true,
	"user.auth.xboxlive.com": true, "xsts.auth.xboxlive.com": true, "sisu.xboxlive.com": true,
	"api.minecraftservices.com": true, "discovery.minecraftservices.com": true, "sessionserver.mojang.com": true,
}

type readyEvent struct {
	Phase      string `json:"phase"`
	GamePort   int    `json:"game_port"`
	ProxyPort  int    `json:"proxy_port"`
	ProxyToken string `json:"proxy_token"`
}

type relays struct {
	ctx         context.Context
	cancel      context.CancelFunc
	dial        func(context.Context, string, string) (net.Conn, error)
	game, proxy net.Listener
	token, auth string
	hosts       map[string]bool
	discord     bool
	server      *http.Server
	once        sync.Once
}

func startRelays(ctx context.Context, dial func(context.Context, string, string) (net.Conn, error)) (*relays, error) {
	return startScopedRelays(ctx, dial, false)
}

func startScopedRelays(ctx context.Context, dial func(context.Context, string, string) (net.Conn, error), discord bool) (*relays, error) {
	var game net.Listener
	var err error
	hosts := loginHosts
	if discord {
		hosts = map[string]bool{"discord.com": true, "gateway.discord.gg": true}
	} else {
		game, err = net.Listen("tcp4", "127.0.0.1:0")
		if err != nil {
			return nil, errors.New("could not open local game port")
		}
	}
	proxy, err := net.Listen("tcp4", "127.0.0.1:0")
	if err != nil {
		if game != nil {
			game.Close()
		}
		return nil, errors.New("could not open local sign-in port")
	}
	ctx, cancel := context.WithCancel(ctx)
	var secret [32]byte
	rand.Read(secret[:])
	token := hex.EncodeToString(secret[:])
	r := &relays{ctx: ctx, cancel: cancel, game: game, proxy: proxy, dial: dial, token: token, auth: "Basic " + base64.StdEncoding.EncodeToString([]byte("cardinal:"+token))}
	r.server = &http.Server{Handler: http.HandlerFunc(r.connect), ReadHeaderTimeout: 5 * time.Second, MaxHeaderBytes: 8192, IdleTimeout: 15 * time.Second}
	r.hosts = hosts
	r.discord = discord
	if game != nil {
		go r.acceptGame()
	}
	go func() { _ = r.server.Serve(proxy); r.Close() }()
	go func() { <-ctx.Done(); r.Close() }()
	return r, nil
}

func (r *relays) ready() readyEvent {
	gamePort := 0
	if r.game != nil {
		gamePort = r.game.Addr().(*net.TCPAddr).Port
	}
	return readyEvent{"ready", gamePort, r.proxy.Addr().(*net.TCPAddr).Port, r.token}
}

func (r *relays) Close() {
	r.once.Do(func() {
		r.cancel()
		if r.game != nil {
			r.game.Close()
		}
		r.server.Close()
		r.proxy.Close()
	})
}

func (r *relays) dialTunnel(address string) (net.Conn, error) {
	ctx, cancel := context.WithTimeout(r.ctx, 12*time.Second)
	defer cancel()
	return r.dial(ctx, "tcp", address)
}

func (r *relays) acceptGame() {
	defer r.Close()
	for {
		local, err := r.game.Accept()
		if err != nil {
			return
		}
		go func() {
			defer local.Close()
			local.SetReadDeadline(time.Now().Add(6 * time.Second))
			input := bufio.NewReader(local)
			first, err := talonHandshake(input)
			if err != nil {
				return
			}
			local.SetReadDeadline(time.Time{})
			upstream, err := r.dialTunnel(talonAddress)
			if err != nil {
				return
			}
			defer upstream.Close()
			if _, err = upstream.Write(first); err != nil {
				return
			}
			r.stream(local, input, upstream)
		}()
	}
}

// Vanilla puts its local relay port in the first packet. Talon's frontend must
// receive its public virtual host and port for both the status and login states.
func talonHandshake(input *bufio.Reader) ([]byte, error) {
	bad := errors.New("invalid Minecraft handshake for Talon World")
	size, err := binary.ReadUvarint(input)
	if err != nil || size < 7 || size > 2048 {
		return nil, bad
	}
	packet := make([]byte, size)
	if _, err = io.ReadFull(input, packet); err != nil {
		return nil, bad
	}
	reader := bytes.NewReader(packet)
	id, _ := reader.ReadByte()
	version, err := binary.ReadUvarint(reader)
	if id != 0 || err != nil || version > 0xffffffff {
		return nil, bad
	}
	length, err := binary.ReadUvarint(reader)
	if err != nil || length != uint64(len("talonworld.xyz")) || reader.Len() != int(length)+3 {
		return nil, bad
	}
	host := make([]byte, length)
	reader.Read(host)
	if !strings.EqualFold(string(host), "talonworld.xyz") {
		return nil, bad
	}
	state := packet[len(packet)-1]
	if state != 1 && state != 2 && state != 3 {
		return nil, bad
	}
	binary.BigEndian.PutUint16(packet[len(packet)-3:len(packet)-1], 25888)
	return append(binary.AppendUvarint(nil, size), packet...), nil
}

func (r *relays) connect(w http.ResponseWriter, req *http.Request) {
	if subtle.ConstantTimeCompare([]byte(req.Header.Get("Proxy-Authorization")), []byte(r.auth)) != 1 {
		w.Header().Set("Proxy-Authenticate", `Basic realm="Cardinal"`)
		http.Error(w, "Local tunnel authentication required", http.StatusProxyAuthRequired)
		return
	}
	host, port, err := net.SplitHostPort(req.RequestURI)
	host = strings.ToLower(host)
	allowed := r.hosts[host] || (r.discord && len(host) <= 63+len(".discord.gg") && discordRegion.MatchString(host))
	if req.Method != http.MethodConnect || err != nil || port != "443" || !allowed || req.Host != req.RequestURI {
		http.Error(w, "Destination outside this service", http.StatusForbidden)
		return
	}
	upstream, err := r.dialTunnel(net.JoinHostPort(strings.ToLower(host), "443"))
	if err != nil {
		http.Error(w, "Service unreachable through the tunnel", http.StatusBadGateway)
		return
	}
	defer upstream.Close()
	local, rw, err := w.(http.Hijacker).Hijack()
	if err != nil {
		return
	}
	defer local.Close()
	local.SetDeadline(time.Time{})
	if _, err = rw.WriteString("HTTP/1.1 200 Connection Established\r\n\r\n"); err != nil {
		return
	}
	if err = rw.Flush(); err != nil {
		return
	}
	// Use the buffered reader in case CONNECT and the first TLS record arrived together.
	r.stream(local, rw.Reader, upstream)
}

func (r *relays) stream(local net.Conn, inbound io.Reader, upstream net.Conn) {
	stop := context.AfterFunc(r.ctx, func() { local.Close(); upstream.Close() })
	defer stop()
	done := make(chan struct{})
	go func() {
		_, _ = io.Copy(upstream, inbound)
		if half, ok := upstream.(interface{ CloseWrite() error }); ok {
			half.CloseWrite()
		} else {
			upstream.Close()
		}
		close(done)
	}()
	_, _ = io.Copy(local, upstream)
	local.Close()
	upstream.Close()
	<-done
}
