package main

import (
	"bufio"
	"encoding/base64"
	"encoding/hex"
	"errors"
	"fmt"
	"io"
	"net/netip"
	"os"
	"path/filepath"
	"strconv"
	"strings"
)

type profile struct {
	addresses, dns []netip.Addr
	mtu            int
	ipc            string
}

const maxProfile = 64 << 10

func readProfile(path string) (*profile, error) {
	// Local ordinary files only. Opening a UNC path can authenticate over SMB.
	if !filepath.IsAbs(path) || strings.HasPrefix(filepath.ToSlash(path), "//") {
		return nil, errors.New("select a local Proton WireGuard export")
	}
	info, err := os.Stat(path)
	if err != nil || !info.Mode().IsRegular() || info.Size() > maxProfile {
		return nil, errors.New("the local Proton profile is unavailable")
	}
	file, err := os.Open(path)
	if err != nil {
		return nil, errors.New("the local Proton profile could not be opened")
	}
	defer file.Close()
	raw, err := io.ReadAll(io.LimitReader(file, maxProfile+1))
	if err != nil || len(raw) > maxProfile {
		return nil, errors.New("the local Proton profile could not be read")
	}
	return parseProfile(string(raw))
}

func parseProfile(raw string) (*profile, error) {
	fields := map[string]string{}
	sections := map[string]bool{}
	allowed := map[string]bool{
		"Interface.Address": true, "Interface.DNS": true, "Interface.PrivateKey": true, "Interface.MTU": true,
		"Peer.PublicKey": true, "Peer.PresharedKey": true, "Peer.AllowedIPs": true, "Peer.Endpoint": true, "Peer.PersistentKeepalive": true,
	}
	section := ""
	lines := bufio.NewScanner(strings.NewReader(strings.TrimPrefix(raw, "\ufeff")))
	for lines.Scan() {
		line := strings.TrimSpace(strings.SplitN(lines.Text(), "#", 2)[0])
		if line == "" {
			continue
		}
		if line == "[Interface]" || line == "[Peer]" {
			section = strings.Trim(line, "[]")
			if sections[section] {
				return nil, errors.New("one interface and one peer are required")
			}
			sections[section] = true
			continue
		}
		key, value, ok := strings.Cut(line, "=")
		key = section + "." + strings.TrimSpace(key)
		value = strings.TrimSpace(value)
		if _, duplicate := fields[key]; !ok || !allowed[key] || duplicate || value == "" {
			return nil, errors.New("unsupported or duplicate WireGuard profile setting")
		}
		fields[key] = value
	}
	if err := lines.Err(); err != nil {
		return nil, errors.New("invalid WireGuard profile")
	}
	p := &profile{mtu: 1420}
	for _, value := range strings.Split(fields["Interface.Address"], ",") {
		network, err := netip.ParsePrefix(strings.TrimSpace(value))
		if err != nil || network.Addr().IsUnspecified() || network.Addr().IsMulticast() {
			return nil, errors.New("invalid tunnel address")
		}
		p.addresses = append(p.addresses, network.Addr())
	}
	for _, value := range strings.Split(fields["Interface.DNS"], ",") {
		ip, err := netip.ParseAddr(strings.TrimSpace(value))
		if err != nil || ip.Zone() != "" || ip.IsUnspecified() || ip.IsMulticast() {
			return nil, errors.New("the tunnel requires numeric DNS addresses")
		}
		p.dns = append(p.dns, ip)
	}
	if value, exists := fields["Interface.MTU"]; exists {
		mtu, err := strconv.Atoi(value)
		if err != nil || mtu < 1280 || mtu > 65535 {
			return nil, errors.New("invalid tunnel MTU")
		}
		p.mtu = mtu
	}
	endpoint, err := netip.ParseAddrPort(fields["Peer.Endpoint"])
	if err != nil || endpoint.Port() == 0 || endpoint.Addr().Zone() != "" || !endpoint.Addr().IsGlobalUnicast() || endpoint.Addr().IsPrivate() {
		return nil, errors.New("the Proton peer requires a numeric public endpoint")
	}
	var ipc strings.Builder
	for _, key := range []struct {
		name, wire string
		optional   bool
	}{
		{"Interface.PrivateKey", "private_key", false}, {"Peer.PublicKey", "public_key", false}, {"Peer.PresharedKey", "preshared_key", true},
	} {
		value := fields[key.name]
		if key.optional && value == "" {
			continue
		}
		decoded, err := base64.StdEncoding.DecodeString(value)
		if err != nil || len(decoded) != 32 || strings.Trim(string(decoded), "\x00") == "" {
			return nil, errors.New("invalid key in the Proton profile")
		}
		fmt.Fprintf(&ipc, "%s=%s\n", key.wire, hex.EncodeToString(decoded))
	}
	fmt.Fprintf(&ipc, "endpoint=%s\n", endpoint)
	for _, part := range strings.Split(fields["Peer.AllowedIPs"], ",") {
		network, err := netip.ParsePrefix(strings.TrimSpace(part))
		if err != nil {
			return nil, errors.New("invalid peer network")
		}
		fmt.Fprintf(&ipc, "allowed_ip=%s\n", network.Masked())
	}
	if value, exists := fields["Peer.PersistentKeepalive"]; exists {
		interval, err := strconv.ParseUint(value, 10, 16)
		if err != nil {
			return nil, errors.New("invalid keepalive interval")
		}
		fmt.Fprintf(&ipc, "persistent_keepalive_interval=%d\n", interval)
	}
	p.ipc = ipc.String()
	return p, nil
}
