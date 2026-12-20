// Cardinal's Talon World worker owns its entire WireGuard stack. No Windows
// network interface, routes, DNS settings, service, or system proxy is needed.
package main

import (
	"bufio"
	"context"
	"encoding/json"
	"errors"
	"io"
	"os"
	"strings"

	"golang.zx2c4.com/wireguard/conn"
	"golang.zx2c4.com/wireguard/device"
	"golang.zx2c4.com/wireguard/tun/netstack"
)

func openTunnel(p *profile) (*netstack.Net, *device.Device, error) {
	tun, stack, err := netstack.CreateNetTUN(p.addresses, p.dns, p.mtu)
	if err != nil {
		return nil, nil, errors.New("could not initialize the private network stack")
	}
	wg := device.NewDevice(tun, conn.NewStdNetBind(), device.NewLogger(device.LogLevelSilent, ""))
	if err = wg.IpcSet(p.ipc); err != nil {
		wg.Close()
		return nil, nil, errors.New("WireGuard rejected the supplied profile")
	}
	if err = wg.Up(); err != nil {
		wg.Close()
		return nil, nil, errors.New("could not open the WireGuard UDP transport")
	}
	return stack, wg, nil
}

func run(in io.Reader, out io.Writer) error {
	control := bufio.NewReaderSize(in, 32<<10)
	line, err := control.ReadSlice('\n')
	var req struct {
		Profile string `json:"profile"`
		Purpose string `json:"purpose"`
	}
	if err != nil || json.Unmarshal(line, &req) != nil || strings.TrimSpace(req.Profile) == "" {
		return errors.New("a local profile path is required on the control pipe")
	}
	if req.Purpose != "" && req.Purpose != "manager" {
		return errors.New("unknown private network service")
	}
	p, err := readProfile(req.Profile)
	if err != nil {
		return err
	}
	stack, wg, err := openTunnel(p)
	if err != nil {
		return err
	}
	defer wg.Close()
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	relays, err := startRelays(ctx, stack.DialContext)
	if err != nil {
		return err
	}
	defer relays.Close()
	var ready any = relays.ready()
	if req.Purpose == "manager" {
		discord, err := startScopedRelays(ctx, stack.DialContext, true)
		if err != nil {
			return err
		}
		defer discord.Close()
		go func() { <-discord.ctx.Done(); cancel() }()
		ready = map[string]any{"phase": "ready", "talon": relays.ready(), "discord": discord.ready()}
	}
	if err = json.NewEncoder(out).Encode(ready); err != nil {
		return errors.New("controller disconnected")
	}
	go func() { _, _ = io.Copy(io.Discard, control); cancel() }()
	select {
	case <-ctx.Done():
		return nil
	case <-relays.ctx.Done():
		if ctx.Err() != nil {
			return nil
		}
		return errors.New("local tunnel listener stopped")
	}
}

func main() {
	if err := run(os.Stdin, os.Stdout); err != nil {
		json.NewEncoder(os.Stdout).Encode(map[string]string{"phase": "error", "message": err.Error()})
		os.Exit(1)
	}
}
