# Cardinal’s Talon World tunnel

This Windows worker runs WireGuard and a TCP/IP stack in its own process. It opens two loopback listeners. One carries Minecraft traffic to `talonworld.xyz:25888`. The other accepts authenticated HTTPS CONNECT requests for the fixed list of Microsoft and Minecraft sign-in hosts in `relay.go`. The tunnel resolves their names using the DNS addresses in the WireGuard profile. Windows routes, DNS, proxy settings, and network adapters stay under the PC owner's control.

Cardinal Manager launches the worker when needed. The first line on its private stdin pipe supplies the path to a Proton WireGuard export as a JSON object with a `profile` field. A `ready` event on stdout returns the two ephemeral loopback ports and a random proxy password for this invocation. It means the listeners are ready. A Minecraft status exchange is required to confirm reachability. Closing the control pipe shuts down the tunnel. Keep the profile and control-pipe output private.

## Build and check

Run these commands from this directory with Go 1.25 or newer. Dependencies are pinned in `go.mod` and authenticated by `go.sum`.

```powershell
go mod verify
go test -count=1 ./...
go build -trimpath -buildvcs=false -o ../../artifacts/cardinal-minecraft/talon-tunnel/cardinal-talon-tunnel.exe .
```

Tests use synthetic keys and loopback sockets. The encrypted-peer test exercises DNS and a Java status handshake across two in-process WireGuard peers and checks the loss of reachability when the remote peer goes down. The relay tests check destination restrictions and the lifetime of the local listeners. [WireGuard userspace implementation](https://git.zx2c4.com/wireguard-go/) · [Proton profile exports](https://protonvpn.com/support/wireguard-configurations)
