# Taking a Nest Audio fully offline — findings

Investigation log for adapting this project from a Nest Mini to a Nest Audio.
`jetson.md` is the runbook; this is the reasoning, including the dead ends.

**Result: nothing is forwarded to Google.** A Nest Audio (cast firmware
3.78.540761) boots from cold and answers voice queries entirely locally, with
every Google hostname either answered from disk or refused. No passthrough
tunnels, no allowlisted upstream hosts.

Tested on two speakers, 2026-12-12/13. Google-facing connections were needed
only during two brief capture windows, and are not needed in steady state.

## What is actually required

Four things, none of which the upstream Nest Mini project needed:

1. **An NTP server on the proxy host.** A Nest has no battery-backed clock.
2. **`data/native-template.bin`** — one captured Google voice reply, used as the
   frame template for every local reply. Upstream needed this too.
3. **`data/cast-baseconfig.bin`** — one captured Cast configuration response,
   replayed on every boot. This was the hard one.
4. **`data/offline-account-ids.json`** — for the local OAuth token reply.
   Upstream's mechanism, which we initially skipped.

Plus the host-side plumbing in `jetson.md`: DNS rewrites scoped to the speaker,
a MAC-based WAN block, and `iptables` REDIRECT of the speaker's 443/80.

## The boot sequence, and where it breaks

A cold Nest will not accept a voice query until it has, in order:

| Step | Needs | If it fails |
| --- | --- | --- |
| NTP time | chrony on the proxy host | every TLS handshake fails — "can't connect to the internet" |
| connectivity check | local 204 | retries `generate_204` every ~3 s |
| Cast base config | stored copy replayed | "Hm. Something went wrong" / "Sorry, something is not right" |
| Assistant (S3) | local endpoint + template | no spoken reply |

Everything else it attempts — push registration, update checks, metrics, the
pinned control-plane hosts — can fail indefinitely and it does not care.

The crucial asymmetry: **a running speaker tolerates failures that a booting
speaker will not.** A speaker initialised through a Google window keeps working
offline for as long as it stays powered, which made early results look better
than they were. The state does not survive a power cycle.

## Problems, in the order we hit them

### The speaker bypassed DNS over IPv6

The AdGuard rewrites were scoped by client IPv4 address, so the speaker simply
used IPv6 and reached Google directly. Fixed with a LuCI firewall rule matching
the **MAC**, which covers both families. A source-IPv4 rule does not.

### Certificates rejected after a reboot — no clock

The speaker accepted the forged eMudhra chain, then after a reboot rejected the
identical chain with `certificate_unknown`.

The diagnosis that settled it: dump the leaf certificate from a known-good
proxy and the failing one and `diff` the two. Only serial, validity dates and
signature differed, so the certificate was not the variable. `uptime` in
`eureka_info` showed a recent reboot.

A Nest has no RTC. It resolves `time.google.com`, which the AdGuard rewrite
sweeps up and points at the proxy host, and sends NTPv3 there. With nothing
listening on UDP 123 it never gets a clock, so every certificate falls outside
its validity window. chrony with `allow <lan>/24` and `local stratum 10` fixed
it. The second directive is required, or chrony will not answer clients until
it has synced upstream itself.

Side effect worth knowing: the speaker now depends on the proxy host for time.

### Certificate pinning on part of the control plane

`play.googleapis.com`, `homeplatformmesh-pa.googleapis.com` and
`www.googleapis.com` reject the forged chain (`unknown ca`, or disconnecting
mid-handshake). They cannot be intercepted, and because we cannot decrypt them
we cannot reverse-engineer them either — the `app/bootstrap.py` approach used
for `googleoauthtoken` is unavailable.

During template capture this blocks everything: the speaker retries
`play.googleapis.com` indefinitely and never opens the Assistant stream. Raw
TCP passthrough (`PASSTHROUGH_HOSTS`) solves it for the capture window.

In steady state they turn out to be **tolerated**. Both speakers fail these
hosts constantly and work fine.

### Cast base config — the actual blocker

`clients3.google.com/cast/chromecast/device/baseconfig`, answered with 503,
stops a rebooted speaker dead.

It returns ~620 KB of protobuf wrapping JSON: Cast receiver flags, player
versions, per-device-type defaults. Google's global configuration, not
per-device data, so a captured copy replays fine. The request carries device
identity (model, firmware, serial) but the response appears not to depend on it.

mitmproxy already records every flow to `data/nest-traffic.mitm`, so no new
capture plumbing was needed — `app/capture_baseconfig.py` just reads it back.

Two fetches by the same device differ by ~17 bytes, so something inside varies.
Replaying a snapshot works anyway.

## Dead ends and negative results

**Blackholing pinned hosts does not help.** The theory was that a client might
treat a certificate error as a fault worth retrying forever, but a refused
connection as "offline, carry on degraded". `BLACKHOLE_HOSTS` routes them to
`127.0.0.1:1` so the connection dies before any certificate is sent. The Nest
Audio treats both identically. The option is kept for other devices.

**Passthrough is not required.** It looked required for a long time, because
every test of it coincided with `baseconfig` also failing. Once `baseconfig`
was served locally, `PASSTHROUGH_ALWAYS=0` worked.

**A stale `BLACKHOLE_HOSTS` line silently defeats a passthrough test**, since
blackhole is checked first. This cost an hour: a passthrough test "failed"
while the hosts were still being blackholed.

**`tools.google.com` is a red herring.** It had the highest retry count among
blocked hosts, but its path is `/service/update2` — the Omaha firmware update
check. Correctly refused. Host counts alone are misleading; always group by
host **and path**.

**The token bootstrap was not the problem.** Worth fixing regardless — it had
been failing closed with 503 — but the speaker never requested that path during
a failing boot.

## Diagnostic techniques that paid off

- **Diff the certificates** before assuming a certificate problem. Note that
  `grep 'subject=|issuer='` shows only the leaf; the chain needs
  `sed -n '/Certificate chain/,/^---/p'`.
- **Log the client address.** Several speakers share one proxy, and for most of
  this investigation the logs could not attribute a request to a device. Adding
  a `client` field to `nest_relay.py`'s log made the inventories trustworthy.
- **Inventory by host *and path*, filtered to one device:**

  ```sh
  docker compose -f compose.jetson.yml logs --no-log-prefix --since 10m nest-proxy \
    | grep '^{' \
    | jq -r --arg ip "$NEST_IP" \
        'select(.client==$ip and .kind=="upstream_blocked") | "\(.host)\t\(.path)"' \
    | sort | uniq -c | sort -rn
  ```

  Retry counts rank candidates: a host being hammered is one the device wants.
  When a change works, its count collapses.
- **Change one thing, then verify what the process actually parsed**, not what
  you put in `.env`:

  ```sh
  docker compose -f compose.jetson.yml exec nest-proxy \
    python -c "import nest_relay as n; print(n.UPSTREAM_ALLOW, n.PASSTHROUGH_ALWAYS, n.BLACKHOLE_HOSTS)"
  ```

  `env_file` is read at container creation, so `.env` edits need
  `up -d --force-recreate`, not `restart`.
- **Use the flow file.** mitmproxy's `-w` capture is a complete record; the
  base-config response was recoverable from it after the fact.

## Caveats

- Findings are specific to a Nest Audio on cast firmware **3.78.540761**. A
  different model or build may need a different set.
- The stored base config is a snapshot and is never refreshed. That is
  deliberate, but it means configuration drift at Google is invisible.
- Keeping the speaker off updates is what preserves the eMudhra hole. The
  firmware blocklist is enforced even for `UPSTREAM_ALLOW` entries, but the
  real protection is the router's MAC-based WAN block.
- Capture windows are the only time anything reaches Google, and passthrough
  tunnels during those windows are opaque. Check `has_update: false` first and
  keep them short.
- Two speakers shared one template and one base config without trouble. A third
  device of a different model might not.
