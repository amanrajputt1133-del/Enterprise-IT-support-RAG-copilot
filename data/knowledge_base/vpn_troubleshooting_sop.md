---
doc_id: sop_vpn_001
title: Enterprise VPN Troubleshooting SOP (AnyConnect & GlobalProtect)
category: network
os: all
department: network_ops
severity: high
---

# Enterprise VPN Troubleshooting SOP

## Common Symptoms
Users report VPN connection drops every 10–15 minutes, `Error 412: The remote peer is no longer responding`, or inability to resolve internal `*.corp.internal` hostnames after connecting.

## Step 1: Verify Local Network & Captive Portal
1. Confirm the endpoint is not behind a hotel or airport captive portal by opening `http://neverssl.com` in a browser.
2. Disconnect from mobile hotspots temporarily if dual-VPN or IPv6 carrier-grade NAT is active.
3. Run `ping vpn-gw.enterprise.local` to verify basic reachability.

## Step 2: Reset VPN Client Cache (Windows)
1. Close Cisco AnyConnect / GlobalProtect completely from the system tray.
2. Open PowerShell as Administrator and flush DNS and Winsock state:
   - `ipconfig /flushdns`
   - `Restart-Service Dnscache`
3. Delete stale client profile cache under `%LOCALAPPDATA%\Cisco\Cisco AnyConnect Secure Mobility Client\preferences.xml`.
4. Reopen the VPN client and authenticate via Okta SSO.

## Step 3: Reset VPN Client Cache (macOS)
1. Quit the VPN client from the menu bar.
2. Open Terminal and run `sudo killall -HUP mDNSResponder` to flush macOS DNS cache.
3. Verify no conflicting third-party VPN profiles exist in **System Settings > VPN**.

## Escalation Criteria
Escalate to **Network Ops (Tier-2)** if:
- Error 412 persists across two different Wi-Fi networks.
- Certificate validation fails with `Untrusted Server Certificate`.
- Internal DNS fails for all users in a regional office.
