# Corporate VPN Troubleshooting Guide

**Document type:** Internal support knowledge article  
**Version:** 1.0  
**Applies to:** Synthetic Support Operations demo environment  
**Last reviewed:** 7 December 2026

## Purpose
Provide first-line checks for customers who cannot connect to the corporate VPN, experience repeated disconnections, or cannot reach internal resources after connecting.

## Information to collect
- Device operating system and version.
- VPN client name and version, if visible.
- Exact error message (or a screenshot with personal information hidden).
- Whether the issue affects one network or multiple networks.
- Approximate time the issue began.
- Whether other users at the same location are affected.

Never request a password, one-time code, private key, or secret VPN configuration.

## Basic connection checks
1. Confirm the device has internet access by opening an approved public website.
2. Check that the customer is using the organization's approved VPN client and profile.
3. Confirm device date, time, and time zone are correct.
4. Close and reopen the VPN client.
5. If organizational policy permits, restart the device.
6. Try again and record the exact error if it fails.

## Common symptoms

### VPN client cannot reach the gateway
Verify internet access without the VPN. Ask whether the customer is using restricted guest Wi-Fi. If permitted, test another trusted network. If the gateway remains unreachable, escalate with the gateway name, time, client version, and error text.

### Authentication fails
Confirm the organization account is being used and check whether sign-in to another approved service works. Ask whether multi-factor authentication appears and completes. Never request or record passwords or one-time codes. Escalate repeated failures to identity or VPN administration.

### VPN connects but internal resources do not load
Ask which internal application or hostname is unavailable and whether other internal resources work. Record the time and scope. Do not ask customers to change DNS, routing, firewall, or security settings unless an authorized IT procedure instructs them to do so. Escalate possible routing, DNS, access-policy, or service-side problems to network support.

### VPN disconnects repeatedly
Ask whether disconnections happen on one or multiple networks. Record approximate times and client messages. Note whether the device switches between Wi-Fi and wired/mobile networks. Escalate with client version, operating system, network type, and timestamps.

## Security and safety
- Never ask for VPN passwords, one-time codes, private keys, certificates, or secret configuration files.
- Do not recommend disabling endpoint protection, firewalls, or security controls.
- Do not recommend unapproved VPN clients.
- Do not promise a resolution time without confirmation.

## Suggested customer response
Hello,

I'm sorry you're having trouble connecting to the corporate VPN. Please confirm that your internet connection works without the VPN, then close and reopen the approved VPN client and try again.

If it still fails, please share the exact error message, your device operating system, VPN client version (if available), and whether the issue occurs on more than one network. Please do not send your password or authentication code.

Regards,  
Support Team

## Escalation criteria
Escalate if the gateway cannot be reached across working networks, authentication repeatedly fails, multiple internal resources remain unavailable, disconnections are frequent, or unauthorized access is suspected.

## Search terms
VPN not connecting, corporate VPN, VPN gateway unreachable, VPN authentication failed, VPN disconnects, internal application unavailable, remote access
