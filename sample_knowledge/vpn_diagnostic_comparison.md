# Synthetic Demonstration: Comparing VPN Failure Scope

This fictional diagnostic guide is for a demonstration environment. It does not authorize network changes or represent a real company's network policy.

## Record a comparison, not a guessed cause

Collect the approved VPN client version, operating system, exact error text, approximate time, and whether the client reports disconnected or connected. Distinguish a client connection failure from an application failure after connection.

## Gateway connection versus internal application

If approved public internet access works but the VPN cannot reach its gateway, record the gateway name from the approved client profile and whether the same symptom occurs on another permitted trusted network. A different result is useful evidence of network scope, not proof of a firewall defect.

If the VPN reports connected but one internal application is unavailable, compare that application with another approved internal resource. Record the unavailable hostname and whether the second resource works. If multiple resources fail, include that scope in the network-support handoff. Do not assert that DNS, routing, or the server is the cause without diagnostic confirmation.

## Authentication versus transport

A displayed authentication rejection should be routed with the error category and whether another approved service accepts the account. A connection timeout without an authentication prompt is not evidence that the password is wrong. Record whether MFA was presented and completed, without recording codes.

## Escalation boundaries

Send repeatable comparison results to the authorized network or identity team. Do not disable firewalls, endpoint protection, certificate checks, or MFA. Do not change DNS, routes, or gateway settings without an authorized procedure. Do not promise an outage diagnosis or restoration time.
