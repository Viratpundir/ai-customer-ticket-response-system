# Account Support Escalation Guide

**Document type:** Internal support knowledge article  
**Version:** 1.0  
**Applies to:** Synthetic Support Operations demo environment  
**Last reviewed:** 7 December 2026

## Purpose
Help support agents identify account issues that require specialist review and prepare a useful, safe escalation.

## Issues suitable for escalation
Route to account support or identity specialists when:
- The customer cannot access an account after the standard password-reset process.
- The account appears locked and approved recovery does not resolve it.
- The registered email or account ownership information needs an authorized change.
- Identity verification cannot be completed through the standard process.
- The customer reports suspicious sign-in activity or possible account takeover.
- Account records conflict or appear associated with the wrong customer.

Suspected account compromise, unauthorized access, or exposure of authentication secrets should be routed promptly through the organization's security incident process.

## Information to include
- Ticket ID.
- Customer or account reference from approved internal records.
- Concise description of the problem.
- Date and approximate time the issue occurred.
- Exact error text, with secrets and personal information removed.
- Troubleshooting steps completed and their results.
- Relevant system or audit-event reference, if available and authorized.
- Specific reason specialist action is required.

Never include passwords, one-time codes, reset links, session cookies, access tokens, private keys, or full payment credentials.

## Escalation workflow
1. Confirm the issue and acknowledge the customer.
2. Perform only first-line checks permitted by the relevant support guide.
3. Record the results clearly in the ticket.
4. Select the appropriate specialist queue or escalation category.
5. State what decision or action is needed from the receiving team.
6. Tell the customer the case has been referred only after the escalation has actually been submitted.
7. Keep ticket status and customer updates consistent with the actual workflow.

## Priority and urgency
Use the priority definitions configured in the organization's ticketing system. Do not invent response-time commitments or service-level agreements.

Treat suspected account compromise, unauthorized access, or exposure of authentication secrets as security-sensitive. Follow the established security incident process rather than handling it as an ordinary password-reset request.

If multiple customers are affected, note the known scope and link related tickets where supported. Do not claim a widespread incident without evidence.

## Escalation handoff template
**Reason for escalation:** [Brief issue summary]

**Ticket/account reference:** [Approved reference]

**Customer impact:** [What the customer cannot do]

**When it started:** [Date and approximate time]

**Error or evidence:** [Exact error text or approved event reference; redact secrets]

**Checks completed:**
- [Check and result]
- [Check and result]

**Action requested from specialist team:** [Specific review or action]

**Security concern:** [Yes/No; describe without including secrets]

## Suggested customer response
Hello,

Thank you for providing those details. The issue requires review by our specialist account-support team. I have documented the troubleshooting completed and the information needed for their investigation.

We will update you when we have a confirmed outcome. Please do not send your password, one-time verification codes, or reset links in your reply.

Regards,  
Support Team

## Escalation criteria
Escalate account lockouts unresolved by normal recovery, identity-verification failures, suspected account takeover, unauthorized access, conflicting account records, or account ownership changes requiring authorization.

## Search terms
account locked, account recovery, identity verification, account email change, suspicious login, account takeover, unauthorized access, account escalation
