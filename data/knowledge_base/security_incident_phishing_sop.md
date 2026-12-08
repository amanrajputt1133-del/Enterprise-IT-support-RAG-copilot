---
doc_id: sop_sec_005
title: Security Incident & Phishing Response SOP
category: security
os: all
department: secops
severity: critical
---

# Security Incident & Phishing Response SOP

## Immediate Containment for Suspected Phishing
If an employee clicked a suspicious link, downloaded an unknown attachment, or entered corporate credentials on an untrusted page:
1. **Do NOT delete the email.** Instruct the user to use the **Report Phishing** button or forward it as an attachment to `secops@enterprise.local`.
2. Disconnect the device from corporate Wi-Fi and VPN immediately if an executable or macro-enabled Office file was opened.
3. Revoke active Okta sessions and force an immediate password + MFA reset.

## Mandatory Immediate Human Escalation
Any suspected **ransomware**, **data breach**, **stolen corporate laptop**, or **active credential compromise** MUST be escalated immediately to **SecOps On-Call (Tier-3)** with severity `critical`. Automated self-service troubleshooting is not permitted for active security compromises.
