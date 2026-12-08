---
doc_id: sop_cloud_006
title: AWS Production Access & Break-Glass Escalation SOP
category: cloud_access
os: all
department: cloud_platform
severity: high
---

# AWS Production Access & Break-Glass Escalation SOP

## Standard Read-Only AWS Access
1. Developers needing read-only staging or sandbox access should submit a request via the **Internal Access Portal** selecting role `AWS-Staging-ReadOnly`.
2. Standard SSO permissions sync within 15 minutes via Okta group membership.

## Production Admin & Break-Glass Access Policy
Direct **AWS Production Admin**, **prod database**, or **root/break-glass** access cannot be granted automatically by IT Helpdesk or the AI Copilot:
1. Every production elevation request requires **Engineering Manager approval** and a linked Jira change/incident ticket.
2. Temporary break-glass IAM sessions are limited to 2 hours and audited in CloudTrail.
3. Escalate all production access requests to **Cloud Platform & IAM On-Call** for human review.
