---
doc_id: sop_sw_004
title: Microsoft Outlook & Exchange Sync Troubleshooting Guide
category: software
os: windows
department: workplace_apps
severity: medium
---

# Microsoft Outlook & Exchange Sync Troubleshooting Guide

## Symptoms
Outlook displays `Disconnected`, `Updating Inbox`, or fails to send/receive messages while Exchange Online / Outlook Web Access (`outlook.office.com`) works normally.

## Step 1: Verify Connectivity & Disable Offline Mode
1. Check the bottom status bar in Outlook; if **Working Offline** is shown, go to **Send/Receive > Work Offline** to toggle back online.
2. Confirm the user's session in Outlook Web Access works to isolate client vs. mailbox issues.

## Step 2: Rebuild Corrupt OST Cache
1. Close Outlook completely and verify `OUTLOOK.EXE` is not running in Task Manager.
2. Open `Control Panel > Mail (Microsoft Outlook) > Data Files` and note the `.ost` file location under `%LOCALAPPDATA%\Microsoft\Outlook\`.
3. Rename the `.ost` file to `.ost.bak` (do not delete until sync completes).
4. Reopen Outlook; a fresh `.ost` cache will rebuild from Exchange Online automatically.

## Step 3: Clear Office Credential Manager Tokens
1. Open **Windows Credential Manager > Windows Credentials**.
2. Remove entries starting with `MicrosoftOffice16_Data:ADAL` or `msteams`.
3. Relaunch Outlook and sign in with Okta SSO.

## Escalation Criteria
Escalate to **Messaging / Workplace Apps (Tier-2)** if mailbox size exceeds 98 GB quota or shared mailbox permissions fail to propagate after 2 hours.
