---
doc_id: sop_hw_003
title: Windows BitLocker Recovery Key & TPM Troubleshooting SOP
category: hardware
os: windows
department: endpoint
severity: high
---

# Windows BitLocker Recovery Key & TPM Troubleshooting SOP

## Trigger Conditions
A Windows 11 laptop boots to the blue **BitLocker Recovery** screen asking for a 48-digit recovery key after a BIOS/UEFI firmware update, docking station change, or motherboard service.

## Step 1: Retrieve the 48-Digit Recovery Key
1. Open **Microsoft Intune Admin Center > Devices > Windows > [Hostname] > Recovery keys** (or Active Directory `msFVE-RecoveryInformation`).
2. Match the **Key ID** (first 8 characters shown on the laptop screen) with the stored Key ID in Intune.
3. Verify the employee's identity before reading the 48-digit recovery key aloud or sending it via verified out-of-band Slack/SMS.

## Step 2: Prevent Repeated BitLocker Prompts
1. Once signed into Windows, open an elevated Command Prompt or PowerShell.
2. Check TPM status by running `manage-bde -status C:` and `Get-Tpm`.
3. Suspend protection before pending BIOS updates: `Suspend-BitLocker -MountPoint "C:" -RebootCount 1`.
4. Reboot and verify Windows boots cleanly without prompting again.

## Escalation Criteria
Escalate to **Endpoint Engineering (Tier-2)** if:
- No matching Key ID exists in Intune or Active Directory.
- `Get-Tpm` reports `TpmReady: False` or `TPM hardware failure`.
