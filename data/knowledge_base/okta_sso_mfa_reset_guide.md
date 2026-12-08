---
doc_id: sop_iam_002
title: Okta SSO & MFA Device Reset Guide
category: identity
os: all
department: iam
severity: high
---

# Okta SSO & MFA Device Reset Guide

## Account Lockout After Failed Logins
If a user sees `Your account is locked` on `sso.enterprise.local`:
1. Wait 15 minutes for automatic soft-lock expiration, OR verify identity via the IT Self-Service Portal.
2. Confirm the user is not running an outdated Outlook or mobile Mail app with a cached old password, which triggers repeated lockouts.

## Lost Phone or New Okta Verify Device
1. Verify employee identity using manager approval or government photo ID over a live video call.
2. Navigate to **Okta Admin Console > Directory > People > [User] > More Actions > Reset Multifactor**.
3. Issue a temporary 24-hour bypass code if the user cannot enroll Okta Verify immediately.
4. Instruct the user to scan the new QR code in the **Okta Verify** mobile app and complete a test sign-in.

## Push Notification Not Arriving
1. Confirm **Background App Refresh** and **Notifications** are enabled for Okta Verify on iOS/Android.
2. Ask the user to tap **Enter a Code** on the login prompt and enter the 6-digit TOTP rolling code instead of waiting for Push.
3. Check that device clock synchronization is set to **Automatic**.

## Escalation Criteria
Escalate immediately to **IAM / SecOps** if the user reports receiving unexpected MFA push prompts they did not initiate.
