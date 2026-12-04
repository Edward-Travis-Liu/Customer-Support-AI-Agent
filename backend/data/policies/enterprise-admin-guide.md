---
title: Enterprise Admin Guide
doc_id: enterprise-admin-guide
tiers: [enterprise]
doc_type: guide
effective_date: 2026-08-20
---

# Enterprise Admin Guide

## Configuring SAML SSO

In Admin > Security > SSO, upload your identity provider metadata XML or enter the SSO URL and certificate. Test the connection with a non-admin account before enforcing SSO. Supported identity providers include Okta, Microsoft Entra ID and Google Workspace.

## SCIM provisioning

Enable SCIM in Admin > Security > Provisioning and copy the SCIM token into your identity provider. Users removed in the identity provider are deactivated in the product within 15 minutes, and their seats are released.

## Managing seats

Enterprise admins can add members up to the contracted seat count. Adding members beyond the contracted seats requires a contract amendment through the account manager.

## Audit logs

Audit logs record sign-ins, permission changes, exports and deletions. Export them as CSV from Admin > Compliance > Audit log, or stream them to a SIEM through the audit log API.
