---
title: Pro Guide - Integrations and Automations
doc_id: pro-integrations-guide
tiers: [pro, enterprise]
doc_type: guide
effective_date: 2026-08-20
---

# Pro Guide: Integrations and Automations

## Connecting Slack

Go to Settings > Integrations > Slack and click Connect. Choose the Slack channel for each project. Notifications include task assignments, due-date reminders and comments that mention a user.

## Connecting GitHub

Go to Settings > Integrations > GitHub, install the Orbitly GitHub app on the repositories you want, and link a repository to a project. Mentioning a task ID like ORB-123 in a pull request title links the pull request to that task.

## Automation rules

Pro workspaces can create up to 50 automation rules; Enterprise workspaces have no limit. A rule has a trigger (for example, task moved to Done) and an action (for example, notify a channel). Rules run within 1 minute of the trigger.

## API access

Pro and Enterprise workspaces can create personal API tokens under Settings > API. The API rate limit is 100 requests per minute on Pro and 1,000 on Enterprise.
