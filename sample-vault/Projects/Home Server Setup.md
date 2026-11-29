---
title: Home Server Setup
tags: [project, tech, homelab]
created: 2026-08-15
---
# Home Server Setup

A small fanless mini PC in the hallway cupboard runs file sync, a photo library and the backups.

## Hardware
- 4 core low-power CPU, 16 GB RAM
- 1 TB NVMe for the system and apps
- Two 4 TB disks in a mirror for data

## Backups
The rule is 3-2-1: three copies, two kinds of media, one off-site. Nightly snapshots run at 02:30.
An encrypted copy goes to an external disk that lives at my sister's flat; we swap it every first
weekend of the month. Restore was last tested on 2026-10-04 and took 40 minutes for 120 GB.

## Network
The server has a fixed address of 192.168.1.20. Only the sync port is open on the local network.
Nothing is exposed to the internet; remote access goes through a VPN on the router.

## Next steps
- [ ] Replace the UPS battery (it is from 2021)
- [ ] TODO: write down the disk serial numbers in this note
