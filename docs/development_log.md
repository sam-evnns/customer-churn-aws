### AWS Deployment — SSH Connectivity Troubleshooting

**Date:** December 27, 2026

**Problem:** Both browser-based EC2 Instance Connect and direct SSH connections failed.

**Root cause of direct SSH failure:** The EC2 security group contained an IPv6 inbound rule, while the client was attempting to connect using IPv4.

**Resolution:** Identified the client's public IPv4 address, removed the incompatible IPv6 rule, and created a new TCP port 22 inbound rule restricted to the client's IPv4 address using /32 CIDR notation.

**Result:** Successfully established an encrypted SSH connection to the Ubuntu EC2 instance without opening SSH access to the entire internet.

**Skills demonstrated:** Cloud networking, firewall configuration, SSH authentication, CIDR notation and infrastructure troubleshooting.