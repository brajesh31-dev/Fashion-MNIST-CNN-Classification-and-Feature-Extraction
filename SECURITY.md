# Security policy

This repository is an unreleased research prototype. Report vulnerabilities privately through GitHub private vulnerability reporting if enabled or through the maintainer's public profile. Do not post credentials, private images, or potentially malicious model artifacts publicly.

The browser runs inference locally with user-selected JSON and image files. It validates the tensor shapes, numerical ranges, class order and preprocessing metadata. These checks do not authenticate training provenance. Do not trust arbitrary checkpoints; obtain artifacts from a known experiment and compare hashes through a trusted channel. The browser limits file sizes and image dimensions, but these limits are not a complete defense against resource exhaustion.

Keep source notebooks without redistribution clearance, credentials, training outputs and private input images out of version control. The Python loader's safe mode is not a guarantee that untrusted model files are safe. Use a trusted checkpoint and isolated environment.

Dependency auditing and secret scanning are distinct. A passing pip-audit run does not establish absence of all vulnerabilities. No stable supported release or security certification is claimed.
