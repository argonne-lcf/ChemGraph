# Gaussian licensing precautions

Gaussian is commercial software from Gaussian, Inc. The terms that apply are
set by the license the user's site or group holds, not by ChemGraph. This page
lists precautions for agents; it is not legal advice. When a step's
permissibility depends on the license, stop and ask the user.

## Access

- Use only a Gaussian installation that the user says they are entitled to run
  on the current machine. A site license usually covers specific machines or
  sites, not cloud instances, containers, or personal computers.
- HPC centers usually restrict Gaussian to members of a Unix group. If `g16`
  exists but fails with a permission or license error, report that the user may
  need to request access from the facility. Do not retry under another account,
  change group membership or file permissions, or use `sg`/`newgrp` to get
  around the check.
- Never download, install, build, or copy Gaussian binaries, utilities, or
  installation directories. Do not copy them into a run directory, a container
  image, an artifact, a shared folder, or another machine. Run the installed
  executable in place.

## Data handling

- Inputs, logs, checkpoints, and formatted checkpoints the user produced are the
  user's data and may be moved with their results. Keep them in locations other
  users cannot read unless the user asks otherwise.
- Do not copy license files, installation paths with embedded license data,
  or Gaussian's own documentation or basis-set library files into outputs.

## Reporting and publication

- Report the Gaussian revision printed in the log (for example `G16 Rev. C.02`)
  with every result, and point the user to the citation that the log prints for
  that revision.
- Some Gaussian licenses restrict publishing performance or timing comparisons
  with other programs. Before preparing benchmark or speed comparisons for
  publication, remind the user to check their license terms.
