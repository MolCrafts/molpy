---
name: molpy-release
description: >-
  Bump the one version of molpy, rehearse a release, or publish it to crates.io, npm, PyPI and
  GitHub from master. Use when asked to bump the version, check packages, tag, or repair a
  partial release.
---

# Release molpy

One version and one tag cover the whole project. Releases come from `master` of
`MolCrafts/molpy`. The channels and their first setup are in
`docs/developer/release-process.md`.

## Stop where the request stops

| Request | Stop after |
|---|---|
| bump the version | step 2 |
| rehearse a release | step 4 |
| publish | step 6 |

Push nothing and create no `v*` tag before the user has confirmed the remote, the branch and
the version.

## Steps

1. Set `[workspace.package].version` in `Cargo.toml`, the same number in its
   `[workspace.dependencies]`, and in `crates/molrs-ffi`,
   `molpy`, `molwasm`, `molc` and `molcxx`: their own version and their pins of
   `molcrafts-molrs*`. Let cargo renew every committed `Cargo.lock`, and update the examples in
   `README.md` and `docs/` that name a version.
2. Run `scripts/check.sh repository`. It names every manifest that was left behind.
3. Run `scripts/check.sh wheel crate`. It looks at what would be published.
4. Start the workflow `release` by hand on the branch. That is a rehearsal and uploads nothing.
5. Bring the reviewed commit into `master` and wait until its run of `test.yml` has passed on
   every platform. The release reads that run.
6. Tag that commit with `vX.Y.Z` and push only the tag. Wait for `release.yml`, then install the
   crate, the npm package and a wheel, and look at the GitHub Release.

Report the tag, the commit and the state of each channel.

## Gotchas

- Every upload skips a version that the registry already has. Repair a partial release by
  running the workflow of the tag again; never move the tag.
- Because of that skip, a manifest with the old version publishes nothing and still reports
  success.
- Uploads use trusted publishing. No token belongs in a command, log or report.
