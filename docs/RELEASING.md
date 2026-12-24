# Releasing

1. On a branch: set `version` in `Cargo.toml` (`cargo check` updates `Cargo.lock`), and give the section in
   `CHANGELOG.md` the version and the date in place of "unreleased". Merge it.
2. Run the gates on that commit and wait for them: `ci`, `macos`, `arm-gate` and `fuzz` (Actions, "Run workflow"), and on an
   x86-64 machine with the corpus (docs/TESTING.md)
   ```sh
   for k in full silk silk-st hybrid trans audio api; do tools/enc_sweep.sh $k --both && tools/enc_sweep.sh $k --stock; done
   tools/enc_sweep.sh robust --long; tools/opusenc_sweep.sh full; tools/dec_sweep.sh
   ```
3. Tag it: `git tag -a v0.1.0 -m "oxopus 0.1.0" && git push origin v0.1.0`, on the merged commit of `main`. `release.yml` builds the tools and drafts the
   GitHub release.
4. `cargo publish` (needs a crates.io token; `cargo login`). **This cannot be undone**: a version can be yanked, not replaced.
5. Read the draft release and publish it.
