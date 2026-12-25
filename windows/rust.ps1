# Builds the Rust programs (oxopus, opus1) with MSVC into the folder build.sh made, then zips it.
# Run on Windows from the repository root.
param([Parameter(Mandatory)][string]$Out)
$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $true
$target = 'x86_64-pc-windows-msvc'
rustup update stable --no-self-update   # opus1 needs Rust 1.98
rustup default stable
$env:RUSTFLAGS = '-C target-feature=+crt-static'   # no Visual C++ runtime to install
cargo build --release --target $target --features devtools --bin appbench --bin bench --bin flacbench
cargo build --release --target $target --locked --manifest-path tools/cmp_opus1/Cargo.toml
$r = "target/$target/release"
Copy-Item "$r/appbench.exe" "$Out/bin/enc_oxopus.exe"
Copy-Item "$r/bench.exe" "$Out/bin/dec_oxopus.exe"
Copy-Item "$r/flacbench.exe" "$Out/bin/dec_flac_oxopus.exe"
Copy-Item "tools/cmp_opus1/$r/cmp_opus1.exe" "$Out/bin/"
Compress-Archive -Path $Out -DestinationPath opus-bench-windows.zip -Force
