use std::path::Path;

/// Embeds net/vijo-op.nnue when it is present. Without it the engine uses
/// the hand-written evaluation.
fn main() {
    println!("cargo:rustc-check-cfg=cfg(has_net)");
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-changed=net/vijo-op.nnue");
    if Path::new("net/vijo-op.nnue").is_file() {
        println!("cargo:rustc-cfg=has_net");
    }
}
