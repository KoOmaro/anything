//! The speech engine is C++, and on Linux it would have the programs ask
//! the system for its C++ library: one more thing a system has to have,
//! and in a version no older than the one of the machine that built the
//! programs. Until now they asked for the C library alone. So that this
//! stays so, the C++ library is made part of the programs: the linker is
//! shown a folder that holds only the static one, before it comes to the
//! folders of the system. Where the compiler has no static one, the
//! programs are built as they would be without this, and it is said.

use std::path::{Path, PathBuf};
use std::process::Command;

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-env-changed=CXX");
    println!("cargo:rerun-if-env-changed=ANYTHING_SHARED_CXX");
    let set = |name: &str| std::env::var(name).unwrap_or_default();
    if std::env::var_os("CARGO_FEATURE_SPEECH").is_none()
        || set("CARGO_CFG_TARGET_OS") != "linux"
        || set("CARGO_CFG_TARGET_ENV") != "gnu"
        || std::env::var_os("ANYTHING_SHARED_CXX").is_some()
    {
        return;
    }
    let compiler = std::env::var_os("CXX").unwrap_or_else(|| "c++".into());
    // A compiler that has none answers with the bare name.
    let library = Command::new(&compiler)
        .arg("-print-file-name=libstdc++.a")
        .output()
        .ok()
        .map(|output| PathBuf::from(String::from_utf8_lossy(&output.stdout).trim()))
        .filter(|path| path.is_absolute() && path.is_file());
    let Some(library) = library else {
        println!(
            "cargo:warning=no static C++ library found with {}: the programs will need \
             libstdc++.so.6 where they run",
            Path::new(&compiler).display()
        );
        return;
    };
    let folder = PathBuf::from(std::env::var_os("OUT_DIR").expect("OUT_DIR")).join("cxx");
    let copy = folder.join("libstdc++.a");
    let made = std::fs::create_dir_all(&folder).and_then(|()| {
        // What is there goes first, whatever it is: nothing is ever
        // written through a link, least of all one to the library itself.
        match std::fs::remove_file(&copy) {
            Err(e) if e.kind() != std::io::ErrorKind::NotFound => return Err(e),
            _ => {}
        }
        std::fs::copy(&library, &copy).map(drop)
    });
    match made {
        Ok(()) => println!("cargo:rustc-link-search=native={}", folder.display()),
        Err(e) => println!("cargo:warning=cannot set the static C++ library up: {e}"),
    }
}
