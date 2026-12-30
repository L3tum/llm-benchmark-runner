#![allow(
    clippy::assigning_clones,
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::format_push_string,
    clippy::missing_errors_doc,
    clippy::too_many_lines,
    clippy::items_after_statements,
    clippy::implicit_hasher,
    clippy::float_cmp,
    clippy::match_same_arms,
    clippy::unnecessary_wraps,
    clippy::similar_names,
    clippy::needless_pass_by_value,
    clippy::missing_panics_doc,
    clippy::ref_option,
    clippy::semicolon_if_nothing_returned,
    clippy::manual_let_else,
    clippy::trivially_copy_pass_by_ref,
    clippy::format_collect,
    clippy::return_self_not_must_use,
    clippy::map_unwrap_or,
    clippy::default_trait_access,
    clippy::comparison_chain,
    clippy::needless_continue,
    clippy::unused_self,
    clippy::struct_excessive_bools,
    clippy::no_effect_underscore_binding,
    clippy::case_sensitive_file_extension_comparisons
)]

// build.rs - Download and embed Three.js r184 + OrbitControls for offline use
//              Conditionally compile official minebench renderer (renderer-official feature)

use std::fs;
use std::io::Write;
use std::path::Path;
use std::process::Command;

fn main() {
    let three_version = "0.139.0";
    let orbitcontrols_output = "src/reports/templates/voxel-viewer-orbitcontrols.js";
    let threejs_output = "src/reports/templates/voxel-viewer-three.js";

    // Ensure the embedded Three.js artifacts are present and verified.
    // Cached copies are re-checked against their pinned SHA-256 on every
    // build (one hash over the file, no network); a missing or
    // checksum-invalid file triggers a re-download.
    ensure_threejs_artifacts(three_version, threejs_output, orbitcontrols_output);

    // Conditionally compile official renderer
    if cfg!(feature = "renderer-official") {
        compile_official_renderer();
    }
}

/// Ensure both embedded JS artifacts exist and match their pinned SHA-256.
fn ensure_threejs_artifacts(version: &str, threejs_path: &str, orbitcontrols_path: &str) {
    let threejs_url = format!("https://cdn.jsdelivr.net/npm/three@{version}/build/three.min.js");
    let orbitcontrols_url = format!(
        "https://cdn.jsdelivr.net/npm/three@{version}/examples/js/controls/OrbitControls.js"
    );
    download_or_verify_embedded(
        &threejs_url,
        threejs_path,
        &format!("// Embedded Three.js r{version}\n// Source: {threejs_url}\n\n"),
    );
    download_or_verify_embedded(
        &orbitcontrols_url,
        orbitcontrols_path,
        &format!(
            "// Embedded OrbitControls from three.js r{version}\n// Source: {orbitcontrols_url}\n\n"
        ),
    );

    println!("cargo:warning=Three.js r{version} embedded/verified successfully.");
}

/// Ensure `output_path` holds the verified download from `url` prefixed by
/// `header`.
///
/// Fast path (normal rebuilds): the cached file exists and its body
/// (everything after the header) still hashes to the pinned SHA-256 — one
/// sha256 over the cached file, no network.
/// Slow path (first build, or a cached file that no longer verifies):
/// download, verify, and write header + body. Previously any existing file
/// was trusted, so a corrupted or tampered embed survived every rebuild; a
/// cached file that fails re-verification is now treated as missing and
/// re-fetched, and a fresh download that fails verification aborts the build.
fn download_or_verify_embedded(url: &str, output_path: &str, header: &str) {
    let path = Path::new(output_path);
    if let Ok(cached) = fs::read(path)
        && let Some(body) = cached.strip_prefix(header.as_bytes())
    {
        match verify_download_checksum(url, body) {
            Ok(()) => {
                println!("cargo:warning=Verified cached {output_path} (checksum OK).");
                return;
            }
            Err(e) => println!(
                "cargo:warning=Cached {output_path} failed checksum re-verification ({e}) — re-downloading."
            ),
        }
    }

    let content = reqwest::blocking::get(url)
        .unwrap_or_else(|e| panic!("Failed to fetch {url}: {e}"))
        .bytes()
        .expect("Failed to read artifact response");
    verify_download_checksum(url, &content).unwrap_or_else(|e| panic!("{e}"));

    let mut f = fs::File::create(output_path).expect("Failed to create artifact file");
    f.write_all(header.as_bytes())
        .expect("Failed to write artifact header");
    f.write_all(&content)
        .expect("Failed to write artifact content");
}

/// Compile official minebench renderer from TypeScript (requires Node.js)
///
/// NOTE: This downloads source files from the minebench repo (Ammaar-Alam/minebench)
/// pinned to a specific commit SHA. The SHA is hardcoded in the files array below.
/// Update it to a newer commit when upgrading to a newer version of the renderer.
///
/// All files are verified against SHA-256 checksums in `verify_download_checksum()`.
/// Checksums were verified 2026-08-07 against commit f3921316c7025f4c896f4de4d52c5eb0c2a36652.
fn compile_official_renderer() {
    let output = "src/reports/templates/official-renderer.js";

    // Check for Node.js
    let which_node = Command::new("which").arg("node").output();
    match which_node {
        Ok(output) if output.status.success() => {}
        _ => panic!(
            "renderer-official requires Node.js. Please install Node.js 18+ and npm.\n\
             See https://nodejs.org/ for installation instructions."
        ),
    }

    // Create temp directory mirroring minebench repo structure
    let tmp_dir = std::env::temp_dir().join("minebench-renderer-build");
    fs::create_dir_all(&tmp_dir).expect("Failed to create temp build directory");
    fs::create_dir_all(tmp_dir.join("lib/voxel")).expect("Failed to create lib/voxel dir");
    fs::create_dir_all(tmp_dir.join("lib/blocks")).expect("Failed to create lib/blocks dir");
    fs::create_dir_all(tmp_dir.join("public/textures"))
        .expect("Failed to create public/textures dir");

    // Download all TypeScript files from minebench repo
    // Pinned to commit f3921316c7025f4c896f4de4d52c5eb0c2a36652 (latest on 2026-07-14)
    // Update this SHA when upgrading to a newer version of the minebench renderer.
    let files: [(&str, &str); 14] = [
        (
            "lib/voxel/mesh.ts",
            "https://raw.githubusercontent.com/Ammaar-Alam/minebench/f3921316c7025f4c896f4de4d52c5eb0c2a36652/lib/voxel/mesh.ts",
        ),
        (
            "lib/voxel/meshPayloadCache.ts",
            "https://raw.githubusercontent.com/Ammaar-Alam/minebench/f3921316c7025f4c896f4de4d52c5eb0c2a36652/lib/voxel/meshPayloadCache.ts",
        ),
        (
            "lib/voxel/renderVisibility.ts",
            "https://raw.githubusercontent.com/Ammaar-Alam/minebench/f3921316c7025f4c896f4de4d52c5eb0c2a36652/lib/voxel/renderVisibility.ts",
        ),
        (
            "lib/voxel/types.ts",
            "https://raw.githubusercontent.com/Ammaar-Alam/minebench/f3921316c7025f4c896f4de4d52c5eb0c2a36652/lib/voxel/types.ts",
        ),
        (
            "lib/voxel/mesh.worker.ts",
            "https://raw.githubusercontent.com/Ammaar-Alam/minebench/f3921316c7025f4c896f4de4d52c5eb0c2a36652/lib/voxel/mesh.worker.ts",
        ),
        (
            "lib/blocks/palettes.ts",
            "https://raw.githubusercontent.com/Ammaar-Alam/minebench/f3921316c7025f4c896f4de4d52c5eb0c2a36652/lib/blocks/palettes.ts",
        ),
        (
            "lib/blocks/registry.ts",
            "https://raw.githubusercontent.com/Ammaar-Alam/minebench/f3921316c7025f4c896f4de4d52c5eb0c2a36652/lib/blocks/registry.ts",
        ),
        (
            "lib/blocks/atlas.ts",
            "https://raw.githubusercontent.com/Ammaar-Alam/minebench/f3921316c7025f4c896f4de4d52c5eb0c2a36652/lib/blocks/atlas.ts",
        ),
        (
            "lib/blocks/atlas-map.json",
            "https://raw.githubusercontent.com/Ammaar-Alam/minebench/f3921316c7025f4c896f4de4d52c5eb0c2a36652/lib/blocks/atlas-map.json",
        ),
        (
            "lib/blocks/textures.ts",
            "https://raw.githubusercontent.com/Ammaar-Alam/minebench/f3921316c7025f4c896f4de4d52c5eb0c2a36652/lib/blocks/textures.ts",
        ),
        (
            "lib/blocks/blockUtils.ts",
            "https://raw.githubusercontent.com/Ammaar-Alam/minebench/f3921316c7025f4c896f4de4d52c5eb0c2a36652/lib/blocks/blockUtils.ts",
        ),
        (
            "lib/blocks/textureSets.ts",
            "https://raw.githubusercontent.com/Ammaar-Alam/minebench/f3921316c7025f4c896f4de4d52c5eb0c2a36652/lib/blocks/textureSets.ts",
        ),
        (
            "lib/blocks/palettes.json",
            "https://raw.githubusercontent.com/Ammaar-Alam/minebench/f3921316c7025f4c896f4de4d52c5eb0c2a36652/lib/blocks/palettes.json",
        ),
        (
            "public/textures/atlas.png",
            "https://raw.githubusercontent.com/Ammaar-Alam/minebench/f3921316c7025f4c896f4de4d52c5eb0c2a36652/public/textures/atlas.png",
        ),
    ];

    for (name, url) in files {
        let path = tmp_dir.join(name);
        if path.exists() {
            // Re-verify the cached copy against its pinned SHA-256 (one hash
            // over the file) instead of trusting it blindly: a corrupted
            // cache entry is re-downloaded rather than silently reused.
            let verified = fs::read(&path)
                .is_ok_and(|content| verify_download_checksum(url, &content).is_ok());
            if verified {
                continue;
            }
            println!(
                "cargo:warning=Cached {name} failed checksum re-verification — re-downloading."
            );
        }
        match reqwest::blocking::get(url) {
            Ok(resp) if resp.status().is_success() => {
                let content = resp.bytes().unwrap_or_default();
                if let Err(err) = verify_download_checksum(url, &content) {
                    panic!("{err}");
                }
                fs::write(&path, content).expect("Failed to write file");
            }
            _ => {
                println!("cargo:warning=Skipping missing file: {name}");
            }
        }
    }

    println!("cargo:warning=Compiling official renderer with esbuild...");

    // Build esbuild command with aliases for all path imports
    let mut cmd = Command::new("npx");
    cmd.arg("--yes")
        .arg("esbuild")
        .arg(tmp_dir.join("lib/voxel/mesh.ts"))
        .arg("--bundle")
        .arg("--minify")
        .arg("--external:three")
        .arg("--external:@/lib/voxel/mesh.worker.ts")
        .arg("--format=iife")
        .arg("--global-name=createVoxelViewer");

    let aliases = [
        "lib/voxel/mesh",
        "lib/voxel/meshPayloadCache",
        "lib/voxel/renderVisibility",
        "lib/voxel/types",
        "lib/blocks/palettes",
        "lib/blocks/registry",
        "lib/blocks/atlas",
        "lib/blocks/atlas-map.json",
        "lib/blocks/textures",
        "lib/blocks/blockUtils",
        "lib/blocks/textureSets",
        "lib/blocks/palettes.json",
    ];
    for alias in &aliases {
        // Determine correct extension for the alias
        let abs_path = if alias.ends_with(".json") {
            format!("{}/{}", tmp_dir.display(), alias)
        } else {
            format!("{}/{}.ts", tmp_dir.display(), alias)
        };
        cmd.arg(format!("--alias:@/{alias}={abs_path}"));
    }

    cmd.arg(format!("--outfile={output}"));

    let status = cmd.status().expect("Failed to run esbuild");
    if status.success() {
        let content = fs::read_to_string(output).expect("Failed to read bundled renderer");

        // Post-process: the esbuild IIFE runtime throws "Dynamic require of 'three' not supported"
        // because there's no real `require` in the browser. Replace the runtime check with
        // a no-op that returns the global THREE.
        let final_content = content
            // Replace the IIFE runtime error with returning global THREE
            .replace(
                r#"throw Error('Dynamic require of "'+e+'" is not supported')"#,
                "return window.THREE",
            )
            // Replace Node.js process.env with an empty object
            .replace(r"process.env", "({})")
            // Patch the require function to inject OrbitControls into the returned THREE
            // The pattern: return window.THREE});  →  add OrbitControls to it
            .replace(
                r"return window.THREE});",
                "return window.THREE.OrbitControls=window.THREE.OrbitControls,window.THREE});",
            );

        // Read the Web Worker file and embed it as a base64 data URL
        let worker_path = tmp_dir.join("lib/voxel/mesh.worker.ts");
        let worker_content = fs::read_to_string(&worker_path).unwrap_or_else(|_| {
            println!("cargo:warning=Web Worker file missing, stubbing with empty worker");
            "self.onmessage = function() {};".to_string()
        });
        use base64::Engine;
        let worker_b64 =
            base64::engine::general_purpose::STANDARD.encode(worker_content.as_bytes());
        let worker_data_url = format!("data:application/javascript;base64,{worker_b64}");

        // Replace the external worker import with the embedded data URL
        // The external import will appear as: new URL("@/lib/voxel/mesh.worker.ts", import.meta.url)
        // or "./mesh.worker.ts". We'll replace the URL creation with a static data URL.
        let final_content = final_content
            .replace(
                r#""./mesh.worker.ts", import.meta.url)"#,
                &format!("\"{worker_data_url}\""),
            )
            .replace(
                r#""@/lib/voxel/mesh.worker.ts", import.meta.url)"#,
                &format!("\"{worker_data_url}\""),
            )
            .replace(r"import.meta.url", "undefined");

        let header = "// Official minebench renderer compiled from TypeScript (Ammaar-Alam/minebench)\n// Requires global THREE (embedded)\n";
        fs::write(output, header.to_owned() + &final_content)
            .expect("Failed to write final renderer");
        println!("cargo:rerun-if-changed={output}");
        println!("cargo:warning=Official renderer compiled successfully.");
    } else {
        panic!(
            "Failed to compile official renderer with esbuild. Run `npx esbuild --version` to verify."
        );
    }

    // Clean up temp directory
    let _ = fs::remove_dir_all(&tmp_dir);
}

// SHA-256 verification helpers (`sha256_hex`, `verify_download_checksum`) live
// in `src/checksum.rs`, included verbatim here because a build script cannot
// depend on the crate being built. The same code is unit-tested via the
// crate's `cargo test` target.
include!("src/checksum.rs");
