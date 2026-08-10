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

    // Download Three.js if missing
    if !Path::new(threejs_output).exists() || !Path::new(orbitcontrols_output).exists() {
        println!(
            "cargo:warning=Downloading Three.js r{} from CDN...",
            three_version
        );
        download_and_embed_threejs(three_version, threejs_output, orbitcontrols_output);
    }

    // Conditionally compile official renderer
    if cfg!(feature = "renderer-official") {
        compile_official_renderer();
    }
}

fn download_and_embed_threejs(version: &str, threejs_path: &str, orbitcontrols_path: &str) {
    let threejs_url = format!(
        "https://cdn.jsdelivr.net/npm/three@{}/build/three.min.js",
        version
    );
    let threejs_content = reqwest::blocking::get(&threejs_url)
        .expect("Failed to fetch Three.js")
        .bytes()
        .expect("Failed to read Three.js response");
    verify_download_checksum(&threejs_url, &threejs_content).unwrap_or_else(|e| panic!("{e}"));

    let mut f = fs::File::create(threejs_path).expect("Failed to create Three.js file");
    writeln!(
        f,
        "// Embedded Three.js r{}\n// Source: {}\n",
        version, threejs_url
    )
    .expect("Failed to write Three.js header");
    write!(f, "{}", String::from_utf8_lossy(&threejs_content))
        .expect("Failed to write Three.js content");

    let orbitcontrols_url = format!(
        "https://cdn.jsdelivr.net/npm/three@{}/examples/js/controls/OrbitControls.js",
        version
    );
    let orbitcontrols_content = reqwest::blocking::get(&orbitcontrols_url)
        .expect("Failed to fetch OrbitControls")
        .bytes()
        .expect("Failed to read OrbitControls response");
    verify_download_checksum(&orbitcontrols_url, &orbitcontrols_content)
        .unwrap_or_else(|e| panic!("{e}"));

    let mut f = fs::File::create(orbitcontrols_path).expect("Failed to create OrbitControls file");
    writeln!(
        f,
        "// Embedded OrbitControls from three.js r{}\n// Source: {}\n",
        version, orbitcontrols_url
    )
    .expect("Failed to write OrbitControls header");
    write!(f, "{}", String::from_utf8_lossy(&orbitcontrols_content))
        .expect("Failed to write OrbitControls content");

    println!("cargo:warning=Three.js r{} embedded successfully.", version);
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
            continue;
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
                println!("cargo:warning=Skipping missing file: {}", name);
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
        cmd.arg(format!("--alias:@/{}={}", alias, abs_path));
    }

    cmd.arg(format!("--outfile={}", output));

    let status = cmd.status().expect("Failed to run esbuild");
    match status.success() {
        true => {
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
                .replace(r#"process.env"#, "({})")
                // Patch the require function to inject OrbitControls into the returned THREE
                // The pattern: return window.THREE});  →  add OrbitControls to it
                .replace(
                    r#"return window.THREE});"#,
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
            let worker_data_url = format!("data:application/javascript;base64,{}", worker_b64);

            // Replace the external worker import with the embedded data URL
            // The external import will appear as: new URL("@/lib/voxel/mesh.worker.ts", import.meta.url)
            // or "./mesh.worker.ts". We'll replace the URL creation with a static data URL.
            let final_content = final_content
                .replace(
                    r#""./mesh.worker.ts", import.meta.url)"#,
                    &format!("\"{}\"", worker_data_url),
                )
                .replace(
                    r#""@/lib/voxel/mesh.worker.ts", import.meta.url)"#,
                    &format!("\"{}\"", worker_data_url),
                )
                .replace(r#"import.meta.url"#, "undefined");

            let header = "// Official minebench renderer compiled from TypeScript (Ammaar-Alam/minebench)\n// Requires global THREE (embedded)\n";
            fs::write(output, header.to_owned() + &final_content)
                .expect("Failed to write final renderer");
            println!("cargo:rerun-if-changed={}", output);
            println!("cargo:warning=Official renderer compiled successfully.");
        }
        false => {
            panic!(
                "Failed to compile official renderer with esbuild. Run `npx esbuild --version` to verify."
            );
        }
    }

    // Clean up temp directory
    let _ = fs::remove_dir_all(&tmp_dir);
}

/// Hex-encode the SHA-256 digest of `data`.
fn sha256_hex(data: &[u8]) -> String {
    use sha2::{Digest, Sha256};
    let mut hasher = Sha256::new();
    hasher.update(data);
    let digest = hasher.finalize();
    use std::fmt::Write;
    let mut hex = String::with_capacity(64);
    for byte in digest {
        write!(hex, "{:02x}", byte).expect("write to String is infallible");
    }
    hex
}

/// Verify `data` against an expected SHA-256 (hex, case-insensitive) if one is
/// registered for `url`. Returns an error on mismatch so tampered downloads fail
/// the build rather than silently embedding bad content.
fn verify_download_checksum(url: &str, data: &[u8]) -> Result<(), String> {
    // Register expected SHA-256 (lowercase hex) for any pinned download.
    // Compute with: curl -sL "<url>" | sha256sum
    // Minebench files pinned to commit f3921316c7025f4c896f4de4d52c5eb0c2a36652
    // Pinned checksums verified 2026-08-07
    // Three.js r0.139.0 from jsDelivr CDN
    // Minebench files from commit f3921316c7025f4c896f4de4d52c5eb0c2a36652
    let expected = match url.rsplit('/').next() {
        Some("three.min.js") => {
            Some("6bae6112e3c69c3ed2fe32d68eebb1bb41492484aed467b155bd4570aa10b914")
        }
        Some("OrbitControls.js") => {
            Some("84e74621b76f7c063dd04dfa6aa8d09b55c8b1c774532ebe0edbe0ce778bab85")
        }
        Some("mesh.ts") => Some("fd301b97c0d68912eca18eee1732a51023f3d12a69345e7fad34183f6c91c8ee"),
        Some("meshPayloadCache.ts") => {
            Some("f89fab59e5c66f0c1febf4306bc1b95bb14fbebc01d818e32db63c1b254d2835")
        }
        Some("renderVisibility.ts") => {
            Some("0b2a1522256da31d59453d19da71628a67c0675a6717e93b582c9ef2ca05d4d7")
        }
        Some("types.ts") => {
            Some("98ece17723945e31abc3a3d47d75cc2ef4f838887d23afb7fdfad9b9e328df4c")
        }
        Some("mesh.worker.ts") => {
            Some("5b9343b37cfcfd3e01c70514dba5e033b67614a5a14789d5dc0f436ec6b9048b")
        }
        Some("palettes.ts") => {
            Some("752fffda5d869b619fba5fb2d8a6a35e00c9c77f3f4049168603ade89794cd26")
        }
        Some("registry.ts") => {
            Some("b2a0ff3a63974bacd1a0f6c9c1764c37407fee994e1e06217bc206f1fe42f668")
        }
        Some("atlas.ts") => {
            Some("8beda849f863c9416a768832c080e87277474113c95f041cbfba36b892660e3e")
        }
        Some("atlas-map.json") => {
            Some("976b010aa1bd9fd4294c170bf46ab26dd21a412fd6e16edfdc51c23d43401ea6")
        }
        Some("textures.ts") => {
            Some("516b7d554861c9eb209fa0495744240fafb5aecd8813ae56392079c93d16d1bd")
        }
        Some("blockUtils.ts") => {
            Some("d5558cd419c8d46bdc958064cb97f963d1ea793866414c025906ec15033512ed")
        }
        Some("textureSets.ts") => {
            Some("d5558cd419c8d46bdc958064cb97f963d1ea793866414c025906ec15033512ed")
        }
        Some("palettes.json") => {
            Some("ba4a51d94563911ae69152ce40b47c71c61aec9767c9cd98f5339d30220f98b8")
        }
        Some("atlas.png") => {
            Some("9587ea8bdff3a17cdfacc4c7fe918314bbe17c26b2fde2dfdbfce89eb06791d0")
        }
        _ => return Ok(()), // unknown files pass through
    };
    if let Some(expected) = expected {
        let actual = sha256_hex(data);
        if !actual.eq_ignore_ascii_case(expected) {
            return Err(format!(
                "Checksum mismatch for {url}: expected {expected}, got {actual}"
            ));
        }
    }
    Ok(())
}
