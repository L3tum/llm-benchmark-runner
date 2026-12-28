// SHA-256 verification helpers for pinned build-time downloads.
//
// This module is `include!`d verbatim into `build.rs` (a build script cannot
// depend on the crate being built), so it must stay dependency-light: only
// `sha2`, which is both a build-dependency and a regular dependency, is used.
// Unit tests here run via `cargo test` on the crate's test target.

/// Hex-encode the SHA-256 digest of `data`.
#[allow(dead_code)] // used by build.rs (via include!) and by the tests below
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
#[allow(dead_code)] // used by build.rs (via include!) and by the tests below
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

#[cfg(test)]
mod tests {
    use super::*;

    /// NIST test vector: SHA-256("abc").
    #[test]
    fn sha256_hex_matches_known_vector() {
        assert_eq!(
            sha256_hex(b"abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
    }

    /// A known-pinned filename whose bytes do not hash to the registered
    /// SHA-256 must be rejected — this is the comparison that makes
    /// corrupted-cache re-download (and tamper detection) work.
    #[test]
    fn checksum_mismatch_is_rejected() {
        let url = "https://cdn.jsdelivr.net/npm/three@0.139.0/build/three.min.js";
        let err = verify_download_checksum(url, b"definitely not three.min.js")
            .expect_err("mismatching bytes for a pinned file must be rejected");
        assert!(
            err.contains("Checksum mismatch"),
            "expected a mismatch error, got: {err}"
        );
    }

    /// Unknown filenames have no pinned checksum registered and pass through.
    #[test]
    fn unknown_file_passes_checksum_gate() {
        assert!(verify_download_checksum("https://example.com/some-file.txt", b"x").is_ok());
    }
}
