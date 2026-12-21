use std::arch::x86_64::{__cpuid, _pext_u64};
use std::sync::OnceLock;

const INTEL: [u32; 3] = [
    u32::from_le_bytes(*b"Genu"),
    u32::from_le_bytes(*b"ineI"),
    u32::from_le_bytes(*b"ntel"),
];
const AMD: [u32; 3] = [
    u32::from_le_bytes(*b"Auth"),
    u32::from_le_bytes(*b"enti"),
    u32::from_le_bytes(*b"cAMD"),
];

fn fast_family(vendor: [u32; 3], signature: u32) -> bool {
    let base = (signature >> 8) & 0xf;
    let family = if base == 0xf {
        base + ((signature >> 20) & 0xff)
    } else {
        base
    };
    matches!((vendor, family), (INTEL, 6) | (AMD, 0x19 | 0x1a))
}

#[inline]
pub(super) fn available() -> bool {
    static FAST: OnceLock<bool> = OnceLock::new();
    *FAST.get_or_init(|| {
        if !std::is_x86_feature_detected!("bmi2") {
            return false;
        }
        // SAFETY: CPUID is available on x86-64.
        #[allow(unused_unsafe, reason = "older nightlies declare __cpuid unsafe")]
        let (vendor, cpu) = unsafe { (__cpuid(0), __cpuid(1)) };
        // A guest's CPUID can describe an emulated CPU with different instruction timing.
        cpu.ecx & (1 << 31) == 0 && fast_family([vendor.ebx, vendor.edx, vendor.ecx], cpu.eax)
    })
}

#[inline]
#[target_feature(enable = "bmi2")]
fn files<const OUTER: u32, const INNER: u32, const THIRD: u32, const MODEL: bool>(
    bits: u64,
) -> u32 {
    const A_FILE: u64 = 0x0101_0101_0101_0101;
    let outer = _pext_u64(bits, A_FILE << OUTER) as u8;
    let inner = _pext_u64(bits, A_FILE << INNER) as u8;
    let third = if MODEL {
        _pext_u64(bits, A_FILE << THIRD) as u8
    } else {
        0
    };
    u32::from_le_bytes([outer, inner, third, 0])
}

#[target_feature(enable = "bmi2")]
pub(super) fn file_bands<const MODEL: bool>(player: u64, opponent: u64) -> [(u32, u32); 2] {
    [
        (
            files::<0, 1, 2, MODEL>(player),
            files::<0, 1, 2, MODEL>(opponent),
        ),
        (
            files::<7, 6, 5, MODEL>(player),
            files::<7, 6, 5, MODEL>(opponent),
        ),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cpu_dispatch_keeps_older_amd_on_the_portable_path() {
        for (signature, fast) in [
            (0x0080_0f00, false),
            (0x00a0_0f00, true),
            (0x00b0_0f00, true),
        ] {
            assert_eq!(fast_family(AMD, signature), fast);
        }
        assert!(fast_family(INTEL, 0x0003_06c0));
        assert!(!fast_family([0; 3], 0x0003_06c0));
    }

    #[test]
    fn extractor_packs_model_and_ordering_files_like_the_portable_path() {
        if !std::is_x86_feature_detected!("bmi2") {
            return;
        }
        fn check<const MODEL: bool>(player: u64, opponent: u64) {
            let expected = [
                (
                    super::super::files::<0, 1, 2, MODEL>(player),
                    super::super::files::<0, 1, 2, MODEL>(opponent),
                ),
                (
                    super::super::files::<7, 6, 5, MODEL>(player),
                    super::super::files::<7, 6, 5, MODEL>(opponent),
                ),
            ];
            // SAFETY: The test checked BMI2 before exercising individual file bands.
            assert_eq!(unsafe { file_bands::<MODEL>(player, opponent) }, expected);
        }
        for index in 0..64 {
            let bits = 1u64 << index;
            check::<true>(bits, !bits);
            check::<false>(bits, !bits);
        }
    }
}
