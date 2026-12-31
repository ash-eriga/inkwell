//! Compute-capability tier classification for runtime kernel dispatch.

use super::DeviceInfo;

/// GPU architecture tier derived from [`DeviceInfo::compute_capability`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum ArchTier {
    /// Pascal (`sm_61` and earlier).
    Pascal61,
    /// Turing (`sm_70..=sm_79`).
    Turing75,
    /// Ampere (`sm_80..=sm_88`).
    Ampere80_86,
    /// Ada Lovelace / Hopper (`sm_89..=sm_99`).
    Ada89,
    /// Blackwell (`sm_100+`, e.g. `sm_120`).
    Blackwell120,
}

impl DeviceInfo {
    /// Classify this device's compute capability `(major, minor)` into an [`ArchTier`].
    #[must_use]
    pub const fn arch_tier(&self) -> ArchTier {
        let cc = self.compute_capability.0 * 10 + self.compute_capability.1;
        match cc {
            0..=69 => ArchTier::Pascal61,
            70..=79 => ArchTier::Turing75,
            80..=88 => ArchTier::Ampere80_86,
            89..=99 => ArchTier::Ada89,
            _ => ArchTier::Blackwell120,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{ArchTier, DeviceInfo};

    fn info(major: i32, minor: i32) -> DeviceInfo {
        DeviceInfo {
            name: String::new(),
            total_mem: 0,
            free_mem: 0,
            sm_count: 10,
            compute_capability: (major, minor),
        }
    }

    #[test]
    fn classifies_supported_compute_capabilities() {
        assert_eq!(info(6, 1).arch_tier(), ArchTier::Pascal61);
        assert_eq!(info(7, 5).arch_tier(), ArchTier::Turing75);
        assert_eq!(info(8, 0).arch_tier(), ArchTier::Ampere80_86);
        assert_eq!(info(8, 6).arch_tier(), ArchTier::Ampere80_86);
        assert_eq!(info(8, 9).arch_tier(), ArchTier::Ada89);
        assert_eq!(info(9, 0).arch_tier(), ArchTier::Ada89);
        assert_eq!(info(12, 0).arch_tier(), ArchTier::Blackwell120);
        assert!(ArchTier::Pascal61 < ArchTier::Turing75);
        assert!(ArchTier::Turing75 < ArchTier::Ampere80_86);
        assert!(ArchTier::Ampere80_86 < ArchTier::Ada89);
        assert!(ArchTier::Ada89 < ArchTier::Blackwell120);
    }
}
