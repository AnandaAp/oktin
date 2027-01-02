//! Read-only weight mappings. Releasing a tensor requires two separate hints:
//! the virtual mapping first, then the clean backing pages on Linux.
use super::AdviceHint;
use memmap2::Mmap;
#[cfg(unix)]
use memmap2::{Advice, UncheckedAdvice};
use std::{fs::File, io};

/// One-pass resident loaders can skip layer prefetch when conserving host memory.
/// Set OKTIN_RELEASE_WEIGHTS=0 to retain the host cache for repeated loads.
pub fn release_weights_enabled() -> bool {
    cfg!(all(target_os = "linux", target_pointer_width = "64"))
        && std::env::var_os("OKTIN_RELEASE_WEIGHTS").as_deref() != Some(std::ffi::OsStr::new("0"))
}

#[derive(Debug)]
pub(crate) struct WeightMap {
    pub(crate) mmap: Mmap,
    #[cfg(all(target_os = "linux", target_pointer_width = "64"))]
    file: Option<File>,
}

impl WeightMap {
    pub(crate) fn new(mmap: Mmap, file: File) -> Self {
        #[cfg(not(all(target_os = "linux", target_pointer_width = "64")))]
        drop(file);
        Self {
            mmap,
            // Retain the original inode even if the cache path is replaced.
            #[cfg(all(target_os = "linux", target_pointer_width = "64"))]
            file: release_weights_enabled().then_some(file),
        }
    }

    pub(crate) fn raw_slice(&self, offset: usize, len: usize) -> Option<&[u8]> {
        let end = offset.checked_add(len)?;
        self.mmap.get(offset..end)
    }

    pub(crate) fn advise_random(&self) -> io::Result<()> {
        #[cfg(unix)]
        {
            self.mmap.advise(Advice::Random)
        }
        #[cfg(not(unix))]
        {
            Ok(())
        }
    }

    pub(crate) fn advise(&self, offset: usize, len: usize, hint: AdviceHint) -> io::Result<()> {
        let pages = self.advise_mapping(offset, len, hint)?;
        #[cfg(all(target_os = "linux", target_pointer_width = "64"))]
        if let (Some(file), Some(range)) = (&self.file, pages) {
            release_file_pages(file, range)?;
        }
        #[cfg(not(all(target_os = "linux", target_pointer_width = "64")))]
        let _ = pages;
        Ok(())
    }

    /// Return the exact range of discarded PTEs for optional file release.
    pub(crate) fn advise_mapping(
        &self,
        offset: usize,
        len: usize,
        hint: AdviceHint,
    ) -> io::Result<Option<std::ops::Range<usize>>> {
        let len = len.min(self.mmap.len().saturating_sub(offset));
        if len == 0 {
            return Ok(None);
        }
        #[cfg(unix)]
        match hint {
            AdviceHint::Sequential => self
                .mmap
                .advise_range(Advice::Sequential, offset, len)
                .map(|_| None),
            AdviceHint::WillNeed => self
                .mmap
                .advise_range(Advice::WillNeed, offset, len)
                .map(|_| None),
            AdviceHint::DontNeed => {
                let Some(range) = interior_pages(offset, len, page_size()) else {
                    return Ok(None);
                };
                // SAFETY: this mapping is read-only and the range was clamped above.
                unsafe {
                    self.mmap.unchecked_advise_range(
                        UncheckedAdvice::DontNeed,
                        range.start,
                        range.len(),
                    )?
                };
                Ok(Some(range))
            }
        }
        #[cfg(not(unix))]
        {
            let _ = hint;
            Ok(None)
        }
    }
}

#[cfg(unix)]
fn page_size() -> usize {
    static PAGE: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *PAGE.get_or_init(|| {
        unsafe extern "C" {
            fn getpagesize() -> std::ffi::c_int;
        }
        // SAFETY: this libc query has no arguments or side effects.
        let size = unsafe { getpagesize() };
        usize::try_from(size)
            .ok()
            .filter(|n| *n > 0)
            .unwrap_or(4096)
    })
}

// A zero-length POSIX_FADV_DONTNEED would also discard later tensors.
#[cfg(any(unix, test))]
fn interior_pages(offset: usize, len: usize, page: usize) -> Option<std::ops::Range<usize>> {
    let end = offset.checked_add(len)? / page * page;
    let start = offset.div_ceil(page).checked_mul(page)?;
    (start < end).then_some(start..end)
}

#[cfg(all(target_os = "linux", target_pointer_width = "64"))]
fn release_file_pages(file: &File, range: std::ops::Range<usize>) -> io::Result<()> {
    use std::{ffi::c_int, os::fd::AsRawFd};
    // Linux UAPI asm/fcntl.h. The s390x ABI differs from asm-generic.
    const POSIX_FADV_DONTNEED: c_int = if cfg!(target_arch = "s390x") { 6 } else { 4 };
    unsafe extern "C" {
        fn posix_fadvise(fd: c_int, offset: i64, len: i64, advice: c_int) -> c_int;
    }
    // SAFETY: off_t is 64-bit on these targets. The original descriptor is
    // live and the nonempty range is wholly inside its read-only mapping.
    let rc = unsafe {
        posix_fadvise(
            file.as_raw_fd(),
            range.start as i64,
            range.len() as i64,
            POSIX_FADV_DONTNEED,
        )
    };
    if rc != 0 {
        let err = io::Error::from_raw_os_error(rc);
        static WARN: std::sync::Once = std::sync::Once::new();
        WARN.call_once(|| eprintln!("Oktin: weight file cache release unavailable ({err})"));
        return Err(err);
    }
    Ok(())
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn interior_skips_boundary_pages_and_empty_ranges() {
        for page in [4096, 16384, 65536] {
            assert_eq!(interior_pages(0, page, page), Some(0..page));
            assert_eq!(interior_pages(1, 3 * page, page), Some(page..3 * page));
            assert_eq!(
                interior_pages(page, 2 * page - 1, page),
                Some(page..2 * page)
            );
            assert_eq!(
                interior_pages(page - 1, page + 1, page),
                Some(page..2 * page)
            );
            assert_eq!(interior_pages(0, 0, page), None);
            assert_eq!(interior_pages(1, page, page), None);
            assert_eq!(interior_pages(page, page - 1, page), None);
            assert_eq!(interior_pages(usize::MAX - 1, 2, page), None);
        }
    }

    #[cfg(unix)]
    #[test]
    fn advice_clamps_ranges_and_preserves_a_reread() {
        let n = page_size();
        let data = vec![0x34; 4 * n];
        let path = std::env::temp_dir().join(format!("oktin-mmap-advice-{}", std::process::id()));
        std::fs::write(&path, &data).unwrap();
        let file = File::open(&path).unwrap();
        // SAFETY: this test owns an immutable temporary file.
        let mmap = unsafe { Mmap::map(&file).unwrap() };
        let map = WeightMap::new(mmap, file);
        assert_eq!(
            map.advise_mapping(1, usize::MAX, AdviceHint::DontNeed)
                .unwrap(),
            Some(n..4 * n)
        );
        for hint in [
            AdviceHint::Sequential,
            AdviceHint::WillNeed,
            AdviceHint::DontNeed,
        ] {
            assert_eq!(map.advise_mapping(data.len(), 0, hint).unwrap(), None);
            assert_eq!(map.advise_mapping(1, n - 1, hint).unwrap(), None);
        }
        map.advise(1, usize::MAX, AdviceHint::DontNeed).unwrap();
        assert_eq!(map.mmap[..], data);
        std::fs::remove_file(path).unwrap();
    }

    #[cfg(all(target_os = "linux", target_pointer_width = "64"))]
    #[test]
    fn release_targets_original_inode_after_file_replacement() {
        use std::{fs, os::unix::fs::MetadataExt};
        let path = std::env::temp_dir().join(format!("oktin-advice-{}", std::process::id()));
        let bytes = vec![42u8; 4 * page_size()];
        fs::write(&path, &bytes).unwrap();
        let file = File::open(&path).unwrap();
        let ino = file.metadata().unwrap().ino();
        // SAFETY: the original data remains immutable throughout the test.
        let mmap = unsafe { Mmap::map(&file).unwrap() };
        let map = WeightMap::new(mmap, file);
        fs::remove_file(&path).unwrap();
        fs::write(&path, [1u8; 100]).unwrap();
        if release_weights_enabled() {
            assert_eq!(map.file.as_ref().unwrap().metadata().unwrap().ino(), ino);
        } else {
            assert!(map.file.is_none())
        }
        assert_ne!(fs::metadata(&path).unwrap().ino(), ino);
        let range = map
            .advise_mapping(1, usize::MAX, AdviceHint::DontNeed)
            .unwrap()
            .unwrap();
        assert_eq!(range, page_size()..4 * page_size());
        map.advise(1, usize::MAX, AdviceHint::DontNeed).unwrap();
        assert_eq!(&map.mmap[..], &bytes);
        fs::remove_file(&path).unwrap();
    }
}
