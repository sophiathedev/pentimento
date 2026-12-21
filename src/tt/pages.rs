use std::ptr::NonNull;
use std::slice;

use super::Bucket;

const MIN_BYTES: usize = 32 * 1024 * 1024;

pub(super) struct PageBuckets {
    buckets: NonNull<Bucket>,
    count: usize,
    #[cfg(target_os = "linux")]
    mapping: NonNull<libc::c_void>,
    #[cfg(target_os = "linux")]
    mapping_bytes: usize,
}

// SAFETY: The mapping is owned exclusively. Bucket access follows the normal slice borrow rules.
unsafe impl Send for PageBuckets {}
unsafe impl Sync for PageBuckets {}

impl PageBuckets {
    pub(super) fn new(count: usize) -> Option<Self> {
        let bytes = count.checked_mul(size_of::<Bucket>())?;
        if !(MIN_BYTES..=isize::MAX as usize).contains(&bytes) {
            return None;
        }
        Self::allocate(count, bytes)
    }

    pub(super) fn as_slice(&self) -> &[Bucket] {
        // SAFETY: The zero-filled mapping holds count valid buckets for the lifetime of self.
        unsafe { slice::from_raw_parts(self.buckets.as_ptr(), self.count) }
    }

    pub(super) fn as_mut_slice(&mut self) -> &mut [Bucket] {
        // SAFETY: We exclusively borrow the complete bucket range.
        unsafe { slice::from_raw_parts_mut(self.buckets.as_ptr(), self.count) }
    }

    #[cfg(target_os = "linux")]
    fn allocate(count: usize, bytes: usize) -> Option<Self> {
        const GIB: usize = 1024 * 1024 * 1024;
        if bytes.is_multiple_of(GIB)
            && let Some(mapping) = linux_map(bytes, libc::MAP_HUGETLB | libc::MAP_HUGE_1GB)
        {
            return Some(Self {
                buckets: mapping.cast(),
                count,
                mapping,
                mapping_bytes: bytes,
            });
        }
        let alignment =
            std::fs::read_to_string("/sys/kernel/mm/transparent_hugepage/hpage_pmd_size")
                .ok()
                .and_then(|size| size.trim().parse::<usize>().ok())
                .filter(|&size| size.is_power_of_two() && size >= align_of::<Bucket>())
                .unwrap_or(2 * 1024 * 1024);
        if bytes < alignment {
            return None;
        }
        let mapping_bytes = bytes.checked_add(alignment)?;
        let mapping = linux_map(mapping_bytes, 0)?;
        let base = mapping.as_ptr().cast::<u8>();
        let offset = base.align_offset(alignment);
        // SAFETY: offset is smaller than the reserved alignment slack.
        let start = unsafe { base.add(offset) };
        // SAFETY: The aligned range belongs to this mapping. Failure leaves ordinary pages.
        unsafe { libc::madvise(start.cast(), bytes, libc::MADV_HUGEPAGE) };
        Some(Self {
            // SAFETY: start is within the nonnull mapping.
            buckets: unsafe { NonNull::new_unchecked(start.cast()) },
            count,
            mapping,
            mapping_bytes,
        })
    }

    #[cfg(windows)]
    fn allocate(count: usize, bytes: usize) -> Option<Self> {
        Some(Self {
            buckets: windows::allocate(bytes)?.cast(),
            count,
        })
    }
}

#[cfg(target_os = "linux")]
fn linux_map(bytes: usize, flags: libc::c_int) -> Option<NonNull<libc::c_void>> {
    // SAFETY: The mapping has no file backing and requires no user-supplied address.
    let mapping = unsafe {
        libc::mmap(
            std::ptr::null_mut(),
            bytes,
            libc::PROT_READ | libc::PROT_WRITE,
            libc::MAP_PRIVATE | libc::MAP_ANONYMOUS | flags,
            -1,
            0,
        )
    };
    if mapping == libc::MAP_FAILED {
        return None;
    }
    NonNull::new(mapping).or_else(|| {
        // SAFETY: mmap succeeded, but address zero cannot be used for a Rust slice.
        unsafe { libc::munmap(mapping, bytes) };
        None
    })
}

impl Drop for PageBuckets {
    fn drop(&mut self) {
        // SAFETY: Only this owner releases the original region.
        #[cfg(target_os = "linux")]
        unsafe {
            libc::munmap(self.mapping.as_ptr(), self.mapping_bytes);
        }
        #[cfg(windows)]
        unsafe {
            use windows_sys::Win32::System::Memory::{MEM_RELEASE, VirtualFree};
            VirtualFree(self.buckets.as_ptr().cast(), 0, MEM_RELEASE);
        }
    }
}

#[cfg(windows)]
mod windows {
    use std::ffi::c_void;
    use std::ptr::{NonNull, null, null_mut};
    use std::sync::Mutex;

    use windows_sys::Win32::Foundation::{CloseHandle, ERROR_SUCCESS, GetLastError};
    use windows_sys::Win32::Security::{
        AdjustTokenPrivileges, LUID_AND_ATTRIBUTES, LookupPrivilegeValueA, SE_PRIVILEGE_ENABLED,
        TOKEN_ADJUST_PRIVILEGES, TOKEN_PRIVILEGES, TOKEN_QUERY,
    };
    use windows_sys::Win32::System::Memory::{
        GetLargePageMinimum, MEM_COMMIT, MEM_LARGE_PAGES, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc,
    };
    use windows_sys::Win32::System::Threading::{GetCurrentProcess, OpenProcessToken};

    pub(super) fn allocate(bytes: usize) -> Option<NonNull<c_void>> {
        // SAFETY: GetLargePageMinimum has no caller preconditions.
        let minimum = unsafe { GetLargePageMinimum() };
        if minimum == 0 || !bytes.is_multiple_of(minimum) {
            return None;
        }

        // Serialise temporary changes to the process token across TT allocations.
        static PRIVILEGE: Mutex<()> = Mutex::new(());
        let _guard = PRIVILEGE.lock().ok()?;
        let mut token = null_mut();
        let mut luid = Default::default();
        // SAFETY: The outputs live across each call and only successful token opens need closing.
        unsafe {
            if LookupPrivilegeValueA(null(), c"SeLockMemoryPrivilege".as_ptr().cast(), &mut luid)
                == 0
                || OpenProcessToken(
                    GetCurrentProcess(),
                    TOKEN_ADJUST_PRIVILEGES | TOKEN_QUERY,
                    &mut token,
                ) == 0
            {
                return None;
            }
            let request = TOKEN_PRIVILEGES {
                PrivilegeCount: 1,
                Privileges: [LUID_AND_ATTRIBUTES {
                    Luid: luid,
                    Attributes: SE_PRIVILEGE_ENABLED,
                }],
            };
            let mut previous = TOKEN_PRIVILEGES::default();
            let mut required = 0;
            let enabled = AdjustTokenPrivileges(
                token,
                0,
                &request,
                size_of::<TOKEN_PRIVILEGES>() as u32,
                &mut previous,
                &mut required,
            ) != 0
                && GetLastError() == ERROR_SUCCESS;
            let memory = if enabled {
                VirtualAlloc(
                    null(),
                    bytes,
                    MEM_RESERVE | MEM_COMMIT | MEM_LARGE_PAGES,
                    PAGE_READWRITE,
                )
            } else {
                null_mut()
            };
            if previous.PrivilegeCount != 0 {
                AdjustTokenPrivileges(token, 0, &previous, 0, null_mut(), null_mut());
            }
            CloseHandle(token);
            NonNull::new(memory)
        }
    }
}
