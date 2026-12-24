//! The window's plane's ring (`direct`): where the presented surface lies in no memory a compositor
//! can import (on the Vulkan platform every surface is in the runtime's own device images), the
//! frame is copied on the GPU into one of a small ring of exported surfaces, and the plane shows
//! that. One GPU copy a frame, no readback and no copy over a network. The surfaces are made only
//! where a peer was asked for (`REIMS_VGPU_WINDOW_EXPORT`), so nothing changes otherwise.
//!
//! **Linear.** `new_exported_surface` makes a linear image, the `LINEAR` modifier the compositor
//! lists; a tiled modifier is not asked for, as rt's surface spec names none.
//!
//! **Never block the guest.** A slot is free once the route no longer holds its [`DisplayHold`]
//! (the compositor released it). With no slot free the frame is skipped (counted); the guest's
//! present is answered as a draw's is.
//!
//! **A finished frame.** The copy is committed after every write of the guest's surface (the
//! present waits for them as a draw does), and is waited for before the plane shows its slot, so
//! the compositor reads a slot only once the GPU has finished writing it.
//!
//! Part of this file is new for the corona fork of Reims (GPL-2.0-or-later OR LGPL-3.0-or-later,
//! as the crate).

use std::sync::Arc;

use reims_vgpu_vulkan::core::platform::Platform;
use reims_vgpu_vulkan::core::platform::device::GpuDevice as _;
use reims_vgpu_vulkan::core::platform::resource::{
    SurfaceDesc, SurfaceHandle, SurfaceMemory, SurfacePlaneDesc,
};
use reims_vgpu_vulkan::core::raise::OnFault;
use reims_vgpu_window::direct::{PlaneLayout, XRGB8888};

use super::DisplayHold;
use crate::entry::no_catch;

/// How many surfaces the ring keeps: one shown, one the compositor may still read, one to write.
const SLOTS: usize = 5;

/// `ShaderRead | ShaderWrite | RenderTarget | PixelFormatView`.
const USAGE: u64 = 1 | 2 | 4 | 16;

/// The DRM format a ring surface of Metal pixel format `format` is shown as, where there is one:
/// `MTLPixelFormatBGRA8Unorm` (80) and its sRGB form (81) are `XRGB8888` in memory (the bytes
/// are the same), `RGBA8Unorm` (70) and its sRGB form (71) `XBGR8888`.
pub(crate) fn drm_format(format: u64) -> Option<reims_vgpu_window::direct::Fourcc> {
    match format {
        80 | 81 => Some(XRGB8888),
        70 | 71 => Some(u32::from_le_bytes(*b"XB24")),
        _ => None,
    }
}

/// Keys of the ring's slots: above any a texture's own plane names.
static KEYS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1 << 62);

/// A CPU mapping of a slot, for the stamp (`REIMS_VGPU_WINDOW_EXPORT_STAMP`): each frame's number
/// written into the slot's first two pixels once its draw is done, so a peer can tell a frame
/// rewritten while it was shown (a tear) and a frame that went backwards (stale) from the pixels.
pub(crate) struct StampMap(*mut u8, usize);

// SAFETY: a shared mapping of a dma-buf, written by one thread a frame, read by the peer.
unsafe impl Send for StampMap {}
// SAFETY: as above.
unsafe impl Sync for StampMap {}

impl StampMap {
    fn of(file: &std::os::fd::OwnedFd, bytes: usize) -> Option<StampMap> {
        use std::os::fd::AsFd as _;
        reims_vgpu_vulkan::os::map_shared(file.as_fd(), bytes).map(|at| StampMap(at, bytes))
    }

    /// Writes frame `n` into the first 8 bytes.
    pub(crate) fn write(&self, n: u64) {
        // SAFETY: the mapping is at least 8 bytes and page-aligned.
        unsafe { self.0.cast::<u64>().write_volatile(n) };
    }
}

impl Drop for StampMap {
    fn drop(&mut self) {
        reims_vgpu_vulkan::os::unmap(self.0, self.1);
    }
}

/// Whether frames are stamped (a test's check, not for a user).
pub(crate) fn stamping() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("REIMS_VGPU_WINDOW_EXPORT_STAMP").is_some())
}

/// One exported surface of the ring.
pub(crate) struct Slot<P: Platform> {
    /// The surface's texture, which a copy writes.
    pub(crate) texture: P::Texture,
    /// Its memory, whose file the compositor imports.
    pub(crate) memory: Arc<dyn SurfaceMemory>,
    /// Its key, as a candidate's.
    pub(crate) key: u64,
    /// Its life: the slot holds the one strong reference.
    pub(crate) life: Arc<()>,
    /// What the route holds while the compositor may read the slot: the slot is free when it is the
    /// only holder left.
    pub(crate) hold: Arc<DisplayHold>,
    /// Its buffer's layout.
    pub(crate) layout: PlaneLayout,
    /// Its stamp's mapping, where frames are stamped.
    pub(crate) map: Option<StampMap>,
}

/// The ring, for one size of frame.
pub(crate) struct Ring<P: Platform> {
    /// The frame's size in pixels.
    pub(crate) size: (u64, u64),
    /// Its Metal pixel format.
    #[expect(dead_code, reason = "the ring's surfaces' format, for its logs")]
    pub(crate) format: u64,
    /// The slots.
    pub(crate) slots: Vec<Slot<P>>,
    /// Where the next search for a free slot starts, so the slots take turns.
    next: usize,
}

impl<P: Platform> Ring<P> {
    /// A ring of surfaces of `size` on `device`; `None` where the platform makes any not.
    pub(crate) fn make(device: &P::Device, size: (u64, u64), format: u64) -> Option<Ring<P>> {
        let fourcc = drm_format(format)?;
        let plane = SurfacePlaneDesc {
            pixel_format: format,
            width: size.0,
            height: size.1,
            usage: USAGE,
            rows_below: 0,
        };
        let planes = [plane];
        let desc = SurfaceDesc {
            handle: SurfaceHandle::DmaBuf,
            pitch_multiple: 64,
            start_multiple: 1,
            planes: &planes,
        };
        let (width, height) = (u32::try_from(size.0).ok()?, u32::try_from(size.1).ok()?);
        let mut slots = Vec::with_capacity(SLOTS);
        for _ in 0..SLOTS {
            let made = no_catch(device.new_exported_surface(OnFault::Die, &desc))?;
            let texture = made.planes.into_iter().next()?;
            let pitch = made.memory.layout().first()?.row_pitch;
            let layout = PlaneLayout::single(
                fourcc,
                0,
                (width, height),
                (0, u32::try_from(pitch).ok()?),
            );
            let map = if stamping() {
                let exported = made.memory.export().ok()?;
                StampMap::of(&exported.fd, usize::try_from(exported.allocation_size).ok()?)
            } else {
                None
            };
            slots.push(Slot {
                texture,
                memory: made.memory,
                key: KEYS.fetch_add(1, std::sync::atomic::Ordering::Relaxed),
                life: Arc::new(()),
                hold: Arc::new(DisplayHold::of_no_block()),
                layout,
                map,
            });
        }
        Some(Ring {
            size,
            format,
            slots,
            next: 0,
        })
    }

    /// The index of a slot no one holds, taking turns; `None` where all are shown or awaited.
    pub(crate) fn free(&mut self) -> Option<usize> {
        let n = self.slots.len();
        let at = (0..n)
            .map(|i| (self.next + i) % n)
            .find(|&i| Arc::strong_count(&self.slots[i].hold) == 1)?;
        self.next = (at + 1) % n;
        Some(at)
    }
}
