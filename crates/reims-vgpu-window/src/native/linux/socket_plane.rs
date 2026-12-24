//! A plane whose compositor is a peer on a unix socket: the window's presented surface goes to another process as a dma-buf, with
//! the same explicit-sync timelines the Wayland plane ([`super::plane`]) hands a compositor, and the window's own draw stays as the
//! fallback while no peer is there. Made instead of the Wayland plane where `REIMS_VGPU_WINDOW_EXPORT` names a socket path
//! ([`plane_of`]).
//!
//! **Why.** The route that shows a surface's dma-buf on the compositor ([`crate::direct`]) already exports everything a second
//! process needs. This lets such a process, for example one that shows each guest window's rectangle of the screen as a window of
//! the host's own, be that "compositor": it imports the dma-buf, crops it as it likes, and gives the buffer back. Nothing is copied.
//!
//! **Protocol** (one `SOCK_SEQPACKET` datagram a message, little endian, descriptors in `SCM_RIGHTS`). The window listens on the path;
//! one peer at a time; a peer that stops reading (its socket full) or goes is let go of, and the window takes its own draw again.
//! - peer to window, once on connecting, `HELLO`: `u32 tag=1, u32 version=1, u32 major, u32 minor, u32 n`, then `n` times
//!   `u32 fourcc, u32 0, u64 modifier`: the DRM node (major, minor) of the GPU the peer's compositor composites on (the same answer
//!   the Wayland plane takes from dma-buf feedback) and the formats and modifiers it imports. It is the plane's feedback.
//! - window to peer, after `HELLO`: `TIMELINE` (`u32 tag=10`) with one fd: the acquire timeline. Then for each buffer imported
//!   (replayed, same ids, to a peer that comes later): `BUFFER` (`u32 tag=11, id, fourcc, planes, width, height, pad; u64 modifier;
//!   4 x (u32 offset, u32 pitch)`) with two fds: the dma-buf and the buffer's release timeline.
//! - window to peer, per show: `SHOW` (`u32 tag=12, id, width, height, pad; u64 acquire_point, release_point`): the buffer is ready at
//!   the acquire point of the acquire timeline; the peer signals the release point of that buffer's release timeline when it reads the
//!   buffer no more. `DETACH` (`u32 tag=13`): show nothing. `FORGET` (`u32 tag=14, id`): the buffer is let go of.
//!
//! Nothing here waits: every call is a non-blocking socket call, and an answer not there is `Pending`.

use std::fs::File;
use std::io;
use std::os::fd::{AsRawFd, BorrowedFd, FromRawFd, OwnedFd, RawFd};
use std::sync::Arc;
use std::task::Poll;

use super::syncobj::{Timeline, render_node_of};
use crate::direct::{
    BufferId, DirectPlane, Feedback, Fourcc, MAX_PLANES, PlaneLayout, Taken, Tranche,
};

const HELLO: u32 = 1;
const TIMELINE: u32 = 10;
const BUFFER: u32 = 11;
const SHOW: u32 = 12;
const DETACH: u32 = 13;
const FORGET: u32 = 14;

/// The variable that names the socket.
pub(crate) const EXPORT_VAR: &str = "REIMS_VGPU_WINDOW_EXPORT";

/// A buffer imported: its dma-buf, layout, release timeline and last release point.
struct Buffer {
    file: OwnedFd,
    layout: PlaneLayout,
    release: Timeline,
    point: u64,
}

/// The peer: its socket, and what its hello said.
struct Peer {
    fd: OwnedFd,
}

pub(crate) struct SocketPlane {
    listener: OwnedFd,
    peer: Option<Peer>,
    feedback: Option<Feedback>,
    node: Option<Arc<File>>,
    acquire: Option<(Timeline, u64)>,
    buffers: Vec<Option<Buffer>>,
    serial: u64,
}

fn put_u32(out: &mut Vec<u8>, v: u32) {
    out.extend_from_slice(&v.to_le_bytes());
}
fn put_u64(out: &mut Vec<u8>, v: u64) {
    out.extend_from_slice(&v.to_le_bytes());
}
fn u32_at(b: &[u8], at: usize) -> Option<u32> {
    Some(u32::from_le_bytes(b.get(at..at + 4)?.try_into().ok()?))
}
fn u64_at(b: &[u8], at: usize) -> Option<u64> {
    Some(u64::from_le_bytes(b.get(at..at + 8)?.try_into().ok()?))
}

/// One message with `fds`, without waiting.
fn send(fd: RawFd, bytes: &[u8], fds: &[RawFd]) -> io::Result<()> {
    let mut control = vec![0_u8; unsafe { libc::CMSG_SPACE((4 * fds.len()) as u32) } as usize];
    let mut iov = libc::iovec {
        iov_base: bytes.as_ptr() as *mut _,
        iov_len: bytes.len(),
    };
    // SAFETY: a zeroed msghdr is valid; the pointers below outlive the call.
    let mut msg: libc::msghdr = unsafe { std::mem::zeroed() };
    msg.msg_iov = &mut iov;
    msg.msg_iovlen = 1;
    if !fds.is_empty() {
        msg.msg_control = control.as_mut_ptr().cast();
        msg.msg_controllen = control.len() as _;
        // SAFETY: the control buffer is CMSG_SPACE of the descriptors.
        unsafe {
            let c = libc::CMSG_FIRSTHDR(&msg);
            (*c).cmsg_level = libc::SOL_SOCKET;
            (*c).cmsg_type = libc::SCM_RIGHTS;
            (*c).cmsg_len = libc::CMSG_LEN((4 * fds.len()) as u32) as _;
            std::ptr::copy_nonoverlapping(
                fds.as_ptr().cast::<u8>(),
                libc::CMSG_DATA(c),
                4 * fds.len(),
            );
        }
    }
    // SAFETY: a connected socket and a message built above.
    let n = unsafe { libc::sendmsg(fd, &msg, libc::MSG_DONTWAIT | libc::MSG_NOSIGNAL) };
    if n < 0 { Err(io::Error::last_os_error()) } else { Ok(()) }
}

/// One datagram, without waiting: `Ok(None)` where there is none, `Err` where the peer is gone.
fn recv(fd: RawFd) -> io::Result<Option<Vec<u8>>> {
    let mut buf = vec![0_u8; 4096];
    let mut control = vec![0_u8; 64];
    let mut iov = libc::iovec {
        iov_base: buf.as_mut_ptr().cast(),
        iov_len: buf.len(),
    };
    // SAFETY: as in `send`.
    let mut msg: libc::msghdr = unsafe { std::mem::zeroed() };
    msg.msg_iov = &mut iov;
    msg.msg_iovlen = 1;
    msg.msg_control = control.as_mut_ptr().cast();
    msg.msg_controllen = control.len() as _;
    // SAFETY: as in `send`.
    let n = unsafe { libc::recvmsg(fd, &mut msg, libc::MSG_DONTWAIT | libc::MSG_CMSG_CLOEXEC) };
    if n < 0 {
        let e = io::Error::last_os_error();
        return if e.kind() == io::ErrorKind::WouldBlock { Ok(None) } else { Err(e) };
    }
    if n == 0 {
        return Err(io::ErrorKind::UnexpectedEof.into());
    }
    // A hello carries no descriptors; any that came are closed by taking them.
    // SAFETY: descriptors the kernel just made for this process.
    unsafe {
        let mut c = libc::CMSG_FIRSTHDR(&msg);
        while !c.is_null() {
            if (*c).cmsg_level == libc::SOL_SOCKET && (*c).cmsg_type == libc::SCM_RIGHTS {
                let count = ((*c).cmsg_len as usize - libc::CMSG_LEN(0) as usize) / 4;
                for i in 0..count {
                    let p = libc::CMSG_DATA(c).cast::<RawFd>().add(i);
                    drop(OwnedFd::from_raw_fd(p.read_unaligned()));
                }
            }
            c = libc::CMSG_NXTHDR(&msg, c);
        }
    }
    buf.truncate(n as usize);
    Ok(Some(buf))
}

/// A hello's feedback, `None` where the message is not one.
fn parse_hello(b: &[u8]) -> Option<Feedback> {
    if u32_at(b, 0)? != HELLO || u32_at(b, 4)? != 1 {
        return None;
    }
    let device = (u32_at(b, 8)?, u32_at(b, 12)?);
    let n = u32_at(b, 16)? as usize;
    let mut formats = Vec::new();
    for i in 0..n.min(64) {
        let at = 24 + i * 16; // the header is 20 bytes, its entries start 8-aligned
        formats.push((u32_at(b, at)? as Fourcc, u64_at(b, at + 8)?));
    }
    Some(Feedback {
        main_device: device,
        tranches: vec![Tranche {
            device,
            formats,
            scanout: false,
        }],
        serial: 0,
    })
}

impl SocketPlane {
    /// A plane listening on `path`; `None` where the socket cannot be made.
    pub(crate) fn new(path: &str) -> Option<SocketPlane> {
        let fd = unsafe { libc::socket(libc::AF_UNIX, libc::SOCK_SEQPACKET | libc::SOCK_NONBLOCK | libc::SOCK_CLOEXEC, 0) };
        if fd < 0 {
            return None;
        }
        // SAFETY: a socket just made.
        let owned = unsafe { OwnedFd::from_raw_fd(fd) };
        let _ = std::fs::remove_file(path);
        let mut addr: libc::sockaddr_un = unsafe { std::mem::zeroed() };
        addr.sun_family = libc::AF_UNIX as _;
        let bytes = path.as_bytes();
        if bytes.len() >= addr.sun_path.len() {
            return None;
        }
        for (d, s) in addr.sun_path.iter_mut().zip(bytes) {
            *d = *s as _;
        }
        // SAFETY: a socket and a filled address.
        let ok = unsafe {
            libc::bind(fd, (&raw const addr).cast(), size_of::<libc::sockaddr_un>() as u32) == 0
                && libc::listen(fd, 1) == 0
        };
        if !ok {
            return None;
        }
        Some(SocketPlane {
            listener: owned,
            peer: None,
            feedback: None,
            node: None,
            acquire: None,
            buffers: Vec::new(),
            serial: 0,
        })
    }

    fn drop_peer(&mut self) {
        self.peer = None;
        self.acquire = None;
    }

    /// Takes a new peer and its hello, and reads what a present peer sent; true where something happened.
    fn pump(&mut self) -> u64 {
        let mut events = 0;
        if self.peer.is_none() {
            // accept4 on the listening descriptor: the peer's socket is a datagram-style stream of one connection.
            let fd = unsafe {
                libc::accept4(
                    self.listener.as_raw_fd(),
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                    libc::SOCK_NONBLOCK | libc::SOCK_CLOEXEC,
                )
            };
            if fd >= 0 {
                // SAFETY: a socket the kernel just made.
                self.peer = Some(Peer { fd: unsafe { OwnedFd::from_raw_fd(fd) } });
                events += 1;
            }
        }
        let Some(fd) = self.peer.as_ref().map(|p| p.fd.as_raw_fd()) else {
            return events;
        };
        loop {
            match recv(fd) {
                Ok(Some(message)) => {
                    events += 1;
                    if let Some(mut feedback) = parse_hello(&message) {
                        self.serial += 1;
                        feedback.serial = self.serial;
                        if !self.start(&feedback) {
                            self.drop_peer();
                            return events;
                        }
                        self.feedback = Some(feedback);
                    }
                }
                Ok(None) => return events,
                Err(_) => {
                    self.drop_peer();
                    return events + 1;
                }
            }
        }
    }

    /// After a hello: the acquire timeline, then every buffer again, to this peer.
    fn start(&mut self, feedback: &Feedback) -> bool {
        let Some(node) = render_node_of(feedback.main_device) else {
            return false;
        };
        let Some(acquire) = Timeline::new(&node) else {
            return false;
        };
        let Some(file) = acquire.file() else {
            return false;
        };
        let fd = self.peer.as_ref().map(|p| p.fd.as_raw_fd()).unwrap_or(-1);
        let mut m = Vec::new();
        put_u32(&mut m, TIMELINE);
        if send(fd, &m, &[file.as_raw_fd()]).is_err() {
            return false;
        }
        self.acquire = Some((acquire, 0));
        self.node = Some(node);
        for id in 0..self.buffers.len() {
            if !self.send_buffer(id) {
                return false;
            }
        }
        true
    }

    fn send_buffer(&self, id: usize) -> bool {
        let (Some(Some(b)), Some(peer)) = (self.buffers.get(id), self.peer.as_ref()) else {
            return true;
        };
        let Some(release) = b.release.file() else {
            return false;
        };
        let l = &b.layout;
        let mut m = Vec::new();
        for v in [BUFFER, id as u32, l.format, l.planes, l.width, l.height, 0] {
            put_u32(&mut m, v);
        }
        put_u64(&mut m, l.modifier);
        for (offset, pitch) in l.parts.iter().take(MAX_PLANES) {
            put_u32(&mut m, *offset);
            put_u32(&mut m, *pitch);
        }
        send(peer.fd.as_raw_fd(), &m, &[b.file.as_raw_fd(), release.as_raw_fd()]).is_ok()
    }

    fn tell(&mut self, m: &[u8]) {
        if let Some(peer) = &self.peer
            && send(peer.fd.as_raw_fd(), m, &[]).is_err()
        {
            self.drop_peer();
        }
    }

    fn up(&self) -> bool {
        self.peer.is_some() && self.acquire.is_some()
    }
}

impl DirectPlane for SocketPlane {
    fn ready(&mut self) -> Poll<Result<(), String>> {
        self.pump();
        if self.up() && self.feedback.is_some() { Poll::Ready(Ok(())) } else { Poll::Pending }
    }

    fn feedback(&mut self) -> Option<&Feedback> {
        self.feedback.as_ref()
    }

    fn take_events(&mut self) -> Taken {
        Taken { events: self.pump(), ..Taken::default() }
    }

    fn import(&mut self, fd: BorrowedFd<'_>, layout: &PlaneLayout) -> Result<BufferId, String> {
        let node = self.node.clone().ok_or("no peer yet")?;
        let release = Timeline::new(&node).ok_or("the kernel refused a timeline")?;
        let file = fd.try_clone_to_owned().map_err(|e| e.to_string())?;
        let id = self.buffers.len();
        self.buffers.push(Some(Buffer { file, layout: *layout, release, point: 0 }));
        if self.peer.is_some() && !self.send_buffer(id) {
            self.drop_peer();
        }
        Ok(id as BufferId)
    }

    fn imported(&mut self, id: BufferId) -> Poll<Result<(), String>> {
        match self.buffers.get(id as usize) {
            Some(Some(_)) => Poll::Ready(Ok(())),
            _ => Poll::Ready(Err(format!("no buffer {id}"))),
        }
    }

    fn show(&mut self, id: BufferId, size: (u32, u32)) -> Option<u64> {
        if !self.up() || size.0 == 0 || size.1 == 0 {
            return None;
        }
        let (acquire, acquire_point) = self.acquire.as_mut()?;
        *acquire_point += 1;
        acquire.signal(*acquire_point)?;
        let acquire_point = *acquire_point;
        let buffer = self.buffers.get_mut(id as usize)?.as_mut()?;
        buffer.point += 1;
        let point = buffer.point;
        let mut m = Vec::new();
        for v in [SHOW, id, size.0, size.1, 0] {
            put_u32(&mut m, v);
        }
        put_u64(&mut m, acquire_point);
        put_u64(&mut m, point);
        let sent = send(self.peer.as_ref()?.fd.as_raw_fd(), &m, &[]);
        if sent.is_err() {
            // A peer that does not read is let go of: the window draws again by itself.
            self.drop_peer();
            return None;
        }
        Some(point)
    }

    fn released(&mut self, id: BufferId, point: u64) -> bool {
        self.buffers.get(id as usize).and_then(Option::as_ref).is_some_and(|b| b.release.reached(point))
    }

    fn force_release(&mut self, id: BufferId, point: u64) {
        if let Some(Some(b)) = self.buffers.get(id as usize) {
            let _ = b.release.signal(point);
        }
    }

    fn recovers_alone(&self) -> bool {
        true
    }

    fn detach(&mut self) {
        let mut m = Vec::new();
        put_u32(&mut m, DETACH);
        self.tell(&m);
    }

    fn unmap(&mut self) {
        self.detach();
    }

    fn forget(&mut self, id: BufferId) {
        let mut m = Vec::new();
        put_u32(&mut m, FORGET);
        put_u32(&mut m, id);
        self.tell(&m);
        if let Some(slot) = self.buffers.get_mut(id as usize) {
            *slot = None;
        }
    }
}

/// The plane `REIMS_VGPU_WINDOW_EXPORT` asks for, where it is set.
pub(crate) fn plane_of() -> Option<Box<dyn DirectPlane>> {
    let path = std::env::var(EXPORT_VAR).ok().filter(|p| !p.is_empty())?;
    match SocketPlane::new(&path) {
        Some(plane) => Some(Box::new(plane)),
        None => {
            log::warn!("{EXPORT_VAR}: cannot listen on the socket: the window keeps its own route");
            None
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A datagram and the number of descriptors with it.
    fn receive(fd: RawFd) -> (Vec<u8>, usize) {
        let mut buf = vec![0_u8; 4096];
        let mut control = vec![0_u8; 128];
        let mut iov = libc::iovec { iov_base: buf.as_mut_ptr().cast(), iov_len: buf.len() };
        let mut msg: libc::msghdr = unsafe { std::mem::zeroed() };
        msg.msg_iov = &mut iov;
        msg.msg_iovlen = 1;
        msg.msg_control = control.as_mut_ptr().cast();
        msg.msg_controllen = control.len() as _;
        let n = unsafe { libc::recvmsg(fd, &mut msg, libc::MSG_DONTWAIT) };
        assert!(n > 0, "no message");
        buf.truncate(n as usize);
        let mut fds = 0;
        let mut c = unsafe { libc::CMSG_FIRSTHDR(&msg) };
        while !c.is_null() {
            unsafe {
                fds += ((*c).cmsg_len as usize - libc::CMSG_LEN(0) as usize) / 4;
                c = libc::CMSG_NXTHDR(&msg, c);
            }
        }
        (buf, fds)
    }

    /// A peer that says hello, takes the acquire timeline and a buffer, sees a show, and is let go of when it goes; the plane
    /// is `Pending` while there is none. Needs a render node (skipped without one).
    #[test]
    fn a_peer_gets_the_timeline_the_buffer_and_the_shows() {
        let Some(node) = (|| {
            let rdev = std::fs::metadata("/dev/dri/renderD128").ok()?;
            use std::os::unix::fs::MetadataExt;
            Some(super::super::feedback::major_minor(rdev.rdev()))
        })() else {
            return;
        };
        let path = format!("/tmp/reims-socket-plane-test-{}", std::process::id());
        let mut plane = SocketPlane::new(&path).expect("a socket");
        assert!(matches!(plane.ready(), Poll::Pending));
        let peer = unsafe { libc::socket(libc::AF_UNIX, libc::SOCK_SEQPACKET | libc::SOCK_CLOEXEC, 0) };
        let mut addr: libc::sockaddr_un = unsafe { std::mem::zeroed() };
        addr.sun_family = libc::AF_UNIX as _;
        for (d, s) in addr.sun_path.iter_mut().zip(path.as_bytes()) {
            *d = *s as _;
        }
        assert_eq!(unsafe { libc::connect(peer, (&raw const addr).cast(), size_of::<libc::sockaddr_un>() as u32) }, 0);
        let mut hello = Vec::new();
        for v in [HELLO, 1, node.0, node.1, 1, 0, crate::direct::XRGB8888, 0] {
            put_u32(&mut hello, v);
        }
        put_u64(&mut hello, 0);
        send(peer, &hello, &[]).unwrap();
        assert!(matches!(plane.ready(), Poll::Ready(Ok(()))));
        assert_eq!(plane.feedback().unwrap().main_device, node);
        let (m, fds) = receive(peer);
        assert_eq!((u32_at(&m, 0), fds), (Some(TIMELINE), 1));
        // any descriptor will do for a buffer's memory here
        let memory = File::open("/dev/null").unwrap();
        let layout = PlaneLayout::single(crate::direct::XRGB8888, 0, (64, 64), (0, 256));
        let id = plane.import(memory.as_fd(), &layout).unwrap();
        let (m, fds) = receive(peer);
        assert_eq!((u32_at(&m, 0), u32_at(&m, 4), fds), (Some(BUFFER), Some(id), 2));
        let point = plane.show(id, (32, 32)).expect("a show");
        let (m, fds) = receive(peer);
        assert_eq!((u32_at(&m, 0), u32_at(&m, 4), u32_at(&m, 8), u64_at(&m, 20), u64_at(&m, 28), fds), (Some(SHOW), Some(id), Some(32), Some(1), Some(point), 0));
        assert!(!plane.released(id, point));
        plane.force_release(id, point);
        assert!(plane.released(id, point));
        // the peer goes: the next show is not made, and a peer that comes later gets the buffer again
        unsafe { libc::close(peer) };
        assert_eq!(plane.show(id, (32, 32)), None);
        let _ = std::fs::remove_file(&path);
    }
}
