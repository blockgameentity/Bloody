//! The `critpath-*.bin` file: a header and a stream of records, appended as the run goes, so a run that
//! is killed leaves everything but the last chunk.
//!
//! ```text
//! "VCRITP01" origin_unix_us:u64le
//! then records, each a tag byte:
//!   1 thread name   tid:u16 len:u16 name
//!   2 family name   id:u16  len:u16 name
//!   3 events        tid:u16 n:u32   n * 64-byte events
//!   4 lost          tid:u16 n:u64   events a ring dropped before they were written
//!   5 image         idx:u16 base:u64 size:u64 len:u16 name   a loaded image (the title's call sites are offsets in one)
//! ```
//!
//! Times in events are ns on the recorder's clock, which began at `origin_unix_us` (Unix us), so the
//! analyzer can put them next to the queue timeline's Unix-us lines.

use std::io::{self, Read, Write};

use super::event::{EVENT_BYTES, Event};

pub const MAGIC: &[u8; 8] = b"VCRITP01";

pub fn write_header(out: &mut impl Write, origin_unix_us: u64) -> io::Result<()> {
    out.write_all(MAGIC)?;
    out.write_all(&origin_unix_us.to_le_bytes())
}

fn write_named(out: &mut impl Write, tag: u8, id: u16, name: &str) -> io::Result<()> {
    let name = &name.as_bytes()[..name.len().min(255)];
    out.write_all(&[tag])?;
    out.write_all(&id.to_le_bytes())?;
    out.write_all(&(name.len() as u16).to_le_bytes())?;
    out.write_all(name)
}

pub fn write_thread(out: &mut impl Write, tid: u16, name: &str) -> io::Result<()> {
    write_named(out, 1, tid, name)
}

pub fn write_family(out: &mut impl Write, id: u16, name: &str) -> io::Result<()> {
    write_named(out, 2, id, name)
}

pub fn write_events(out: &mut impl Write, tid: u16, events: &[Event]) -> io::Result<()> {
    if events.is_empty() {
        return Ok(());
    }
    out.write_all(&[3])?;
    out.write_all(&tid.to_le_bytes())?;
    out.write_all(&(events.len() as u32).to_le_bytes())?;
    for e in events {
        out.write_all(&e.to_bytes())?;
    }
    Ok(())
}

pub fn write_image(out: &mut impl Write, idx: u16, base: u64, size: u64, name: &str) -> io::Result<()> {
    let name = &name.as_bytes()[..name.len().min(255)];
    out.write_all(&[5])?;
    out.write_all(&idx.to_le_bytes())?;
    out.write_all(&base.to_le_bytes())?;
    out.write_all(&size.to_le_bytes())?;
    out.write_all(&(name.len() as u16).to_le_bytes())?;
    out.write_all(name)
}

pub fn write_lost(out: &mut impl Write, tid: u16, n: u64) -> io::Result<()> {
    if n == 0 {
        return Ok(());
    }
    out.write_all(&[4])?;
    out.write_all(&tid.to_le_bytes())?;
    out.write_all(&n.to_le_bytes())
}

/// What a file holds.
#[derive(Debug, Default, Clone)]
pub struct Trace {
    pub origin_unix_us: u64,
    pub threads: Vec<ThreadTrace>,
    pub families: Vec<(u16, String)>,
    /// Loaded images by index (see [`super::event::pack_site`]).
    pub images: Vec<Image>,
}

#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct Image {
    pub base: u64,
    pub size: u64,
    pub name: String,
}

#[derive(Debug, Default, Clone)]
pub struct ThreadTrace {
    pub tid: u16,
    pub name: String,
    pub events: Vec<Event>,
    pub lost: u64,
}

impl Trace {
    pub fn thread_mut(&mut self, tid: u16) -> &mut ThreadTrace {
        if let Some(i) = self.threads.iter().position(|t| t.tid == tid) {
            return &mut self.threads[i];
        }
        self.threads.push(ThreadTrace { tid, name: format!("thread-{tid}"), ..ThreadTrace::default() });
        self.threads.last_mut().expect("just pushed")
    }

    pub fn family_name(&self, id: u16) -> String {
        self.families.iter().find(|(i, _)| *i == id).map_or_else(|| format!("family-{id}"), |(_, n)| n.clone())
    }

    pub fn event_count(&self) -> usize {
        self.threads.iter().map(|t| t.events.len()).sum()
    }

    pub fn lost(&self) -> u64 {
        self.threads.iter().map(|t| t.lost).sum()
    }
}

/// Parses a file's bytes; a truncated tail (a killed run) is dropped, a wrong magic is `None`.
pub fn parse(bytes: &[u8]) -> Option<Trace> {
    read(bytes, |_, _| true)
}

/// [`parse`] from a stream, a chunk at a time, holding only the events for which `keep(origin_unix_us, event)`: a recording is
/// several GB, and its raw bytes beside the events of the whole run took 11 GiB for one of 3.2 GB.
pub fn read(mut from: impl Read, mut keep: impl FnMut(u64, &Event) -> bool) -> Option<Trace> {
    fn take<const N: usize>(from: &mut impl Read) -> Option<[u8; N]> {
        let mut b = [0; N];
        from.read_exact(&mut b).ok().map(|()| b)
    }
    fn body(from: &mut impl Read, len: usize, buf: &mut Vec<u8>) -> Option<()> {
        buf.clear();
        (from.by_ref().take(len as u64).read_to_end(buf).ok()? == len).then_some(())
    }
    if &take::<8>(&mut from)? != MAGIC {
        return None;
    }
    let mut trace = Trace { origin_unix_us: u64::from_le_bytes(take(&mut from)?), ..Trace::default() };
    let mut buf = Vec::new();
    // One record; `None` at the end, at a cut record and at an unknown tag.
    let mut record = |trace: &mut Trace| -> Option<()> {
        let [tag] = take(&mut from)?;
        if !(1..=5).contains(&tag) {
            return None;
        }
        let id = u16::from_le_bytes(take(&mut from)?);
        match tag {
            1 | 2 => {
                let len = u16::from_le_bytes(take(&mut from)?);
                body(&mut from, usize::from(len), &mut buf)?;
                let name = String::from_utf8_lossy(&buf).into_owned();
                if tag == 1 {
                    trace.thread_mut(id).name = name;
                } else {
                    trace.families.retain(|(i, _)| *i != id);
                    trace.families.push((id, name));
                }
            }
            3 => {
                let n = u32::from_le_bytes(take(&mut from)?) as usize;
                body(&mut from, n * EVENT_BYTES, &mut buf)?;
                let origin = trace.origin_unix_us;
                let events = buf.as_chunks::<EVENT_BYTES>().0.iter().filter_map(|c| Event::from_bytes(c)).filter(|e| keep(origin, e));
                trace.thread_mut(id).events.extend(events);
            }
            4 => trace.thread_mut(id).lost += u64::from_le_bytes(take(&mut from)?),
            _ => {
                let (base, size) = (u64::from_le_bytes(take(&mut from)?), u64::from_le_bytes(take(&mut from)?));
                let len = u16::from_le_bytes(take(&mut from)?);
                body(&mut from, usize::from(len), &mut buf)?;
                let idx = usize::from(id);
                if trace.images.len() <= idx {
                    trace.images.resize(idx + 1, Image::default());
                }
                trace.images[idx] = Image { base, size, name: String::from_utf8_lossy(&buf).into_owned() };
            }
        }
        Some(())
    };
    while record(&mut trace).is_some() {}
    Some(trace)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::critpath::event::Kind;

    #[test]
    fn a_file_round_trips_and_a_cut_tail_is_dropped() {
        let mut buf = Vec::new();
        write_header(&mut buf, 1234).unwrap();
        write_thread(&mut buf, 3, "guest-20").unwrap();
        write_family(&mut buf, 5, "submit").unwrap();
        let mut ev = Event::new(Kind::Span, 900);
        ev.a = 100;
        ev.b = 5;
        ev.tid = 3;
        write_events(&mut buf, 3, &[ev, ev]).unwrap();
        write_lost(&mut buf, 3, 7).unwrap();
        let full = parse(&buf).unwrap();
        assert_eq!(full.origin_unix_us, 1234);
        assert_eq!(full.threads[0].name, "guest-20");
        assert_eq!(full.threads[0].events, vec![ev, ev]);
        assert_eq!(full.threads[0].lost, 7);
        assert_eq!(full.family_name(5), "submit");
        // Cut inside the second event: the whole chunk goes, the rest stays.
        let cut = parse(&buf[..buf.len() - 10 - 70]).unwrap();
        assert_eq!(cut.threads[0].events.len(), 0);
        assert_eq!(cut.threads[0].name, "guest-20");
        assert!(parse(b"nope").is_none());
        // Only the events asked for are held; names and losses stay.
        ev.t = 2_000;
        write_events(&mut buf, 3, &[ev]).unwrap();
        let late = read(&buf[..], |origin, e| origin == 1234 && e.t > 1_000).unwrap();
        assert_eq!((late.threads[0].events.as_slice(), late.lost()), (&[ev][..], 7));
    }
}

#[cfg(test)]
mod image_tests {
    use super::*;

    #[test]
    fn image_records_round_trip_in_index_order() {
        let mut buf = Vec::new();
        write_header(&mut buf, 1).unwrap();
        write_image(&mut buf, 0, 0x1_4000_0000, 0x600_0000, "game_scarlett_master.exe").unwrap();
        write_image(&mut buf, 1, 0x7f00_0000_0000, 0x2000, "libHttpClient.GDK.dll").unwrap();
        let t = parse(&buf).unwrap();
        assert_eq!(t.images.len(), 2);
        assert_eq!(t.images[0], Image { base: 0x1_4000_0000, size: 0x600_0000, name: "game_scarlett_master.exe".into() });
        assert_eq!(t.images[1].name, "libHttpClient.GDK.dll");
        // A cut record is dropped, the first stays.
        let cut = parse(&buf[..buf.len() - 3]).unwrap();
        assert_eq!(cut.images.len(), 1);
    }
}
