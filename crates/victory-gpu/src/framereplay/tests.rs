use std::io::Cursor;

use victory_vulkan::capture::{Capture, Opened, model::*};

use super::*;

fn small() -> Vec<u8> {
    let mut cap = Capture::default();
    cap.meta.complete = true;
    cap.meta.frame = 7;
    cap.meta.trigger = "frame>=7".into();
    cap.meta.images.push(ImageRec { handle: 1, width: 4, height: 4, mips: 1, layers: 1, ..Default::default() });
    cap.submissions.push(vec![victory_vulkan::capture::CmdRec::Dispatch { x: 1, y: 1, z: 1 }]);
    let mut out = Cursor::new(Vec::new());
    cap.write(&mut out, 1 << 20).unwrap();
    out.into_inner()
}

#[test]
fn a_whole_capture_describes_as_replayable() {
    let _serial = crate::test_serial::lock();
    let open = Opened::open(Cursor::new(small())).unwrap();
    let text = describe(&open);
    assert!(text.contains("frame 7 (frame>=7)"), "{text}");
    assert!(text.contains("dispatch=1"), "{text}");
    assert!(text.contains("replayable: yes"), "{text}");
}

#[test]
fn an_incomplete_capture_lists_its_gaps() {
    let _serial = crate::test_serial::lock();
    let mut cap = Capture::default();
    cap.meta.not_captured.push("image contents".into());
    let mut out = Cursor::new(Vec::new());
    cap.write(&mut out, 1 << 20).unwrap();
    let text = describe(&Opened::open(Cursor::new(out.into_inner())).unwrap());
    assert!(text.contains("replayable: NO") && text.contains("not captured: image contents"), "{text}");
}

#[test]
fn inspect_names_the_file_it_could_not_read() {
    let _serial = crate::test_serial::lock();
    let e = inspect(Path::new("/nonexistent/x.vcap")).unwrap_err();
    assert!(e.contains("/nonexistent/x.vcap"), "{e}");
}
