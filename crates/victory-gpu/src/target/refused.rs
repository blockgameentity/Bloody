//! Which refusal reasons were logged already.

/// Whether `why` is a reason not logged before (up to 64 distinct ones). One
/// shared "first failure" flag hid every later reason behind the first one
/// logged (a multisampled texture), so ~92k refused image creations a run
/// went unseen.
pub(super) fn first_time(why: &str) -> bool {
    static SEEN: parking_lot::Mutex<Vec<String>> = parking_lot::Mutex::new(Vec::new());
    let mut seen = SEEN.lock();
    if seen.len() >= 64 || seen.iter().any(|s| s == why) {
        return false;
    }
    seen.push(why.to_owned());
    true
}
