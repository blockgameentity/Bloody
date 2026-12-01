//! `teb.rs`'s tests: the layouts match Windows, and the PEB's wide strings.

use super::*;
use std::mem::offset_of;

    #[test]
    fn layouts_match_windows() {
        assert_eq!(offset_of!(Teb, stack_base), 0x08);
        assert_eq!(offset_of!(Teb, stack_limit), 0x10);
        assert_eq!(offset_of!(Teb, self_), 0x30);
        assert_eq!(offset_of!(Teb, process_id), 0x40);
        assert_eq!(offset_of!(Teb, thread_id), 0x48);
        assert_eq!(offset_of!(Teb, thread_local_storage_pointer), 0x58);
        assert_eq!(offset_of!(Teb, peb), 0x60);
        assert_eq!(offset_of!(Teb, last_error), 0x68);
        assert_eq!(offset_of!(Teb, deallocation_stack), 0x1478);
        assert_eq!(offset_of!(Teb, tls_slots), 0x1480);
        assert_eq!(offset_of!(Teb, tls_expansion_slots), 0x1780);
        assert_eq!(offset_of!(Teb, fls_data), 0x17C8);
        assert_eq!(offset_of!(Teb, tls_blocks), 0x1838);

        assert_eq!(offset_of!(Peb, being_debugged), 0x02);
        assert_eq!(offset_of!(Peb, image_base_address), 0x10);
        assert_eq!(offset_of!(Peb, ldr), 0x18);
        assert_eq!(offset_of!(Peb, process_parameters), 0x20);
        assert_eq!(offset_of!(Peb, process_heap), 0x30);
        assert_eq!(offset_of!(Peb, number_of_processors), 0xB8);
        assert_eq!(offset_of!(Peb, os_major_version), 0x118);
        assert_eq!(offset_of!(Peb, os_build_number), 0x120);
        assert_eq!(offset_of!(Peb, os_platform_id), 0x124);
        assert_eq!(size_of::<Peb>(), 0x7C8);

        assert_eq!(offset_of!(PebLdrData, in_load_order), 0x10);
        assert_eq!(offset_of!(PebLdrData, in_initialization_order), 0x30);
        assert_eq!(size_of::<UnicodeString>(), 16);
        assert_eq!(offset_of!(ProcessParameters, current_directory), 0x38);
        assert_eq!(offset_of!(ProcessParameters, image_path_name), 0x60);
        assert_eq!(offset_of!(ProcessParameters, command_line), 0x70);
        assert_eq!(offset_of!(ProcessParameters, environment), 0x80);
    }

    #[test]
    fn process_parameters_are_wide_and_terminated() {
        set_process_parameters("G:\\a.exe", "a.exe -x", "G:\\");
        // SAFETY: our PEB, just filled.
        let line = unsafe { (*(*peb()).process_parameters).command_line };
        assert_eq!(line.length, 16);
        // SAFETY: `length / 2` units plus the terminator.
        let text = unsafe { std::slice::from_raw_parts(line.buffer, 9) };
        assert_eq!(String::from_utf16_lossy(&text[..8]), "a.exe -x");
        assert_eq!(text[8], 0);
    }

    #[test]
    fn last_error_without_a_teb_is_per_thread() {
        set_last_error(5);
        assert_eq!(std::thread::spawn(last_error).join().unwrap(), 0);
        assert_eq!(last_error(), 5);
    }
