//! What a SPIR-V module can touch, read from its instructions alone.

/// Whether the module holds any instruction that reads, writes, samples or
/// queries an image (`OpImageTexelPointer`, `OpSampledImage` ..
/// `OpImageQuerySamples`, the sparse image reads). A module without one cannot
/// access any image, whatever descriptors are bound: every translated module
/// declares the Set 1 / Set 2 image arrays, so declarations prove nothing.
/// A malformed module is answered `true`.
pub fn uses_images(words: &[u32]) -> bool {
    if words.len() < 5 || words[0] != 0x0723_0203 {
        return true;
    }
    let mut i = 5;
    while i < words.len() {
        let count = (words[i] >> 16) as usize;
        let op = words[i] & 0xffff;
        if count == 0 {
            return true;
        }
        if op == 60 || (86..=107).contains(&op) || (305..=320).contains(&op) {
            return true;
        }
        i += count;
    }
    false
}

/// [`uses_images`] of a module's bytes (little-endian words).
pub fn bytes_use_images(bytes: &[u8]) -> bool {
    let words: Vec<u32> = bytes.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
    uses_images(&words)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn module(body: &[u32]) -> Vec<u32> {
        let mut m = vec![0x0723_0203, 0x0001_0500, 0, 100, 0];
        m.extend_from_slice(body);
        m
    }

    #[test]
    fn image_instructions_are_found_and_others_are_not() {
        // OpCapability Shader (17), OpReturn (253).
        assert!(!uses_images(&module(&[0x0002_0011, 1, 0x0001_00fd])));
        // OpImageFetch (95): result type, result, image, coordinate.
        assert!(uses_images(&module(&[0x0005_005f, 1, 2, 3, 4])));
        // OpImageTexelPointer (60) for an image atomic.
        assert!(uses_images(&module(&[0x0006_003c, 1, 2, 3, 4, 5])));
    }

    #[test]
    fn a_malformed_module_counts_as_using_images() {
        assert!(uses_images(&[1, 2, 3]));
        assert!(uses_images(&module(&[0x0000_0011])), "a zero word count");
    }
}
