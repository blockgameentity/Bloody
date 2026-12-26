// Ported from VI-Ultrawide (https://github.com/outcome/VI-Ultrawide, commit 9f5c60f,
// `src/patches.rs`), under its licence:
//
// MIT License. Copyright (c) 2026 PicaroDL
//
// Permission is hereby granted, free of charge, to any person obtaining a copy of this software and
// associated documentation files (the "Software"), to deal in the Software without restriction,
// including without limitation the rights to use, copy, modify, merge, publish, distribute,
// sublicense, and/or sell copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all copies or
// substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT
// NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND
// NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM,
// DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT
// OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.

//! A small assembler for our own code: bytes written as hex beside their mnemonic, displacements to
//! image offsets, and jumps to labels.

/// The disp32 from the end of an instruction (`next`) to `target`, both image offsets.
pub fn rel32(target: usize, next: usize) -> [u8; 4] {
    i32::try_from(target as i64 - next as i64)
        .expect("our block is within reach of the image")
        .to_le_bytes()
}

/// Code at the image offset `at`.
pub struct Asm {
    at: usize,
    code: Vec<u8>,
    labels: Vec<(&'static str, usize)>,
    /// Where a displacement goes, whether it is 4 bytes (else 1), and its label.
    jumps: Vec<(usize, bool, &'static str)>,
}

impl Asm {
    pub fn new(at: usize) -> Self {
        Self {
            at,
            code: Vec::new(),
            labels: Vec::new(),
            jumps: Vec::new(),
        }
    }

    /// The image offset of the next byte.
    pub fn here(&self) -> usize {
        self.at + self.code.len()
    }

    pub fn bytes(&mut self, bytes: &[u8]) -> &mut Self {
        self.code.extend_from_slice(bytes);
        self
    }

    pub fn hex(&mut self, digits: &str) -> &mut Self {
        assert!(digits.len().is_multiple_of(2), "odd hex: {digits}");
        for at in (0..digits.len()).step_by(2) {
            self.code
                .push(u8::from_str_radix(&digits[at..at + 2], 16).expect("hex digits"));
        }
        self
    }

    pub fn u32(&mut self, value: u32) -> &mut Self {
        self.bytes(&value.to_le_bytes())
    }

    pub fn u64(&mut self, value: u64) -> &mut Self {
        self.bytes(&value.to_le_bytes())
    }

    /// `opcode` and a disp32 to the image offset `target`, which ends the instruction.
    pub fn to(&mut self, opcode: &str, target: usize) -> &mut Self {
        self.hex(opcode);
        let disp = rel32(target, self.here() + 4);
        self.bytes(&disp)
    }

    /// `opcode` and a disp32 to `label`.
    pub fn jump(&mut self, opcode: &str, label: &'static str) -> &mut Self {
        self.hex(opcode);
        self.jumps.push((self.code.len(), true, label));
        self.u32(0)
    }

    /// `opcode` and a disp8 to `label`.
    pub fn short(&mut self, opcode: &str, label: &'static str) -> &mut Self {
        self.hex(opcode);
        self.jumps.push((self.code.len(), false, label));
        self.bytes(&[0])
    }

    pub fn label(&mut self, name: &'static str) -> &mut Self {
        assert!(
            self.labels.iter().all(|l| l.0 != name),
            "label {name} twice"
        );
        self.labels.push((name, self.code.len()));
        self
    }

    /// Ends one routine: its jumps get their displacements, its labels are forgotten, and the next
    /// routine starts 16-byte aligned (at least one `int3` between).
    pub fn end(&mut self) -> &mut Self {
        for (at, wide, label) in std::mem::take(&mut self.jumps) {
            let to = self
                .labels
                .iter()
                .find(|l| l.0 == label)
                .expect("a label of this routine")
                .1;
            if wide {
                self.code[at..at + 4].copy_from_slice(&rel32(to, at + 4));
            } else {
                let disp = i8::try_from(to as i64 - (at as i64 + 1)).expect("a short jump");
                self.code[at] = disp as u8;
            }
        }
        self.labels.clear();
        self.code.push(0xcc);
        while !self.here().is_multiple_of(16) {
            self.code.push(0xcc);
        }
        self
    }

    pub fn code(&self) -> &[u8] {
        &self.code
    }
}
