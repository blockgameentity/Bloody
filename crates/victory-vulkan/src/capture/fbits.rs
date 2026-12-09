//! `f32` fields of a capture as their exact bit patterns (`u32`).
//!
//! JSON has no NaN or infinity: `serde_json` wrote a title's NaN clear or
//! viewport value as `null`, and the capture would not open again
//! (`target/loop/win-cap`: "invalid type: null, expected f32"). Bits keep
//! NaN payloads, infinities and `-0.0` exactly.

use serde::{Deserialize, Deserializer, Serialize, Serializer};

fn to_bits<const N: usize>(v: &[f32; N]) -> [u32; N] {
    v.map(f32::to_bits)
}

pub(crate) mod arr4 {
    use super::*;

    pub(crate) fn serialize<S: Serializer>(v: &[f32; 4], s: S) -> Result<S::Ok, S::Error> {
        to_bits(v).serialize(s)
    }

    pub(crate) fn deserialize<'de, D: Deserializer<'de>>(d: D) -> Result<[f32; 4], D::Error> {
        Ok(<[u32; 4]>::deserialize(d)?.map(f32::from_bits))
    }
}

pub(crate) mod opt {
    use super::*;

    pub(crate) fn serialize<S: Serializer>(v: &Option<f32>, s: S) -> Result<S::Ok, S::Error> {
        v.map(f32::to_bits).serialize(s)
    }

    pub(crate) fn deserialize<'de, D: Deserializer<'de>>(d: D) -> Result<Option<f32>, D::Error> {
        Ok(Option::<u32>::deserialize(d)?.map(f32::from_bits))
    }
}

pub(crate) mod viewports {
    use super::*;

    pub(crate) fn serialize<S: Serializer>(v: &[[f32; 6]], s: S) -> Result<S::Ok, S::Error> {
        v.iter().map(to_bits).collect::<Vec<_>>().serialize(s)
    }

    pub(crate) fn deserialize<'de, D: Deserializer<'de>>(d: D) -> Result<Vec<[f32; 6]>, D::Error> {
        Ok(Vec::<[u32; 6]>::deserialize(d)?.into_iter().map(|a| a.map(f32::from_bits)).collect())
    }
}

#[cfg(test)]
mod tests {
    use super::super::cmd::{CmdRec, DynRec};

    #[test]
    fn non_finite_floats_survive_a_round_trip_bit_for_bit() {
        let odd = [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, -0.0];
        let cmds = vec![vec![
            CmdRec::Dynamic(DynRec::BlendConstants(odd)),
            CmdRec::SetViewport(vec![[f32::NAN, 1.0, 2.0, 3.0, -0.0, f32::INFINITY]]),
        ]];
        let json = crate::capture::commands_json(&cmds).expect("serialize");
        let back: Vec<Vec<CmdRec>> = serde_json::from_slice(&json).expect("a capture with NaN opens again");
        let bits = |c: &CmdRec| match c {
            CmdRec::Dynamic(DynRec::BlendConstants(v)) => v.map(f32::to_bits).to_vec(),
            CmdRec::SetViewport(v) => v[0].map(f32::to_bits).to_vec(),
            other => panic!("unexpected {other:?}"),
        };
        for (a, b) in cmds[0].iter().zip(&back[0]) {
            assert_eq!(bits(a), bits(b));
        }
    }
}
