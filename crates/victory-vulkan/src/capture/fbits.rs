//! `f32` fields of a capture as their exact bit patterns (`u32`).
//!
//! JSON has no NaN or infinity: `serde_json` wrote a title's NaN clear or
//! viewport value as `null`, and the capture would not open again
//! (`target/loop/win-cap`: "invalid type: null, expected f32"). Bits keep
//! NaN payloads, infinities and `-0.0` exactly.
//!
//! Reading also accepts format 1, which wrote plain JSON numbers (always with
//! a point or exponent, so never an integer) and `null` for a non-finite value
//! (read back as NaN).

use serde::{Deserialize, Deserializer, Serialize, Serializer};

#[derive(Deserialize)]
#[serde(untagged)]
enum Lenient {
    Bits(u32),
    Float(f32),
    Null(()),
}

impl From<Lenient> for f32 {
    fn from(v: Lenient) -> f32 {
        match v {
            Lenient::Bits(b) => f32::from_bits(b),
            Lenient::Float(f) => f,
            Lenient::Null(()) => f32::NAN,
        }
    }
}

fn to_bits<const N: usize>(v: &[f32; N]) -> [u32; N] {
    v.map(f32::to_bits)
}

pub(crate) mod arr4 {
    use super::*;

    pub(crate) fn serialize<S: Serializer>(v: &[f32; 4], s: S) -> Result<S::Ok, S::Error> {
        to_bits(v).serialize(s)
    }

    pub(crate) fn deserialize<'de, D: Deserializer<'de>>(d: D) -> Result<[f32; 4], D::Error> {
        Ok(<[Lenient; 4]>::deserialize(d)?.map(f32::from))
    }
}

pub(crate) mod opt {
    use super::*;

    pub(crate) fn serialize<S: Serializer>(v: &Option<f32>, s: S) -> Result<S::Ok, S::Error> {
        v.map(f32::to_bits).serialize(s)
    }

    pub(crate) fn deserialize<'de, D: Deserializer<'de>>(d: D) -> Result<Option<f32>, D::Error> {
        Ok(Option::<Lenient>::deserialize(d)?.map(f32::from))
    }
}

pub(crate) mod viewports {
    use super::*;

    pub(crate) fn serialize<S: Serializer>(v: &[[f32; 6]], s: S) -> Result<S::Ok, S::Error> {
        v.iter().map(to_bits).collect::<Vec<_>>().serialize(s)
    }

    pub(crate) fn deserialize<'de, D: Deserializer<'de>>(d: D) -> Result<Vec<[f32; 6]>, D::Error> {
        Ok(Vec::<[Lenient; 6]>::deserialize(d)?.into_iter().map(|a| a.map(f32::from)).collect())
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

#[cfg(test)]
mod v1_tests {
    use super::super::cmd::{CmdRec, DynRec};

    #[test]
    fn format_one_floats_and_nulls_read_as_numbers_and_nan() {
        let v1 = br#"[[{"Dynamic":{"BlendConstants":[0.5,1.0,null,-0.0]}},{"SetViewport":[[0.0,1.5,2.0,3.0,0.0,1.0e20]]}]]"#;
        let back: Vec<Vec<CmdRec>> = serde_json::from_slice(v1).expect("v1 commands open");
        match &back[0][0] {
            CmdRec::Dynamic(DynRec::BlendConstants(v)) => {
                assert_eq!((v[0], v[1]), (0.5, 1.0));
                assert!(v[2].is_nan());
                assert!(v[3] == 0.0 && v[3].is_sign_negative());
            }
            other => panic!("{other:?}"),
        }
        match &back[0][1] {
            CmdRec::SetViewport(v) => assert_eq!((v[0][1], v[0][5]), (1.5, 1.0e20)),
            other => panic!("{other:?}"),
        }
        let v2 = format!(r#"[[{{"Dynamic":{{"BlendConstants":[{},0,0,0]}}}}]]"#, 0.25f32.to_bits());
        let back: Vec<Vec<CmdRec>> = serde_json::from_slice(v2.as_bytes()).unwrap();
        assert!(matches!(&back[0][0], CmdRec::Dynamic(DynRec::BlendConstants(v)) if v[0] == 0.25));
    }
}
