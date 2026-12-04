//! The instruction set this interpreter implements.
//!
//! The list is the RDNA2 (GFX10) integer subset `victory-spirv-emit` accepts,
//! by mnemonic. Which *names* exist and how they are encoded is a fact about
//! the ISA and is shared with the disassembler; what an opcode *does* lives in
//! [`crate::alu`] and comes from the manual alone.

/// Where an instruction puts its result.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Dest {
    /// One SGPR.
    Sgpr,
    /// One value per executing lane, into VGPRs.
    Vgpr,
    /// The scalar condition code, from a scalar compare.
    Scc,
    /// The per-lane compare mask, from a `v_cmp_*`.
    Vcc,
    /// The wave's EXEC mask, from a `v_cmpx_*`.
    Exec,
}

impl Dest {
    /// Whether this instruction's result is a scalar word.
    pub fn is_scalar(self) -> bool {
        matches!(self, Dest::Sgpr | Dest::Scc)
    }
}

/// What one instruction reads and writes, independent of its operand values.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct OpInfo {
    /// The mnemonic as the ISA manual and the disassembler spell it.
    pub name: &'static str,
    /// Where the result goes.
    pub dest: Dest,
    /// How many sources it reads (SGPRs, VGPRs, or VCC/EXEC).
    pub sources: u8,
    /// Whether it also writes SCC.
    pub writes_scc: bool,
    /// Whether it also writes VCC (the `v_add_co_*` carries do).
    pub writes_vcc: bool,
}

macro_rules! ops {
    ($(
        $variant:ident => $name:literal, $dest:ident, $sources:literal
            $(, scc: $scc:literal)? $(, vcc: $vcc:literal)?
    );* $(;)?) => {
        /// One instruction.
        #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
        #[non_exhaustive]
        pub enum Op { $($variant,)* }

        impl Op {
            /// Every instruction this interpreter implements.
            pub const ALL: &'static [Op] = &[$(Op::$variant,)*];

            /// The mnemonic.
            pub fn name(self) -> &'static str {
                match self { $(Op::$variant => $name,)* }
            }

            /// What it reads and writes.
            pub fn info(self) -> OpInfo {
                match self {
                    $(Op::$variant => OpInfo {
                        name: $name,
                        dest: Dest::$dest,
                        sources: $sources,
                        writes_scc: false $(|| $scc)?,
                        writes_vcc: false $(|| $vcc)?,
                    },)*
                }
            }

            /// The instruction with this mnemonic, if the interpreter has it.
            pub fn from_name(name: &str) -> Option<Op> {
                Op::ALL.iter().copied().find(|op| op.name() == name)
            }
        }
    };
}

ops! {
    // --- Scalar (SOP1/SOP2/SOPC) -------------------------------------------
    SMovB32      => "s_mov_b32", Sgpr, 1;
    SNotB32      => "s_not_b32", Sgpr, 1;
    SSextI32I8   => "s_sext_i32_i8", Sgpr, 1;
    SSextI32I16  => "s_sext_i32_i16", Sgpr, 1;
    SBitset0B32  => "s_bitset0_b32", Sgpr, 2;
    SBitset1B32  => "s_bitset1_b32", Sgpr, 2;
    SAddU32      => "s_add_u32", Sgpr, 2, scc: true;
    SAddI32      => "s_add_i32", Sgpr, 2, scc: true;
    SSubU32      => "s_sub_u32", Sgpr, 2, scc: true;
    SSubI32      => "s_sub_i32", Sgpr, 2, scc: true;
    SAddcU32     => "s_addc_u32", Sgpr, 2, scc: true;
    SSubbU32     => "s_subb_u32", Sgpr, 2, scc: true;
    SMinI32      => "s_min_i32", Sgpr, 2;
    SMinU32      => "s_min_u32", Sgpr, 2;
    SMaxI32      => "s_max_i32", Sgpr, 2;
    SMaxU32      => "s_max_u32", Sgpr, 2;
    SAndB32      => "s_and_b32", Sgpr, 2;
    SOrB32       => "s_or_b32", Sgpr, 2;
    SXorB32      => "s_xor_b32", Sgpr, 2;
    SAndn2B32    => "s_andn2_b32", Sgpr, 2;
    SOrn2B32     => "s_orn2_b32", Sgpr, 2;
    SNandB32     => "s_nand_b32", Sgpr, 2;
    SNorB32      => "s_nor_b32", Sgpr, 2;
    SXnorB32     => "s_xnor_b32", Sgpr, 2;
    SLshlB32     => "s_lshl_b32", Sgpr, 2;
    SLshrB32     => "s_lshr_b32", Sgpr, 2;
    SAshrI32     => "s_ashr_i32", Sgpr, 2;
    SCmpkEqI32   => "s_cmpk_eq_i32", Scc, 1;
    SCmpkLgI32   => "s_cmpk_lg_i32", Scc, 1;
    SCmpkGtI32   => "s_cmpk_gt_i32", Scc, 1;
    SCmpkGeI32   => "s_cmpk_ge_i32", Scc, 1;
    SCmpkLtI32   => "s_cmpk_lt_i32", Scc, 1;
    SCmpkLeI32   => "s_cmpk_le_i32", Scc, 1;
    SCmpkEqU32   => "s_cmpk_eq_u32", Scc, 1;
    SCmpkLgU32   => "s_cmpk_lg_u32", Scc, 1;
    SCmpkGtU32   => "s_cmpk_gt_u32", Scc, 1;
    SCmpkGeU32   => "s_cmpk_ge_u32", Scc, 1;
    SCmpkLtU32   => "s_cmpk_lt_u32", Scc, 1;
    SCmpkLeU32   => "s_cmpk_le_u32", Scc, 1;
    SBfeU32      => "s_bfe_u32", Sgpr, 2;
    SBfeI32      => "s_bfe_i32", Sgpr, 2;
    SBfmB32      => "s_bfm_b32", Sgpr, 2;
    SMulI32      => "s_mul_i32", Sgpr, 2;
    SLshl1AddU32 => "s_lshl1_add_u32", Sgpr, 2;
    SLshl2AddU32 => "s_lshl2_add_u32", Sgpr, 2;
    SLshl3AddU32 => "s_lshl3_add_u32", Sgpr, 2;
    SLshl4AddU32 => "s_lshl4_add_u32", Sgpr, 2;
    SCmpEqI32    => "s_cmp_eq_i32", Scc, 2;
    SCmpLgI32    => "s_cmp_lg_i32", Scc, 2;
    SCmpGtI32    => "s_cmp_gt_i32", Scc, 2;
    SCmpGeI32    => "s_cmp_ge_i32", Scc, 2;
    SCmpLtI32    => "s_cmp_lt_i32", Scc, 2;
    SCmpLeI32    => "s_cmp_le_i32", Scc, 2;
    SCmpEqU32    => "s_cmp_eq_u32", Scc, 2;
    SCmpLgU32    => "s_cmp_lg_u32", Scc, 2;
    SCmpGtU32    => "s_cmp_gt_u32", Scc, 2;
    SCmpGeU32    => "s_cmp_ge_u32", Scc, 2;
    SCmpLtU32    => "s_cmp_lt_u32", Scc, 2;
    SCmpLeU32    => "s_cmp_le_u32", Scc, 2;

    // --- Vector (VOP1) ------------------------------------------------------
    VMovB32      => "v_mov_b32", Vgpr, 1;
    VNotB32      => "v_not_b32", Vgpr, 1;
    VBfrevB32    => "v_bfrev_b32", Vgpr, 1;

    // --- Vector (VOP2, and the same ops in VOP3 form) -----------------------
    VAddNcU32    => "v_add_nc_u32", Vgpr, 2;
    VSubNcU32    => "v_sub_nc_u32", Vgpr, 2;
    VSubrevNcU32 => "v_subrev_nc_u32", Vgpr, 2;
    VAddCoU32    => "v_add_co_u32", Vgpr, 2, vcc: true;
    VSubCoU32    => "v_sub_co_u32", Vgpr, 2, vcc: true;
    VSubrevCoU32 => "v_subrev_co_u32", Vgpr, 2, vcc: true;
    VAndB32      => "v_and_b32", Vgpr, 2;
    VOrB32       => "v_or_b32", Vgpr, 2;
    VXorB32      => "v_xor_b32", Vgpr, 2;
    VXnorB32     => "v_xnor_b32", Vgpr, 2;
    VMinI32      => "v_min_i32", Vgpr, 2;
    VMaxI32      => "v_max_i32", Vgpr, 2;
    VMinU32      => "v_min_u32", Vgpr, 2;
    VMaxU32      => "v_max_u32", Vgpr, 2;
    VLshlrevB32  => "v_lshlrev_b32", Vgpr, 2;
    VLshrrevB32  => "v_lshrrev_b32", Vgpr, 2;
    VAshrrevI32  => "v_ashrrev_i32", Vgpr, 2;
    VMulLoU32    => "v_mul_lo_u32", Vgpr, 2;
    VMulHiU32    => "v_mul_hi_u32", Vgpr, 2;
    VMulHiI32    => "v_mul_hi_i32", Vgpr, 2;
    VCndmaskB32  => "v_cndmask_b32", Vgpr, 2;

    // --- Vector (VOP3 only) -------------------------------------------------
    VAdd3U32      => "v_add3_u32", Vgpr, 3;
    VLshlAddU32   => "v_lshl_add_u32", Vgpr, 3;
    VAddLshlU32   => "v_add_lshl_u32", Vgpr, 3;
    VXadU32       => "v_xad_u32", Vgpr, 3;
    VLshlOrB32    => "v_lshl_or_b32", Vgpr, 3;
    VAndOrB32     => "v_and_or_b32", Vgpr, 3;
    VOr3B32       => "v_or3_b32", Vgpr, 3;
    VBfeU32       => "v_bfe_u32", Vgpr, 2;
    VBfeI32       => "v_bfe_i32", Vgpr, 2;
    VBfmB32       => "v_bfm_b32", Vgpr, 2;
    VBfiB32       => "v_bfi_b32", Vgpr, 3;
    VAlignbitB32  => "v_alignbit_b32", Vgpr, 3;
    VAlignbyteB32 => "v_alignbyte_b32", Vgpr, 3;
    VPermB32      => "v_perm_b32", Vgpr, 3;
    VMin3I32      => "v_min3_i32", Vgpr, 3;
    VMin3U32      => "v_min3_u32", Vgpr, 3;
    VMax3I32      => "v_max3_i32", Vgpr, 3;
    VMax3U32      => "v_max3_u32", Vgpr, 3;
    VMed3I32      => "v_med3_i32", Vgpr, 3;
    VMed3U32      => "v_med3_u32", Vgpr, 3;

    // --- Vector compares (VOPC) --------------------------------------------
    VCmpEqI32  => "v_cmp_eq_i32", Vcc, 2;
    VCmpLgI32  => "v_cmp_ne_i32", Vcc, 2;
    VCmpLtI32  => "v_cmp_lt_i32", Vcc, 2;
    VCmpLeI32  => "v_cmp_le_i32", Vcc, 2;
    VCmpGtI32  => "v_cmp_gt_i32", Vcc, 2;
    VCmpGeI32  => "v_cmp_ge_i32", Vcc, 2;
    VCmpEqU32  => "v_cmp_eq_u32", Vcc, 2;
    VCmpLgU32  => "v_cmp_ne_u32", Vcc, 2;
    VCmpLtU32  => "v_cmp_lt_u32", Vcc, 2;
    VCmpLeU32  => "v_cmp_le_u32", Vcc, 2;
    VCmpGtU32  => "v_cmp_gt_u32", Vcc, 2;
    VCmpGeU32  => "v_cmp_ge_u32", Vcc, 2;
    VCmpxEqI32 => "v_cmpx_eq_i32", Exec, 2;
    VCmpxLgI32 => "v_cmpx_ne_i32", Exec, 2;
    VCmpxLtI32 => "v_cmpx_lt_i32", Exec, 2;
    VCmpxLeI32 => "v_cmpx_le_i32", Exec, 2;
    VCmpxGtI32 => "v_cmpx_gt_i32", Exec, 2;
    VCmpxGeI32 => "v_cmpx_ge_i32", Exec, 2;
    VCmpxEqU32 => "v_cmpx_eq_u32", Exec, 2;
    VCmpxLgU32 => "v_cmpx_ne_u32", Exec, 2;
    VCmpxLtU32 => "v_cmpx_lt_u32", Exec, 2;
    VCmpxLeU32 => "v_cmpx_le_u32", Exec, 2;
    VCmpxGtU32 => "v_cmpx_gt_u32", Exec, 2;
    VCmpxGeU32 => "v_cmpx_ge_u32", Exec, 2;

}
