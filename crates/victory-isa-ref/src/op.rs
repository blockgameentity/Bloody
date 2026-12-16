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
    /// Whether the result is an SGPR pair (the `_b64`/`_i64` scalar forms).
    /// Which *source* of such an instruction is the pair is the instruction's
    /// own business, stated where its semantics are.
    pub pair: bool,
    /// Whether the instruction reads VCC as an operand the mnemonic does not
    /// spell: `v_addc_u32` and `v_subb_u32` take a carry/borrow in from it.
    pub reads_vcc: bool,
}

macro_rules! ops {
    ($(
        $variant:ident => $name:literal, $dest:ident, $sources:literal
            $(, scc: $scc:literal)? $(, vcc: $vcc:literal)? $(, pair: $pair:literal)? $(, vccsrc: $vccsrc:literal)?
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
                        pair: false $(|| $pair)?,
                        reads_vcc: false $(|| $vccsrc)?,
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
    SMovB64      => "s_mov_b64", Sgpr, 1, pair: true;
    SNotB32      => "s_not_b32", Sgpr, 1, scc: true;
    SBreveB32    => "s_brev_b32", Sgpr, 1;
    SSextI32I8   => "s_sext_i32_i8", Sgpr, 1;
    SSextI32I16  => "s_sext_i32_i16", Sgpr, 1;
    SBitset0B32  => "s_bitset0_b32", Sgpr, 2;
    SBitset1B32  => "s_bitset1_b32", Sgpr, 2;
    SBitset0B64  => "s_bitset0_b64", Sgpr, 2, pair: true;
    SBitset1B64  => "s_bitset1_b64", Sgpr, 2, pair: true;
    SAddU32      => "s_add_u32", Sgpr, 2, scc: true;
    SAddI32      => "s_add_i32", Sgpr, 2, scc: true;
    SSubU32      => "s_sub_u32", Sgpr, 2, scc: true;
    SSubI32      => "s_sub_i32", Sgpr, 2, scc: true;
    SAddcU32     => "s_addc_u32", Sgpr, 2, scc: true;
    SSubbU32     => "s_subb_u32", Sgpr, 2, scc: true;
    SCselectB32  => "s_cselect_b32", Sgpr, 2;
    SAbsdiffI32  => "s_absdiff_i32", Sgpr, 2, scc: true;
    SMinI32      => "s_min_i32", Sgpr, 2, scc: true;
    SMinU32      => "s_min_u32", Sgpr, 2, scc: true;
    SMaxI32      => "s_max_i32", Sgpr, 2, scc: true;
    SMaxU32      => "s_max_u32", Sgpr, 2, scc: true;
    SAndB32      => "s_and_b32", Sgpr, 2, scc: true;
    SOrB32       => "s_or_b32", Sgpr, 2, scc: true;
    SXorB32      => "s_xor_b32", Sgpr, 2, scc: true;
    SAndn2B32    => "s_andn2_b32", Sgpr, 2, scc: true;
    SOrn2B32     => "s_orn2_b32", Sgpr, 2, scc: true;
    SNandB32     => "s_nand_b32", Sgpr, 2, scc: true;
    SNorB32      => "s_nor_b32", Sgpr, 2, scc: true;
    SXnorB32     => "s_xnor_b32", Sgpr, 2, scc: true;
    SLshlB32     => "s_lshl_b32", Sgpr, 2, scc: true;
    SLshrB32     => "s_lshr_b32", Sgpr, 2, scc: true;
    SAshrI32     => "s_ashr_i32", Sgpr, 2, scc: true;
    SLshlB64     => "s_lshl_b64", Sgpr, 2, scc: true, pair: true;
    SLshrB64     => "s_lshr_b64", Sgpr, 2, scc: true, pair: true;
    SAshrI64     => "s_ashr_i64", Sgpr, 2, scc: true, pair: true;
    SAndB64      => "s_and_b64", Sgpr, 2, scc: true, pair: true;
    SOrB64       => "s_or_b64", Sgpr, 2, scc: true, pair: true;
    SXorB64      => "s_xor_b64", Sgpr, 2, scc: true, pair: true;
    SAndn2B64    => "s_andn2_b64", Sgpr, 2, scc: true, pair: true;
    SOrn2B64     => "s_orn2_b64", Sgpr, 2, scc: true, pair: true;
    SNandB64     => "s_nand_b64", Sgpr, 2, scc: true, pair: true;
    SNorB64      => "s_nor_b64", Sgpr, 2, scc: true, pair: true;
    SXnorB64     => "s_xnor_b64", Sgpr, 2, scc: true, pair: true;
    SNotB64      => "s_not_b64", Sgpr, 1, scc: true, pair: true;
    // --- More scalar and 24-bit integer forms --------------------------------
    SCselectB64   => "s_cselect_b64", Sgpr, 2, pair: true;
    SWqmB32       => "s_wqm_b32", Sgpr, 1, scc: true;
    SWqmB64       => "s_wqm_b64", Sgpr, 1, scc: true, pair: true;
    SFf1I32B32    => "s_ff1_i32_b32", Sgpr, 1;
    SFf1I32B64    => "s_ff1_i32_b64", Sgpr, 1;
    SMulkI32      => "s_mulk_i32", Sgpr, 1;
    VSubrevF32    => "v_subrev_f32", Vgpr, 2;
    VMulU32U24    => "v_mul_u32_u24", Vgpr, 2;
    VMulI32I24    => "v_mul_i32_i24", Vgpr, 2;
    VMadU32U24    => "v_mad_u32_u24", Vgpr, 3;
    VMadI32I24    => "v_mad_i32_i24", Vgpr, 3;
    SAddkI32     => "s_addk_i32", Sgpr, 1, scc: true;
    SAbsI32      => "s_abs_i32", Sgpr, 1, scc: true;
    SBcnt0I32B32 => "s_bcnt0_i32_b32", Sgpr, 1, scc: true;
    SBcnt1I32B32 => "s_bcnt1_i32_b32", Sgpr, 1, scc: true;
    SCmpkEqI32   => "s_cmpk_eq_i32", Scc, 1, scc: true;
    SCmpkLgI32   => "s_cmpk_lg_i32", Scc, 1, scc: true;
    SCmpkGtI32   => "s_cmpk_gt_i32", Scc, 1, scc: true;
    SCmpkGeI32   => "s_cmpk_ge_i32", Scc, 1, scc: true;
    SCmpkLtI32   => "s_cmpk_lt_i32", Scc, 1, scc: true;
    SCmpkLeI32   => "s_cmpk_le_i32", Scc, 1, scc: true;
    SCmpkEqU32   => "s_cmpk_eq_u32", Scc, 1, scc: true;
    SCmpkLgU32   => "s_cmpk_lg_u32", Scc, 1, scc: true;
    SCmpkGtU32   => "s_cmpk_gt_u32", Scc, 1, scc: true;
    SCmpkGeU32   => "s_cmpk_ge_u32", Scc, 1, scc: true;
    SCmpkLtU32   => "s_cmpk_lt_u32", Scc, 1, scc: true;
    SCmpkLeU32   => "s_cmpk_le_u32", Scc, 1, scc: true;
    SBfeU32      => "s_bfe_u32", Sgpr, 2, scc: true;
    SBfeI32      => "s_bfe_i32", Sgpr, 2, scc: true;
    SBfmB32      => "s_bfm_b32", Sgpr, 2;
    SMulHiU32    => "s_mul_hi_u32", Sgpr, 2;
    SMulHiI32    => "s_mul_hi_i32", Sgpr, 2;
    SPackLlB32B16 => "s_pack_ll_b32_b16", Sgpr, 2;
    SMulI32      => "s_mul_i32", Sgpr, 2;
    SLshl1AddU32 => "s_lshl1_add_u32", Sgpr, 2, scc: true;
    SLshl2AddU32 => "s_lshl2_add_u32", Sgpr, 2, scc: true;
    SLshl3AddU32 => "s_lshl3_add_u32", Sgpr, 2, scc: true;
    SLshl4AddU32 => "s_lshl4_add_u32", Sgpr, 2, scc: true;
    SCmpEqI32    => "s_cmp_eq_i32", Scc, 2, scc: true;
    SCmpLgI32    => "s_cmp_lg_i32", Scc, 2, scc: true;
    SCmpGtI32    => "s_cmp_gt_i32", Scc, 2, scc: true;
    SCmpGeI32    => "s_cmp_ge_i32", Scc, 2, scc: true;
    SCmpLtI32    => "s_cmp_lt_i32", Scc, 2, scc: true;
    SCmpLeI32    => "s_cmp_le_i32", Scc, 2, scc: true;
    SCmpEqU32    => "s_cmp_eq_u32", Scc, 2, scc: true;
    SCmpLgU32    => "s_cmp_lg_u32", Scc, 2, scc: true;
    SCmpGtU32    => "s_cmp_gt_u32", Scc, 2, scc: true;
    SCmpGeU32    => "s_cmp_ge_u32", Scc, 2, scc: true;
    SCmpLtU32    => "s_cmp_lt_u32", Scc, 2, scc: true;
    SCmpLeU32    => "s_cmp_le_u32", Scc, 2, scc: true;

    // --- Vector (VOP1) ------------------------------------------------------
    VMovB32      => "v_mov_b32", Vgpr, 1;
    VNotB32      => "v_not_b32", Vgpr, 1;
    VBfrevB32    => "v_bfrev_b32", Vgpr, 1;
    // `v_frexp_mant_f32`/`v_frexp_exp_i32_f32` split a float into
    // `mant * 2^exp`; `v_ldexp_f32` puts it back together.
    VFrexpMantF32 => "v_frexp_mant_f32", Vgpr, 1;
    VFrexpExpI32F32 => "v_frexp_exp_i32_f32", Vgpr, 1;
    VLdexpF32    => "v_ldexp_f32", Vgpr, 2;

    // --- Vector (VOP2, and the same ops in VOP3 form) -----------------------
    // `v_addc_u32`/`v_subb_u32` take their carry in from VCC and write their
    // carry out back to it, so VCC is an operand here without being a source:
    // the two sources are the values being added, as the mnemonic reads.
    VAddNcU32    => "v_add_nc_u32", Vgpr, 2;
    VSubNcU32    => "v_sub_nc_u32", Vgpr, 2;
    VSubrevNcU32 => "v_subrev_nc_u32", Vgpr, 2;
    VAddCoU32    => "v_add_co_u32", Vgpr, 2, vcc: true;
    VSubCoU32    => "v_sub_co_u32", Vgpr, 2, vcc: true;
    VSubrevCoU32 => "v_subrev_co_u32", Vgpr, 2, vcc: true;
    VAddcU32     => "v_addc_u32", Vgpr, 2, vcc: true, vccsrc: true;
    VSubbU32     => "v_subb_u32", Vgpr, 2, vcc: true, vccsrc: true;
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
    VMbcntLoU32B32 => "v_mbcnt_lo_u32_b32", Vgpr, 2;
    VMbcntHiU32B32 => "v_mbcnt_hi_u32_b32", Vgpr, 2;
    // Cross-lane reads into an SGPR: `v_readlane_b32` takes the lane index
    // from its second source, `v_readfirstlane_b32` reads the lowest lane
    // EXEC enables, and both leave the word in every lane's copy.
    VReadlaneB32 => "v_readlane_b32", Sgpr, 2;
    VReadfirstlaneB32 => "v_readfirstlane_b32", Sgpr, 2;
    VCndmaskB32  => "v_cndmask_b32", Vgpr, 2;

    // --- Vector (VOP3 only) -------------------------------------------------
    VAdd3U32      => "v_add3_u32", Vgpr, 3;
    VLshlAddU32   => "v_lshl_add_u32", Vgpr, 3;
    VAddLshlU32   => "v_add_lshl_u32", Vgpr, 3;
    VXadU32       => "v_xad_u32", Vgpr, 3;
    VLshlOrB32    => "v_lshl_or_b32", Vgpr, 3;
    VAndOrB32     => "v_and_or_b32", Vgpr, 3;
    VOr3B32       => "v_or3_b32", Vgpr, 3;
    VBfeU32       => "v_bfe_u32", Vgpr, 3;
    VBfeI32       => "v_bfe_i32", Vgpr, 3;
    VBfmB32       => "v_bfm_b32", Vgpr, 2;
    VBfiB32       => "v_bfi_b32", Vgpr, 3;
    VAlignbitB32  => "v_alignbit_b32", Vgpr, 3;
    VAlignbyteB32 => "v_alignbyte_b32", Vgpr, 3;
    VPermB32      => "v_perm_b32", Vgpr, 3;
    // `v_permlanex16_b32`: lane `n` reads the lane a 4-bit selector names in the opposite
    // row of 16 of its 32-lane half (`lane::permlanex16`); the selectors are two SGPRs.
    VPermlanex16B32 => "v_permlanex16_b32", Vgpr, 3;
    VMin3I32      => "v_min3_i32", Vgpr, 3;
    VMin3U32      => "v_min3_u32", Vgpr, 3;
    VMax3I32      => "v_max3_i32", Vgpr, 3;
    VMax3U32      => "v_max3_u32", Vgpr, 3;
    VMed3I32      => "v_med3_i32", Vgpr, 3;
    VMed3U32      => "v_med3_u32", Vgpr, 3;
    VMed3F32      => "v_med3_f32", Vgpr, 3;
    VMin3F32      => "v_min3_f32", Vgpr, 3;
    VMax3F32      => "v_max3_f32", Vgpr, 3;

    // --- Vector 16-bit packing (VOP3P) --------------------------------------
    // One instruction, two 16-bit lanes: bits 15:0 of the destination is the
    // operation on the *low* halves and bits 31:16 the same on the *high*
    // halves, each half picked by `op_sel`/`op_sel_hi` (see
    // [`crate::run::Operands::half_select`]). Every one of these is 16 bits
    // wide, so a 16-bit shift count of 16 or more is a zero (or a sign fill)
    // and the arithmetic wraps at 16 bits.
    VPkMadI16       => "v_pk_mad_i16", Vgpr, 3;
    VPkMulLoU16     => "v_pk_mul_lo_u16", Vgpr, 2;
    VPkAddI16       => "v_pk_add_i16", Vgpr, 2;
    VPkSubI16       => "v_pk_sub_i16", Vgpr, 2;
    VPkLshlrevB16   => "v_pk_lshlrev_b16", Vgpr, 2;
    VPkLshrrevB16   => "v_pk_lshrrev_b16", Vgpr, 2;
    VPkAshrrevI16   => "v_pk_ashrrev_i16", Vgpr, 2;
    VPkMaxI16       => "v_pk_max_i16", Vgpr, 2;
    VPkMinI16       => "v_pk_min_i16", Vgpr, 2;
    VPkMadU16       => "v_pk_mad_u16", Vgpr, 3;
    VPkAddU16       => "v_pk_add_u16", Vgpr, 2;
    VPkSubU16       => "v_pk_sub_u16", Vgpr, 2;
    VPkMaxU16       => "v_pk_max_u16", Vgpr, 2;
    VPkMinU16       => "v_pk_min_u16", Vgpr, 2;
    VPkFmaF16       => "v_pk_fma_f16", Vgpr, 3;
    VPkAddF16       => "v_pk_add_f16", Vgpr, 2;
    VPkMulF16       => "v_pk_mul_f16", Vgpr, 2;
    VPkMinF16       => "v_pk_min_f16", Vgpr, 2;
    VPkMaxF16       => "v_pk_max_f16", Vgpr, 2;

    // --- Vector float (VOP2 and VOP3) ---------------------------------------
    // Exact IEEE-754, no fast-math: these are the ops where a wrong NaN or a
    // lost signed zero shows up.
    VAddF32       => "v_add_f32", Vgpr, 2;
    VSubF32       => "v_sub_f32", Vgpr, 2;
    VMulF32       => "v_mul_f32", Vgpr, 2;
    VMinF32       => "v_min_f32", Vgpr, 2;
    VMaxF32       => "v_max_f32", Vgpr, 2;
    // The legacy multiply flushes denormal inputs and results to zero.
    VMulLegacyF32 => "v_mul_legacy_f32", Vgpr, 2;
    // `v_fma_f32` rounds once; `v_mad_f32` is the multiply and the add, two
    // roundings. The accumulator is the third source in both.
    VFmaF32       => "v_fma_f32", Vgpr, 3;
    VMadF32       => "v_mad_f32", Vgpr, 3;

    // --- Vector conversion and one-input float (VOP1) -----------------------
    // The transcendentals are the manual's ideal functions rounded once: the
    // hardware is within 1 ulp of them, so a comparison against them has to
    // allow for that (`victory-spirv-emit`'s `archdiff` does).
    VCvtF32U32    => "v_cvt_f32_u32", Vgpr, 1;
    VCvtF32I32    => "v_cvt_f32_i32", Vgpr, 1;
    VCvtU32F32    => "v_cvt_u32_f32", Vgpr, 1;
    VCvtI32F32    => "v_cvt_i32_f32", Vgpr, 1;
    VCvtFlrI32F32 => "v_cvt_flr_i32_f32", Vgpr, 1;
    VCvtRpiI32F32 => "v_cvt_rpi_i32_f32", Vgpr, 1;
    VCvtPkU8F32   => "v_cvt_pk_u8_f32", Vgpr, 3;
    VCvtF32Ubyte0 => "v_cvt_f32_ubyte0", Vgpr, 1;
    VCvtF32Ubyte1 => "v_cvt_f32_ubyte1", Vgpr, 1;
    VCvtF32Ubyte2 => "v_cvt_f32_ubyte2", Vgpr, 1;
    VCvtF32Ubyte3 => "v_cvt_f32_ubyte3", Vgpr, 1;
    VTruncF32     => "v_trunc_f32", Vgpr, 1;
    VFloorF32     => "v_floor_f32", Vgpr, 1;
    VCeilF32      => "v_ceil_f32", Vgpr, 1;
    VRndneF32     => "v_rndne_f32", Vgpr, 1;
    VFractF32     => "v_fract_f32", Vgpr, 1;
    VRcpF32       => "v_rcp_f32", Vgpr, 1;
    VRcpIflagF32  => "v_rcp_iflag_f32", Vgpr, 1;
    VRsqF32       => "v_rsq_f32", Vgpr, 1;
    VSqrtF32      => "v_sqrt_f32", Vgpr, 1;
    VExpF32       => "v_exp_f32", Vgpr, 1;
    VLogF32       => "v_log_f32", Vgpr, 1;
    VSinF32       => "v_sin_f32", Vgpr, 1;
    VCosF32       => "v_cos_f32", Vgpr, 1;

    // --- Vector compares (VOPC) --------------------------------------------
    // The manual's eight predicate rows: F, LT, EQ, LE, GT, NE (spelt LG),
    // GE, T. The 64-bit family's `f`/`t` forms are the same two rows.
    VCmpFI32   => "v_cmp_f_i32", Vcc, 2;
    VCmpFU32   => "v_cmp_f_u32", Vcc, 2;
    VCmpTI32   => "v_cmp_t_i32", Vcc, 2;
    VCmpTU32   => "v_cmp_t_u32", Vcc, 2;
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
    VCmpxFI32  => "v_cmpx_f_i32", Exec, 2;
    VCmpxFU32  => "v_cmpx_f_u32", Exec, 2;
    VCmpxTI32  => "v_cmpx_t_i32", Exec, 2;
    VCmpxTU32  => "v_cmpx_t_u32", Exec, 2;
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
    // The 64-bit unsigned family: each source is an SGPR or VGPR pair, and the
    // eight rows are the same eight.
    VCmpFU64   => "v_cmp_f_u64", Vcc, 2;
    VCmpLtU64  => "v_cmp_lt_u64", Vcc, 2;
    VCmpEqU64  => "v_cmp_eq_u64", Vcc, 2;
    VCmpLeU64  => "v_cmp_le_u64", Vcc, 2;
    VCmpGtU64  => "v_cmp_gt_u64", Vcc, 2;
    VCmpLgU64  => "v_cmp_ne_u64", Vcc, 2;
    VCmpGeU64  => "v_cmp_ge_u64", Vcc, 2;
    VCmpTU64   => "v_cmp_t_u64", Vcc, 2;
    VCmpxFU64  => "v_cmpx_f_u64", Exec, 2;
    VCmpxLtU64 => "v_cmpx_lt_u64", Exec, 2;
    VCmpxEqU64 => "v_cmpx_eq_u64", Exec, 2;
    VCmpxLeU64 => "v_cmpx_le_u64", Exec, 2;
    VCmpxGtU64 => "v_cmpx_gt_u64", Exec, 2;
    VCmpxLgU64 => "v_cmpx_ne_u64", Exec, 2;
    VCmpxGeU64 => "v_cmpx_ge_u64", Exec, 2;
    VCmpxTU64  => "v_cmpx_t_u64", Exec, 2;
    // The `f32` family: the same sixteen rows the manual gives for VOPC, with
    // the ordered rows false and the `n` rows (and `u`) true for a NaN.
    VCmpFF32    => "v_cmp_f_f32", Vcc, 2;
    VCmpLtF32   => "v_cmp_lt_f32", Vcc, 2;
    VCmpEqF32   => "v_cmp_eq_f32", Vcc, 2;
    VCmpLeF32   => "v_cmp_le_f32", Vcc, 2;
    VCmpGtF32   => "v_cmp_gt_f32", Vcc, 2;
    VCmpLgF32   => "v_cmp_lg_f32", Vcc, 2;
    VCmpGeF32   => "v_cmp_ge_f32", Vcc, 2;
    VCmpOF32    => "v_cmp_o_f32", Vcc, 2;
    VCmpUF32    => "v_cmp_u_f32", Vcc, 2;
    VCmpNgeF32  => "v_cmp_nge_f32", Vcc, 2;
    VCmpNlgF32  => "v_cmp_nlg_f32", Vcc, 2;
    VCmpNgtF32  => "v_cmp_ngt_f32", Vcc, 2;
    VCmpNleF32  => "v_cmp_nle_f32", Vcc, 2;
    VCmpNeqF32  => "v_cmp_neq_f32", Vcc, 2;
    VCmpNltF32  => "v_cmp_nlt_f32", Vcc, 2;
    VCmpTF32    => "v_cmp_t_f32", Vcc, 2;
    VCmpxFF32   => "v_cmpx_f_f32", Exec, 2;
    VCmpxLtF32  => "v_cmpx_lt_f32", Exec, 2;
    VCmpxEqF32  => "v_cmpx_eq_f32", Exec, 2;
    VCmpxLeF32  => "v_cmpx_le_f32", Exec, 2;
    VCmpxGtF32  => "v_cmpx_gt_f32", Exec, 2;
    VCmpxLgF32  => "v_cmpx_lg_f32", Exec, 2;
    VCmpxGeF32  => "v_cmpx_ge_f32", Exec, 2;
    VCmpxOF32   => "v_cmpx_o_f32", Exec, 2;
    VCmpxUF32   => "v_cmpx_u_f32", Exec, 2;
    VCmpxNgeF32 => "v_cmpx_nge_f32", Exec, 2;
    VCmpxNlgF32 => "v_cmpx_nlg_f32", Exec, 2;
    VCmpxNgtF32 => "v_cmpx_ngt_f32", Exec, 2;
    VCmpxNleF32 => "v_cmpx_nle_f32", Exec, 2;
    VCmpxNeqF32 => "v_cmpx_neq_f32", Exec, 2;
    VCmpxNltF32 => "v_cmpx_nlt_f32", Exec, 2;
    VCmpxTF32   => "v_cmpx_t_f32", Exec, 2;
    // `v_cmp_class_f32 src, mask`: bit k of the mask selects one class of src.
    VCmpClassF32  => "v_cmp_class_f32", Vcc, 2;
    VCmpxClassF32 => "v_cmpx_class_f32", Exec, 2;

}
