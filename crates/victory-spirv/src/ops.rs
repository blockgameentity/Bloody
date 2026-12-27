//! The opcodes and enumerations a shader names, one enum per operand kind.

/// One instruction's opcode.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum Op {
    Nop = 0,
    Undef = 1,
    SourceContinued = 2,
    Source = 3,
    SourceExtension = 4,
    Name = 5,
    MemberName = 6,
    String = 7,
    Line = 8,
    Extension = 10,
    ExtInstImport = 11,
    ExtInst = 12,
    MemoryModel = 14,
    EntryPoint = 15,
    ExecutionMode = 16,
    Capability = 17,
    TypeVoid = 19,
    TypeBool = 20,
    TypeInt = 21,
    TypeFloat = 22,
    TypeVector = 23,
    TypeMatrix = 24,
    TypeImage = 25,
    TypeSampler = 26,
    TypeSampledImage = 27,
    TypeArray = 28,
    TypeRuntimeArray = 29,
    TypeStruct = 30,
    TypeOpaque = 31,
    TypePointer = 32,
    TypeFunction = 33,
    /// `SPV_KHR_untyped_pointers`: a pointer that remembers its storage
    /// class only, which is what a descriptor-heap index is walked with.
    /// Read back from a module `spirv-as` assembled from the *name* and
    /// `spirv-val` accepted: `OpTypeUntypedPointerKHR` writes 4417.
    TypeUntypedPointerKHR = 4417,
    /// `SPV_EXT_descriptor_heap`: a buffer descriptor's storage class.
    TypeBufferEXT = 5115,
    /// `SPV_EXT_descriptor_heap`: turn a buffer descriptor into a pointer.
    BufferPointerEXT = 5119,
    /// `SPV_KHR_ray_query` (numbers from spirv-headers 1.4.363 `spirv.h`).
    TypeRayQueryKHR = 4472,
    TypeAccelerationStructureKHR = 5341,
    ConvertUToAccelerationStructureKHR = 4447,
    RayQueryInitializeKHR = 4473,
    RayQueryTerminateKHR = 4474,
    RayQueryGenerateIntersectionKHR = 4475,
    RayQueryConfirmIntersectionKHR = 4476,
    RayQueryProceedKHR = 4477,
    RayQueryGetIntersectionTypeKHR = 4479,
    RayQueryGetRayTMinKHR = 6016,
    RayQueryGetRayFlagsKHR = 6017,
    RayQueryGetIntersectionTKHR = 6018,
    RayQueryGetIntersectionInstanceCustomIndexKHR = 6019,
    RayQueryGetIntersectionInstanceIdKHR = 6020,
    RayQueryGetIntersectionInstanceShaderBindingTableRecordOffsetKHR = 6021,
    RayQueryGetIntersectionGeometryIndexKHR = 6022,
    RayQueryGetIntersectionPrimitiveIndexKHR = 6023,
    RayQueryGetIntersectionBarycentricsKHR = 6024,
    RayQueryGetIntersectionFrontFaceKHR = 6025,
    RayQueryGetIntersectionCandidateAABBOpaqueKHR = 6026,
    RayQueryGetWorldRayDirectionKHR = 6029,
    RayQueryGetWorldRayOriginKHR = 6030,
    /// `SPV_KHR_ray_tracing_position_fetch`: the hit triangle's three vertices.
    RayQueryGetIntersectionTriangleVertexPositionsKHR = 5340,
    ConstantTrue = 41,
    ConstantFalse = 42,
    Constant = 43,
    ConstantComposite = 44,
    ConstantSampler = 45,
    ConstantNull = 46,
    SpecConstantTrue = 48,
    SpecConstantFalse = 49,
    SpecConstant = 50,
    SpecConstantComposite = 51,
    Function = 54,
    FunctionParameter = 55,
    FunctionEnd = 56,
    FunctionCall = 57,
    Variable = 59,
    /// `SPV_KHR_untyped_pointers`: a module-scope variable whose type is an
    /// untyped pointer (the shape `%res_heap = OpUntypedVariableKHR ...`).
    /// Read back from a module `spirv-as` assembled from the *name*: 4418.
    /// Vulkan also requires a `UniformConstant` one to name a data type
    /// unless it is decorated `SamplerHeapEXT` (`VUID-...-11347`).
    UntypedVariableKHR = 4418,
    /// `OpUntypedAccessChainKHR`: walk into the object an untyped pointer
    /// designates, naming the type at the end.
    UntypedAccessChainKHR = 4419,
    ImageTexelPointer = 60,
    Load = 61,
    Store = 62,
    CopyMemory = 63,
    CopyMemorySized = 64,
    AccessChain = 65,
    InBoundsAccessChain = 66,
    ArrayLength = 68,
    Decorate = 71,
    MemberDecorate = 72,
    DecorateId = 332,
    VectorExtractDynamic = 77,
    VectorInsertDynamic = 78,
    VectorShuffle = 79,
    CompositeConstruct = 80,
    CompositeExtract = 81,
    CompositeInsert = 82,
    CopyObject = 83,
    Transpose = 84,
    SampledImage = 86,
    ImageSampleImplicitLod = 87,
    ImageSampleExplicitLod = 88,
    ImageSampleDrefExplicitLod = 90,
    ImageSampleDrefImplicitLod = 89,
    ImageSampleProjImplicitLod = 91,
    ImageFetch = 95,
    ImageGather = 96,
    ImageRead = 98,
    ImageWrite = 99,
    Image = 100,
    ImageQuerySizeLod = 103,
    ImageQuerySize = 104,
    ImageQueryLod = 105,
    ImageQueryLevels = 106,
    ImageQuerySamples = 107,
    ConvertFToU = 109,
    ConvertFToS = 110,
    ConvertSToF = 111,
    ConvertUToF = 112,
    UConvert = 113,
    SConvert = 114,
    FConvert = 115,
    QuantizeToF16 = 116,
    ConvertPtrToU = 117,
    ConvertUToPtr = 120,
    Bitcast = 124,
    SNegate = 126,
    FNegate = 127,
    IAdd = 128,
    FAdd = 129,
    ISub = 130,
    FSub = 131,
    IMul = 132,
    FMul = 133,
    UDiv = 134,
    SDiv = 135,
    FDiv = 136,
    UMod = 137,
    SRem = 138,
    SMod = 139,
    FRem = 140,
    FMod = 141,
    VectorTimesScalar = 142,
    MatrixTimesScalar = 143,
    VectorTimesMatrix = 144,
    MatrixTimesVector = 145,
    MatrixTimesMatrix = 146,
    OuterProduct = 147,
    Dot = 148,
    IAddCarry = 149,
    ISubBorrow = 150,
    UMulExtended = 151,
    SMulExtended = 152,
    Any = 154,
    All = 155,
    IsNan = 156,
    IsInf = 157,
    IsFinite = 158,
    IsNormal = 159,
    LogicalEqual = 164,
    LogicalNotEqual = 165,
    LogicalOr = 166,
    LogicalAnd = 167,
    LogicalNot = 168,
    Select = 169,
    IEqual = 170,
    INotEqual = 171,
    UGreaterThan = 172,
    SGreaterThan = 173,
    UGreaterThanEqual = 174,
    SGreaterThanEqual = 175,
    ULessThan = 176,
    SLessThan = 177,
    ULessThanEqual = 178,
    SLessThanEqual = 179,
    FOrdEqual = 180,
    FUnordEqual = 181,
    FOrdNotEqual = 182,
    FUnordNotEqual = 183,
    FOrdLessThan = 184,
    FUnordLessThan = 185,
    FOrdGreaterThan = 186,
    FUnordGreaterThan = 187,
    FOrdLessThanEqual = 188,
    FUnordLessThanEqual = 189,
    FOrdGreaterThanEqual = 190,
    FUnordGreaterThanEqual = 191,
    ShiftRightLogical = 194,
    ShiftRightArithmetic = 195,
    ShiftLeftLogical = 196,
    BitwiseOr = 197,
    BitwiseXor = 198,
    BitwiseAnd = 199,
    Not = 200,
    BitFieldInsert = 201,
    BitFieldSExtract = 202,
    BitFieldUExtract = 203,
    BitReverse = 204,
    BitCount = 205,
    DPdx = 207,
    DPdy = 208,
    Fwidth = 209,
    DPdxFine = 210,
    DPdyFine = 211,
    FwidthFine = 212,
    DPdxCoarse = 213,
    DPdyCoarse = 214,
    FwidthCoarse = 215,
    EmitVertex = 218,
    EndPrimitive = 219,
    AtomicLoad = 227,
    AtomicStore = 228,
    AtomicExchange = 229,
    AtomicCompareExchange = 230,
    AtomicIIncrement = 232,
    AtomicIDecrement = 233,
    AtomicIAdd = 234,
    AtomicISub = 235,
    AtomicSMin = 236,
    AtomicUMin = 237,
    AtomicSMax = 238,
    AtomicUMax = 239,
    AtomicAnd = 240,
    AtomicOr = 241,
    AtomicXor = 242,
    Phi = 245,
    LoopMerge = 246,
    SelectionMerge = 247,
    Label = 248,
    Branch = 249,
    BranchConditional = 250,
    Switch = 251,
    Kill = 252,
    Return = 253,
    ReturnValue = 254,
    Unreachable = 255,
    LifetimeStart = 256,
    LifetimeStop = 257,
    /// `OpGroupNonUniformElect`: true in the first active lane (333).
    GroupNonUniformElect = 333,
    // 338 in the SPIR-V spec; 352 is `OpGroupNonUniformFMul`, which takes a
    // group operation and made every `v_readfirstlane` module invalid.
    GroupNonUniformBroadcastFirst = 338,
    /// `OpGroupNonUniformBallot`: per-lane boolean to 128-bit subgroup mask (339).
    GroupNonUniformBallot = 339,
    /// `OpGroupNonUniformBallotBitCount`: bitcount/scan of a ballot mask (342).
    GroupNonUniformBallotBitCount = 342,
    /// `OpGroupNonUniformShuffle`: one lane's value, chosen per lane (345).
    GroupNonUniformShuffle = 345,
    /// `OpGroupNonUniformShuffleXor`: the value of lane `own ^ mask` (346).
    GroupNonUniformShuffleXor = 346,
    /// `OpGroupNonUniformQuadBroadcast`: the value of one lane of the own quad (365).
    GroupNonUniformQuadBroadcast = 365,
    /// `OpGroupNonUniformQuadSwap`: the value across the own quad, by direction (366).
    GroupNonUniformQuadSwap = 366,
    /// `OpGroupNonUniform<op>` arithmetic (349-361): a group operation over
    /// the active invocations (`wave_reduce.rs`).
    GroupNonUniformIAdd = 349,
    GroupNonUniformSMin = 353,
    GroupNonUniformUMin = 354,
    GroupNonUniformFMin = 355,
    GroupNonUniformSMax = 356,
    GroupNonUniformUMax = 357,
    GroupNonUniformFMax = 358,
    GroupNonUniformBitwiseAnd = 359,
    GroupNonUniformBitwiseOr = 360,
    GroupNonUniformBitwiseXor = 361,
    ControlBarrier = 224,
    MemoryBarrier = 225,
    /// `SPV_EXT_mesh_shader`: `OpSetMeshOutputsEXT` (spirv-as: 5295).
    SetMeshOutputsEXT = 5295,
    /// `SPV_EXT_fragment_shader_interlock`: the critical section of a fragment shader.
    BeginInvocationInterlockEXT = 5364,
    EndInvocationInterlockEXT = 5365,
}
/// A capability the module declares.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum Capability {
    Matrix = 0,
    Shader = 1,
    Geometry = 2,
    Tessellation = 3,
    Addresses = 4,
    Linkage = 5,
    Kernel = 6,
    Vector16 = 7,
    Float16Buffer = 8,
    Float16 = 9,
    Float64 = 10,
    Int64 = 11,
    Int64Atomics = 12,
    Int16 = 22,
    Int8 = 39,
    StorageBuffer16BitAccess = 4433,
    StorageBuffer8BitAccess = 4448,
    MinLod = 42,
    ImageQuery = 50,
    DerivativeControl = 51,
    SampledBuffer = 46,
    StorageImageReadWithoutFormat = 55,
    StorageImageWriteWithoutFormat = 56,
    MultiViewport = 70,
    ClipDistance = 32,
    CullDistance = 33,
    SampleMask = 34,
    SampleRateShading = 35,
    DrawParameters = 4427,
    GroupNonUniform = 61,
    /// What `OpGroupNonUniformBroadcastFirst` needs.
    GroupNonUniformBallot = 64,
    /// What `OpGroupNonUniformShuffle` needs: a lane-selected read.
    GroupNonUniformShuffle = 65,
    /// What `OpGroupNonUniformQuadBroadcast` needs.
    GroupNonUniformQuad = 68,
    /// What `OpGroupNonUniformIAdd`/`UMin`/`BitwiseOr`... need.
    GroupNonUniformArithmetic = 63,
    SubgroupBallotKHR = 4423,
    SubgroupVoteKHR = 4431,
    PhysicalStorageBufferAddresses = 5347,

    /// `SPV_KHR_untyped_pointers`: what makes an untyped pointer and its
    /// `OpUntypedAccessChainKHR` legal.
    /// Read back from a module `spirv-as` assembled from the *name* and
    /// `spirv-val` accepted: `OpCapability UntypedPointersKHR` writes 4473.
    UntypedPointersKHR = 4473,
    /// `SPV_EXT_descriptor_heap`: a shader reads a heap by index with no set.
    /// Read back from a module `spirv-as` assembled from the *name* and
    /// `spirv-val` accepted: `OpCapability DescriptorHeapEXT` writes 5128.
    DescriptorHeapEXT = 5128,
    VulkanMemoryModel = 5345,
    ShaderNonUniform = 5301,
    RuntimeDescriptorArray = 5302,
    SampledImageArrayNonUniformIndexing = 5307,
    ImageRobustAccess = 4484,
    /// `SPV_EXT_mesh_shader` (spirv-as: 5283).
    MeshShadingEXT = 5283,
    /// `SPV_EXT_fragment_shader_interlock`.
    FragmentShaderSampleInterlockEXT = 5363,
    FragmentShaderPixelInterlockEXT = 5378,
    /// `SPV_KHR_ray_query`.
    RayQueryKHR = 4472,
    /// `SPV_KHR_ray_tracing_position_fetch`, for a ray query.
    RayQueryPositionFetchKHR = 5391,
    /// `SPV_KHR_float_controls` (core in SPIR-V 1.4): the denormal execution modes.
    DenormPreserve = 4464,
    DenormFlushToZero = 4465,
    /// `SPV_KHR_float_controls`: NaN, infinity and the sign of zero kept (no fast-math folds).
    SignedZeroInfNanPreserve = 4466,
    /// `SPV_KHR_quad_control`: `QuadDerivativesKHR` / `RequireFullQuadsKHR`, `OpGroupNonUniformQuadAllKHR`.
    QuadControlKHR = 5087,
    /// `SPV_KHR_compute_shader_derivatives`: `DerivativeGroupLinearKHR`.
    ComputeDerivativeGroupLinearKHR = 5350,
}

/// The address model the module assumes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum AddressingModel {
    Logical = 0,
    Physical32 = 1,
    Physical64 = 2,
    PhysicalStorageBuffer64 = 5348,
}

/// The memory model the module assumes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum MemoryModel {
    Simple = 0,
    Glsl450 = 1,
    OpenCl = 2,
    Vulkan = 3,
}

/// Which kind of program an entry point is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum ExecutionModel {
    Vertex = 0,
    TessellationControl = 1,
    TessellationEvaluation = 2,
    Geometry = 3,
    Fragment = 4,
    GlCompute = 5,
    Kernel = 6,
    /// `VK_EXT_mesh_shader` (SPIR-V extension `SPV_EXT_mesh_shader`).
    TaskNV = 5267,
    MeshNV = 5268,
    /// `SPV_EXT_mesh_shader` (spirv-as: 5365).
    MeshEXT = 5365,
}

/// The ways an entry point's behaviour is restricted.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum ExecutionMode {
    Invocations = 0,
    SpacingEqual = 1,
    OriginUpperLeft = 7,
    OriginLowerLeft = 8,
    EarlyFragmentTests = 9,
    DepthReplacing = 12,
    DepthGreater = 14,
    DepthLess = 15,
    DepthUnchanged = 16,
    LocalSize = 17,
    LocalSizeHint = 18,
    InputPoints = 19,
    InputLines = 20,
    InputTriangles = 22,
    OutputVertices = 26,
    OutputLineStrip = 27,
    OutputTriangleStrip = 28,
    LocalSizeId = 38,
    SubgroupSize = 35,
    /// `SPV_EXT_mesh_shader` (spirv-as: 5270, 5298).
    OutputPrimitivesEXT = 5270,
    OutputTrianglesEXT = 5298,
    /// `SPV_EXT_fragment_shader_interlock`: fragments of one pixel (sample) enter the section in primitive order.
    PixelInterlockOrderedEXT = 5366,
    SampleInterlockOrderedEXT = 5368,
    /// `SPV_KHR_float_controls`: denormals of one bit width kept, or flushed
    /// to zero (the literal is the width).
    DenormPreserve = 4459,
    DenormFlushToZero = 4460,
    /// `SPV_KHR_float_controls`: NaN, infinity and signed zero of one bit width kept as IEEE says.
    SignedZeroInfNanPreserve = 4461,
    /// `SPV_KHR_quad_control` (the derivative group is the quad / helper lanes spawned so every quad is full).
    QuadDerivativesKHR = 5088,
    RequireFullQuadsKHR = 5089,
    /// `SPV_KHR_compute_shader_derivatives`: derivatives over four consecutive `LocalInvocationIndex`.
    DerivativeGroupLinearKHR = 5290,
    /// `SPV_KHR_maximal_reconvergence`.
    MaximallyReconvergesKHR = 6023,
}
