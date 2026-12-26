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

//! Every place of the title (game_scarlett_master.exe 1.0.2.1) the ultrawide patches write to: where,
//! how many bytes, and the XXH3-128 of the stock bytes. No byte of the title is kept here.

/// Bytes of the title that are replaced: `len` at the image offset `at`, stock if they hash to `hash`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Site {
    pub at: usize,
    pub len: usize,
    pub hash: &'static str,
}

const fn site(at: usize, len: usize, hash: &'static str) -> Site {
    Site { at, len, hash }
}

/// The title's five output modes, `(width, height, fps, 1)` each.
pub const PRESETS: Site = site(0x615c0c0, 80, "90e733ec7b54beffa24c08e66dcc12c2");
/// `jbe` over the `int3` that fires when over 2 MiB of the back-buffer pool is left over.
pub const POOL_ASSERT: Site = site(0x247af2b, 2, "6b7403cfd12010a1dc0dbfe6ecbc1d7f");
/// The settings' output size handed to the title's setter.
pub const OUTPUT_SIZE: Site = site(0x224352b, 61, "3a5e20641dfaa2a2066f8f74ffc73b39");
/// Two floats, 3840 and 2160: the default viewport.
pub const FALLBACK_SIZE: Site = site(0x615a3ec, 8, "998549c37a386f025954e0b86d3152a8");
/// The load of the settings preview panels' viewport size.
pub const SCREEN_RECT: Site = site(0x58048d4, 8, "22c36a4db4b7a1a41064d5cc5cf56022");
/// `lea` of the output width the UI pixel size is made from.
pub const UI_PIXEL_W: Site = site(0x1f77fc5, 7, "a8634f9419a5527b1a2cda38bb841f92");
/// `lea` of the output height the UI pixel size is made from.
pub const UI_PIXEL_H: Site = site(0x1f77fd4, 7, "1ecfdcd4427b599d9fda3c91c88a2f0e");
/// `jbe` over the code that narrows the UI to a centred window past 16:9.
pub const UI_WINDOW: Site = site(0x32be289, 2, "2f27cbcb320b72419fe34707e74a98e9");
/// Size of Series X's render-target heap (a `u64`, 2199 MiB).
pub const TARGET_HEAP: Site = site(0x61862b8, 8, "c689ec0c9f7a204f723b57bf2790bc68");
/// The reservation of the per-frame target page pool (64 KiB pages).
pub const PAGE_POOL: Site = site(0x1d488ac, 24, "01aaa1056f7877fb206c9b46487c70fc");
/// `lea`s of the page array of [`PAGE_POOL`].
pub const PAGE_ARRAY: [Site; 4] = [
    site(0x2473fa1, 7, "ad84ec1392f0b537b2699844ec214d02"),
    site(0x2474079, 7, "f74b0bbbec23cab97c8c1d30cf9532d4"),
    site(0x24740ec, 7, "fb1feb4b4adf2381e711ada8ae9f7cd9"),
    site(0x5eb278d, 7, "3f7799b5cbe22156b64fb467978fb0d9"),
];
/// `mov dword [rcx+90h], 2/3`: the scene's size over the output's.
pub const SCENE_SCALE: Site = site(0x28f1e78, 10, "d72f155f37db424e88f3c70c2365a82b");
/// Eight aspect ratios the title snaps to.
pub const ASPECTS: Site = site(0x654fc80, 32, "69281ade2b454b66befa1b7d5cf5ab38");
/// Calls of the base aspect getter (`+0x73c0d0`, always 16:9) that must give the output's ratio. The
/// getter is a leaf that writes nothing but `xmm0`, and so is ours: whatever its callers keep in other
/// registers or flags across the call stays as it was.
pub const ASPECT_CALL: [Site; 12] = [
    // The scene and cutscene cameras (VI-Ultrawide's five).
    site(0x417ab11, 5, "6e3f8a784b402cbebd640e9bbcf5042b"),
    site(0x4193a69, 5, "d2f81a6b9eef40d3755c8821094261a2"),
    site(0x418aac9, 5, "ff7fa2cecfb11ced4de8736dfd2f0bf6"),
    site(0x41798aa, 5, "1408bd6a740265a68b3604b0e0b6b896"),
    site(0x4163225, 5, "5471654aa77ea842af5e824ef7c612e6"),
    // View volumes made from a camera's vertical field of view: the five-plane search volume, the
    // frustum an entity job tests against, and the camera frustum kept at its owner's +0x820.
    site(0x1295e52, 5, "77e0bb9f403895635d3f211d07f1666d"),
    site(0x2e2075e, 5, "934727ee4c0d88f85b8ae522b4aa578b"),
    site(0x737d0d, 5, "af33915a7a033318de847000d1dc5d0b"),
    // The view cone an entity's box is tested with before its share of the screen is measured.
    site(0x36aa738, 5, "fce6258661b97db431a22d0e77d84b85"),
    // Targeting: distance from the screen's centre in screen heights, for a target and for its parts.
    site(0x73be75, 5, "1fbe359b47b2330adb52466c619d17b7"),
    site(0x73bf6d, 5, "feac80743d9ce370f9b1c3fb28ddcac1"),
    // The off-screen arrow's circle, 0.4 screen heights around the centre.
    site(0xe45f87, 5, "a18c22c7c1c553ee77d38614e0244eb3"),
];
/// The getter's other three callers, which keep 16:9 (`docs/ultrawide.md` says why): the cinematic
/// bars (but see [`BARS_TOP`]), the aim offset of a framed shot, and the distance that fits a box into the view.
pub const ASPECT_KEPT: [usize; 3] = [0x1914852, 0x1d5030d, 0x4a24418];
/// The multiply by 16:9 in the field-of-view scaling.
pub const FOV_BASE: Site = site(0x4163240, 8, "4a9f763fccb524a3e44eb8d64ce9709c");
/// The call that snaps the aspect ratio to the table in the field-of-view scaling.
pub const FOV_SNAP: Site = site(0x416323b, 5, "5a2dbdd4a0f1cd217fdd61b0781d345c");
/// The test before the UI composite uploads its constants.
pub const PROJECTION: Site = site(0x4fa3227, 5, "6baf497d9de4fe4a7c0df543e557c4df");
/// The call that fetches a canvas's design size.
pub const CANVAS_FIT: Site = site(0x12a5002, 5, "0285d92c5d0317bdb9f8d8e5406a3e99");
/// Entry of a UI movie's view update.
pub const VIEW_UPDATE: Site = site(0x13cc090, 11, "c76df28bb1e94414ad50d28e0d4a0557");
/// The view update's load of the movie's scale mode.
pub const SCALE_MODE: Site = site(0x13cc16f, 6, "4796351d7da42b86aacfa51e2831f7fb");
/// Entry of a UI movie's `SetViewport`.
pub const SET_VIEWPORT: Site = site(0x13cbca0, 6, "cb6f8717d3252f1a7c91abdc4cf966e1");
/// The branch that hands the UI the scene's depth buffer.
pub const DEPTH_GET: Site = site(0x31a7dc, 6, "b502deebec663fdcb3bd430c4d47d0ed");
/// The branch that skips making a depth buffer for the UI.
pub const DEPTH_MAKE: Site = site(0x1edba18, 6, "839d2a577936a9404584523e3df29a60");
/// Entry of a UI movie wrapper's update.
pub const MOVIE_UPDATE: Site = site(0x590c90, 7, "2a9ebfb7d894216c6ce4582b843a7060");
/// The pause map camera takes its window size.
pub const MAP_CAM: Site = site(0xaca563, 6, "d3e010e4b0441e9b1a22745f19c5ef74");
/// The pause map overlays take their size.
pub const MAP_OVERLAYS: Site = site(0x2a60e7d, 6, "d5c10c7a5008f2674137d641900e9ba4");
/// Entry of the pause map window setup.
pub const MAP_WINDOW: Site = site(0x1833ea0, 7, "41c2b682160a4b3f1809f68e1119e81f");
/// The pause map cursor stores x.
pub const CURSOR_X: Site = site(0x2324701, 11, "89d02bed5bdbfbf3d1104760e5ec2e49");
/// The pause map cursor stores y.
pub const CURSOR_Y: Site = site(0x2324714, 5, "ab2ed59d0019c360d60b9dc0d5a607d5");
/// The pause map cursor is handed to the map renderer.
pub const CURSOR_DRAW: Site = site(0x232474a, 13, "ff2895c4c13a5497319c8d14766211c1");
/// Loads of the pause map cursor: four want screen pixels, the last one UI pixels.
pub const CURSOR_READ: [Site; 5] = [
    site(0x2324f1d, 8, "e2eb73bc719c854020f7b62f4c6904d3"),
    site(0x2322fec, 8, "d77c6bf58c4632c6cc21c10c1a67cc6e"),
    site(0x23240fa, 8, "e2eb73bc719c854020f7b62f4c6904d3"),
    site(0x232415d, 8, "cbe7fb6c970c3bcf4b9807e3a316e941"),
    site(0x2324356, 8, "e2eb73bc719c854020f7b62f4c6904d3"),
];
/// The map renderer's loads of the map window's size: index 3 is the height, the others the width or both.
pub const CAM_SIZE: [Site; 5] = [
    site(0x2a7d60b, 8, "6751964086bd1191e0a84ff5e4de9d51"),
    site(0x2a7d664, 8, "29ec79fc96ffc514d658a9d3e261ddf5"),
    site(0x2a7d822, 8, "37ff5599696e55bf4180e94176d5a539"),
    site(0x2a7d82e, 8, "fd3ef04675af7c3ab55371f1aedbe4c7"),
    site(0x22c76d2, 7, "a7f3b6eaa152ab52a6498ed0c20f4340"),
];
/// `vbroadcastss` of 16:9, the ratio cinematic bars at the top and bottom are measured against.
pub const BARS_TOP: Site = site(0x19148c9, 9, "e23b5c415882908186b14428e4e0f43c");
/// `vinsertps` of the ratio (`xmm6`) side bars are measured against, beside the picture's (`xmm1`).
pub const BARS_SIDE: Site = site(0x1914912, 6, "ab09c20a316e5ea362389bbc1275a55a");
/// The call that draws a full-screen movie.
pub const MOVIE_DRAW: Site = site(0x2349b09, 5, "b7f01aa1a6a6157049a3c42046c6f56c");
/// `or` that makes a movie's vertices white.
pub const MOVIE_COLOUR: Site = site(0x3a182f3, 6, "b1f74b9765fbdfcbf2ebadbf2c4f570e");
/// Every instruction with a RIP-relative operand on the UI's width.
pub const UI_WIDTH_LOADS: [Site; 33] = [
    site(0x323910e, 7, "c8ba05f697bd71517b353ca708175427"),
    site(0x5b6d7bf, 7, "4bdf3717073e6eb7b63c616206a9cfb2"),
    site(0x1204ca, 8, "5bde76fac5a5459e377fda3c5f178264"),
    site(0x20b46c, 10, "7ba60e8d2e992b1ff4691708f10f8249"),
    site(0x73c7c0, 8, "a7e725b7ab5b85470a2b1fdf1820153c"),
    site(0x96177c, 7, "ee48fea291d921610c374aed60765a8b"),
    site(0xcab820, 6, "7e172686d0c3471e6ef1dd3c16bd8e30"),
    site(0x156b7a7, 8, "5f81fd2c5a97fc5f4ae0b122b8fe562b"),
    site(0x17c0bfa, 6, "ae84a3c926bf2a713e8ad372751adda5"),
    site(0x1833fed, 8, "d22908d542606f65eb5b209be0fcf939"),
    site(0x1a4b883, 8, "a556fcfea422c40fb73b50aed2544914"),
    site(0x1edb046, 6, "ad20a9c7e2870c3071ace0f64cb7670c"),
    site(0x1edc2bb, 7, "68b471661bc8327ceafe8de1fa5c2179"),
    site(0x1fb4e38, 6, "008b6acfdda932757b30fbeffe0bdec3"),
    site(0x23402dd, 8, "61a5c9ab1623eb4392d5359420f992af"),
    site(0x25d394b, 7, "2297eaf65a67eb9b032b54d7effbb767"),
    site(0x25efad0, 6, "1e04ad1f7ca43d71ea5895c3c748654a"),
    site(0x2627eef, 6, "1c7e44a3254372edcfc94b27139ae924"),
    site(0x27f6bc7, 6, "a83869b844135505584c9c406e47b554"),
    site(0x28c0794, 8, "6047254c99d35e3c32dc58b2176476b2"),
    site(0x28edcbb, 8, "f066da85707682785ff0f347cfdef6aa"),
    site(0x28fde50, 6, "2fee016267cea3d58ed32afbf5810cf3"),
    site(0x32bcf46, 8, "f40114e7079891d4eec5c54a9267c3ec"),
    site(0x32be26d, 8, "61103279ca9f4d39b826029a0cf1c844"),
    site(0x3a00051, 8, "d14d8b439a56b2797b57e8f3755f07c9"),
    site(0x3c2dd60, 8, "c1f651017e2b50674e534caa8da90e86"),
    site(0x4f21f10, 6, "e0d20db09b69d76b1c308c16dd6b1390"),
    site(0x5b67ae3, 7, "80e3f6a7e549ae1d77d56944fb1eb518"),
    site(0x5b67bc1, 7, "25d778b2c7ff294a13877a19e1a71049"),
    site(0x5b6d9ca, 8, "e8e16d06f5df5c698d0f7c18faa1daad"),
    site(0x5bc2a2c, 6, "4eb92fe52298383566c618c8033041a8"),
    site(0x5bfa640, 6, "23922ee4bfa6dfbd73cea11212c6fde8"),
    site(0x5efbd20, 6, "d2feb6ba7cb4470865fbc9ece385b59f"),
];
/// Every instruction with a RIP-relative operand on the UI's height.
pub const UI_HEIGHT_LOADS: [Site; 33] = [
    site(0x323911c, 7, "54cdca49530d812cf2a6343061230dc7"),
    site(0x5b6d756, 7, "59b16ebdb356b753794306d93c3940ee"),
    site(0x1204e1, 8, "657b35e3235af8cdfef498d8c630f57a"),
    site(0x20b464, 8, "14f583fd49bf6fe284a4c7df0153a76d"),
    site(0x73c7c8, 8, "b4f549b150f5f01c450019318fcbb8ad"),
    site(0x961776, 6, "4d0be4694b2981f753927fc0a675d539"),
    site(0xcab828, 6, "b87a88d13942450543c5f3e858792ca2"),
    site(0x156b7d7, 8, "bbd75dcd2d9b30b74b6433e9ccae12b4"),
    site(0x17c0c08, 6, "1ab86172e5df4adaf9bf624afd8eaad4"),
    site(0x1833fe3, 8, "70ee41991ac551af598270f82089a912"),
    site(0x1a4b88f, 10, "500d0ae1100008a7e6f1c32e0cdd729a"),
    site(0x1edb02d, 6, "709ab71e58962977e15dea2bbec1209f"),
    site(0x1edc2b4, 7, "1840da3a3cee2cbecbd408d3c1ad6880"),
    site(0x1fb4e3e, 6, "7cdea7cb2abf4362eb05ec3579f7bbb4"),
    site(0x23402f3, 10, "64fe39ea2650ce3b547ff7f12484685e"),
    site(0x25d3945, 6, "9f529ee920cb36590b1a0e7ba8e59efb"),
    site(0x25efae0, 6, "933ae9ebcc8a2819ce78918e05ec562f"),
    site(0x2627ef5, 6, "cbfdf79de5aad111bd139090d99f54ba"),
    site(0x27f6bcd, 6, "6b76ca000ee64e06486d724b013bedb8"),
    site(0x28c07b1, 8, "342196e6a16cc10321bced798477d004"),
    site(0x28edd00, 10, "24d5f0a144aeb23627cbeff1a455d941"),
    site(0x28fde4a, 6, "536551625c9088dc162a986f4f911974"),
    site(0x32bcf56, 8, "96ad028bf30c447106e3111090a89555"),
    site(0x32be275, 8, "3dedea47abc99e74831780303ac10170"),
    site(0x3a00086, 10, "c2cf1c37038c622f9840f756d0725ed7"),
    site(0x3c2dd68, 8, "09ef5056e00a3507762a1d2ab9a2ac18"),
    site(0x4f21f00, 6, "d086764b89c6e7dde04ebc08af92eccb"),
    site(0x5b67adc, 7, "5ce5efd85ed63e5acea9d81565788c0f"),
    site(0x5b67bba, 7, "cce68ac56348875cb9913ff2ae146b67"),
    site(0x5b6d9d2, 8, "39f8d232be9314097b49faa6ed2a67a8"),
    site(0x5bc2a32, 6, "bacbf1fd9646bc2eea83e1cb07544e32"),
    site(0x5bfa648, 7, "bb54f3600e2aeb4a0f06f15b27dc191c"),
    site(0x5efbd28, 6, "8031b8054c4268446bab8f1476424ffd"),
];

/// Every site, in no particular order.
pub fn all() -> Vec<Site> {
    let mut all = vec![
        PRESETS,
        POOL_ASSERT,
        OUTPUT_SIZE,
        FALLBACK_SIZE,
        SCREEN_RECT,
        UI_PIXEL_W,
        UI_PIXEL_H,
        UI_WINDOW,
        TARGET_HEAP,
        PAGE_POOL,
        SCENE_SCALE,
        ASPECTS,
        FOV_BASE,
        FOV_SNAP,
        PROJECTION,
        CANVAS_FIT,
        VIEW_UPDATE,
        SCALE_MODE,
        SET_VIEWPORT,
        DEPTH_GET,
        DEPTH_MAKE,
        MOVIE_UPDATE,
        MAP_CAM,
        MAP_OVERLAYS,
        MAP_WINDOW,
        CURSOR_X,
        CURSOR_Y,
        CURSOR_DRAW,
        BARS_TOP,
        BARS_SIDE,
        MOVIE_DRAW,
        MOVIE_COLOUR,
    ];
    all.extend(PAGE_ARRAY);
    all.extend(ASPECT_CALL);
    all.extend(CURSOR_READ);
    all.extend(CAM_SIZE);
    all.extend(UI_WIDTH_LOADS);
    all.extend(UI_HEIGHT_LOADS);
    all
}
