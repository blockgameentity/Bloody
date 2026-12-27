# pdf

Foundational pure-Blood PDF 1.4–1.7 library for lexing, parsing, structural validation, bounded raw text extraction, and page split/merge serialization over in-memory byte slices.

**Status:** `alpha` (early / foundational subset) · `caps: []` · zero `unsafe` · zero FFI

## Quick start

```blood
fn inspect_and_extract(data: [u8]) -> (pdf.CheckSummary, std.bytes.Bytes) fails { pdf.Error } {
    let doc = pdf.parse_doc(data)?
    let summary = pdf.check_doc(data, mut doc)?
    let pages = pdf.collect_pages(data, mut doc)?
    let text = std.bytes.Bytes.new()
    pdf.extract_all_text(data, mut doc, pages.view_of(), mut text)?
    (summary, text)
}

fn take_pages(data: [u8], spec: str) -> Vec<u8> fails { pdf.Error } {
    let doc = pdf.parse_doc(data)?
    let pages = pdf.collect_pages(data, mut doc)?
    let selected = pdf.parse_page_spec(spec, pages.len())?
    let writer = pdf.Writer.new(data.len())
    pdf.append_doc_pages(mut writer, data, mut doc, pages.view_of(), selected.view_of())?
    pdf.finish_pdf(mut writer)?
    writer.out.into_vec()
}
```

Callers own all file I/O; pass PDF bytes as `[u8]` and reuse `Writer` across multiple `append_doc_pages` calls to merge documents.

## Supported vs Missing

| Area | Status | Notes |
|---|---|---|
| Lexer | Supported | Zero-copy PDF 1.4–1.7 tokenizer; literal, hex, and name escape decoding (`std.enc.HEX_VALUES`) |
| Object model | Supported | Compact `Copy` arena (`ObjArena`) with mark/restore and byte spans |
| Parser & xref/trailer | Supported | Classic xref tables, XRef streams, `/Prev` update chains (read-only), indirect objects, and `/Type /ObjStm` |
| Stream decoding | Partial | `FlateDecode` (`/Fl`) via `std.compress.deflate` with PNG/TIFF predictors, `ASCIIHexDecode` (`/AHx`), chains up to 8 filters |
| Page tree traversal | Supported | `quick_page_count`, `collect_pages`, `collect_pages_strict`, inherited `/MediaBox`/`/CropBox`/`/Resources`/`/Rotate`, cycle guard, 1-based `parse_page_spec` |
| Structural check | Supported | `check_doc` returns version, page, object, stream, and compressed-object counts with typed `Error` variants |
| Raw text extraction | Partial | `BT`/`ET`, `Tj`/`TJ`/`'`/`"`, `Td`/`TD`/`T*`/`Tm` with cumulative decode/output budgets (ASCII single-byte text; `pdftotext -raw` style) |
| Page split & merge serialization | Supported | Single-pass PDF 1.7 writer (`Writer`) with dense reference renumbering, `/ObjStm` unpacking, inherited attribute materialization, and cross-page link pruning |
| Page rendering / rasterization | Missing | No graphics state interpreter, vector rasterizer, or image output |
| Encryption, passwords & signatures | Missing | Documents with `/Encrypt` fail with `Error.Unsupported`; no digital signature verification or signing |
| AcroForm & annotations editing | Missing | No form-field or annotation creation/modification APIs |
| Writing incremental updates | Missing | Reading `/Prev` xref chains is supported; writing always emits a fresh PDF 1.7 with a classic xref table |
| Full ToUnicode / CJK / subset font decoding | Missing | No CMap, `/ToUnicode`, CIDFont, or custom glyph-encoding translation |
| PDF/A validation | Missing | No PDF/A, PDF/X, or PDF/UA conformance checks |
| Streaming I/O | Missing | Operates strictly on full in-memory byte slices (`caps: []`) |
| Other stream filters | Missing | `LZWDecode`, `ASCII85Decode`, `RunLengthDecode`, `DCTDecode`, `CCITTFaxDecode`, `JBIG2Decode`, `JPXDecode`, and `Crypt` fail with `Error.Unsupported` |

Both text extraction functions return `Error.Unsupported` when `Tf` or a graphics state (`gs`) selects a Type0, Type3, embedded or `/ToUnicode` font, even if no text follows. Unused font resources are ignored. Other fonts retain raw byte output (including bytes above 0x7F); missing font resources do not trigger decoding. On error, the output may contain earlier text.

Inline images are skipped by scanning for a whitespace-delimited `EI`. If that byte sequence occurs inside the image data, extraction can miss later operators, including font changes.

## Built-in safety limits

Font lookups charge `max(1, len)` entries per dictionary search (1 for empty or non-dictionary objects) plus 1 per indirect-reference hop (including cached and dangling references), up to a combined budget of 16,777,216 charged entries and hops per extraction, and equal-length compared key bytes are capped separately at 67,108,864 bytes (64 MiB) per extraction. Other default bounds live in `obj.blood`:

- `MAX_FILE_SIZE` (512 MiB), `MAX_PREALLOC` (16 MiB), `MAX_PAGES` (1,000,000)
- `MAX_XREF_SIZE` (2,000,000), `MAX_XREF_CHAIN` (128)
- `MAX_DEPTH` (64), `MAX_PAREN_DEPTH` (256)
- `MAX_OBJSTM_SIZE` (64 MiB), `MAX_OBJSTM_N` (500,000), `MAX_TOTAL_OBJSTM_SLOTS` (2,000,000 cumulative)
- `MAX_STREAM_DECODE` (128 MiB), `MAX_DEFLATE_BLOCKS` (1,000,000)
- `MAX_DOC_TEXT_DECODE` (256 MiB cumulative), `MAX_DOC_TEXT_OUTPUT` (256 MiB cumulative); overridable via `extract_all_text_with_limits`
- Text extraction caps live content-stream and `TJ` operands at 1,048,576 each, independently of output size
- Object arenas cap objects and array/dict storage at 4,000,000 entries; one array or dictionary caps at 1,048,576 elements

When splitting or merging, `append_doc_pages` pre-marks unselected pages, interior `/Pages` nodes, and the source `/Catalog` with a skip sentinel so cross-page references (such as `/Annots` `/Dest`) rewrite to `null` instead of pulling unselected pages into the output.
