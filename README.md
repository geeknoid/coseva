# coseva

A fast, strict, low-allocation CSV reader and writer.

`coseva` reads and writes CSV and similar formats such as TSV, semicolon-separated exports, PostgreSQL `COPY`, and MySQL text dumps.
It also handles Excel files with CRLF (carriage return and line feed) and a UTF-8 BOM (byte order mark).
It returns fields as borrowed slices of the input whenever the format permits, so steady-state reading does not allocate.

The crate organizes its API into four areas:

- The crate root re-exports core record and error types.
- `stream` provides sans-I/O (parsing and writing without built-in input or output calls) primitives (`ByteReader`, `RecordWriter`). `stream::adapters` provides in-memory and `std::io` adapters (`SliceReader`, `IoReader`, `BytesWriter`, `IoWriter`).
- `config` holds policy and configuration types.
- `encoding` provides typed conversion traits and derive macros.

For files and streams, `IoReader<R>` treats the first record as headers by default:

```rust
use std::io::Cursor;

use coseva::config::ParseOptions;
use coseva::format::Csv;
use coseva::stream::adapters::IoReader;
use coseva::ByteRecord;

let mut reader = IoReader::<_, Csv>::new(
    Cursor::new(b"city,population\nBoston,650706\n"),
    ParseOptions::new(),
)?;
assert_eq!(reader.header_index("population")?, Some(1));

let mut record = ByteRecord::new();
while let Some(mut line) = reader.next_line()? {
    line.read_byte_record_into(&mut record)?;
    println!("{:?}", record.get(0));
}
# Ok::<(), Box<dyn std::error::Error>>(())
```

`read_byte_record_into` keeps the byte and field-index capacity of the record buffer.
It can allocate on first use or when a larger record arrives, but steady-state reads with enough capacity do not allocate.

```rust
use coseva::config::ParseOptions;
use coseva::format::Csv;
use coseva::stream::adapters::SliceReader;

let mut reader = SliceReader::<Csv>::new(b"city,population\nBoston,650706\n", ParseOptions::new())?;

// Every reader consumes the first record as headers by default.
let headers = reader.headers()?.ok_or("expected headers")?;
assert_eq!(headers.get(0), Some(&b"city"[..]));

let mut line = reader.next_line()?.ok_or("expected the first data record")?;
let record = line.record()?;
assert_eq!(record.get_str(0)?, Some("Boston"));
assert_eq!(record.parse::<u64>(1)?, Some(650_706));
# Ok::<(), Box<dyn std::error::Error>>(())
```

`FormatOptions` describes one CSV format for reading and writing.
It sets delimiters, quoting, escaping, comments, trimming, blank lines, recovery rules, BOM handling, and NULL markers.
Every constructor and setter on `FormatOptions` is `const`, so you can declare custom formats as constants.

`ParseOptions` and `EmitOptions` carry format-independent configuration for one operation: headers, field-count rules, resource limits, and buffer or chunk sizing.
Pass a format and matching configuration together to `SliceReader::with_options`, `IoReader::with_options`, `IoReader::from_path`, `ByteReader::with_options`, `BytesWriter::with_options`, `IoWriter::with_options`, `IoWriter::create_path`, or `RecordWriter::with_options`.

`ByteRecord` and `TextRecord` support mutation, conversion, capacity reservation, clearing, reuse, contiguous storage, and per-field range access.
Seekable inputs support `seek`, `seek_raw`, and header-aware `rewind`.
You can convert owned byte records to UTF-8 strictly or lossily.
Reader locations report exact one-based physical line numbers across quoted newlines, CRLF buffer splits, comments, blank lines, custom record endings, seeks, and persistent indexes.

Common formats have built-in constants that you can override:

```rust
use coseva::config::{FormatOptions, Headers, ParseOptions};
use coseva::stream::adapters::SliceReader;

let mut reader = SliceReader::with_options(
    b"Boston\t650706\n",
    FormatOptions::TSV,
    ParseOptions::new().headers(Headers::None),
)?;
let mut line = reader.next_line()?.ok_or("expected a record")?;
let record = line.record()?;
assert_eq!(record.get(0), Some(&b"Boston"[..]));
# Ok::<(), Box<dyn std::error::Error>>(())
```

| Format | Behavior |
| --- | --- |
| `CSV` | Standard comma-separated values |
| `TSV` | Tab-separated values |
| `SEMICOLON` | Semicolon-separated values |
| `PIPE` | Pipe-delimited values |
| `BACKSLASH_CSV` / `BACKSLASH_TSV` | Backslash escaping inside quoted fields |
| `COMMENTED_CSV` | `#` comments and skipped blank lines |
| `TRIMMED_CSV` | ASCII-whitespace trimming of unquoted headers and fields |
| `PYTHON_CSV` | Python-style `skipinitialspace=True` |
| `RFC4180` | Strict RFC 4180 records with mandatory CRLF terminators |
| `EXCEL` | CRLF records, reads a UTF-8 BOM, and writes one |
| `POSTGRES_COPY_CSV` | PostgreSQL `COPY ... CSV` with explicit NULL fields |
| `MYSQL` | MySQL text export with unquoted backslash escapes and `\N` NULL |

One constant describes both directions, so a round trip names its format once.
For example, passing `FormatOptions::EXCEL` to both a reader and a writer makes both use CRLF records and a UTF-8 BOM.
You can refine formats with `const` setters such as `delimiter`, `quote`, `escape`, `comment`, `trim`, `syntax`, `nulls`, and `quoting`.
Each side ignores configuration that applies only to the other direction: writers ignore `trim`, and readers ignore `quoting`.
Python-style initial-space handling skips spaces only after delimiters and does not trim the first field or trailing spaces.
Push readers accept the same format and parse configuration through `ByteReader::with_options`.

Because `const` setters cannot return errors, readers and writers make sure that structural bytes are valid when you construct them.

Database formats keep NULL separate from an empty field without allocating separate metadata.
`Record`, `ByteRecord`, and `TextRecord` expose `is_null`, and owned records also expose `push_null` and `set_null`.
`get` and record iterators still return an empty value for a NULL field, while native and Serde `Option<T>` decoding distinguish NULL from empty.
`push_byte_record`, `push_text_record`, `push_encoded`, and `push_nullable` write the configured database NULL marker.

Strict parsing is always the default.
Non-standard recovery rules, such as disabling quote syntax, accepting arbitrary backslash escapes, or allowing whitespace after a closing quote, require an explicit `Syntax::Compatible` policy.

`RecordWriter`, `BytesWriter`, and `IoWriter` accept byte records, text records, iterators, or an atomic field-at-a-time guard:

```rust
use bytesbuf::mem::GlobalPool;
use coseva::config::EmitOptions;
use coseva::format::Csv;
use coseva::stream::adapters::BytesWriter;

let memory = GlobalPool::new();
let mut writer = BytesWriter::<Csv>::new(EmitOptions::new(), &memory)?;
let mut record = writer.begin_record()?;
record.write_field("Boston")?;
record.write_field("650706")?;
record.finish()?;
assert_eq!(writer.finish_vec()?, b"Boston,650706\n");
# Ok::<(), coseva::Error>(())
```

Writer policies include BOM output, field-count limits, configurable `output_chunk_size`, necessary/always/never quoting, and an explicit raw mode.
`IoWriter` flushes buffered data through `finish()` and returns the destination through `into_inner()`, which returns `Err(self)` if the writer is not finished.
After a transient destination I/O error, `IoWriter` keeps unwritten bytes in `pending()` so you can retry `flush()` or `finish()`.

With the `derive` feature, native typed records resolve headers once and decode directly without Serde:

```rust
use std::io::Cursor;

use coseva::config::ParseOptions;
use coseva::encoding::CsvDecode;
use coseva::format::Csv;
use coseva::stream::adapters::IoReader;

#[derive(CsvDecode)]
struct City {
    name: String,
    population: u64,
}

let mut reader = IoReader::<_, Csv>::new(
    Cursor::new(b"population,name\n650706,Boston\n"),
    ParseOptions::new(),
)?;
let mut line = reader.next_line()?.ok_or("expected a record")?;
let city = line.decoded::<City>()?;
assert_eq!(city.name, "Boston");
# Ok::<(), Box<dyn std::error::Error>>(())
```

`SliceReader` and `IoReader` also provide iterators over owned records: `byte_records`, `text_records`, `decoded_records`, and `deserialized_records`.
Each iterator has a `matching_` variant that pushes a predicate into the scan without creating a separate iterator type:

```rust
use coseva::config::{FormatOptions, Headers, ParseOptions};
use coseva::encoding::CsvDecode;
use coseva::stream::adapters::SliceReader;
use coseva::Predicate;

#[derive(CsvDecode)]
struct City {
    city: String,
    country: String,
}

let mut reader = SliceReader::with_options(
    b"city,country\nBoston,US\nParis,FR\nDenver,US\n",
    FormatOptions::CSV,
    ParseOptions::new().headers(Headers::FirstRecord),
)?;

let predicate = Predicate::equals("country", "US");
let cities = reader
    .matching_decoded_records::<City>(&predicate)
    .map(|city| Ok(city?.city))
    .collect::<Result<Vec<_>, coseva::Error>>()?;
assert_eq!(cities, ["Boston", "Denver"]);
# Ok::<(), Box<dyn std::error::Error>>(())
```

Each iterator item is owned because a Rust iterator cannot yield values that borrow from its reader.
If you want to reuse one record buffer across a loop, use `next_line` and `Line::read_byte_record_into`.

When a header mapping selects only some columns, the reader uses a projected parser automatically.
Every CSV field is still parsed for syntax and counted, but ignored fields are not copied into record storage.
Integer and boolean fields decode directly from raw bytes, and only string fields test bytes for UTF-8.
You do not need a separate API or projection call.

Typed encoding uses stack-based integer and floating-point formatting.
`push_header::<T>()`, `push_encoded`, and `push_encoded_many` are available on `RecordWriter`, `BytesWriter`, and `IoWriter`.

The optional `serde` feature adds `deserialize`, `deserialized`, and `push_serialized`.
Deserialization walks record and header iterators directly instead of allocating per-record reference vectors.
Missing fields deserialize as `None`, while a present empty field stays data (for example, `Some(String::new())`) rather than becoming null globally.

Serde serialization writes named-struct headers by default.
Pass `EmitOptions::headers(WriteHeaders::None)` to omit headers and flatten nested sequences, tuples, and structs depth-first.
If `skip_serializing_if` skips a field, the writer emits an explicit NULL and keeps its header column aligned.
When no NULL marker is configured, it emits an empty field instead.
Native derives remain the primary code-generation path.

A `FieldProjection` resolves the columns you want once, by zero-based index or by header name.
Every record type applies it with `project` and yields fields in projection order.
If a selected position is past the end of a short record, `project` yields `None` so remaining fields do not shift:

```rust
use coseva::{ByteRecord, FieldProjection};

let headers = ByteRecord::from(vec![b"city".to_vec(), b"state".to_vec(), b"pop".to_vec()]);
let projection = FieldProjection::from_headers(&headers, ["pop", "city"])?;

let record = ByteRecord::from(vec![b"Boston".to_vec(), b"MA".to_vec(), b"650706".to_vec()]);
assert_eq!(
    record.project(&projection).collect::<Vec<_>>(),
    [Some(&b"650706"[..]), Some(&b"Boston"[..])],
);
# Ok::<(), Box<dyn std::error::Error>>(())
```

Projecting a borrowed `Record` yields slices borrowed from the parsed input rather than from the record view, so they stay valid after the view drops.
`TextRecord::project` yields `Option<&str>` instead of `Option<&[u8]>`.

`ByteReader` supports callers that own the read loop, such as asynchronous sockets, FFI callbacks, or decompressors.
Each `push` returns a `ReaderItems` cursor whose completed records borrow directly from the pushed chunk.
Drain every `ReaderItems` until `next_line` returns `None` before dropping it, because dropping it early cancels the reader with `ErrorKind::Cancelled`.
Call `finish` at EOF (end of file):

```rust
use coseva::config::ParseOptions;
use coseva::format::Csv;
use coseva::stream::ByteReader;

let chunks: [&[u8]; 3] = [b"city,pop\nBos", b"ton,650706\nLond", b"on,8982000"];
let mut reader = ByteReader::<Csv>::new(ParseOptions::new())?;
let mut cities = Vec::new();

for bytes in chunks {
    let mut items = reader.push(bytes)?;
    while let Some(mut line) = items.next_line()? {
        cities.push(line.record()?.get_str(0)?.unwrap_or_default().to_owned());
    }
}

// The final record has no terminator, so it is released by `finish`.
let mut tail = reader.finish()?;
while let Some(mut line) = tail.next_line()? {
    cities.push(line.record()?.get_str(0)?.unwrap_or_default().to_owned());
}
assert_eq!(cities, ["Boston", "London"]);
# Ok::<(), Box<dyn std::error::Error>>(())
```

When `ReaderItems::next_line` returns `None`, no further complete record exists in the pushed bytes, and any trailing partial record moves into the boundary buffer.
`ByteReader::finish` consumes the reader, so pushing after EOF is a compile-time error.
The reader copies only a record that crosses a chunk boundary, so memory stays bounded by the record limit.
If a source never terminates a record, the reader returns `RecordTooLarge`.

A `coseva::Predicate` pushes a single-column filter into the reader.
Because a `Predicate` is an inspectable value rather than a closure, the SIMD (single instruction, multiple data) scanner searches raw input directly for the literal.
Non-matching records are skipped without splitting them into fields:

```rust
use coseva::config::{FormatOptions, Headers, ParseOptions};
use coseva::stream::adapters::SliceReader;
use coseva::Predicate;

let mut reader = SliceReader::with_options(
    b"city,country\nBoston,US\nParis,FR\nDenver,US\n",
    FormatOptions::CSV,
    ParseOptions::new().headers(Headers::FirstRecord),
)?;

let predicate = Predicate::equals("country", "US");
let mut cities = Vec::new();
while let Some(mut line) = reader.next_matching_line(&predicate)? {
    let record = line.record()?;
    cities.push(record.get_str(0)?.unwrap_or_default().to_owned());
}
assert_eq!(cities, ["Boston", "Denver"]);
# Ok::<(), Box<dyn std::error::Error>>(())
```

Matching stays exact.
The reader fully parses and tests every candidate record before returning it.
If escaping can split the literal, the reader falls back to inspecting every record.
At one match in a thousand, this uses roughly 9x fewer instructions than filtering parsed records in application code.
It also uses roughly 20x fewer instructions than the same filter on the `csv` crate.

`IoReader::next_matching_line()` pushes the same predicate into streaming reads and skips non-matching records inside the read buffer.
Large inputs can be filtered without materializing records that do not match.
At one match in a thousand, this uses roughly 8x fewer instructions than filtering streamed records in application code.

With the `index` feature, `coseva::index::CsvIndex` builds, saves, loads, and tests versioned record-offset indexes.
Each index stores the full format, parsing limits, source length, XXH3 identity, and a whole-index checksum before building a parser at an indexed record.

Neither the source nor the index needs to fit in memory.
`coseva::index::create_path` streams a file and writes each record position directly to disk, so building uses constant memory.
`CsvIndexReader` reads one position per lookup from disk instead of loading the whole table.
Random access seeks the source directly, so you can read random records from a file much larger than RAM.

Seeking inspects the source length, while `validate_reader` streams the source once to test the full XXH3 identity.
`CsvIndexReader` tests the whole-index checksum and the order of every position once before creating its first parser, and `CsvIndexReader::verify` runs that test on demand.
`CsvIndex::parser_at_reader` and `parser_at_path` provide the same seeking access from an in-memory index.

Treat an index file as trusted input.
Its checksums catch accidental corruption, not deliberate edits.
Loading caps stored limits at `Limits::DEFAULT`, and `CsvIndex::load_with_options` also requires a format.

## Feature flags and `no_std`

The default `std` feature adds buffered `IoReader` and `IoWriter` types, filesystem helpers, seeking, Serde, persistent indexes, and benchmark support.
Disable default features for an alloc-only build:

```toml
coseva = { version = "0.1", default-features = false }
```

The alloc-only surface includes formats, configuration, `ByteReader`, `RecordWriter`, `SliceReader`, `BytesWriter`, borrowed and owned records, native typed decoding and encoding, and field projections.
The `derive` feature also works without `std`.
Every fallible operation returns the same `Error` type in every feature combination, so `BytesWriter` and `RecordWriter` return `Error` with or without `std`.

The `serde`, `index`, and `benchmarking` features enable `std`.
Applications must provide the global allocator that their target requires.

The optional `compact_str` feature implements the field traits for [`compact_str::CompactString`].
You can use it anywhere you use `String`, such as in derived struct fields, `Record::parse`, and Serde.
Values of 24 bytes or fewer sit inline without heap allocation, and the type stays the same size as `String`.
This feature works without `std`.

```toml
coseva = { version = "0.1", features = ["compact_str"] }
```

[`compact_str::CompactString`]: https://docs.rs/compact_str/latest/compact_str/struct.CompactString.html

The optional `multibyte` feature supports delimiters and record terminators up to four bytes long through `FormatOptions::delimiter_sequence` and `FormatOptions::record_ending_sequence`.
Some files use multi-byte separators such as `||` or `\t|\t`, which pandas `read_csv` accepts.

This support is optional because the extra bytes grow every `FormatOptions` value from 20 to 28 bytes.
It also adds about 80 instructions to parser construction.
When the feature is off, benchmarks execute the exact same instructions as a build without multi-byte support.
Multi-byte separators also run on the general parser path instead of the SIMD path because all SIMD scans match single bytes.

```toml
coseva = { version = "0.1", features = ["multibyte"] }
```

The optional `parallel` feature parses an in-memory document across threads through `parallel::ParallelParser`.
Each worker is a standard `SliceReader` seeked to a record boundary, so the scanning kernels stay unchanged.
A serial quote-counting scan splits the document at exact record starts, so quoted newlines need no special setting.
Batches of owned records arrive on the calling thread in document order.
If multiple threads hit errors, the parser reports the error at the lowest byte offset.

Measure on your target machine before enabling parallel parsing because the break-even size is high.
On a 16-core machine reading narrow numeric rows, parallel parsing matched one thread at about 16 MiB.
At 64 MiB, it ran about 2.2x faster.
It used roughly three times the CPU time because every record is owned instead of reusing one buffer.

Below 16 MiB, `ParallelParser` parses on the calling thread automatically.
Some formats cannot split by counting quotes: comments, backslash or MySQL escaping, relaxed quoting, and multi-byte separators.
Those formats return an error instead of falling back to serial parsing.

```toml
coseva = { version = "0.1", features = ["parallel"] }
```

## Grammar and failure behavior

The parser enforces these grammar rules:

- An unquoted field cannot contain the quote byte.
- A quoted field must start at the beginning of a field. Its closing quote must precede a delimiter, a record ending, or end of input.
- Double-quote escaping accepts `""`. Backslash escaping accepts only the quote byte or the configured escape byte after a backslash.
- The newline record ending accepts LF and CRLF. Newlines inside quoted fields are data, and the final record does not need a terminator.
- A leading UTF-8 BOM is stripped by default. Comments match only at the start of a record and run through the configured record ending.
- Empty input contains no records, while an empty terminated line contains one empty field.

Malformed input returns a location-aware error and fails the reader for the rest of the current stream.
Seeking or resetting to a known-good state starts a new stream.
The parser enforces record, field, and field-count limits during scanning before unbounded allocation can occur.
Field and record byte limits count raw input bytes.

`ByteReader` yields every complete record before a malformed one and reports the error at the same position as `SliceReader` and `IoReader`.
After a destination I/O error, `IoWriter` keeps unwritten bytes in `pending()` so you can retry `flush()` or `finish()`.
CSV syntax or limit errors latch in `failure()`.

## Benchmarks

Read [`crates/coseva/docs/PERF.md`](crates/coseva/docs/PERF.md) for the summary numbers.
It compares five record shapes across three front ends over five documents against the `csv` crate wherever `csv` supports the shape.
`crates/coseva/scripts/perf_report.rs` generates that file directly from benchmark output, so no number is copied by hand.
To regenerate the report, run that script from a clean git tree.

Seventeen Callgrind suites measure deterministic instruction counts.
Comparison rows parse identical bytes and assert matching checksums so no benchmark can skip work and still look comparable.

Every suite is a [metabench](https://crates.io/crates/metabench) target.
Pass `-- --gungraun` for instruction counts, `-- --criterion` for wall-clock time, or `-- --allocations` for allocation counts.
If you pass no engine flag, Linux runs all three engines and other operating systems skip Callgrind.
Callgrind requires `valgrind` and a `gungraun-runner` matching the `gungraun` version in `Cargo.lock` (`cargo install gungraun-runner --version 0.20.0 --locked`).
Each run writes `target/metabench/<suite>/report.md` and `report.json`.

From the repository root, run any suite with Cargo:

```text
cargo bench --features "std derive serde"  --bench matrix
cargo bench --features std                 --bench read_record
cargo bench --features std                 --bench byte_record
cargo bench --features std                 --bench text_record
cargo bench --features "std serde"         --bench deserialize
cargo bench --features "std derive serde"  --bench decode
cargo bench --features "std derive"        --bench decode_wide
cargo bench --features "std derive serde"  --bench width_sweep
cargo bench --features std                 --bench startup
cargo bench --features "std derive serde"  --bench encode
cargo bench --features std                 --bench quoted
cargo bench --features "std multibyte"     --bench dialects
cargo bench --features "std index derive"  --bench index
cargo bench --features std                 --bench filter
cargo bench --features "std multibyte"     --bench window
cargo bench --features "std serde"         --bench mapping
cargo bench --features std                 --bench literal_search
```

`matrix` is the main benchmark suite.
Its corpus uses five realistic document shapes: narrow numeric rows, 128 columns, heavily quoted rows, long free text, and a spreadsheet export.
The spreadsheet export uses CRLF and a BOM.
The other suites hold every variable except one constant so a 2% change stands out, which makes their numbers best-case baselines.

Each suite targets a distinct cost:

- `read_record` compares borrowed parsing against `csv-core`. `byte_record` and `text_record` compare owned records against `csv`, and their difference measures UTF-8 parsing.
- `deserialize` and `decode` decode two of six columns into a struct over the same corpus through Serde and `#[derive(CsvDecode)]`. `decode` also runs the Serde path of `coseva` in the same binary so both rows are directly comparable.
- `decode_wide` selects five columns from a hundred, and `width_sweep` measures 6, 20, 60, and 200 identical columns to track how cost scales with width.
- `quoted` reads the same records unquoted, quoted, and quoted with doubled quotes. Most other suites read unquoted ASCII, so `quoted` shows the real cost of quoted text.
- `dialects` compares four features off the fast path (CRLF endings, MySQL escapes, NULL markers, and unquoted-only trimming) against the fast path and `csv`.
- `window` shrinks the read buffer below record size to isolate refill paths and compare `buffer_capacity` against push chunking.
- `filter` sweeps match selectivity for equality and substring predicates against a hand-written loop to find the break-even threshold for `next_matching_line`.
- `index` measures per-record index build cost in memory and streamed to disk, seek cost across file positions, and index size.
- `encode` writes six fields through all three writers, `#[derive(CsvEncode)]`, and Serde against the `csv` writer.
- `startup` sweeps header width to isolate fixed startup costs: construction, the first record, and resolving one header name.

Every suite except `width_sweep` and `startup` runs at 1, 10, 100, and 1000 records.
`width_sweep` runs at 100 and 1000 records, and `startup` sweeps header width.
Comparing two sizes separates fixed startup cost from marginal per-record speed.

Measured tables live in the module documentation of each benchmark file.
Each benchmark compiles as its own binary, and compiler inlining depends on the whole binary.
Adding an unrelated function to a file moved an unchanged benchmark by 23%, and two files running identical work disagreed by 17%.
Compare rows only within one table, never across files, and tie each table to the commit that produced it.

## Documentation and license

Additional guides, examples, and release notes live in the repository:

- [The `coseva` crate documentation](https://docs.rs/coseva/latest/coseva/) covers reading, writing, typed rows, streaming, dialects, filtering, indexing, Serde, and errors.
- [`crates/coseva/docs/PERF.md`](crates/coseva/docs/PERF.md) reports generated metabench instruction and allocation counts against `csv`. Do not edit it by hand.
- [`crates/coseva/docs/DESIGN.md`](crates/coseva/docs/DESIGN.md) describes the design principles, processing phases, and crate architecture.
- [`crates/coseva/docs/TESTING.md`](crates/coseva/docs/TESTING.md) documents cross-target AArch64 and i686 tests under QEMU.
- [`crates/coseva/examples/`](crates/coseva/examples) holds runnable examples (`quickstart`, `io`, `typed_decode`, `writing`, `dialects`, `static_formats`, `filtering`, `projection`, `indexed`, `errors`, `serde_roundtrip`, `split_and_append`, and `push`). From the repository root, run an example with `cargo run -p coseva --example quickstart`.
- [`CHANGELOG.md`](https://github.com/geeknoid/coseva/blob/main/CHANGELOG.md) lists release changes and breaking changes.

The `coseva` crates use the [MIT license](LICENSE).
