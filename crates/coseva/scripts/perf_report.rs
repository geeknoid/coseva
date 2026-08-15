#!/usr/bin/env -S cargo +nightly-2026-05-30 -Zscript
---
[package]
edition = "2024"

[dependencies]
serde = { version = "1", features = ["derive"] }
serde_json = "1"
---
//! Measure instructions and allocations and rebuild `crates/coseva/docs/PERF.md`.
//!
//! # Why this exists in the shape it does
//!
//! The script runs every Callgrind benchmark the report quotes, reads its
//! machine-readable output, and renders the report directly. Every number in
//! the report comes from an instruction or allocation measurement. Missing measurements are hard errors,
//! so a renamed or removed benchmark cannot silently leave a plausible-looking
//! row.
//!
//! # Requirements
//!
//! Valgrind, and a `gungraun-runner` on `PATH` whose version matches the
//! `gungraun` library in `Cargo.lock`.
//!
//! The script itself runs on the nightly toolchain in its first line, but the
//! benchmarks build with the repository's own toolchain, the one a plain
//! `cargo bench` uses. So the report and the hard limits in the benchmark
//! files measure the same compiler.
//!
//! # Usage
//!
//! From anywhere in the repository:
//!
//! ```text
//! crates/coseva/scripts/perf_report.rs
//! crates/coseva/scripts/perf_report.rs --output PATH
//! crates/coseva/scripts/perf_report.rs --allow-dirty
//! ```

use std::collections::BTreeMap;
use std::ffi::OsStr;
use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::process::{Command, ExitCode};
use std::{env, fs};

use serde::Deserialize;

#[path = "../benches/documents.rs"]
mod documents;

/// Where [`run_bench`] has metabench write each target's report.
const REPORTS: &str = "target/perf-report/reports";

/// The Cargo profile that matches what a dependent builds `coseva` with.
const DEPENDENT_PROFILE: &str = "dependent";

#[derive(Clone)]
struct Evidence {
    command: String,
    host: Host,
    toolchain: Toolchain,
    source: Source,
}

#[derive(Clone)]
struct Host {
    hostname: String,
    platform: String,
    machine: String,
    cpu_model: String,
    logical_cpus: Option<usize>,
    /// The runtime-selected kernel arm the profiled process reached.
    ///
    /// Rendered only when the dispatch benchmark recorded one. It is not
    /// `cpu_model`: the benchmarks run under Valgrind, which emulates the CPU
    /// that answers `CPUID`.
    dispatch_arm: Option<String>,
}

#[derive(Clone)]
struct Toolchain {
    version: String,
    rustc: String,
    cargo: String,
    release: String,
    commit_hash: String,
}

#[derive(Clone)]
struct Source {
    revision: String,
    tree_clean: bool,
}

struct Artifact {
    read: ReadSection,
    write: InstructionSection,
    index: InstructionSection,
    dependent: DependentSection,
    allocations: AllocationSection,
}

struct AllocationSection {
    evidence: Evidence,
    counts: Vec<AllocationCount>,
}

struct AllocationCount {
    bench: String,
    identity: String,
    allocations: u64,
    bytes: u64,
}

struct ReadSection {
    evidence: Evidence,
    documents: Vec<Document>,
    counts: Vec<ReadCount>,
}

struct ReadCount {
    function: String,
    document: String,
    instructions: u64,
}

struct InstructionSection {
    evidence: Evidence,
    counts: Vec<InstructionCount>,
}

struct InstructionCount {
    case: String,
    variant: String,
    instructions: u64,
}

/// One benchmark measured under both the fat-LTO profile and
/// [`DEPENDENT_PROFILE`].
struct Sentinel {
    label: &'static str,
    bench: &'static str,
    features: &'static str,
    /// A Gungraun filter that selects only this sentinel's cases.
    filter: &'static str,
    group: &'static str,
    name: &'static str,
    /// One case is reported whole; `rows_100` and `rows_1000` are reported as
    /// the marginal cost of one record.
    cases: &'static [&'static str],
}

/// A sentinel's figure under each profile.
struct ProfileGap {
    sentinel: &'static Sentinel,
    fat: f64,
    dependent: f64,
}

struct DependentSection {
    evidence: Evidence,
    gaps: Vec<ProfileGap>,
}

/// The hex digits of the hash metabench puts in front of a benchmark name.
///
/// Gungraun filters match the mangled module path, where a name follows its
/// hash directly. Spelling out the hash keeps `*record_slice` from matching
/// `byte_record_slice`.
macro_rules! hashed {
    ($name:literal) => {
        concat!(
            "*__metabench_benchmark_",
            "[0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f]",
            "[0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f]",
            "[0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f]",
            "[0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f]",
            "_",
            $name
        )
    };
}

/// The benchmarks measured under [`DEPENDENT_PROFILE`], in published order.
///
/// Two parse kernels, one typed decode, one typed encode, and the dispatch
/// probe. Each is compared with the same case in the fat-LTO run.
const SENTINELS: &[Sentinel] = &[
    Sentinel {
        label: "`Record` on `SliceReader`, `metrics`",
        bench: "matrix",
        features: "std,derive,serde",
        filter: concat!(hashed!("record_slice"), "::metrics"),
        group: "matrix",
        name: "record_slice",
        cases: &["metrics"],
    },
    Sentinel {
        label: "`ByteRecord` on `SliceReader`, `quoted`",
        bench: "matrix_byte_record",
        features: "std,derive,serde",
        filter: concat!(hashed!("byte_record_slice"), "::quoted"),
        group: "matrix_byte_record",
        name: "byte_record_slice",
        cases: &["quoted"],
    },
    Sentinel {
        label: "decoded struct on `SliceReader`, `metrics`",
        bench: "matrix",
        features: "std,derive,serde",
        filter: concat!(hashed!("decoded_slice"), "::metrics"),
        group: "matrix",
        name: "decoded_slice",
        cases: &["metrics"],
    },
    Sentinel {
        label: "`CsvEncode` struct into `BytesWriter`, per record",
        bench: "encode",
        features: "std,derive,serde",
        filter: concat!(hashed!("vec_encode"), "::rows_*"),
        group: "encode",
        name: "vec_encode",
        cases: &["rows_100", "rows_1000"],
    },
    Sentinel {
        label: "kernel dispatch probe",
        bench: "dispatch",
        features: "std,benchmarking",
        filter: hashed!("selected"),
        group: "dispatch",
        name: "selected",
        cases: &[],
    },
];

/// A record shape, its prose, and what `csv` calls the same thing.
struct Shape {
    key: &'static str,
    title: &'static str,
    blurb: &'static str,
    /// What `csv` calls the same thing, or `None` when it has no counterpart.
    csv_equivalent: Option<&'static str>,
}

/// Row order in the published tables, and the labels each shape carries.
///
/// Presentation only. No number comes from here. A shape listed with no
/// measurement behind it is a hard error, so this cannot drift out of step with
/// the benchmark the way its predecessor's table did.
const SHAPES: &[Shape] = &[
    Shape {
        key: "record",
        title: "`Record`",
        blurb: "fields borrowed straight from the input, with no allocation per record",
        csv_equivalent: None,
    },
    Shape {
        key: "text_record",
        title: "`TextRecord`",
        blurb: "an owned record of validated `String` fields",
        csv_equivalent: Some("`StringRecord`"),
    },
    Shape {
        key: "byte_record",
        title: "`ByteRecord`",
        blurb: "an owned record of raw byte fields",
        csv_equivalent: Some("`ByteRecord`"),
    },
    Shape {
        key: "decoded",
        title: "decoded struct",
        blurb: "a typed struct via `#[derive(CsvDecode)]`",
        csv_equivalent: None,
    },
    Shape {
        key: "deserialized",
        title: "deserialized struct",
        blurb: "a typed struct via Serde",
        csv_equivalent: Some("Serde"),
    },
];

/// The readers, in the order they are published.
const FRONT_ENDS: &[(&str, &str)] = &[
    ("slice", "`SliceReader`"),
    ("io", "`IoReader`"),
    ("push", "`ByteReader`"),
];

/// A document's dimensions, read directly from `benches/documents.rs`.
struct Document {
    name: String,
    bytes: u64,
    records: u64,
}

fn main() -> ExitCode {
    match run() {
        Ok(message) => {
            println!("{message}");
            ExitCode::SUCCESS
        }
        Err(error) => {
            eprintln!("perf_report: {error}");
            ExitCode::FAILURE
        }
    }
}

fn run() -> Result<String, String> {
    let mut destination = None;
    let mut allow_dirty = false;
    let mut arguments = env::args().skip(1);
    while let Some(argument) = arguments.next() {
        match argument.as_str() {
            "--output" => {
                destination = Some(PathBuf::from(
                    arguments.next().ok_or("--output needs a path")?,
                ));
            }
            "--allow-dirty" => allow_dirty = true,
            "--help" | "-h" => return Ok(usage()),
            other => return Err(format!("unrecognised argument `{other}`; try --help")),
        }
    }

    let crate_root = crate_root()?;
    let workspace_root = crate_root
        .parent()
        .and_then(Path::parent)
        .ok_or("cannot find the workspace root")?
        .to_path_buf();

    let artifact = collect(&workspace_root, allow_dirty)?;
    let report = render(&artifact)?;

    let destination = destination
        .map(|path| {
            if path.is_absolute() {
                path
            } else {
                workspace_root.join(path)
            }
        })
        .unwrap_or_else(|| crate_root.join("docs").join("PERF.md"));
    fs::write(&destination, &report)
        .map_err(|error| format!("cannot write {}: {error}", destination.display()))?;
    Ok(format!(
        "wrote {} from {} read-matrix cases and the focused benchmarks",
        destination.display(),
        artifact.read.counts.len()
    ))
}

fn usage() -> String {
    "usage: perf_report.rs [--output PATH] [--allow-dirty]\n\
     \n\
     \x20 (no flags)     measure every section from a clean tree, then write PERF.md\n\
     \x20 --output PATH  write the report to a different path\n\
     \x20 --allow-dirty  measure uncommitted changes; the report says so"
        .to_string()
}

fn crate_root() -> Result<PathBuf, String> {
    // Derived from the script's own path rather than the working directory, so
    // it can be run from anywhere: the script lives in `<crate>/scripts`.
    let script = PathBuf::from(env::args().next().ok_or("no argv[0]")?);
    let script = script
        .canonicalize()
        .map_err(|error| format!("cannot resolve {}: {error}", script.display()))?;
    script
        .parent()
        .and_then(Path::parent)
        .map(Path::to_path_buf)
        .ok_or_else(|| format!("cannot find the crate root from {}", script.display()))
}

/// The Callgrind benchmarks the report reads, with the features each needs.
const BENCHES: &[(&str, &str)] = &[
    ("dispatch", "std,benchmarking"),
    ("matrix", "std,derive,serde"),
    ("matrix_byte_record", "std,derive,serde"),
    ("matrix_byte_record_io", "std,derive,serde"),
    ("encode", "std,derive,serde"),
    ("index", "std,index,derive"),
];

const ALLOCATION_BENCHES: &[(&str, &str)] = &[
    ("matrix", "std,derive,serde"),
    ("matrix_byte_record", "std,derive,serde"),
    ("matrix_byte_record_io", "std,derive,serde"),
    ("encode", "std,derive,serde,multibyte"),
    ("index", "std,index,derive,multibyte"),
    ("parallel_phases", "std,benchmarking,index,parallel"),
];

fn collect(workspace_root: &Path, allow_dirty: bool) -> Result<Artifact, String> {
    let dirty = command_output(
        workspace_root,
        "git",
        ["status", "--porcelain=v1", "--untracked-files=all"],
    )?;
    if !dirty.is_empty() && !allow_dirty {
        return Err(
            "refusing to publish a performance report from a dirty tree; \
             commit every change first, or pass --allow-dirty"
                .to_string(),
        );
    }
    let tree_clean = dirty.is_empty();

    println!("measuring all report sections; this takes several minutes");
    clear_previous_results(workspace_root)?;

    for (bench, features) in BENCHES {
        run_bench(workspace_root, features, bench, None, None, "gungraun")?;
    }
    for (bench, features) in ALLOCATION_BENCHES {
        run_bench(workspace_root, features, bench, None, None, "allocations")?;
    }
    for (index, sentinel) in SENTINELS.iter().enumerate() {
        run_bench(
            workspace_root,
            sentinel.features,
            sentinel.bench,
            Some(DEPENDENT_PROFILE),
            Some((&dependent_report(index), sentinel.filter)),
            "gungraun",
        )?;
    }

    let command = |bench: &str| {
        let features = BENCHES
            .iter()
            .find(|(name, _)| *name == bench)
            .map_or("", |(_, features)| features);
        format!(
            "CARGO_TARGET_DIR=\"$PWD/target\" cargo bench -p coseva --features {features} --bench {bench} -- --gungraun"
        )
    };
    let read_command = [
        "dispatch",
        "matrix",
        "matrix_byte_record",
        "matrix_byte_record_io",
    ]
    .map(command)
    .join(" && ");
    let shared = evidence(workspace_root, &read_command, tree_clean)?;

    Ok(Artifact {
        read: ReadSection {
            evidence: shared.clone(),
            documents: collect_documents()?,
            counts: collect_matrix(workspace_root)?,
        },
        write: InstructionSection {
            evidence: evidence_with_command(&shared, &command("encode")),
            counts: collect_callgrind(workspace_root, "encode", &["encode"])?,
        },
        index: InstructionSection {
            evidence: evidence_with_command(&shared, &command("index")),
            counts: collect_callgrind(
                workspace_root,
                "index",
                &["building", "persisting", "seeking", "bound_seeking"],
            )?,
        },
        dependent: DependentSection {
            evidence: evidence_with_command(
                &shared,
                &format!(
                    "cargo bench -p coseva --profile {DEPENDENT_PROFILE} --features FEATURES \
                     --bench BENCH -- --gungraun --gungraun-arg=FILTER"
                ),
            ),
            gaps: collect_gaps(workspace_root)?,
        },
        allocations: AllocationSection {
            evidence: evidence_with_command(
                &shared,
                &ALLOCATION_BENCHES
                    .iter()
                    .map(|(bench, features)| {
                        format!(
                            "CARGO_TARGET_DIR=\"$PWD/target\" cargo bench -p coseva --features {features} --bench {bench} -- --allocations --no-baseline"
                        )
                    })
                    .collect::<Vec<_>>()
                    .join(" && "),
            ),
            counts: collect_allocations(workspace_root)?,
        },
    })
}

fn run_command<I, S>(root: &Path, program: impl AsRef<OsStr>, arguments: I) -> Result<(), String>
where
    I: IntoIterator<Item = S>,
    S: AsRef<OsStr>,
{
    let program = program.as_ref();
    let status = repository_toolchain(Command::new(program).current_dir(root))
        .env("CARGO_TARGET_DIR", root.join("target"))
        .args(arguments)
        .status()
        .map_err(|error| format!("cannot run {}: {error}", program.to_string_lossy()))?;
    if status.success() {
        Ok(())
    } else {
        Err(format!(
            "{} failed with {status}",
            program.to_string_lossy()
        ))
    }
}

/// Clear the toolchain override that `cargo +nightly` hands its children.
///
/// rustup passes it in `RUSTUP_TOOLCHAIN`, and some wrappers around rustup in a
/// variable of their own that ends the same way. Without it, `cargo` and
/// `rustc` resolve the repository's toolchain rather than the script's.
fn repository_toolchain(command: &mut Command) -> &mut Command {
    for (name, _) in env::vars_os() {
        if name.to_string_lossy().ends_with("RUSTUP_TOOLCHAIN") {
            command.env_remove(name);
        }
    }
    command
}

/// The report name for the `index`th sentinel's dependent-profile run.
fn dependent_report(index: usize) -> String {
    format!("{DEPENDENT_PROFILE}_{index}")
}

/// Run one benchmark target under Callgrind through metabench.
///
/// The report lands in [`REPORTS`] under the target's name, or under the
/// given report name when a filter selects only some of its cases.
fn run_bench(
    workspace_root: &Path,
    features: &str,
    bench: &str,
    profile: Option<&str>,
    filtered: Option<(&str, &str)>,
    engine: &str,
) -> Result<(), String> {
    let report = filtered.map_or(bench, |(report, _)| report);
    let report = if engine == "allocations" {
        format!("allocations_{report}")
    } else {
        report.to_owned()
    };
    let output = workspace_root.join(REPORTS).join(report);
    let mut arguments = vec![
        OsStr::new("bench").to_owned(),
        OsStr::new("-p").to_owned(),
        OsStr::new("coseva").to_owned(),
    ];
    if let Some(profile) = profile {
        arguments.push("--profile".into());
        arguments.push(profile.into());
    }
    arguments.extend([
        "--features".into(),
        features.into(),
        "--bench".into(),
        bench.into(),
        "--".into(),
        format!("--{engine}").into(),
        "--no-baseline".into(),
        "--output".into(),
        output.into_os_string(),
    ]);
    if let Some((_, filter)) = filtered {
        arguments.push(format!("--gungraun-arg={filter}").into());
    }
    run_command(workspace_root, "cargo", arguments)
}

fn clear_previous_results(workspace_root: &Path) -> Result<(), String> {
    let paths = [REPORTS, "target/perf-report/dispatch-arm.txt"];
    for relative in paths {
        let path = workspace_root.join(relative);
        let result = if path.is_dir() {
            fs::remove_dir_all(&path)
        } else {
            fs::remove_file(&path)
        };
        if let Err(error) = result {
            if error.kind() != std::io::ErrorKind::NotFound {
                return Err(format!("cannot remove {}: {error}", path.display()));
            }
        }
    }
    Ok(())
}

fn command_output<I, S>(
    root: &Path,
    program: impl AsRef<OsStr>,
    arguments: I,
) -> Result<String, String>
where
    I: IntoIterator<Item = S>,
    S: AsRef<OsStr>,
{
    let program = program.as_ref();
    let output = repository_toolchain(Command::new(program).current_dir(root))
        .args(arguments)
        .output()
        .map_err(|error| format!("cannot run {}: {error}", program.to_string_lossy()))?;
    if !output.status.success() {
        return Err(format!(
            "{} failed: {}",
            program.to_string_lossy(),
            String::from_utf8_lossy(&output.stderr).trim()
        ));
    }
    Ok(String::from_utf8_lossy(&output.stdout).trim().to_string())
}

fn read_json<T: for<'de> Deserialize<'de>>(path: &Path) -> Result<T, String> {
    let text = fs::read_to_string(path)
        .map_err(|error| format!("cannot read {}: {error}", path.display()))?;
    serde_json::from_str(&text).map_err(|error| format!("cannot parse {}: {error}", path.display()))
}

fn evidence(workspace_root: &Path, command: &str, tree_clean: bool) -> Result<Evidence, String> {
    let rustc = command_output(workspace_root, "rustc", ["-Vv"])?;
    let mut values = BTreeMap::new();
    for line in rustc.lines().skip(1) {
        if let Some((key, value)) = line.split_once(": ") {
            values.insert(key.to_string(), value.to_string());
        }
    }
    let hostname = command_output(workspace_root, "uname", ["-n"])?;
    let machine = command_output(workspace_root, "uname", ["-m"])?;
    let platform = command_output(workspace_root, "uname", ["-sr"])?;
    let dispatch_path = workspace_root.join("target/perf-report/dispatch-arm.txt");
    let dispatch_arm = fs::read_to_string(dispatch_path)
        .ok()
        .map(|arm| arm.trim().to_string())
        .filter(|arm| !arm.is_empty());

    Ok(Evidence {
        command: command.to_string(),
        host: Host {
            hostname,
            platform,
            machine,
            cpu_model: cpu_model(),
            logical_cpus: std::thread::available_parallelism().ok().map(usize::from),
            dispatch_arm,
        },
        toolchain: Toolchain {
            version: rustc.lines().next().unwrap_or("unknown").to_string(),
            rustc,
            cargo: command_output(workspace_root, "cargo", ["-V"])?,
            release: values.get("release").cloned().unwrap_or_default(),
            commit_hash: values.get("commit-hash").cloned().unwrap_or_default(),
        },
        source: Source {
            revision: command_output(workspace_root, "git", ["rev-parse", "HEAD"])?,
            tree_clean,
        },
    })
}

fn evidence_with_command(evidence: &Evidence, command: &str) -> Evidence {
    let mut evidence = evidence.clone();
    evidence.command = command.to_string();
    evidence
}

fn cpu_model() -> String {
    fs::read_to_string("/proc/cpuinfo")
        .ok()
        .and_then(|text| {
            text.lines()
                .find(|line| line.to_ascii_lowercase().starts_with("model name"))
                .and_then(|line| line.split_once(':'))
                .map(|(_, model)| model.trim().to_string())
        })
        .unwrap_or_else(|| "unknown".to_string())
}

#[derive(Deserialize)]
struct Report {
    entries: Vec<ReportEntry>,
}

#[derive(Deserialize)]
struct ReportEntry {
    identity: String,
    results: BTreeMap<String, EngineResult>,
}

#[derive(Deserialize)]
struct EngineResult {
    #[serde(default)]
    metrics: BTreeMap<String, Metric>,
}

#[derive(Deserialize)]
struct Metric {
    value: serde_json::Value,
}

fn allocation_counts(report: Report, bench: &str) -> Result<Vec<AllocationCount>, String> {
    let mut counts = Vec::new();
    for entry in report.entries {
        let metrics = &entry
            .results
            .get("alloc_tracker")
            .ok_or_else(|| format!("`{}` has no allocation measurement", entry.identity))?
            .metrics;
        let count = |name| {
            metrics
                .get(name)
                .and_then(|metric| metric.value.as_u64())
                .ok_or_else(|| format!("`{}` has no valid `{name}` measurement", entry.identity))
        };
        counts.push(AllocationCount {
            bench: bench.to_owned(),
            allocations: count("Allocations")?,
            bytes: count("Allocated bytes")?,
            identity: entry.identity,
        });
    }
    if counts.is_empty() {
        return Err("no allocation benchmark results found".to_owned());
    }
    Ok(counts)
}

fn include_allocation(bench: &str, identity: &str) -> bool {
    match bench {
        "encode" => {
            identity.ends_with("/rows_1000")
                || ["activated/policy_nulls/", "activated/policy_multibyte/"]
                    .iter()
                    .any(|prefix| identity.starts_with(prefix))
        }
        "parallel_phases" => ["boundaries", "index_hash", "index_stitch"]
            .iter()
            .any(|phase| identity.starts_with(&format!("parallel_phases/{phase}/"))),
        _ => true,
    }
}

fn collect_allocations(workspace_root: &Path) -> Result<Vec<AllocationCount>, String> {
    let mut counts = Vec::new();
    for (bench, _) in ALLOCATION_BENCHES {
        let path = workspace_root
            .join(REPORTS)
            .join(format!("allocations_{bench}.json"));
        let measured = allocation_counts(read_json(&path)?, bench)?;
        counts.extend(
            measured
                .into_iter()
                .filter(|count| include_allocation(bench, &count.identity)),
        );
    }
    counts.sort_by(|left, right| left.identity.cmp(&right.identity));
    Ok(counts)
}

/// Every Callgrind instruction count in the named report, by identity.
fn identity_counts(workspace_root: &Path, report: &str) -> Result<BTreeMap<String, u64>, String> {
    let path = workspace_root.join(REPORTS).join(format!("{report}.json"));
    let report: Report = read_json(&path)?;
    let mut results = BTreeMap::new();
    for entry in report.entries {
        let Some(callgrind) = entry.results.get("gungraun.callgrind") else {
            continue;
        };
        let instructions = callgrind
            .metrics
            .get("Ir")
            .and_then(|metric| metric.value.as_u64())
            .ok_or_else(|| format!("`{}` in {} has no Ir count", entry.identity, path.display()))?;
        results.insert(entry.identity, instructions);
    }
    Ok(results)
}

/// Every Callgrind instruction count in `bench`'s report, split by identity.
///
/// Identities are `group/name/case`; a benchmark without a `#[bench::...]`
/// case has no third segment and cannot appear in these tables.
fn instruction_counts(
    workspace_root: &Path,
    bench: &str,
) -> Result<Vec<(String, String, String, u64)>, String> {
    let mut results = Vec::new();
    for (identity, instructions) in identity_counts(workspace_root, bench)? {
        let mut segments = identity.splitn(3, '/');
        let (Some(group), Some(name), Some(case)) =
            (segments.next(), segments.next(), segments.next())
        else {
            return Err(format!("invalid benchmark identity `{identity}`"));
        };
        results.push((
            group.to_string(),
            name.to_string(),
            case.to_string(),
            instructions,
        ));
    }
    results.sort();
    Ok(results)
}

/// A sentinel's figure from one report: the whole count for one case, or the
/// marginal cost of a record between `rows_100` and `rows_1000`.
fn sentinel_figure(
    counts: &BTreeMap<String, u64>,
    sentinel: &Sentinel,
    report: &str,
) -> Result<f64, String> {
    let lookup = |case: Option<&str>| {
        let identity = match case {
            Some(case) => format!("{}/{}/{case}", sentinel.group, sentinel.name),
            None => format!("{}/{}", sentinel.group, sentinel.name),
        };
        counts
            .get(&identity)
            .copied()
            .ok_or_else(|| format!("no measurement for `{identity}` in the {report} report"))
    };
    match sentinel.cases {
        [] => Ok(lookup(None)? as f64),
        [case] => Ok(lookup(Some(case))? as f64),
        [low, high] => marginal_delta(lookup(Some(low))?, lookup(Some(high))?, sentinel.label),
        _ => Err(format!(
            "sentinel `{}` names too many cases",
            sentinel.label
        )),
    }
}

fn collect_gaps(workspace_root: &Path) -> Result<Vec<ProfileGap>, String> {
    let mut gaps = Vec::new();
    for (index, sentinel) in SENTINELS.iter().enumerate() {
        let fat = identity_counts(workspace_root, sentinel.bench)?;
        let report = dependent_report(index);
        let dependent = identity_counts(workspace_root, &report)?;
        gaps.push(ProfileGap {
            sentinel,
            fat: sentinel_figure(&fat, sentinel, sentinel.bench)?,
            dependent: sentinel_figure(&dependent, sentinel, &report)?,
        });
    }
    Ok(gaps)
}

fn collect_callgrind(
    workspace_root: &Path,
    bench: &str,
    groups: &[&str],
) -> Result<Vec<InstructionCount>, String> {
    Ok(instruction_counts(workspace_root, bench)?
        .into_iter()
        .filter(|(group, ..)| groups.contains(&group.as_str()))
        .map(|(_, case, variant, instructions)| InstructionCount {
            case,
            variant,
            instructions,
        })
        .collect())
}

fn collect_matrix(workspace_root: &Path) -> Result<Vec<ReadCount>, String> {
    let benches = [
        ("matrix", 0_u8),
        ("matrix_byte_record", 1),
        ("matrix_byte_record_io", 2),
    ];
    let mut results = Vec::new();
    for (bench, filter) in benches {
        for (group, function, document, instructions) in instruction_counts(workspace_root, bench)?
        {
            let include = group == bench
                && match filter {
                    0 => !function.starts_with("byte_record_"),
                    1 => matches!(function.as_str(), "byte_record_slice" | "byte_record_push"),
                    _ => matches!(function.as_str(), "byte_record_io" | "byte_record_csv"),
                };
            if include {
                results.push(ReadCount {
                    function,
                    document,
                    instructions,
                });
            }
        }
    }
    if results.is_empty() {
        Err("no read-matrix benchmark results found".to_string())
    } else {
        Ok(results)
    }
}

fn collect_documents() -> Result<Vec<Document>, String> {
    let documents = documents::DOCUMENTS
        .iter()
        .map(|document| {
            document_dimensions(
                document.name,
                document.bytes.len() as u64,
                document.records as u64,
            )
        })
        .collect::<Result<Vec<_>, String>>()?;
    if documents.is_empty() {
        Err("benches/documents.rs produced no documents".to_string())
    } else {
        Ok(documents)
    }
}

fn document_dimensions(name: &str, bytes: u64, records: u64) -> Result<Document, String> {
    if bytes == 0 || records == 0 {
        return Err(format!(
            "document `{name}` must have positive byte and record counts"
        ));
    }
    Ok(Document {
        name: name.to_string(),
        bytes,
        records,
    })
}

/// Instructions per record.
fn per_record(instructions: u64, records: u64) -> f64 {
    instructions as f64 / records as f64
}

/// Look a case up, failing rather than printing a placeholder.
fn count(
    counts: &BTreeMap<(String, String), u64>,
    function: &str,
    document: &Document,
) -> Result<f64, String> {
    counts
        .get(&(function.to_string(), document.name.clone()))
        .map(|instructions| per_record(*instructions, document.records))
        .ok_or_else(|| {
            format!(
                "no measurement for `{function}` on `{}`; the report is incomplete, \
                 so none was written",
                document.name
            )
        })
}

fn render(artifact: &Artifact) -> Result<String, String> {
    let mut out = String::new();
    let documents = &artifact.read.documents;
    let counts = artifact
        .read
        .counts
        .iter()
        .map(|count| {
            (
                (count.function.clone(), count.document.clone()),
                count.instructions,
            )
        })
        .collect::<BTreeMap<_, _>>();

    writeln!(out, "# What coseva costs\n").unwrap();
    writeln!(
        out,
        "Generated directly from the benchmark suite by `scripts/perf_report.rs`.\n\
         Do not edit by hand.\n"
    )
    .unwrap();

    render_preamble(&mut out);
    render_evidence(&mut out, &artifact.read.evidence);
    render_documents(&mut out, documents);

    writeln!(out, "## The matrix\n").unwrap();
    writeln!(
        out,
        "Instructions per record; lower is better. Each document is a different file\n\
         shape, so compare down a column and not across a row. A `wide` record has 128\n\
         columns and a `metrics` record has five, and no ratio between those two means\n\
         anything.\n"
    )
    .unwrap();

    for shape in SHAPES {
        render_shape(&mut out, shape, documents, &counts)?;
    }

    render_capability(&mut out, documents, &counts)?;
    render_mechanisms(&mut out, documents, &counts)?;
    render_write(&mut out, &artifact.write)?;
    render_index(&mut out, &artifact.index)?;
    render_dependent(&mut out, &artifact.dependent)?;
    render_allocations(&mut out, &artifact.allocations);
    render_scaling_procedures(&mut out);
    render_tuning_procedure(&mut out);
    render_caveats(&mut out);
    Ok(out)
}

fn render_allocations(out: &mut String, section: &AllocationSection) {
    writeln!(out, "## Heap allocations\n").unwrap();
    render_evidence(out, &section.evidence);
    writeln!(
        out,
        "Counts cover one complete benchmark invocation, not one record. \
         Setup and teardown run outside the measured region. Reallocations count as allocations. \
         Write cases emit 1,000 records. Parallel rows measure serial phases, \
         because worker allocation counts vary with scheduling. \
         Each input and operation appears in the case name.\n"
    )
    .unwrap();
    for (title, benches) in [
        (
            "Reading",
            &["matrix", "matrix_byte_record", "matrix_byte_record_io"][..],
        ),
        ("Writing", &["encode"][..]),
        (
            "Indexing and parallel parsing",
            &["index", "parallel_phases"][..],
        ),
    ] {
        writeln!(
            out,
            "### {title}\n\n| Case | Allocations | Allocated bytes |\n|---|---:|---:|"
        )
        .unwrap();
        for count in &section.counts {
            if benches.contains(&count.bench.as_str()) {
                writeln!(
                    out,
                    "| `{}` | {} | {} |",
                    count.identity, count.allocations, count.bytes
                )
                .unwrap();
            }
        }
        writeln!(out).unwrap();
    }
}

fn render_preamble(out: &mut String) {
    writeln!(out, "## Read throughput\n").unwrap();
    writeln!(
        out,
        "Callgrind instruction counts: instructions retired reading a whole document,\n\
         divided by the number of records in it. They are reproducible to the\n\
         instruction, which is what makes a 2% difference meaningful rather than noise.\n"
    )
    .unwrap();
    writeln!(
        out,
        "They are not times. Instruction counts do not model cache misses, branch\n\
         misprediction or memory bandwidth, and a document large enough to fall out of L2\n\
         is not modelled well by any of them. Read them as a strong signal about how much\n\
         work is done and a weak one about how long it takes.\n"
    )
    .unwrap();
    writeln!(
        out,
        "Both crates get an 8 KiB buffer and are asked to resolve headers, so no\n\
         comparison here is secretly a comparison of buffer sizes or header settings.\n\
         Every case asserts a checksum computed by the document generator rather than by\n\
         a parse, so a case that skipped a column or stopped unescaping fails instead of\n\
         reporting a better number; `tests/benchmark_parity.rs` runs those same\n\
         assertions without valgrind.\n"
    )
    .unwrap();
}

fn render_evidence(out: &mut String, evidence: &Evidence) {
    let rustc = if evidence.toolchain.version.is_empty() {
        evidence.toolchain.rustc.lines().next().unwrap_or("unknown")
    } else {
        &evidence.toolchain.version
    };
    let release = if evidence.toolchain.release.is_empty() {
        rustc
    } else {
        &evidence.toolchain.release
    };
    let commit = if evidence.toolchain.commit_hash.is_empty() {
        ""
    } else {
        &evidence.toolchain.commit_hash
    };
    let host_detail = [
        evidence.host.platform.as_str(),
        evidence.host.machine.as_str(),
    ]
    .into_iter()
    .filter(|value| !value.is_empty())
    .collect::<Vec<_>>()
    .join(", ");
    writeln!(out, "**Reproduce this section**\n").unwrap();
    writeln!(out, "- Command: `{}`", evidence.command).unwrap();
    writeln!(
        out,
        "- Host: `{}`: {}{}{}{}",
        evidence.host.hostname,
        evidence.host.cpu_model,
        evidence
            .host
            .logical_cpus
            .map_or_else(String::new, |cpus| format!(", {cpus} logical CPUs")),
        if host_detail.is_empty() {
            String::new()
        } else {
            format!(", {host_detail}")
        },
        evidence
            .host
            .dispatch_arm
            .as_deref()
            .filter(|arm| *arm != "unrecorded")
            .map_or_else(String::new, |arm| format!(
                ", dispatched kernels: {arm} (as the profiler emulated them, not as this host reports them)"
            ))
    )
    .unwrap();
    writeln!(
        out,
        "- Rust toolchain: `{release}`{}; `{}`",
        if commit.is_empty() {
            String::new()
        } else {
            format!(" (`{commit}`)")
        },
        evidence.toolchain.cargo
    )
    .unwrap();
    if evidence.source.tree_clean {
        writeln!(
            out,
            "- Source: clean tree at revision `{}`\n",
            evidence.source.revision
        )
        .unwrap();
    } else {
        writeln!(
            out,
            "- Source: revision `{}` plus uncommitted changes\n",
            evidence.source.revision
        )
        .unwrap();
    }
}

fn render_documents(out: &mut String, documents: &[Document]) {
    writeln!(out, "## The documents\n").unwrap();
    writeln!(
        out,
        "Generated from a fixed seed by `benches/documents.rs`, not scraped from\n\
         anywhere, and none of them is a real file. The shapes are drawn from what CSV\n\
         producers actually emit; read a row as \"a file like this\", not as a measurement\n\
         of any particular document.\n"
    )
    .unwrap();
    writeln!(
        out,
        "| Document | Bytes | Records | Bytes/record | What it stresses |"
    )
    .unwrap();
    writeln!(out, "|---|---:|---:|---:|---|").unwrap();
    for document in documents {
        let stresses = match document.name.as_str() {
            "metrics" => "5 narrow numeric columns; per-record overhead",
            "wide" => "128 columns; per-column cost",
            "quoted" => "embedded delimiters and newlines; the quoted path",
            "prose" => "a long free-text column; large-field copying",
            "spreadsheet" => "CRLF, a UTF-8 BOM, quoted text; what a spreadsheet emits",
            _ => "see `benches/documents.rs`",
        };
        writeln!(
            out,
            "| `{}` | {} | {} | {} | {stresses} |",
            document.name,
            thousands(document.bytes),
            thousands(document.records),
            document.bytes / document.records
        )
        .unwrap();
    }
    writeln!(out).unwrap();
}

fn header_row(out: &mut String, first: &str, documents: &[Document]) {
    write!(out, "| {first} |").unwrap();
    for document in documents {
        write!(out, " `{}` |", document.name).unwrap();
    }
    writeln!(out).unwrap();
    write!(out, "|---|").unwrap();
    for _ in documents {
        write!(out, "---:|").unwrap();
    }
    writeln!(out).unwrap();
}

fn render_shape(
    out: &mut String,
    shape: &Shape,
    documents: &[Document],
    counts: &BTreeMap<(String, String), u64>,
) -> Result<(), String> {
    writeln!(out, "### {}: {}\n", shape.title, shape.blurb).unwrap();
    header_row(out, "Front end", documents);

    for (front_end, label) in FRONT_ENDS {
        let function = format!("{}_{front_end}", shape.key);
        write!(out, "| {label} |").unwrap();
        for document in documents {
            write!(out, " {:.0} |", count(counts, &function, document)?).unwrap();
        }
        writeln!(out).unwrap();
    }

    let Some(equivalent) = shape.csv_equivalent else {
        write!(out, "| `csv` |").unwrap();
        for _ in documents {
            write!(out, " no counterpart |").unwrap();
        }
        writeln!(out, "\n").unwrap();
        writeln!(
            out,
            "`csv` cannot express this shape at all, so there is no comparison to draw. The\n\
             row is published because the capability is itself a result, not because it won\n\
             anything.\n"
        )
        .unwrap();
        return Ok(());
    };

    let csv_function = format!("{}_csv", shape.key);
    write!(out, "| `csv` ({equivalent}) |").unwrap();
    let mut csv_values = Vec::new();
    for document in documents {
        let value = count(counts, &csv_function, document)?;
        csv_values.push(value);
        write!(out, " {value:.0} |").unwrap();
    }
    writeln!(out).unwrap();

    // The comparison is the point of the table, so it is computed here rather
    // than left to the reader to do in their head.
    write!(out, "| **best coseva vs `csv`, instructions** |").unwrap();
    for (index, document) in documents.iter().enumerate() {
        let mut best = f64::MAX;
        for (front_end, _) in FRONT_ENDS {
            let value = count(counts, &format!("{}_{front_end}", shape.key), document)?;
            best = best.min(value);
        }
        write!(out, " {} |", ratio(best, csv_values[index])?).unwrap();
    }
    writeln!(out, "\n").unwrap();
    Ok(())
}

/// A difference in instruction count, phrased so the direction cannot be
/// misread.
fn percent_change(value: f64, baseline: f64) -> Result<f64, String> {
    let percent = (value - baseline) / baseline * 100.0;
    if baseline <= 0.0 || !baseline.is_finite() || !percent.is_finite() {
        return Err(format!(
            "invalid percentage comparison: {value} against {baseline}"
        ));
    }
    Ok(percent)
}

fn ratio(coseva: f64, csv: f64) -> Result<String, String> {
    let percent = percent_change(coseva, csv)?;
    Ok(if percent <= -0.5 {
        format!("**{:.0}% fewer**", -percent)
    } else if percent >= 0.5 {
        format!("{percent:.0}% more")
    } else {
        "even".to_string()
    })
}

fn render_capability(
    out: &mut String,
    documents: &[Document],
    counts: &BTreeMap<(String, String), u64>,
) -> Result<(), String> {
    writeln!(out, "## Paths the `csv` crate cannot express\n").unwrap();
    writeln!(
        out,
        "Two of the five shapes have no counterpart in `csv`: it has no borrowed record\n\
         form, and no typed decoding of its own beyond Serde. Those are reasons to reach\n\
         for this crate that a head-to-head instruction count cannot show, so what they\n\
         cost relative to the shapes that *do* have a counterpart is worth stating\n\
         directly.\n"
    )
    .unwrap();
    writeln!(
        out,
        "Instructions per record on `SliceReader`, all five shapes side by side:\n"
    )
    .unwrap();

    header_row(out, "Shape", documents);
    for shape in SHAPES {
        let function = format!("{}_slice", shape.key);
        let marker = if shape.csv_equivalent.is_none() {
            " (coseva only)"
        } else {
            ""
        };
        write!(out, "| {}{marker} |", shape.title).unwrap();
        for document in documents {
            write!(out, " {:.0} |", count(counts, &function, document)?).unwrap();
        }
        writeln!(out).unwrap();
    }
    writeln!(out).unwrap();
    Ok(())
}

/// Explain where the differences come from.
///
/// A ratio nobody can account for reads as a broken benchmark, and on this
/// corpus one of them is nearly fivefold. Each mechanism below was read off a
/// profile, and every figure that supports it is computed from the tables, so
/// the prose cannot drift from the numbers it explains.
fn render_mechanisms(
    out: &mut String,
    documents: &[Document],
    counts: &BTreeMap<(String, String), u64>,
) -> Result<(), String> {
    let document = |name: &str| {
        documents
            .iter()
            .find(|document| document.name == name)
            .ok_or_else(|| format!("no `{name}` document"))
    };
    let best = |shape: &str, document: &Document| -> Result<f64, String> {
        let mut best = f64::MAX;
        for (front_end, _) in FRONT_ENDS {
            best = best.min(count(counts, &format!("{shape}_{front_end}"), document)?);
        }
        Ok(best)
    };
    let saving = |shape: &str, document: &Document| -> Result<f64, String> {
        let csv = count(counts, &format!("{shape}_csv"), document)?;
        Ok(-percent_change(best(shape, document)?, csv)?)
    };

    writeln!(out, "## Where the differences come from\n").unwrap();
    writeln!(
        out,
        "The spread across documents is wide enough to be worth accounting for. Each\n\
         mechanism below was read off a Callgrind profile; the figures come from the\n\
         tables above.\n"
    )
    .unwrap();

    let prose = document("prose")?;
    let per_byte = |instructions: f64| instructions * prose.records as f64 / prose.bytes as f64;
    writeln!(
        out,
        "**Long fields are where the gap is largest.** On `prose`, whose free-text column\n\
         runs to a few hundred bytes, `csv` spends almost all of its instructions inside\n\
         `csv_core`'s reader, which advances one byte at a time through a state machine.\n\
         Reading a `ByteRecord` there costs `csv` {:.1} instructions per input byte, against\n\
         {:.1} for the cheapest coseva front end. This crate locates the closing quote with\n\
         a vector search and copies the field with one `memcpy`. The longer the fields, the\n\
         further those two diverge; a document of short fields would not show it.\n",
        per_byte(count(counts, "byte_record_csv", prose)?),
        per_byte(best("byte_record", prose)?),
    )
    .unwrap();

    let mut narrowest: Option<(&Document, f64)> = None;
    for document in documents {
        let value = saving("byte_record", document)?;
        if narrowest.is_none_or(|(_, least)| value < least) {
            narrowest = Some((document, value));
        }
    }
    let (narrowest, byte_saving) = narrowest.ok_or("no documents were measured")?;
    writeln!(
        out,
        "**The gap is narrowest on `{}`.** There the cheapest coseva front end reads a\n\
         `ByteRecord` in {byte_saving:.0}% fewer instructions than `csv`, and a `TextRecord`\n\
         in {:.0}% fewer. On `prose` the same figures are {:.0}% and {:.0}%.\n",
        narrowest.name,
        saving("text_record", narrowest)?,
        saving("byte_record", prose)?,
        saving("text_record", prose)?,
    )
    .unwrap();

    let mut further = Vec::new();
    for document in documents {
        let record = saving("byte_record", document)?.max(saving("text_record", document)?);
        if saving("deserialized", document)? > record {
            further.push(format!("`{}`", document.name));
        }
    }
    writeln!(
        out,
        "**The typed rows diverge for a different reason.** `csv` has no typed decoding of\n\
         its own, so its Serde path assembles a record first and deserializes out of it;\n\
         this crate decodes from the parsed field spans without materialising the record\n\
         in between. That is a structural difference rather than a faster loop. The\n\
         deserialized rows save more against `csv` than either record row does on {} of\n\
         the {} documents{}.\n",
        further.len(),
        documents.len(),
        if further.is_empty() {
            String::new()
        } else {
            format!(": {}", further.join(", "))
        },
    )
    .unwrap();

    let wide = document("wide")?;
    let metrics = document("metrics")?;
    writeln!(
        out,
        "**Borrowing is worth more the wider the record.** `Record` hands back fields that\n\
         point into the input, where an owned record copies every field. On `SliceReader`,\n\
         a `wide` `Record` costs {:.0} instructions against {:.0} for a `ByteRecord`; on\n\
         `metrics` the figures are {:.0} and {:.0}. Borrowing is available only on\n\
         `SliceReader` and inside a `ByteReader` chunk, where the input outlives the record.\n",
        count(counts, "record_slice", wide)?,
        count(counts, "byte_record_slice", wide)?,
        count(counts, "record_slice", metrics)?,
        count(counts, "byte_record_slice", metrics)?,
    )
    .unwrap();
    let raw = |function: &str| {
        counts
            .get(&(function.to_string(), metrics.name.clone()))
            .copied()
            .ok_or_else(|| format!("no measurement for `{function}` on `metrics`"))
    };
    let io = raw("record_io")?;
    let push = raw("record_push")?;
    let comparison = if io > push {
        format!(
            "costs {} instructions against {} for `ByteReader`, about {:.0} more per\n\
             record",
            thousands(io),
            thousands(push),
            per_record(io.abs_diff(push), metrics.records)
        )
    } else {
        format!(
            "costs {} instructions against {} for `ByteReader`, about {:.0} fewer per\n\
             record",
            thousands(io),
            thousands(push),
            per_record(io.abs_diff(push), metrics.records)
        )
    };
    let mut cheaper_io = Vec::new();
    for name in ["prose", "wide"] {
        let document = document(name)?;
        if count(counts, "record_io", document)? < count(counts, "record_push", document)? {
            cheaper_io.push(format!("`{name}`"));
        }
    }
    writeln!(
        out,
        "`IoReader` and `ByteReader` run the same parse; they differ in how input\n\
         reaches it. The copy into the `IoReader` read buffer costs about 0.1\n\
         instructions per byte, and the rest of the difference is per-record\n\
         bookkeeping in `next_line`. On `metrics`, the `IoReader` record case\n\
         {comparison}.{}\n",
        if cheaper_io.is_empty() {
            String::new()
        } else {
            format!(
                " On {}, `IoReader` is the cheaper reader, because\n\
                 `ByteReader` pays to carry records across its 8 KiB chunks.",
                cheaper_io.join(" and ")
            )
        }
    )
    .unwrap();
    Ok(())
}

fn instruction_map(section: &InstructionSection) -> BTreeMap<(String, String), u64> {
    section
        .counts
        .iter()
        .map(|count| {
            (
                (count.case.clone(), count.variant.clone()),
                count.instructions,
            )
        })
        .collect()
}

fn instruction(
    counts: &BTreeMap<(String, String), u64>,
    case: &str,
    variant: &str,
) -> Result<u64, String> {
    counts
        .get(&(case.to_string(), variant.to_string()))
        .copied()
        .ok_or_else(|| format!("no instruction measurement for `{case}.{variant}`"))
}

fn marginal(counts: &BTreeMap<(String, String), u64>, case: &str) -> Result<f64, String> {
    let low = instruction(counts, case, "rows_100")?;
    let high = instruction(counts, case, "rows_1000")?;
    marginal_delta(low, high, case)
}

fn marginal_delta(low: u64, high: u64, case: &str) -> Result<f64, String> {
    high.checked_sub(low)
        .map(|delta| delta as f64 / 900.0)
        .ok_or_else(|| {
            format!("instruction count decreased with more rows in `{case}`: {low} to {high}")
        })
}

fn render_write(out: &mut String, section: &InstructionSection) -> Result<(), String> {
    writeln!(out, "## Write throughput\n").unwrap();
    writeln!(
        out,
        "Marginal Callgrind instructions per record, computed as\n\
         `(rows_1000 - rows_100) / 900`; lower is better. The sinks are in memory, so\n\
         this isolates CSV emission rather than filesystem throughput.\n"
    )
    .unwrap();
    render_evidence(out, &section.evidence);
    let counts = instruction_map(section);
    let cases = [
        ("vec", "`BytesWriter`, borrowed slices"),
        ("push", "`RecordWriter`, borrowed slices"),
        ("io", "`IoWriter`, borrowed slices"),
        ("csv_writer", "`csv::Writer`, borrowed slices"),
        ("vec_encode", "`CsvEncode` struct"),
        ("vec_serialize", "coseva Serde struct"),
        (
            "vec_encode_dynamic",
            "`CsvEncode` struct, `Dynamic` dialect",
        ),
        (
            "vec_serialize_dynamic",
            "coseva Serde struct, `Dynamic` dialect",
        ),
        ("csv_serialize", "`csv` Serde struct"),
    ];
    writeln!(out, "| Path | Instructions/record |").unwrap();
    writeln!(out, "|---|---:|").unwrap();
    for (case, label) in cases {
        writeln!(out, "| {label} | {:.0} |", marginal(&counts, case)?).unwrap();
    }
    let vec = marginal(&counts, "vec")?;
    let csv = marginal(&counts, "csv_writer")?;
    writeln!(
        out,
        "\nFor pre-split borrowed fields, `BytesWriter` against `csv::Writer` on this corpus\n\
         runs {} instructions. Typed rows include field formatting and dispatch as well\n\
         as CSV framing.\n",
        match ratio(vec, csv)?.as_str() {
            "even" => "about the same number of".to_string(),
            other => other.to_string(),
        }
    )
    .unwrap();
    writeln!(
        out,
        "The `Dynamic` rows write the same structs through `BytesWriter<Dynamic>` built\n\
         from `FormatOptions::CSV`, so the dialect is a runtime value instead of a type.\n\
         Against the static rows, the `CsvEncode` struct costs {} per record and the Serde\n\
         struct {}.\n",
        relative(
            marginal(&counts, "vec_encode_dynamic")?,
            marginal(&counts, "vec_encode")?
        )?,
        relative(
            marginal(&counts, "vec_serialize_dynamic")?,
            marginal(&counts, "vec_serialize")?
        )?,
    )
    .unwrap();
    Ok(())
}

/// A percentage difference from a baseline in plain words.
fn relative(value: f64, baseline: f64) -> Result<String, String> {
    let percent = percent_change(value, baseline)?;
    Ok(if percent >= 0.05 {
        format!("{percent:.1}% more")
    } else if percent <= -0.05 {
        format!("{:.1}% less", -percent)
    } else {
        "the same".to_string()
    })
}

fn render_index(out: &mut String, section: &InstructionSection) -> Result<(), String> {
    writeln!(out, "## Index build, persistence, and seek\n").unwrap();
    writeln!(
        out,
        "Callgrind instructions. Build and persistence rows use the same marginal\n\
         calculation as writing, over an index of the same corpus held in memory;\n\
         seek rows are the fixed cost of resolving and reading one record.\n"
    )
    .unwrap();
    render_evidence(out, &section.evidence);
    let counts = instruction_map(section);
    writeln!(out, "| Path | Instructions/record |").unwrap();
    writeln!(out, "|---|---:|").unwrap();
    for (case, label) in [
        ("build", "in-memory `CsvIndex::build`"),
        ("create", "streaming `coseva::index::create`"),
        (
            "generate",
            "encode and index with `coseva::index::generate`",
        ),
        ("save_to", "persist with `CsvIndex::save_to` into a `Vec`"),
        (
            "load_from",
            "load with `CsvIndex::load_from` over a `Cursor`",
        ),
    ] {
        writeln!(out, "| {label} | {:.0} |", marginal(&counts, case)?).unwrap();
    }
    writeln!(
        out,
        "\n| Seek path | First | Middle | Last |\n|---|---:|---:|---:|"
    )
    .unwrap();
    for (case, label) in [
        ("seek", "validated in-memory index"),
        ("reader_seek", "streamed index reader"),
    ] {
        writeln!(
            out,
            "| {label} | {} | {} | {} |",
            thousands(instruction(&counts, case, "at_first")?),
            thousands(instruction(&counts, case, "at_middle")?),
            thousands(instruction(&counts, case, "at_last")?),
        )
        .unwrap();
    }
    writeln!(
        out,
        "\n| Source rows | Plain seek | Bound seek |\n|---:|---:|---:|"
    )
    .unwrap();
    for rows in [1, 10, 100, 1000] {
        let variant = format!("rows_{rows}");
        writeln!(
            out,
            "| {rows} | {} | {} |",
            thousands(instruction(&counts, "seek_by_size", &variant)?),
            thousands(instruction(&counts, "bound_seek", &variant)?),
        )
        .unwrap();
    }
    writeln!(
        out,
        "\nBinding pays source validation once: plain seek grows with source size, while a\n\
         bound seek stays approximately constant.\n"
    )
    .unwrap();
    Ok(())
}

fn render_dependent(out: &mut String, section: &DependentSection) -> Result<(), String> {
    writeln!(out, "## What a dependent's build costs\n").unwrap();
    writeln!(
        out,
        "Every other number here is measured under the workspace's `release` and `bench`\n\
         profiles, which use fat LTO and one codegen unit. Cargo applies only the\n\
         top-level workspace's profile, so a project that depends on `coseva` builds it\n\
         with its own, by default with no cross-crate LTO and 16 codegen units. The\n\
         `{DEPENDENT_PROFILE}` profile in the workspace `Cargo.toml` reproduces that\n\
         default. The rows below run a few benchmarks under it, each filtered to one\n\
         case, and compare them with the same case in the fat-LTO run above. The\n\
         command runs once per row, with that row's features, benchmark and filter.\n"
    )
    .unwrap();
    render_evidence(out, &section.evidence);
    writeln!(
        out,
        "| Benchmark | Measure | Fat LTO | `{DEPENDENT_PROFILE}` | Difference |\n\
         |---|---|---:|---:|---:|"
    )
    .unwrap();
    for gap in &section.gaps {
        let (measure, fat, dependent) = if gap.sentinel.cases.len() == 2 {
            (
                "instructions/record",
                format!("{:.0}", gap.fat),
                format!("{:.0}", gap.dependent),
            )
        } else {
            (
                "instructions",
                thousands(gap.fat as u64),
                thousands(gap.dependent as u64),
            )
        };
        let percent = percent_change(gap.dependent, gap.fat)?;
        writeln!(
            out,
            "| {} | {measure} | {fat} | {dependent} | {percent:+.1}% |",
            gap.sentinel.label
        )
        .unwrap();
    }
    writeln!(
        out,
        "\nA positive difference is what a dependent pays over the published number. Both\n\
         columns come from different binaries, so a difference of a few per cent can come\n\
         from inlining decisions that the next unrelated change moves.\n"
    )
    .unwrap();
    writeln!(
        out,
        "On the parse paths, most of the gap is calls that fat LTO inlines and a\n\
         dependent's build does not: `RecordIter::next` or `ByteRecordIter::next` once per\n\
         field, and the engine's `position` and `rewind_to_current` steps once per record.\n\
         Marking them `#[inline]` narrows the gap, but it changes how fat LTO optimizes\n\
         the caller's loop and raises several fat-LTO rows by one to several per cent,\n\
         so they stay unmarked. On the encode path the gap is the `Vec<u8>` sink's `push`\n\
         and `extend` calls. Marking those `#[inline]` raises fat-LTO encoding by more\n\
         than a tenth, so they stay unmarked too. The hot accessors in `coseva_unsafe`\n\
         already inline in both builds. The `dispatch` gap is code generation inside the\n\
         structural scan, not a call.\n"
    )
    .unwrap();
    Ok(())
}

fn render_scaling_procedures(out: &mut String) {
    out.push_str(
        r#"## Large-input and parallel benchmarks

The `scaling` target reads and writes 64 KiB, 4 MiB, and 32 MiB documents.
These sizes do not exceed the last-level cache on every host.
The index cases use 4,096 and 16,384 blocks.
They cover plain and multiline records, fresh builds, and repeated seeks.

Run these commands from the repository root on an idle measurement host.
Set the target directory explicitly so metabench can resolve relocated Cargo executables.
`--criterion` measures elapsed time.
`--allocations` measures heap allocation events and requested bytes.
Allocation filtering is not available, so each allocation command runs its whole target.

```sh
export CARGO_TARGET_DIR="$PWD/target"
cargo bench -p coseva --features std,derive,serde --bench scaling -- --criterion --no-baseline --output "$PWD/target/scaling-time"
cargo bench -p coseva --features std,derive,serde --bench scaling -- --allocations --no-baseline --output "$PWD/target/scaling-allocations"
cargo bench -p coseva --features std,index,derive --bench index -- --criterion --no-baseline --criterion-arg index_scaling/ --output "$PWD/target/index-scaling-time"
cargo bench -p coseva --features std,index,derive --bench index -- --allocations --no-baseline --output "$PWD/target/index-allocations"
```

The parallel matrix sweeps 1, 2, 4, 8, and 16 workers on 8, 32, and 64 MiB inputs.
Its metrics, prose, and wide corpora each have uniform and skewed record sizes.
The four operations are `fold`, `for_each_record`, `for_each_batch`, and `byte_records`.
The `byte_records` cases retain all output and use more memory than the source.
Worker allocation counts can vary with scheduling.
The fixed tables above include only deterministic serial phases.

```sh
cargo bench -p coseva --features std,benchmarking,index,parallel --bench parallel_phases -- --criterion --no-baseline --criterion-arg parallel_scaling/ --output "$PWD/target/parallel-scaling-time"
cargo bench -p coseva --features std,benchmarking,index,parallel --bench parallel_phases -- --allocations --no-baseline --output "$PWD/target/parallel-allocations"
```

The full Criterion sweep measures every case.
For a shorter run, replace the `--criterion-arg` value with one case's identity.
Do not treat a short run on a shared host as a general thread-scaling result.

"#,
    );
}

fn render_tuning_procedure(out: &mut String) {
    out.push_str(
        r#"## Threshold sweeps and native ARM measurements

The `tuning` target compares alternative values for nine thresholds in eight workload groups.
Overrides apply only when the `benchmarking` feature is enabled.
Other builds retain the production defaults.
Each alternative below changes one threshold and checks the expected records, positions, and payloads.

Run the sweep from the repository root with a matching `gungraun-runner` on `PATH`.
Keep one source revision, Cargo.lock, toolchain, feature set, and profile throughout the sweep.
The `dependent` profile uses optimization without cross-crate LTO.
Do not compare its instruction counts with the fat-LTO tables above.

```sh
unset COSEVA_TUNE_DEFAULT_BORROWED_PROBE COSEVA_TUNE_BORROWED_QUOTE_RUN \
  COSEVA_TUNE_FUSED_SCAN_LIMIT COSEVA_TUNE_NEAR_PROBE_BYTES \
  COSEVA_TUNE_TWO_WAY_MIN_NEEDLE_BYTES COSEVA_TUNE_MAX_BATCHED_RECORD \
  COSEVA_TUNE_WIDE_RECORD_FIELDS COSEVA_TUNE_RECLAIM_FLOOR \
  COSEVA_TUNE_RECLAIM_EXCESS_FACTOR
export CARGO_BUILD_JOBS=2
export CARGO_TARGET_DIR="$PWD/target"
mkdir -p "$CARGO_TARGET_DIR/threshold-sweep"
gungraun-runner --version
cargo bench -p coseva --profile dependent --features benchmarking,multibyte \
  --bench tuning -- --gungraun --no-baseline \
  --output "$CARGO_TARGET_DIR/threshold-sweep/default"
while read -r name lower higher filter; do
  for value in "$lower" "$higher"; do
    env "COSEVA_TUNE_${name}=$value" cargo bench -p coseva --profile dependent \
      --features benchmarking,multibyte --bench tuning -- --gungraun \
      --no-baseline --output "$CARGO_TARGET_DIR/threshold-sweep/${name}-${value}" \
      "--gungraun-arg=*__metabench_benchmark_*_${filter}::*"
  done
done <<'SWEEPS'
DEFAULT_BORROWED_PROBE 32 128 borrowed_probe
BORROWED_QUOTE_RUN 8 32 quote_run
FUSED_SCAN_LIMIT 48 192 fused_seek
NEAR_PROBE_BYTES 8 32 near_search
TWO_WAY_MIN_NEEDLE_BYTES 4 16 two_way
MAX_BATCHED_RECORD 2048 8192 batched_record
WIDE_RECORD_FIELDS 8 32 wide_owned
RECLAIM_FLOOR 4096 16384 reclaim
RECLAIM_EXCESS_FACTOR 2 8 reclaim
SWEEPS
```

Match JSON entries by their complete identity, not their position.
Compare `results["gungraun.callgrind"].metrics.Ir.value` with the default report.
Keep the original reports and host/compiler metadata.
For reclaim, also measure allocations and record the retained capacity.
Less reclaim work can mean more retained memory.
These fixtures do not establish globally optimal defaults.

Native ARM timing requires a real little-endian AArch64 host.
QEMU and Valgrind cannot supply native ARM throughput.
Use an idle host and a clean source revision.
Record its CPU model, affinity, frequency policy, temperatures, toolchain, and Cargo.lock hash.

```sh
git rev-parse HEAD
sha256sum Cargo.lock
rustc -Vv
cargo -V
lscpu
lscpu -e=CPU,CORE,SOCKET,ONLINE
rustc --print cfg -C target-cpu=native
```

Make sure that the compiler configuration reports `target_arch="aarch64"`, `target_endian="little"`, and `target_feature="neon"`.
Set `CORE` to an idle physical core's CPU number from the `lscpu` output.
If you change frequency controls on a host you manage, record and restore their previous values.
Do not change those controls on a shared host without approval.

```sh
(
set -eu
test "$(uname -m)" = aarch64
test -z "$(git status --porcelain)"
: "${CORE:?Set CORE to an idle physical core first}"
export CARGO_BUILD_JOBS=2
export CARGO_TARGET_DIR="$PWD/target"
RUSTFLAGS="-C target-cpu=native" cargo test --locked -p coseva \
  --features benchmarking --test benchmark_api
RUSTFLAGS="-C target-cpu=native" cargo bench --locked -p coseva \
  --features benchmarking --bench dispatch --no-run
for trial in 1 2 3; do
  RUSTFLAGS="-C target-cpu=native" taskset -c "$CORE" \
    cargo bench --locked -p coseva --features benchmarking --bench dispatch -- \
    --criterion --no-baseline \
    --output "$CARGO_TARGET_DIR/arm-native-$trial" -- \
    --sample-size 50 --warm-up-time 3 --measurement-time 10
  test "$(cat target/perf-report/dispatch-arm.txt)" = neon || exit 1
done
)
```

Keep the raw Criterion samples and all three reports.
Report medians, confidence intervals, variability, and bytes per second for the 65,536-byte dispatch input.
Record the detected `neon` arm with the results.
The scalar case is portable Rust that LLVM can vectorize, not a forced scalar machine-code control.
The local x86 measurements do not establish native ARM throughput.

"#,
    );
}

fn render_caveats(out: &mut String) {
    writeln!(out, "## How to read the measurements\n").unwrap();
    writeln!(
        out,
        "- Instruction tables report Callgrind counts, not elapsed time.\n\
         - Allocation tables report allocation events and requested heap bytes.\n\
         - Every corpus is synthetic. Measure your own data when its shape differs.\n\
         - Instruction counts from different benchmark binaries are not comparable to each\n\
         \x20 other; the optimizer's inlining decisions inside a measured loop depend on the\n\
         \x20 rest of the binary. Every ratio quoted anywhere in this crate is between rows\n\
         \x20 measured in one binary, except the profile comparison above, which says so.\n\
         - Source comments justifying an `#[inline]` with a percentage record what removing\n\
         \x20 it measured at the time. They are observations, not enforced properties: a\n\
         \x20 measurement can only see the code as written, never the counterfactual.\n"
    )
    .unwrap();
    writeln!(
        out,
        "The report records each section's exact command, host, toolchain and revision.\n\
         Generation refuses a dirty tree unless told otherwise, and then says so in every\n\
         section. It clears prior benchmark output first, so a missing benchmark fails\n\
         rather than reusing stale data or printing a placeholder."
    )
    .unwrap();
}

/// Group digits so a six-figure byte count is readable.
fn thousands(value: u64) -> String {
    let digits = value.to_string();
    let mut out = String::with_capacity(digits.len() + digits.len() / 3);
    for (index, digit) in digits.chars().enumerate() {
        if index > 0 && (digits.len() - index) % 3 == 0 {
            out.push(',');
        }
        out.push(digit);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn allocation_measurements_require_both_counts_and_keep_zero() {
        let report = |metrics| {
            serde_json::from_value(serde_json::json!({
                "entries": [{
                    "identity": "matrix/record_slice/metrics",
                    "results": { "alloc_tracker": { "metrics": metrics } }
                }]
            }))
            .unwrap()
        };
        let counts = allocation_counts(
            report(serde_json::json!({
                "Allocations": { "value": 0 },
                "Allocated bytes": { "value": 0 }
            })),
            "matrix",
        )
        .unwrap();
        assert_eq!((counts[0].allocations, counts[0].bytes), (0, 0));
        for metrics in [
            serde_json::json!({}),
            serde_json::json!({ "Allocations": { "value": 0 } }),
            serde_json::json!({
                "Allocations": { "value": -1 },
                "Allocated bytes": { "value": 0 }
            }),
        ] {
            assert!(allocation_counts(report(metrics), "matrix").is_err());
        }
    }

    #[test]
    fn invalid_measurements_do_not_render_plausible_comparisons() {
        assert!(marginal_delta(2, 1, "decreasing").is_err());
        assert_eq!(marginal_delta(100, 1_000, "increasing"), Ok(1.0));
        assert!(ratio(0.0, 0.0).is_err());
        assert!(relative(f64::NAN, 1.0).is_err());
        assert!(percent_change(1.0, f64::INFINITY).is_err());
    }

    #[test]
    fn allocation_tables_select_full_write_batches_and_serial_parallel_phases() {
        for identity in [
            "encode/vec_encode/rows_1000",
            "activated/policy_nulls/postgres_vec",
            "activated/policy_multibyte/vec",
        ] {
            assert!(include_allocation("encode", identity), "{identity}");
        }
        assert!(!include_allocation("encode", "encode/vec_encode/rows_1"));
        for identity in [
            "parallel_phases/boundaries/rows_1000",
            "parallel_phases/index_hash/rows_1000",
            "parallel_phases/index_stitch/rows_1000",
        ] {
            assert!(
                include_allocation("parallel_phases", identity),
                "{identity}"
            );
        }
        assert!(!include_allocation(
            "parallel_phases",
            "parallel_scaling/parse_owned/metrics_uniform_mib32_threads16"
        ));
    }

    #[test]
    fn document_dimensions_must_both_be_positive() {
        for (bytes, records) in [(0, 10), (10, 0)] {
            assert!(document_dimensions("empty", bytes, records).is_err());
        }
        assert!(document_dimensions("document", 20, 10).is_ok());
        assert_eq!(collect_documents().unwrap().len(), 5);
    }
}
