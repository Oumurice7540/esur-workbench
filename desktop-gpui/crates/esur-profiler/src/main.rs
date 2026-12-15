//! Native Win32 high-precision process-tree profiler (`esur-profiler`).
//!
//! Achieves accurate 100ms RAM/CPU sampling without GPU PDH counters blocking the loop.
//! Records monotonic elapsed time, requested interval, actual interval, P50/P95/max/missed samples,
//! full process-tree PWS/Private Bytes/WS/CPU%, split by Root / WebView2 / Python / Other,
//! plus asynchronous GPU Dedicated & Shared memory.

use esur_platform::profiler::{IntervalStats, ProcessTreeProfiler, ProcessTreeSample};
use serde::Serialize;
use std::{
    collections::BTreeMap,
    env,
    fs::{self, File},
    io::{BufWriter, Write},
    path::PathBuf,
    thread,
    time::{Duration, Instant},
};

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct PhaseSummary {
    samples: usize,
    pws_median_mib: f64,
    pws_peak_mib: f64,
    private_bytes_median_mib: f64,
    private_bytes_peak_mib: f64,
    python_pws_peak_mib: f64,
    webview2_pws_median_mib: f64,
    cpu_mean_percent: f64,
    cpu_peak_percent: f64,
    gpu_dedicated_median_mib: Option<f64>,
    gpu_shared_median_mib: Option<f64>,
    interval_stats: IntervalStats,
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct ProfilerSummary {
    pid: u32,
    requested_interval_ms: u64,
    total_samples: usize,
    total_duration_ms: f64,
    overall_intervals: IntervalStats,
    phases: BTreeMap<String, PhaseSummary>,
}

fn median(vals: &[f64]) -> f64 {
    if vals.is_empty() {
        return 0.0;
    }
    let mut v = vals.to_vec();
    v.sort_by(|a, b| a.total_cmp(b));
    let n = v.len();
    ((v[n / 2]) * 100.0).round() / 100.0
}

fn max_val(vals: &[f64]) -> f64 {
    let m = vals.iter().copied().fold(0.0f64, f64::max);
    (m * 100.0).round() / 100.0
}

fn mean(vals: &[f64]) -> f64 {
    if vals.is_empty() {
        return 0.0;
    }
    let s: f64 = vals.iter().sum();
    ((s / vals.len() as f64) * 100.0).round() / 100.0
}

fn parse_latest_phase(events_log: &PathBuf) -> String {
    let Ok(text) = fs::read_to_string(events_log) else {
        return "startup".into();
    };
    for line in text.lines().rev() {
        let mut parts = line.split('\t');
        let _ts = parts.next();
        if let Some(ev) = parts.next()
            && !ev.trim().is_empty()
        {
            return ev.trim().to_owned();
        }
    }
    "startup".into()
}

fn csv_escape(s: &str) -> String {
    if s.contains(',') || s.contains('"') || s.contains('\n') {
        format!("\"{}\"", s.replace('"', "\"\""))
    } else {
        s.to_owned()
    }
}

fn write_csv_header(w: &mut impl Write) -> std::io::Result<()> {
    writeln!(
        w,
        "elapsedMs,requestedIntervalMs,actualIntervalMs,phase,processCount,privateWorkingSetMiB,privateBytesMiB,workingSetMiB,rootPwsMiB,webview2PwsMiB,pythonPwsMiB,otherPwsMiB,cpuPercent,gpuDedicatedMiB,gpuSharedMiB,gpuSampleAgeMs,processes"
    )
}

fn write_csv_row(w: &mut impl Write, s: &ProcessTreeSample) -> std::io::Result<()> {
    let g_ded = s
        .gpu_dedicated_mib
        .map(|v| format!("{v:.2}"))
        .unwrap_or_else(|| "NA".into());
    let g_shr = s
        .gpu_shared_mib
        .map(|v| format!("{v:.2}"))
        .unwrap_or_else(|| "NA".into());
    let g_age = s
        .gpu_sample_age_ms
        .map(|v| v.to_string())
        .unwrap_or_else(|| "NA".into());
    writeln!(
        w,
        "{:.2},{},{:.2},{},{},{:.2},{:.2},{:.2},{:.2},{:.2},{:.2},{:.2},{:.2},{},{},{},{}",
        s.elapsed_ms,
        s.requested_interval_ms,
        s.actual_interval_ms,
        csv_escape(&s.phase),
        s.process_count,
        s.private_working_set_mib,
        s.private_bytes_mib,
        s.working_set_mib,
        s.root_pws_mib,
        s.webview2_pws_mib,
        s.python_pws_mib,
        s.other_pws_mib,
        s.cpu_percent,
        g_ded,
        g_shr,
        g_age,
        csv_escape(&s.processes)
    )
}

fn build_summary(
    pid: u32,
    requested_ms: u64,
    total_duration_ms: f64,
    samples: &[ProcessTreeSample],
) -> ProfilerSummary {
    let all_intervals: Vec<f64> = samples
        .iter()
        .skip(1)
        .map(|s| s.actual_interval_ms)
        .collect();
    let overall_intervals = IntervalStats::from_intervals(requested_ms, &all_intervals);

    let mut by_phase: BTreeMap<String, Vec<&ProcessTreeSample>> = BTreeMap::new();
    for s in samples {
        by_phase.entry(s.phase.clone()).or_default().push(s);
    }

    let mut phases = BTreeMap::new();
    for (phase, list) in by_phase {
        let pws: Vec<f64> = list.iter().map(|s| s.private_working_set_mib).collect();
        let pb: Vec<f64> = list.iter().map(|s| s.private_bytes_mib).collect();
        let py: Vec<f64> = list.iter().map(|s| s.python_pws_mib).collect();
        let wv: Vec<f64> = list.iter().map(|s| s.webview2_pws_mib).collect();
        let cpu: Vec<f64> = list.iter().map(|s| s.cpu_percent).collect();
        let g_ded: Vec<f64> = list.iter().filter_map(|s| s.gpu_dedicated_mib).collect();
        let g_shr: Vec<f64> = list.iter().filter_map(|s| s.gpu_shared_mib).collect();
        let ints: Vec<f64> = list
            .iter()
            .filter(|s| s.actual_interval_ms > 0.0)
            .map(|s| s.actual_interval_ms)
            .collect();
        phases.insert(
            phase,
            PhaseSummary {
                samples: list.len(),
                pws_median_mib: median(&pws),
                pws_peak_mib: max_val(&pws),
                private_bytes_median_mib: median(&pb),
                private_bytes_peak_mib: max_val(&pb),
                python_pws_peak_mib: max_val(&py),
                webview2_pws_median_mib: median(&wv),
                cpu_mean_percent: mean(&cpu),
                cpu_peak_percent: max_val(&cpu),
                gpu_dedicated_median_mib: if g_ded.is_empty() {
                    None
                } else {
                    Some(median(&g_ded))
                },
                gpu_shared_median_mib: if g_shr.is_empty() {
                    None
                } else {
                    Some(median(&g_shr))
                },
                interval_stats: IntervalStats::from_intervals(requested_ms, &ints),
            },
        );
    }

    ProfilerSummary {
        pid,
        requested_interval_ms: requested_ms,
        total_samples: samples.len(),
        total_duration_ms: (total_duration_ms * 100.0).round() / 100.0,
        overall_intervals,
        phases,
    }
}

fn main() {
    let args: Vec<String> = env::args().collect();
    let mut pid: Option<u32> = None;
    let mut phase = "sample".to_owned();
    let mut interval_ms: u64 = 100;
    let mut max_duration_ms: u64 = 300_000;
    let mut max_samples: Option<usize> = None;
    let mut output_csv: Option<PathBuf> = None;
    let mut summary_json: Option<PathBuf> = None;
    let mut events_log: Option<PathBuf> = None;
    let mut stop_marker: Option<String> = None;
    let mut auto_handshake = false;

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--pid" => {
                i += 1;
                pid = args.get(i).and_then(|s| s.parse().ok());
            }
            "--phase" => {
                i += 1;
                if let Some(v) = args.get(i) {
                    phase = v.clone();
                }
            }
            "--interval-ms" => {
                i += 1;
                if let Some(v) = args.get(i).and_then(|s| s.parse::<u64>().ok()) {
                    interval_ms = v.clamp(20, 10_000);
                }
            }
            "--duration-ms" => {
                i += 1;
                if let Some(v) = args.get(i).and_then(|s| s.parse().ok()) {
                    max_duration_ms = v;
                }
            }
            "--samples" => {
                i += 1;
                max_samples = args.get(i).and_then(|s| s.parse().ok());
            }
            "--output" => {
                i += 1;
                output_csv = args.get(i).map(PathBuf::from);
            }
            "--summary" => {
                i += 1;
                summary_json = args.get(i).map(PathBuf::from);
            }
            "--events-log" => {
                i += 1;
                events_log = args.get(i).map(PathBuf::from);
            }
            "--stop-marker" => {
                i += 1;
                stop_marker = args.get(i).cloned();
            }
            "--auto-handshake" => {
                auto_handshake = true;
            }
            "--self-test" => {
                // Quick built-in self-test profiling our own process for 1.2s at 100ms
                pid = Some(std::process::id());
                interval_ms = 100;
                max_samples = Some(12);
                phase = "self-test".into();
            }
            _ => {}
        }
        i += 1;
    }

    let Some(target_pid) = pid else {
        eprintln!(
            "Usage: esur-profiler --pid <PID> [--interval-ms 100] [--duration-ms 60000] [--samples N] [--phase NAME] [--events-log FILE] [--stop-marker TEXT] [--auto-handshake] [--output CSV] [--summary JSON]"
        );
        std::process::exit(2);
    };

    let mut profiler = match ProcessTreeProfiler::attach(target_pid) {
        Ok(p) => p,
        Err(e) => {
            eprintln!("Profiler attach failed: {e}");
            std::process::exit(1);
        }
    };

    let mut csv_writer = output_csv.as_ref().map(|p| {
        if let Some(parent) = p.parent() {
            let _ = fs::create_dir_all(parent);
        }
        let file = File::create(p).expect("create profiler output csv");
        let mut w = BufWriter::new(file);
        write_csv_header(&mut w).expect("write csv header");
        w
    });

    let started = Instant::now();
    let step = Duration::from_millis(interval_ms);
    let mut next_tick = started;
    let mut samples: Vec<ProcessTreeSample> = Vec::new();
    let mut idle_samples_seen = 0usize;
    let mut after_samples_seen = 0usize;
    let mut sent_go_pred = false;
    let mut sent_go_exit = false;

    loop {
        if started.elapsed().as_millis() as u64 >= max_duration_ms {
            break;
        }
        if let Some(limit) = max_samples
            && samples.len() >= limit
        {
            break;
        }
        if !profiler.is_root_alive() {
            break;
        }

        let cur_phase = events_log
            .as_ref()
            .map(parse_latest_phase)
            .unwrap_or_else(|| phase.clone());

        if let Some(sample) = profiler.sample_now(&cur_phase, interval_ms) {
            if let Some(w) = csv_writer.as_mut() {
                let _ = write_csv_row(w, &sample);
            }
            samples.push(sample);
        } else {
            break;
        }

        if auto_handshake && let Some(log_path) = &events_log {
            if cur_phase == "IDLE_SAMPLE_START" {
                idle_samples_seen += 1;
                if !sent_go_pred && idle_samples_seen >= 30 {
                    let sig = PathBuf::from(format!("{}.go-pred", log_path.display()));
                    let _ = fs::write(sig, "1");
                    sent_go_pred = true;
                }
            }
            if cur_phase == "AFTER_SAMPLE_START" {
                after_samples_seen += 1;
                if !sent_go_exit && after_samples_seen >= 20 {
                    let sig = PathBuf::from(format!("{}.go-exit", log_path.display()));
                    let _ = fs::write(sig, "1");
                    sent_go_exit = true;
                }
            }
        }

        if let Some(marker) = &stop_marker
            && cur_phase == *marker
        {
            break;
        }

        next_tick += step;
        let now = Instant::now();
        if next_tick > now {
            thread::sleep(next_tick - now);
        } else {
            // Re-sync clock if we fell behind by more than 2 ticks
            if now.duration_since(next_tick) > step * 2 {
                next_tick = now;
            }
        }
    }

    if let Some(mut w) = csv_writer {
        let _ = w.flush();
    }

    let summary = build_summary(
        target_pid,
        interval_ms,
        started.elapsed().as_secs_f64() * 1000.0,
        &samples,
    );
    let json = serde_json::to_string_pretty(&summary).expect("serialize profiler summary");
    if let Some(sp) = summary_json {
        if let Some(parent) = sp.parent() {
            let _ = fs::create_dir_all(parent);
        }
        let _ = fs::write(sp, &json);
    }
    println!("{json}");
}
