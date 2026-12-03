use anyhow::{Context, Result, ensure};
use serde::Serialize;
use std::{
    collections::{BTreeSet, HashMap, HashSet},
    fs,
    path::{Path, PathBuf},
};

#[derive(Debug, Serialize)]
pub struct HardwareProfile {
    pub architecture: &'static str,
    pub model_name: Option<String>,
    pub logical_cpus: usize,
    pub physical_cores: Option<usize>,
    pub affinity_threads: usize,
    pub effective_threads: usize,
    pub cpu_quota: Option<f64>,
    pub instruction_sets: Vec<String>,
    pub memory_total_bytes: u64,
    pub memory_available_bytes: u64,
    pub host_memory_available_bytes: u64,
    pub swap_total_bytes: u64,
    pub swap_free_bytes: u64,
    pub cgroup_memory_limit_bytes: Option<u64>,
    pub cgroup_memory_available_bytes: Option<u64>,
    pub cgroup_swap_limit_bytes: Option<u64>,
    pub numa_nodes: Vec<NumaNode>,
    pub load_average: Option<[f64; 3]>,
}

#[derive(Debug, Serialize)]
pub struct NumaNode {
    pub id: u32,
    pub cpus: Vec<u32>,
    pub memory_total_bytes: Option<u64>,
}

pub fn profile() -> Result<HardwareProfile> {
    ensure!(
        cfg!(target_os = "linux"),
        "hardware profiling requires Linux"
    );

    let online = read_cpu_list(Path::new("/sys/devices/system/cpu/online"));
    let available_threads = std::thread::available_parallelism()?.get();
    let affinity = fs::read_to_string("/proc/self/status")
        .ok()
        .and_then(|status| {
            let list = status
                .lines()
                .find_map(|line| line.strip_prefix("Cpus_allowed_list:"))?;
            parse_cpu_list(list.trim())
        })
        .unwrap_or_else(|| online.clone());

    let cpu_info = fs::read_to_string("/proc/cpuinfo").unwrap_or_default();
    let (model_name, instruction_sets) = parse_cpu_info(&cpu_info, &affinity);
    let cgroup = cgroup_profile();
    let meminfo = fs::read_to_string("/proc/meminfo").context("read /proc/meminfo")?;
    let memory_total_bytes = read_kib(&meminfo, "MemTotal:").context("missing MemTotal")?;
    let host_memory_available_bytes =
        read_kib(&meminfo, "MemAvailable:").context("missing MemAvailable")?;
    let logical_cpus = online.len().max(affinity.len()).max(available_threads);
    let affinity_threads = affinity.len().max(available_threads);
    let quota_threads = cgroup
        .cpu_quota
        .map_or(affinity_threads, |quota| (quota as usize).max(1));

    Ok(HardwareProfile {
        architecture: std::env::consts::ARCH,
        model_name,
        logical_cpus,
        physical_cores: physical_cores(&online),
        affinity_threads,
        effective_threads: affinity_threads.min(quota_threads).min(available_threads),
        cpu_quota: cgroup.cpu_quota,
        instruction_sets,
        memory_total_bytes,
        memory_available_bytes: cgroup
            .memory_available
            .unwrap_or(host_memory_available_bytes)
            .min(host_memory_available_bytes),
        host_memory_available_bytes,
        swap_total_bytes: read_kib(&meminfo, "SwapTotal:").unwrap_or_default(),
        swap_free_bytes: read_kib(&meminfo, "SwapFree:").unwrap_or_default(),
        cgroup_memory_limit_bytes: cgroup.memory_limit,
        cgroup_memory_available_bytes: cgroup.memory_available,
        cgroup_swap_limit_bytes: cgroup.swap_limit,
        numa_nodes: numa_nodes(),
        load_average: load_average(),
    })
}

impl HardwareProfile {
    pub fn admit(&self, threads: usize, memory_limit_bytes: Option<u64>) -> Result<()> {
        ensure!(
            (1..=self.effective_threads).contains(&threads),
            "requested {threads} threads; this runtime has capacity for 1 through {}",
            self.effective_threads
        );
        if let Some(bytes) = memory_limit_bytes {
            ensure!(
                (1..=self.memory_available_bytes).contains(&bytes),
                "requested memory limit of {bytes} bytes; {} bytes are currently available",
                self.memory_available_bytes
            );
        }
        Ok(())
    }
}

fn parse_cpu_list(list: &str) -> Option<Vec<u32>> {
    const MAX_CPU_ID: u32 = 1_048_575;
    let mut cpus = BTreeSet::new();
    for item in list.split(',') {
        let (first, last): (u32, u32) = match item.split_once('-') {
            Some((first, last)) => (first.parse().ok()?, last.parse().ok()?),
            None => {
                let number = item.parse().ok()?;
                (number, number)
            }
        };
        if first > last || last > MAX_CPU_ID {
            return None;
        }
        cpus.extend(first..=last);
    }
    Some(cpus.into_iter().collect())
}

fn read_cpu_list(path: &Path) -> Vec<u32> {
    fs::read_to_string(path)
        .ok()
        .and_then(|text| parse_cpu_list(text.trim()))
        .unwrap_or_default()
}

fn physical_cores(cpus: &[u32]) -> Option<usize> {
    if cpus.is_empty() {
        return None;
    }
    let mut cores = HashSet::new();
    for cpu in cpus {
        let topology = PathBuf::from(format!("/sys/devices/system/cpu/cpu{cpu}/topology"));
        // Thread siblings share a core. Linux supplies the full list on x86 and
        // arm64, including systems where core IDs repeat between dies.
        let siblings = read_cpu_list(&topology.join("thread_siblings_list"));
        cores.insert(*siblings.first()?);
    }
    Some(cores.len())
}

fn parse_cpu_info(info: &str, affinity: &[u32]) -> (Option<String>, Vec<String>) {
    let mut model_name = None;
    let mut flags: Option<BTreeSet<&str>> = None;
    for processor in info.split("\n\n") {
        let fields: HashMap<_, _> = processor
            .lines()
            .filter_map(|line| line.split_once(':'))
            .map(|(key, value)| (key.trim(), value.trim()))
            .collect();
        if let Some(cpu) = fields.get("processor").and_then(|id| id.parse().ok())
            && !affinity.is_empty()
            && affinity.binary_search(&cpu).is_err()
        {
            continue;
        }
        if model_name.is_none() {
            model_name = fields
                .get("model name")
                .or_else(|| fields.get("Hardware"))
                .map(|name| (*name).to_owned());
        }
        let feature_field = fields.get("flags").or_else(|| fields.get("Features"));
        if feature_field.is_none() && !fields.contains_key("processor") {
            continue;
        }
        let available: BTreeSet<_> = feature_field
            .into_iter()
            .flat_map(|value| value.split_whitespace())
            .collect();
        match &mut flags {
            Some(common) => common.retain(|feature| available.contains(feature)),
            None => flags = Some(available),
        }
    }
    (
        model_name,
        flags
            .unwrap_or_default()
            .into_iter()
            .map(str::to_owned)
            .collect(),
    )
}

fn read_kib(meminfo: &str, key: &str) -> Option<u64> {
    let value = meminfo.lines().find_map(|line| line.strip_prefix(key))?;
    let mut parts = value.split_whitespace();
    let kib = parts.next()?.parse::<u64>().ok()?;
    (parts.next()? == "kB").then_some(kib.checked_mul(1024)?)
}

fn numa_nodes() -> Vec<NumaNode> {
    let mut nodes: Vec<_> = fs::read_dir("/sys/devices/system/node")
        .into_iter()
        .flatten()
        .filter_map(|entry| {
            let entry = entry.ok()?;
            let id = entry
                .file_name()
                .to_str()?
                .strip_prefix("node")?
                .parse()
                .ok()?;
            let prefix = format!("Node {id} MemTotal:");
            let node = entry.path();
            Some(NumaNode {
                id,
                cpus: read_cpu_list(&node.join("cpulist")),
                memory_total_bytes: fs::read_to_string(node.join("meminfo"))
                    .ok()
                    .and_then(|info| read_kib(&info, &prefix)),
            })
        })
        .collect();
    nodes.sort_by_key(|node| node.id);
    nodes
}

fn load_average() -> Option<[f64; 3]> {
    let contents = fs::read_to_string("/proc/loadavg").ok()?;
    let mut loads = contents.split_whitespace();
    Some([
        loads.next()?.parse().ok()?,
        loads.next()?.parse().ok()?,
        loads.next()?.parse().ok()?,
    ])
}

#[derive(Default)]
struct CgroupProfile {
    memory_limit: Option<u64>,
    memory_available: Option<u64>,
    swap_limit: Option<u64>,
    cpu_quota: Option<f64>,
}

fn cgroup_profile() -> CgroupProfile {
    let membership = fs::read_to_string("/proc/self/cgroup").unwrap_or_default();
    let mountinfo = fs::read_to_string("/proc/self/mountinfo").unwrap_or_default();
    collect_cgroups(&membership, &mountinfo)
}

fn collect_cgroups(membership: &str, mountinfo: &str) -> CgroupProfile {
    let members: HashMap<_, _> = membership
        .lines()
        .filter_map(|line| {
            let mut fields = line.splitn(3, ':');
            fields.next()?;
            let controllers = fields.next()?;
            let location = fields.next()?;
            Some(controllers.split(',').map(move |name| (name, location)))
        })
        .flatten()
        .collect();
    let mut result = CgroupProfile::default();
    for mount in mountinfo.lines() {
        let Some((before, after)) = mount.split_once(" - ") else {
            continue;
        };
        let mut left = before.split_whitespace().skip(3);
        let mut right = after.split_whitespace();
        let (Some(root), Some(point), Some(filesystem), Some(options)) =
            (left.next(), left.next(), right.next(), right.nth(1))
        else {
            continue;
        };
        let root = PathBuf::from(decode_mount_path(root));
        let point = PathBuf::from(decode_mount_path(point));
        match filesystem {
            "cgroup2" => {
                if let Some(path) = members.get("") {
                    walk_cgroup(&root, &point, path, |directory| {
                        result.observe_memory(directory, "memory.max", "memory.current", true);
                        if let Some(swap) = read_number(directory, "memory.swap.max") {
                            update_min(&mut result.swap_limit, swap);
                        }
                        if let Ok(raw) = fs::read_to_string(directory.join("cpu.max"))
                            && let Some(quota) = parse_cpu_max(&raw)
                        {
                            update_min(&mut result.cpu_quota, quota);
                        }
                    });
                }
            }
            "cgroup" => {
                for controller in options.split(',') {
                    let Some(path) = members.get(controller) else {
                        continue;
                    };
                    walk_cgroup(&root, &point, path, |directory| match controller {
                        "memory" => result.observe_memory(
                            directory,
                            "memory.limit_in_bytes",
                            "memory.usage_in_bytes",
                            false,
                        ),
                        "cpu" => {
                            if let (Some(quota), Some(period)) = (
                                read_number(directory, "cpu.cfs_quota_us"),
                                read_number(directory, "cpu.cfs_period_us"),
                            ) && quota > 0
                                && period > 0
                            {
                                update_min(&mut result.cpu_quota, quota as f64 / period as f64);
                            }
                        }
                        _ => {}
                    });
                }
            }
            _ => {}
        }
    }
    result
}

impl CgroupProfile {
    fn observe_memory(&mut self, directory: &Path, limit: &str, usage: &str, unified: bool) {
        // On 64-bit Linux, v1 represents unlimited memory with page-aligned LONG_MAX.
        if let Some(limit) =
            read_number(directory, limit).filter(|limit| unified || *limit < 1 << 60)
        {
            update_min(&mut self.memory_limit, limit);
            let available =
                read_number(directory, usage).map_or(limit, |usage| limit.saturating_sub(usage));
            update_min(&mut self.memory_available, available);
        }
    }
}

fn walk_cgroup(root: &Path, mount: &Path, location: &str, mut visit: impl FnMut(&Path)) {
    let location = Path::new(location);
    let relative = location
        .strip_prefix(root)
        .or_else(|_| location.strip_prefix("/"));
    let Ok(relative) = relative else { return };
    if relative
        .components()
        .any(|component| !matches!(component, std::path::Component::Normal(_)))
    {
        return;
    }
    let directory = mount.join(relative);
    for ancestor in directory
        .ancestors()
        .take_while(|path| path.starts_with(mount))
    {
        visit(ancestor);
    }
}

fn decode_mount_path(encoded: &str) -> String {
    encoded
        .replace("\\040", " ")
        .replace("\\011", "\t")
        .replace("\\012", "\n")
        .replace("\\134", "\\")
}

fn read_number(directory: &Path, name: &str) -> Option<u64> {
    fs::read_to_string(directory.join(name))
        .ok()?
        .trim()
        .parse()
        .ok()
}

fn parse_cpu_max(raw: &str) -> Option<f64> {
    let mut parts = raw.split_whitespace();
    let quota = parts.next()?.parse::<u64>().ok()?;
    let period = parts.next()?.parse::<u64>().ok()?;
    (quota > 0 && period > 0).then_some(quota as f64 / period as f64)
}

fn update_min<T: Copy + PartialOrd>(limit: &mut Option<T>, value: T) {
    if limit.is_none_or(|old| value < old) {
        *limit = Some(value);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cpu_lists_and_features_are_affinity_aware() {
        assert_eq!(parse_cpu_list("5,0-2,1"), Some(vec![0, 1, 2, 5]));
        assert_eq!(parse_cpu_list("10-0"), None);
        assert_eq!(parse_cpu_list("0-999999999"), None);
        assert_eq!(parse_cpu_list("0,5,"), None);
        let info = "processor : 0\nmodel name : Demo\nflags : avx avx2\n\nprocessor : 1\nflags : avx sse2\n";
        assert_eq!(
            parse_cpu_info(info, &[0, 1]),
            (Some("Demo".into()), vec!["avx".into()])
        );
        assert_eq!(parse_cpu_info(info, &[0]).1, vec!["avx", "avx2"]);
        let arm = "processor : 0\nFeatures : fp asimd sve\n";
        assert_eq!(parse_cpu_info(arm, &[0]).1, vec!["asimd", "fp", "sve"]);
    }

    #[test]
    fn cgroup_hierarchies_preserve_the_tightest_limit_and_headroom() -> Result<()> {
        let temp = tempfile::tempdir()?;
        let mount = temp.path().join("cgroup test");
        let child = mount.join("team/job");
        fs::create_dir_all(&child)?;
        fs::write(mount.join("cpu.max"), "350000 100000")?;
        fs::write(mount.join("memory.max"), "1000")?;
        fs::write(mount.join("memory.current"), "900")?;
        fs::write(child.join("cpu.max"), "150000 100000")?;
        fs::write(child.join("memory.max"), "700")?;
        fs::write(child.join("memory.current"), "500")?;
        fs::write(child.join("memory.swap.max"), "0")?;
        let line = format!(
            "12 11 0:1 /delegation {} rw - cgroup2 none rw",
            mount.display().to_string().replace(' ', "\\040")
        );
        let profile = collect_cgroups("0::/delegation/team/job", &line);
        assert_eq!(profile.cpu_quota, Some(1.5));
        assert_eq!(profile.memory_limit, Some(700));
        assert_eq!(profile.memory_available, Some(100));
        assert_eq!(profile.swap_limit, Some(0));
        Ok(())
    }

    #[test]
    fn legacy_cgroup_unlimited_memory_and_cpu_quota() -> Result<()> {
        let temp = tempfile::tempdir()?;
        let child = temp.path().join("slice");
        fs::create_dir_all(&child)?;
        fs::write(
            temp.path().join("memory.limit_in_bytes"),
            "9223372036854771712",
        )?;
        fs::write(child.join("memory.limit_in_bytes"), "2048")?;
        fs::write(child.join("memory.usage_in_bytes"), "1024")?;
        fs::write(child.join("cpu.cfs_quota_us"), "50000")?;
        fs::write(child.join("cpu.cfs_period_us"), "100000")?;
        let line = format!(
            "12 11 0:1 / {} rw - cgroup none rw,cpu,memory",
            temp.path().display()
        );
        let profile = collect_cgroups("1:cpu,memory:/slice", &line);
        assert_eq!(profile.cpu_quota, Some(0.5));
        assert_eq!(profile.memory_limit, Some(2048));
        assert_eq!(profile.memory_available, Some(1024));
        Ok(())
    }

    #[test]
    fn live_linux_profile_and_admission() -> Result<()> {
        let profile = profile()?;
        assert!(profile.logical_cpus >= profile.effective_threads);
        assert!(profile.memory_total_bytes > 0);
        assert!(profile.memory_available_bytes <= profile.memory_total_bytes);
        assert!(profile.swap_free_bytes <= profile.swap_total_bytes);
        profile.admit(1, None)?;
        assert!(profile.admit(0, None).is_err());
        assert!(profile.admit(profile.effective_threads + 1, None).is_err());
        assert!(profile.admit(1, Some(0)).is_err());
        assert!(profile.admit(1, Some(u64::MAX)).is_err());
        Ok(())
    }
}
