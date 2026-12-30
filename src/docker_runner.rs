use anyhow::{Context, Result};
use std::collections::HashMap;
use std::io::{self, Read};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::{Arc, Mutex, OnceLock, mpsc};
use std::thread::JoinHandle;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

#[derive(Debug, Clone)]
pub struct DockerMount {
    pub source: PathBuf,
    pub target: String,
    pub readonly: bool,
    pub map_host_repo_path: bool,
}

impl DockerMount {
    pub fn readonly(source: impl Into<PathBuf>, target: impl Into<String>) -> Self {
        Self {
            source: source.into(),
            target: target.into(),
            readonly: true,
            map_host_repo_path: true,
        }
    }

    pub fn readwrite(source: impl Into<PathBuf>, target: impl Into<String>) -> Self {
        Self {
            source: source.into(),
            target: target.into(),
            readonly: false,
            map_host_repo_path: true,
        }
    }

    /// Direct mount (no host repo path mapping) with read-only access.
    /// Used ONLY by the SWE-bench evaluation harness for the Docker socket;
    /// containers that execute LLM-generated commands must never use this.
    pub fn direct_readonly(source: impl Into<PathBuf>, target: impl Into<String>) -> Self {
        Self {
            source: source.into(),
            target: target.into(),
            readonly: true,
            map_host_repo_path: false,
        }
    }
}

#[derive(Debug, Clone)]
pub struct DockerBuildConfig {
    pub image: String,
    pub dockerfile: PathBuf,
    pub context: PathBuf,
    pub timeout_secs: u64,
    pub host_repo_path: Option<PathBuf>,
}

impl DockerBuildConfig {
    pub fn new(
        image: impl Into<String>,
        dockerfile: impl Into<PathBuf>,
        context: impl Into<PathBuf>,
        timeout_secs: u64,
    ) -> Self {
        Self {
            image: image.into(),
            dockerfile: dockerfile.into(),
            context: context.into(),
            timeout_secs,
            host_repo_path: None,
        }
    }
}

#[derive(Debug, Clone)]
pub struct DockerRunConfig {
    pub image: String,
    pub command: Vec<String>,
    pub mounts: Vec<DockerMount>,
    pub workdir: Option<String>,
    pub env: Vec<(String, String)>,
    pub timeout_secs: u64,
    pub host_repo_path: Option<PathBuf>,
    pub network_none: bool,
    pub read_only_root: bool,
    pub tmpfs: Vec<String>,
    pub cap_drop_all: bool,
    pub no_new_privileges: bool,
    pub pids_limit: Option<u64>,
    pub memory: Option<String>,
    pub cpus: Option<f64>,
    pub gpus: Option<String>,
    pub storage_mb: Option<u64>,
    pub name_prefix: String,
}

impl DockerRunConfig {
    pub fn new(image: impl Into<String>, command: Vec<String>, timeout_secs: u64) -> Self {
        Self {
            image: image.into(),
            command,
            mounts: Vec::new(),
            workdir: None,
            env: Vec::new(),
            timeout_secs,
            host_repo_path: None,
            network_none: true,
            read_only_root: true,
            tmpfs: vec!["/tmp:rw,noexec,nosuid,size=64m".to_string()],
            cap_drop_all: true,
            no_new_privileges: true,
            pids_limit: Some(128),
            memory: Some("512m".to_string()),
            cpus: None,
            gpus: None,
            storage_mb: None,
            name_prefix: "llm-benchmark-runner".to_string(),
        }
    }

    /// Whether this spec mounts the host Docker socket (source or target
    /// matching `/var/run/docker.sock`). Such a mount grants full control of
    /// the host Docker daemon, i.e. container escape == host root.
    ///
    /// SECURITY (H2): only the SWE-bench evaluation harness may ever receive
    /// this mount. Container specs built for LLM-command-execution paths
    /// (`terminal_bench` agents, SWE-bench bash-agent sandbox) must assert this
    /// returns `false`.
    pub fn has_docker_socket_mount(&self) -> bool {
        const DOCKER_SOCK: &str = "/var/run/docker.sock";
        self.mounts
            .iter()
            .any(|m| m.target == DOCKER_SOCK || m.source.to_string_lossy().as_ref() == DOCKER_SOCK)
    }
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct DockerRunResult {
    pub timed_out: bool,
    pub exit_code: Option<i32>,
    pub stdout: String,
    pub stderr: String,
}

impl DockerRunResult {
    pub fn success(&self) -> bool {
        !self.timed_out && self.exit_code == Some(0)
    }

    /// A concise description suitable for logs and command results returned to
    /// an agent. A signal-terminated process has no portable exit code.
    pub fn status_text(&self) -> String {
        if self.timed_out {
            "timed out".to_string()
        } else if let Some(code) = self.exit_code {
            format!("exit code {code}")
        } else {
            "process ended without an exit code".to_string()
        }
    }

    /// Include both output streams when reporting a failed Docker operation.
    pub fn error_message(&self) -> String {
        let mut message = self.status_text();
        if !self.stdout.is_empty() {
            message.push_str("\nstdout:\n");
            message.push_str(&self.stdout);
        }
        if !self.stderr.is_empty() {
            message.push_str("\nstderr:\n");
            message.push_str(&self.stderr);
        }
        message
    }
}

/// Process factory used internally so tests can supply a fake Docker
/// executable without changing the process-wide `PATH`.
#[derive(Clone, Debug)]
struct DockerCommandRunner {
    executable: PathBuf,
}

impl DockerCommandRunner {
    fn new(executable: impl Into<PathBuf>) -> Self {
        Self {
            executable: executable.into(),
        }
    }

    fn from_env() -> Self {
        let executable = std::env::var_os("LLM_BENCHMARK_DOCKER")
            .or_else(|| std::env::var_os("DOCKER_BIN"))
            .map_or_else(|| PathBuf::from("docker"), PathBuf::from);
        Self::new(executable)
    }

    fn command(&self) -> Command {
        let command = Command::new(&self.executable);
        #[cfg(all(test, unix))]
        let command = {
            use std::os::unix::process::CommandExt;
            let mut command = command;
            // Avoid posix_spawn's script-write race in parallel fake-Docker
            // tests. Production commands keep the standard spawn path.
            if self.executable.to_string_lossy().contains("fake-docker") {
                unsafe {
                    command.pre_exec(|| Ok(()));
                }
            }
            command
        };
        command
    }

    fn remove_container(&self, container: &str) {
        // Cleanup is best-effort. The original command's status and output are
        // more useful to callers than a secondary cleanup failure.
        let _ = self.command().arg("rm").arg("-f").arg(container).output();
    }
}

impl Default for DockerCommandRunner {
    fn default() -> Self {
        Self::from_env()
    }
}

pub struct DockerRunner;

/// Compatibility default for callers using the original two-argument `exec`.
/// Benchmark call sites pass their configured timeout explicitly through
/// [`DockerRunner::exec_with_timeout`]. The wrapper and constant are retained
/// so existing status-bearing callers keep their API; the allowance avoids a
/// false dead-code warning for this compatibility surface.
#[allow(dead_code)]
pub const DEFAULT_EXEC_TIMEOUT_SECS: u64 = 300;

impl DockerRunner {
    pub fn image_exists(image: &str) -> Result<bool> {
        let output = DockerCommandRunner::default()
            .command()
            .arg("image")
            .arg("inspect")
            .arg(image)
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status()
            .with_context(
                || "failed to inspect docker image; is Docker installed and available on PATH?",
            )?;
        Ok(output.success())
    }

    pub fn build_image(config: &DockerBuildConfig) -> Result<DockerRunResult> {
        let dockerfile = docker_mount_source(&config.dockerfile, config.host_repo_path.as_deref())?;
        let context = docker_mount_source(&config.context, config.host_repo_path.as_deref())?;
        let mut command = DockerCommandRunner::default().command();
        command
            .arg("build")
            .arg("-f")
            .arg(dockerfile)
            .arg("-t")
            .arg(&config.image)
            .arg(context)
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        run_command_with_timeout(command, config.timeout_secs)
    }

    pub fn run(config: &DockerRunConfig) -> Result<DockerRunResult> {
        Self::run_with_runner(&DockerCommandRunner::default(), config)
    }

    fn run_with_runner(
        runner: &DockerCommandRunner,
        config: &DockerRunConfig,
    ) -> Result<DockerRunResult> {
        let container_name = docker_container_name(&config.name_prefix);
        let mut command = runner.command();
        command
            .arg("run")
            .arg("--rm")
            .arg("--name")
            .arg(&container_name);

        Self::build_run_command(&mut command, config)?;
        command.arg(&config.image);
        for arg in &config.command {
            command.arg(arg);
        }
        command.stdout(Stdio::piped()).stderr(Stdio::piped());

        let cleanup_runner = runner.clone();
        run_command_with_timeout_and_cleanup(command, config.timeout_secs, move || {
            cleanup_runner.remove_container(&container_name);
        })
    }

    /// Start a detached container and return its ID/name.
    /// The configured command is used verbatim. The startup CLI and the
    /// container's lifetime are both bounded by `config.timeout_secs`.
    pub fn run_detached(config: &DockerRunConfig) -> Result<String> {
        Self::run_detached_with_runner(&DockerCommandRunner::default(), config)
    }

    fn run_detached_with_runner(
        runner: &DockerCommandRunner,
        config: &DockerRunConfig,
    ) -> Result<String> {
        let container_name = docker_container_name(&config.name_prefix);
        let mut command = runner.command();
        command
            .arg("run")
            .arg("-d") // detached
            .arg("--name")
            .arg(&container_name);

        Self::build_run_command(&mut command, config)?;
        command.arg(&config.image);
        // An empty command deliberately uses the image entrypoint. Callers
        // that need a long-running agent container set this explicitly.
        command.args(&config.command);
        command.stdout(Stdio::piped()).stderr(Stdio::piped());

        let cleanup_runner = runner.clone();
        let cleanup_name = container_name.clone();
        let output =
            run_command_with_timeout_and_cleanup(command, config.timeout_secs, move || {
                cleanup_runner.remove_container(&cleanup_name);
            })
            .with_context(|| "failed to start docker container")?;
        if !output.success() {
            return Err(anyhow::anyhow!(
                "docker run -d failed for {}: {}",
                container_name,
                output.error_message()
            ));
        }

        start_detached_watchdog(
            (*runner).clone(),
            container_name.clone(),
            Duration::from_secs(config.timeout_secs),
        );
        Ok(container_name)
    }

    /// Execute a trusted command in a running container and return its complete
    /// status, stdout, and stderr.
    ///
    /// # Security
    /// The `command` is passed to `sh -c`. Commands containing the string
    /// "docker" are rejected to prevent Docker-in-Docker / container-escape
    /// attempts. The caller must also enforce length limits (max 4 KB).
    ///
    /// **The denylist is defense-in-depth ONLY — it is NOT a security
    /// boundary.** It blocks obvious token matches but is trivially bypassed
    /// (e.g. base64-decoded payloads, absolute paths, `python -c`). The
    /// load-bearing protections are the sandbox defaults in
    /// [`DockerRunConfig`] (network-none, cap-drop=ALL, no-new-privileges,
    /// read-only root) and — critically — the host Docker socket NOT being
    /// mounted in containers that execute LLM-generated commands (only the
    /// SWE-bench evaluation harness may receive it; see
    /// [`DockerRunConfig::has_docker_socket_mount`]).
    /// Compatibility entry point returning the full status-bearing result.
    /// Prefer [`DockerRunner::exec_with_timeout`] when a deadline is known.
    #[allow(dead_code)] // Retained for callers of the original two-argument API.
    pub fn exec(container: &str, command: &str) -> Result<DockerRunResult> {
        Self::exec_with_timeout(container, command, DEFAULT_EXEC_TIMEOUT_SECS)
    }

    /// Execute a command with an explicit deadline. Non-zero exits are
    /// returned as a result (rather than `Err`) so callers can inspect stdout,
    /// stderr, and the exit code; `success()` is false for every failure.
    pub fn exec_with_timeout(
        container: &str,
        command: &str,
        timeout_secs: u64,
    ) -> Result<DockerRunResult> {
        Self::exec_with_runner(
            &DockerCommandRunner::default(),
            container,
            command,
            timeout_secs,
        )
    }

    fn exec_with_runner(
        runner: &DockerCommandRunner,
        container: &str,
        command: &str,
        timeout_secs: u64,
    ) -> Result<DockerRunResult> {
        Self::exec_with_runner_duration(
            runner,
            container,
            command,
            Duration::from_secs(timeout_secs),
        )
    }

    fn exec_with_runner_duration(
        runner: &DockerCommandRunner,
        container: &str,
        command: &str,
        timeout: Duration,
    ) -> Result<DockerRunResult> {
        const MAX_CMD_LEN: usize = 4 * 1024;
        if command.len() > MAX_CMD_LEN {
            return Err(anyhow::anyhow!(
                "Command exceeds maximum length ({}/{} bytes)",
                command.len(),
                MAX_CMD_LEN
            ));
        }

        // SECURITY: Denylist check (defense-in-depth only, NOT a security
        // boundary — see the doc comment above) — block Docker-in-Docker /
        // escape attempts.
        if Self::command_rejected(command) {
            return Err(anyhow::anyhow!(
                "Command rejected: 'docker' is not allowed in sandboxed commands"
            ));
        }

        let mut docker = runner.command();
        docker
            .arg("exec")
            .arg(container)
            .arg("sh")
            .arg("-c")
            .arg(command)
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        run_command_with_timeout_duration_and_cleanup(docker, timeout, || {})
            .with_context(|| format!("failed to exec in container {container}"))
    }

    /// Pure shell denylist predicate used by [`DockerRunner::exec`].
    ///
    /// Defense-in-depth only, NOT a security boundary (see the `exec` doc
    /// comment). Normalizes shell metacharacters to spaces so that tokens
    /// like "echo;docker" or "$(echo docker)" are properly split, then uses
    /// word-boundary matching so "undocker" etc. are not blocked.
    pub(crate) fn command_rejected(command: &str) -> bool {
        let normalized = command.replace(
            &[';', '|', '$', '(', ')', '&', '`', '\n', '\t', '`'][..],
            " ",
        );
        normalized
            .split(|c: char| c.is_whitespace() || c == '\'' || c == '"' || c == '`')
            .any(|token| token.trim().to_lowercase() == "docker")
    }

    /// Stop and remove a container.
    pub fn stop(container: &str) -> Result<()> {
        Self::stop_with_runner(&DockerCommandRunner::default(), container)
    }

    fn stop_with_runner(runner: &DockerCommandRunner, container: &str) -> Result<()> {
        cancel_detached_watchdog(container);
        let _ = runner
            .command()
            .arg("stop")
            .arg("-t")
            .arg("5")
            .arg(container)
            .output();
        runner.remove_container(container);
        Ok(())
    }

    /// Copy files from host to a running container.
    pub fn cp_to(container: &str, src: &Path, dest: &str) -> Result<()> {
        let src = src.canonicalize()?;
        let src_str = src.to_string_lossy().to_string();
        let output = DockerCommandRunner::default()
            .command()
            .arg("cp")
            .arg(&src_str)
            .arg(format!("{container}:{dest}"))
            .output()
            .with_context(|| format!("failed to cp to container {container}"))?;
        if !output.status.success() {
            return Err(anyhow::anyhow!(
                "docker cp to container {} failed with exit code {:?}: {}",
                container,
                output.status.code(),
                String::from_utf8_lossy(&output.stderr)
            ));
        }
        Ok(())
    }

    /// Apply all shared `docker run` flags from config to a command.
    /// Used by both `run()` and `run_detached()` — caller must already have
    /// initialised the command with `"docker run ..."` and must append the
    /// image + command arguments after calling this.
    fn build_run_command(cmd: &mut Command, config: &DockerRunConfig) -> Result<()> {
        if config.network_none {
            cmd.arg("--network").arg("none");
        }
        if config.read_only_root {
            cmd.arg("--read-only");
        }
        for tmpfs in &config.tmpfs {
            cmd.arg("--tmpfs").arg(tmpfs);
        }
        if config.cap_drop_all {
            cmd.arg("--cap-drop=ALL");
        }
        if config.no_new_privileges {
            cmd.arg("--security-opt=no-new-privileges");
        }
        if let Some(limit) = config.pids_limit {
            cmd.arg("--pids-limit").arg(limit.to_string());
        }
        if let Some(memory) = &config.memory {
            cmd.arg("--memory").arg(memory);
        }
        if let Some(cpus) = config.cpus {
            cmd.arg("--cpus").arg(cpus.to_string());
        }
        if let Some(gpus) = &config.gpus {
            cmd.arg("--gpus").arg(gpus);
        }
        if let Some(storage_mb) = config.storage_mb {
            cmd.arg("--storage-opt").arg(format!("size={storage_mb}m"));
        }
        for mount in &config.mounts {
            let source: PathBuf = if mount.map_host_repo_path {
                docker_mount_source(&mount.source, config.host_repo_path.as_deref())?
            } else {
                mount.source.clone()
            };
            let mode = if mount.readonly { "ro" } else { "rw" };
            cmd.arg("-v")
                .arg(format!("{}:{}:{}", source.display(), mount.target, mode));
        }
        if let Some(workdir) = &config.workdir {
            cmd.arg("-w").arg(workdir);
        }
        for (key, value) in &config.env {
            cmd.arg("-e").arg(format!("{key}={value}"));
        }
        Ok(())
    }
}

fn run_command_with_timeout(command: Command, timeout_secs: u64) -> Result<DockerRunResult> {
    run_command_with_timeout_and_cleanup(command, timeout_secs, || {})
}

fn run_command_with_timeout_and_cleanup(
    command: Command,
    timeout_secs: u64,
    cleanup: impl FnOnce(),
) -> Result<DockerRunResult> {
    run_command_with_timeout_duration_and_cleanup(
        command,
        Duration::from_secs(timeout_secs),
        cleanup,
    )
}

fn run_command_with_timeout_duration_and_cleanup(
    mut command: Command,
    timeout: Duration,
    cleanup: impl FnOnce(),
) -> Result<DockerRunResult> {
    // A separate process group lets timeout cleanup kill a fake Docker script
    // and any child processes it started, rather than leaving pipe readers
    // blocked until a long-running child exits.
    #[cfg(unix)]
    {
        use std::os::unix::process::CommandExt;
        command.process_group(0);
    }
    command
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());

    let mut child = command
        .spawn()
        .with_context(|| "failed to start docker; is Docker installed and available on PATH?")?;
    let mut stdout_reader = child.stdout.take().map(OutputReader::spawn);
    let mut stderr_reader = child.stderr.take().map(OutputReader::spawn);
    let deadline = Instant::now().checked_add(timeout);
    let mut cleanup = Some(cleanup);
    let mut child_status = None;

    let (status, timed_out) = loop {
        if child_status.is_none() {
            match child.try_wait() {
                Ok(Some(status)) => child_status = Some(status),
                Ok(None) => {}
                Err(error) => {
                    terminate_child(&mut child);
                    let _ = child.wait();
                    if let Some(cleanup) = cleanup.take() {
                        cleanup();
                    }
                    return Err(error).with_context(|| "failed to wait for docker command");
                }
            }
        }

        // A direct child can exit while background children still hold either
        // output pipe open. Wait for both readers as well as the child so their
        // output is captured before returning successfully.
        let readers_finished = output_readers_finished(&stdout_reader, &stderr_reader);
        if child_status.is_some() && readers_finished {
            break (child_status.take().unwrap(), false);
        }

        let now = Instant::now();
        if deadline.is_some_and(|deadline| now >= deadline) {
            // The process group can outlive its direct leader. Kill the group
            // even after try_wait has reaped that leader so background pipe
            // holders are terminated too.
            terminate_child(&mut child);
            let status = match child_status.take() {
                Some(status) => status,
                None => match child.wait() {
                    Ok(status) => status,
                    Err(error) => {
                        if let Some(cleanup) = cleanup.take() {
                            cleanup();
                        }
                        return Err(error)
                            .with_context(|| "failed to reap timed-out docker command");
                    }
                },
            };
            break (status, true);
        }

        let sleep_for = deadline.map_or(Duration::from_millis(10), |deadline| {
            deadline
                .saturating_duration_since(now)
                .min(Duration::from_millis(10))
        });
        if sleep_for.is_zero() {
            std::thread::yield_now();
        } else {
            std::thread::sleep(sleep_for);
        }
    };

    // `--rm` normally handles successful runs. Explicit removal is also needed
    // for failed and timed-out runs, and is harmless if the daemon already did
    // the removal.
    if (timed_out || !status.success())
        && let Some(cleanup) = cleanup.take()
    {
        cleanup();
    }

    if timed_out {
        // A descendant can escape the process group with `setsid` and keep a
        // pipe open after the direct child has been killed. Give both readers
        // one shared, short grace period rather than joining a blocked reader
        // indefinitely. Finished readers are joined as they become available.
        drain_output_readers(
            &mut stdout_reader,
            &mut stderr_reader,
            Instant::now() + OUTPUT_READER_GRACE,
        )?;
    } else {
        // Normal completion required both readers to reach EOF above. Joining
        // now is therefore bounded and preserves reader panics/read errors.
        if let Some(reader) = stdout_reader.as_mut() {
            reader.join()?;
        }
        if let Some(reader) = stderr_reader.as_mut() {
            reader.join()?;
        }
    }

    let stdout = output_snapshot(stdout_reader.as_ref());
    let stderr = output_snapshot(stderr_reader.as_ref());
    Ok(DockerRunResult {
        timed_out,
        exit_code: if timed_out { None } else { status.code() },
        stdout: String::from_utf8_lossy(&stdout).to_string(),
        stderr: String::from_utf8_lossy(&stderr).to_string(),
    })
}

const OUTPUT_READER_GRACE: Duration = Duration::from_millis(100);
const OUTPUT_READER_POLL_INTERVAL: Duration = Duration::from_millis(10);

struct OutputReader {
    buffer: Arc<Mutex<Vec<u8>>>,
    handle: Option<JoinHandle<io::Result<()>>>,
}

impl OutputReader {
    fn spawn<R>(mut reader: R) -> Self
    where
        R: Read + Send + 'static,
    {
        let buffer = Arc::new(Mutex::new(Vec::new()));
        let reader_buffer = Arc::clone(&buffer);
        let handle = std::thread::spawn(move || -> io::Result<()> {
            let mut chunk = [0_u8; 8192];
            loop {
                match reader.read(&mut chunk) {
                    Ok(0) => return Ok(()),
                    Ok(count) => {
                        reader_buffer
                            .lock()
                            .unwrap_or_else(std::sync::PoisonError::into_inner)
                            .extend_from_slice(&chunk[..count]);
                    }
                    Err(error) if error.kind() == io::ErrorKind::Interrupted => {}
                    Err(error) => return Err(error),
                }
            }
        });
        Self {
            buffer,
            handle: Some(handle),
        }
    }

    fn is_finished(&self) -> bool {
        self.handle.as_ref().is_none_or(JoinHandle::is_finished)
    }

    fn join(&mut self) -> Result<()> {
        let Some(handle) = self.handle.take() else {
            return Ok(());
        };
        handle
            .join()
            .map_err(|_| anyhow::anyhow!("Docker output reader thread panicked"))?
            .context("failed to read Docker output")
    }

    fn snapshot(&self) -> Vec<u8> {
        self.buffer
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone()
    }
}

fn output_readers_finished(
    stdout_reader: &Option<OutputReader>,
    stderr_reader: &Option<OutputReader>,
) -> bool {
    stdout_reader.as_ref().is_none_or(OutputReader::is_finished)
        && stderr_reader.as_ref().is_none_or(OutputReader::is_finished)
}

fn join_finished_output_reader(
    reader: &mut Option<OutputReader>,
    first_error: &mut Option<anyhow::Error>,
) {
    if let Some(reader) = reader.as_mut()
        && reader.is_finished()
        && let Err(error) = reader.join()
        && first_error.is_none()
    {
        *first_error = Some(error);
    }
}

fn drain_output_readers(
    stdout_reader: &mut Option<OutputReader>,
    stderr_reader: &mut Option<OutputReader>,
    deadline: Instant,
) -> Result<()> {
    let mut first_error = None;
    let mut final_poll = false;
    loop {
        join_finished_output_reader(stdout_reader, &mut first_error);
        join_finished_output_reader(stderr_reader, &mut first_error);

        if output_readers_finished(stdout_reader, stderr_reader) || final_poll {
            // The completion check may observe a reader that finished just
            // after the polling pass above. Join it now so its result and any
            // error are not lost, while still never joining a blocked reader.
            join_finished_output_reader(stdout_reader, &mut first_error);
            join_finished_output_reader(stderr_reader, &mut first_error);
            break;
        }

        let now = Instant::now();
        if now >= deadline {
            // Poll once more at the deadline so readers that finished during
            // the last sleep are joined, without waiting on a blocked reader.
            final_poll = true;
            continue;
        }

        let sleep_for = deadline
            .saturating_duration_since(now)
            .min(OUTPUT_READER_POLL_INTERVAL);
        if sleep_for.is_zero() {
            std::thread::yield_now();
        } else {
            std::thread::sleep(sleep_for);
        }
    }

    if let Some(error) = first_error {
        Err(error)
    } else {
        Ok(())
    }
}

fn output_snapshot(reader: Option<&OutputReader>) -> Vec<u8> {
    match reader {
        Some(reader) => reader.snapshot(),
        None => Vec::new(),
    }
}

fn terminate_child(child: &mut Child) {
    #[cfg(unix)]
    {
        // SAFETY: the child was started in its own process group with
        // `process_group(0)`, so its pid is also its process-group id.
        unsafe {
            libc::killpg(child.id() as i32, libc::SIGKILL);
        }
    }
    let _ = child.kill();
}

fn detached_watchdogs() -> &'static Mutex<HashMap<String, mpsc::Sender<()>>> {
    static WATCHDOGS: OnceLock<Mutex<HashMap<String, mpsc::Sender<()>>>> = OnceLock::new();
    WATCHDOGS.get_or_init(|| Mutex::new(HashMap::new()))
}

fn cancel_detached_watchdog(container: &str) {
    let sender = detached_watchdogs()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .remove(container);
    if let Some(sender) = sender {
        let _ = sender.send(());
    }
}

fn start_detached_watchdog(runner: DockerCommandRunner, container: String, timeout: Duration) {
    let (sender, receiver) = mpsc::channel();
    detached_watchdogs()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .insert(container.clone(), sender);
    std::thread::spawn(move || match receiver.recv_timeout(timeout) {
        Ok(()) | Err(mpsc::RecvTimeoutError::Disconnected) => {}
        Err(mpsc::RecvTimeoutError::Timeout) => {
            runner.remove_container(&container);
            detached_watchdogs()
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .remove(&container);
        }
    });
}

fn docker_container_name(prefix: &str) -> String {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    format!("{}-{}-{}", sanitize_name(prefix), std::process::id(), nanos)
}

fn sanitize_name(value: &str) -> String {
    value
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '-' || c == '_' || c == '.' {
                c
            } else {
                '-'
            }
        })
        .collect()
}

pub fn docker_mount_source(path: &Path, host_repo_path: Option<&Path>) -> Result<PathBuf> {
    let canonical = path.canonicalize()?;
    if let Some(host_repo_path) = host_repo_path {
        let repo_root = std::env::current_dir()?.canonicalize()?;
        let relative = canonical.strip_prefix(&repo_root).with_context(|| {
            format!(
                "mount source {} is not under repo root {}; cannot apply host_repo_path",
                canonical.display(),
                repo_root.display()
            )
        })?;
        Ok(host_repo_path.join(relative))
    } else {
        Ok(canonical)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::Path;

    // --- P0-2: shell denylist on DockerRunner::exec ---

    #[test]
    fn exec_blocks_docker_command() {
        let result = DockerRunner::exec("test-container", "docker ps");
        let err = result.unwrap_err().to_string();
        assert!(err.contains("docker"), "unexpected error: {err}");
    }

    #[test]
    fn exec_allows_undocker() {
        // "undocker" is not the "docker" command and must not be blocked
        let result = DockerRunner::exec("test-container", "echo undocker");
        if let Err(e) = result {
            let msg = e.to_string();
            assert!(
                !msg.contains("Command rejected: 'docker'"),
                "'echo undocker' should not be blocked by denylist: {msg}"
            );
        }
    }

    #[test]
    fn exec_blocks_docker_case_insensitive() {
        let result = DockerRunner::exec("test-container", "DOCKER info");
        assert!(
            result.is_err(),
            "case-insensitive 'docker' should be blocked"
        );
    }

    #[test]
    fn exec_blocks_docker_in_subcommand() {
        let result = DockerRunner::exec("test-container", "bash -c 'docker images'");
        assert!(
            result.is_err(),
            "'docker' nested in a subcommand should be blocked"
        );
    }

    #[test]
    fn exec_allows_safe_command() {
        // A safe command may succeed (if Docker is present) or fail for other
        // reasons, but it must never be rejected by the denylist itself.
        let result = DockerRunner::exec("test-container", "echo hello");
        if let Err(e) = result {
            let msg = e.to_string();
            assert!(
                !msg.contains("Command rejected: 'docker'"),
                "safe command should not be blocked by denylist: {msg}"
            );
        }
    }

    // --- H5: pure denylist predicate tests (no live Docker required) ---

    #[test]
    fn command_rejected_blocks_docker_token() {
        assert!(DockerRunner::command_rejected("docker ps"));
        assert!(DockerRunner::command_rejected("docker info"));
        assert!(DockerRunner::command_rejected("sudo docker ps"));
    }

    #[test]
    fn command_rejected_blocks_docker_case_insensitive() {
        assert!(DockerRunner::command_rejected("DOCKER info"));
        assert!(DockerRunner::command_rejected("DoCkEr -v"));
    }

    #[test]
    fn command_rejected_blocks_docker_after_metacharacters() {
        assert!(DockerRunner::command_rejected("echo hi;docker images"));
        assert!(DockerRunner::command_rejected("echo $(docker images)"));
        assert!(DockerRunner::command_rejected("true && docker ps | head"));
        assert!(DockerRunner::command_rejected("curl http://x/y`docker ps`"));
    }

    #[test]
    fn command_rejected_blocks_docker_in_quoted_subcommand() {
        assert!(DockerRunner::command_rejected("bash -c 'docker images'"));
        assert!(DockerRunner::command_rejected("sh -c \"docker ps\""));
    }

    #[test]
    fn command_rejected_allows_benign_commands() {
        for cmd in [
            "ls -la",
            "cat file.txt",
            "echo undocker",
            "grep -rn 'unblock' src/",
            "python3 -c 'print(1)'",
            "find /tmp -name '*.txt' -print",
        ] {
            assert!(
                !DockerRunner::command_rejected(cmd),
                "'{cmd}' must not be rejected by the denylist"
            );
        }
    }

    // --- P2-4: pure helper tests (no live Docker required) ---

    #[test]
    fn sanitize_name_replaces_illegal_chars() {
        assert_eq!(sanitize_name("my bench/name:1"), "my-bench-name-1");
    }

    #[test]
    fn sanitize_name_keeps_alnum_dash_underscore_dot() {
        assert_eq!(sanitize_name("aB-9_x.y"), "aB-9_x.y");
    }

    #[test]
    fn container_name_contains_prefix() {
        let name = docker_container_name("swe-bench");
        assert!(name.starts_with("swe-bench-"), "unexpected name: {name}");
    }

    #[test]
    fn mount_source_without_host_repo_returns_canonical() {
        let p = Path::new(".").canonicalize().unwrap();
        let out = docker_mount_source(Path::new("."), None).unwrap();
        assert_eq!(out, p);
    }

    #[test]
    fn mount_source_outside_repo_errors_with_host_repo_path() {
        // A temp dir lives outside the crate root, so with host_repo_path set the
        // source cannot be remapped and must error rather than silently mount.
        let tmp = tempfile::tempdir().unwrap();
        let abs = tmp.path().canonicalize().unwrap();
        let res = docker_mount_source(&abs, Some(Path::new("/host/repo")));
        assert!(res.is_err(), "expected error for out-of-repo mount source");
    }

    // --- H2: Docker-socket mount detection (pure, no Docker daemon) ---

    #[test]
    fn no_socket_mount_by_default() {
        let spec = DockerRunConfig::new("img", vec!["sh".to_string()], 10);
        assert!(!spec.has_docker_socket_mount());
    }

    #[test]
    fn detects_socket_mount_by_target_and_by_source() {
        let mut spec = DockerRunConfig::new("img", vec![], 10);
        assert!(!spec.has_docker_socket_mount());
        spec.mounts.push(DockerMount::direct_readonly(
            "/var/run/docker.sock",
            "/var/run/docker.sock",
        ));
        assert!(spec.has_docker_socket_mount());
        spec.mounts.clear();
        // An unusual target but the host socket as source must still be caught.
        spec.mounts.push(DockerMount::direct_readonly(
            "/var/run/docker.sock",
            "/custom/sock",
        ));
        assert!(spec.has_docker_socket_mount());
    }

    #[test]
    fn unrelated_mounts_not_flagged() {
        let mut spec = DockerRunConfig::new("img", vec![], 10);
        spec.mounts
            .push(DockerMount::readonly("/tmp/data", "/data"));
        assert!(!spec.has_docker_socket_mount());
    }

    // --- Fake Docker process tests (no daemon required) ---

    #[cfg(unix)]
    fn shell_quote(value: &str) -> String {
        format!("'{}'", value.replace('\'', "'\\''"))
    }

    #[cfg(unix)]
    fn fake_docker() -> (tempfile::TempDir, DockerCommandRunner, PathBuf) {
        use std::fs;
        use std::os::unix::fs::PermissionsExt;
        use std::sync::atomic::{AtomicU64, Ordering};

        static INVOCATION_COUNTER: AtomicU64 = AtomicU64::new(0);

        // Watchdogs can outlive their TempDir. Unique names prevent a reused
        // tempdir path from rewriting a script or log they still reference.
        let invocation = INVOCATION_COUNTER.fetch_add(1, Ordering::Relaxed);
        let unique_suffix = format!("{}-{invocation}", std::process::id());
        let dir = tempfile::tempdir().unwrap();
        let log = dir.path().join(format!("docker-calls-{unique_suffix}.log"));
        let script = dir.path().join(format!("fake-docker-{unique_suffix}"));
        let script_contents = format!(
            r#"#!/bin/sh
printf '%s\n' "$*" >> {}
case "$1" in
  exec)
    case "$5" in
      fail)
        printf 'partial stdout\n'
        printf 'partial stderr\n' >&2
        exit 7
        ;;
      slow)
        printf 'before timeout\n'
        sleep 10
        printf 'after timeout\n'
        ;;
      background)
        sleep 30 &
        printf 'before-timeout\n'
        exit 0
        ;;
      detached)
        setsid sleep 30 &
        printf 'before-detached-timeout\n'
        exit 0
        ;;
      stderr)
        printf 'stdout text\n'
        printf 'stderr text\n' >&2
        ;;
      *) printf 'exec:%s\n' "$5" ;;
    esac
    ;;
  run)
    case "$*" in
      *slow-start*) sleep 10 ;;
      *bad-start*)
        printf 'startup stderr\n' >&2
        exit 19
        ;;
    esac
    printf 'fake-container-id\n'
    ;;
  stop|rm) exit 0 ;;
  *) exit 0 ;;
esac
"#,
            shell_quote(&log.to_string_lossy())
        );
        fs::write(&script, script_contents).unwrap();
        let mut permissions = fs::metadata(&script).unwrap().permissions();
        permissions.set_mode(0o755);
        fs::set_permissions(&script, permissions).unwrap();
        (dir, DockerCommandRunner::new(script), log)
    }

    #[cfg(unix)]
    #[test]
    fn fake_docker_exec_preserves_nonzero_exit_and_both_streams() {
        let (_dir, runner, _log) = fake_docker();
        let failed = DockerRunner::exec_with_runner(&runner, "container", "fail", 5).unwrap();
        assert_eq!(failed.exit_code, Some(7));
        assert!(!failed.success());
        assert!(failed.stdout.contains("partial stdout"));
        assert!(failed.stderr.contains("partial stderr"));

        let succeeded = DockerRunner::exec_with_runner(&runner, "container", "stderr", 5).unwrap();
        assert!(succeeded.success());
        assert!(succeeded.stdout.contains("stdout text"));
        assert!(succeeded.stderr.contains("stderr text"));
    }

    #[cfg(unix)]
    #[test]
    fn fake_docker_exec_enforces_deadline() {
        let (_dir, runner, _log) = fake_docker();
        let started = Instant::now();
        let result = DockerRunner::exec_with_runner_duration(
            &runner,
            "container",
            "slow",
            Duration::from_millis(50),
        )
        .unwrap();
        assert!(result.timed_out);
        assert_eq!(result.exit_code, None);
        assert!(!result.success());
        assert!(result.stdout.contains("before timeout"));
        assert!(started.elapsed() < Duration::from_secs(2));
    }

    #[cfg(unix)]
    #[test]
    fn fake_docker_exec_background_pipe_holders_enforce_deadline() {
        let (_dir, runner, _log) = fake_docker();
        let started = Instant::now();
        let result = DockerRunner::exec_with_runner_duration(
            &runner,
            "container",
            "background",
            Duration::from_millis(50),
        )
        .unwrap();
        assert!(result.timed_out);
        assert_eq!(result.exit_code, None);
        assert!(result.stdout.contains("before-timeout"));
        assert!(started.elapsed() < Duration::from_secs(2));
    }

    #[cfg(unix)]
    #[test]
    fn fake_docker_exec_detached_pipe_holders_enforce_deadline() {
        let (_dir, runner, _log) = fake_docker();
        let started = Instant::now();
        let result = DockerRunner::exec_with_runner_duration(
            &runner,
            "container",
            "detached",
            Duration::from_millis(50),
        )
        .unwrap();
        assert!(result.timed_out);
        assert_eq!(result.exit_code, None);
        assert!(result.stdout.contains("before-detached-timeout"));
        assert!(started.elapsed() < Duration::from_secs(2));
    }

    #[cfg(unix)]
    #[test]
    fn fake_docker_detached_startup_timeout_cleans_up() {
        let (_dir, runner, log) = fake_docker();
        let mut config = DockerRunConfig::new(
            "slow-start",
            vec!["sleep".to_string(), "infinity".to_string()],
            1,
        );
        config.name_prefix = "fake-startup-timeout".to_string();
        let error = DockerRunner::run_detached_with_runner(&runner, &config).unwrap_err();
        assert!(format!("{error:#}").contains("timed out"), "{error:#}");
        let calls = std::fs::read_to_string(log).unwrap();
        assert!(calls.contains("rm -f"), "cleanup missing: {calls}");
    }

    #[cfg(unix)]
    #[test]
    fn fake_docker_detached_nonzero_startup_reports_stderr_and_cleans_up() {
        let (_dir, runner, log) = fake_docker();
        let mut config = DockerRunConfig::new(
            "bad-start",
            vec!["sleep".to_string(), "infinity".to_string()],
            5,
        );
        config.name_prefix = "fake-startup-failure".to_string();
        let error = DockerRunner::run_detached_with_runner(&runner, &config).unwrap_err();
        let message = error.to_string();
        assert!(message.contains("exit code 19"), "{message}");
        assert!(message.contains("startup stderr"), "{message}");
        let calls = std::fs::read_to_string(log).unwrap();
        assert!(calls.contains("rm -f"), "cleanup missing: {calls}");
    }

    #[cfg(unix)]
    #[test]
    fn fake_docker_detached_uses_command_and_cleans_up_at_lifetime_deadline() {
        let (_dir, runner, log) = fake_docker();
        let mut config = DockerRunConfig::new(
            "image",
            vec!["sleep".to_string(), "infinity".to_string()],
            1,
        );
        config.name_prefix = "fake-lifetime".to_string();
        let container = DockerRunner::run_detached_with_runner(&runner, &config).unwrap();
        let deadline = Instant::now() + Duration::from_secs(3);
        loop {
            let calls = std::fs::read_to_string(&log).unwrap();
            assert!(
                calls.contains("sleep infinity"),
                "configured command missing: {calls}"
            );
            assert!(
                !calls.contains("sleep 3600"),
                "hard-coded command remains: {calls}"
            );
            if calls.contains("rm -f") {
                break;
            }
            assert!(
                Instant::now() < deadline,
                "container was not removed: {calls}"
            );
            std::thread::sleep(Duration::from_millis(20));
        }
        DockerRunner::stop_with_runner(&runner, &container).unwrap();
    }
}
