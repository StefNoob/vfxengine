use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

/// Creates a Command that never pops up a console window on Windows (ffmpeg, cmd, etc.).
pub fn quiet_command(program: &str) -> Command {
    #[cfg_attr(not(windows), allow(unused_mut))]
    let mut cmd = Command::new(program);
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        cmd.creation_flags(CREATE_NO_WINDOW);
    }
    cmd
}

/// Opens a URL in the default browser without stealing focus or spawning a visible console window.
pub fn open_in_browser(url: &str) {
    #[cfg(target_os = "windows")]
    let mut cmd = {
        let mut c = quiet_command("cmd");
        c.args(["/C", "start", "", url]);
        c
    };
    #[cfg(target_os = "macos")]
    let mut cmd = {
        let mut c = quiet_command("open");
        c.arg(url);
        c
    };
    #[cfg(all(unix, not(target_os = "macos")))]
    let mut cmd = {
        let mut c = quiet_command("xdg-open");
        c.arg(url);
        c
    };
    #[cfg(not(any(windows, unix)))]
    return;

    #[cfg(any(windows, unix))]
    let _ = cmd
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn();
}

/// User home directory without external crates (works on Windows, macOS, Linux).
pub fn home_dir() -> Option<PathBuf> {
    std::env::var_os("USERPROFILE")
        .filter(|s| !s.is_empty())
        .map(PathBuf::from)
        .or_else(|| {
            std::env::var_os("HOME")
                .filter(|s| !s.is_empty())
                .map(PathBuf::from)
        })
        .or_else(|| {
            let drive = std::env::var_os("HOMEDRIVE")?;
            let path = std::env::var_os("HOMEPATH")?;
            Some(PathBuf::from(drive).join(path))
        })
}

/// Creates the directory if missing and returns an absolute normalized path.
pub fn ensure_abs_dir(dir: &Path) -> std::io::Result<PathBuf> {
    std::fs::create_dir_all(dir)?;
    std::path::absolute(dir)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn home_dir_is_non_empty() {
        let h = home_dir().expect("home dir should exist in test env");
        assert!(!h.as_os_str().is_empty());
    }

    #[test]
    fn ensure_abs_dir_creates_missing_dirs() {
        let base = std::env::temp_dir().join("vfxengine_util_ensure_abs_dir");
        let _ = std::fs::remove_dir_all(&base);
        let target = base.join("nested");
        let abs = ensure_abs_dir(&target).unwrap();
        assert!(abs.is_absolute() && abs.is_dir());
        let _ = std::fs::remove_dir_all(&base);
    }
}
