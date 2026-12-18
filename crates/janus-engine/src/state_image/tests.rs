//! [`replace_atomically`]'s edge cases: a symbolic link as the path, two
//! saves to one path at the same time, and keeping the replaced file on a
//! file system without hard links; and [`remove_leftovers`], which removes
//! what interrupted saves left behind. Its ordinary steps and failures are
//! tested through the checkpoint that uses it, in
//! `upstream_nnue/tests/checkpoint.rs`.

use super::*;
use std::sync::mpsc;

/// Used for a scratch directory unique to one test, under the system's
/// temporary directory.
///
/// # Arguments
///
/// * `name` - the test's tag
///
/// # Returns
///
/// The empty directory.
fn scratch(name: &str) -> PathBuf {
    let directory =
        std::env::temp_dir().join(format!("janus-state-image-{name}-{}", std::process::id()));
    let _ = fs::remove_dir_all(&directory);
    fs::create_dir_all(&directory).expect("the scratch directory must be creatable");
    directory
}

/// Used for a file's bytes, or `None` when nothing is there.
///
/// # Arguments
///
/// * `path` - the file
///
/// # Returns
///
/// The bytes.
fn contents(path: &Path) -> Option<Vec<u8>> {
    fs::read(path).ok()
}

/// Used for the names in a directory, sorted, to show no temporary file is
/// left behind.
///
/// # Arguments
///
/// * `directory` - the directory
///
/// # Returns
///
/// Its entries' file names.
fn names(directory: &Path) -> Vec<String> {
    let mut names: Vec<String> = fs::read_dir(directory)
        .expect("the scratch directory must be readable")
        .map(|entry| {
            let entry = entry.expect("a directory entry");
            entry.file_name().to_string_lossy().into_owned()
        })
        .collect();
    names.sort();
    names
}

/// Used for verifying a path that is a symbolic link is refused before
/// anything is written, and the link and the file it points to are left as
/// they were. Following the link here while linking and renaming the link
/// itself turned a checkpoint linked to its own `<path>.prev` into a link to
/// itself, losing the kept file.
#[cfg(unix)]
#[test]
fn a_symbolic_link_as_the_path_is_refused_and_left_as_it_was() {
    let directory = scratch("symlink");
    let path = directory.join("run");
    let previous = directory.join("run.prev");
    fs::write(&previous, b"the kept file").expect("the kept file");
    std::os::unix::fs::symlink("run.prev", &path).expect("a symbolic link");

    let saved = replace_atomically(&path, |file| {
        file.write_all(b"a new file")?;
        Ok(())
    });
    assert_eq!(
        saved,
        Err(StateError::Io {
            kind: io::ErrorKind::InvalidInput
        })
    );
    assert_eq!(
        fs::read_link(&path).expect("the link is still there"),
        Path::new("run.prev")
    );
    assert_eq!(contents(&previous).as_deref(), Some(&b"the kept file"[..]));
    assert_eq!(names(&directory), ["run", "run.prev"]);
    fs::remove_dir_all(&directory).expect("the scratch directory must be removable");
}

/// Used for verifying two saves to one path at the same time keep to their
/// own temporary files: the second starts while the first is writing and
/// writes half its file before the first finishes. With one temporary name
/// for both, the second removed the first's file and the first renamed the
/// second's half-written one into place and reported success.
#[test]
fn a_save_never_renames_another_saves_partial_file_into_place() {
    let directory = scratch("concurrent");
    let path = directory.join("run");
    std::thread::scope(|scope| {
        let (halfway_sender, halfway) = mpsc::channel::<()>();
        let (finish, finish_receiver) = mpsc::channel::<()>();
        let path = path.as_path();
        let mut second = None;
        let first = replace_atomically(path, |file| {
            file.write_all(b"the first ")?;
            second = Some(scope.spawn(move || {
                replace_atomically(path, |file| {
                    file.write_all(b"the second ")?;
                    halfway_sender.send(()).expect("the first save waits");
                    finish_receiver
                        .recv()
                        .expect("the first save says when to finish");
                    file.write_all(b"save")?;
                    Ok(())
                })
            }));
            halfway
                .recv()
                .expect("the second save writes half its file");
            file.write_all(b"save")?;
            Ok(())
        });
        // Read before the second save may finish, and asserted after it
        // has, so that a failure never leaves it waiting.
        let after_first = contents(path);
        finish.send(()).expect("the second save waits");
        let second = second
            .expect("the second save started")
            .join()
            .expect("the second save does not panic");

        assert_eq!(first, Ok(()));
        assert_eq!(
            after_first.as_deref(),
            Some(&b"the first save"[..]),
            "the first save put its own whole file in place"
        );
        assert_eq!(second, Ok(()));
        assert_eq!(contents(path).as_deref(), Some(&b"the second save"[..]));
        let previous = beside(path, ".prev");
        assert_eq!(contents(&previous).as_deref(), Some(&b"the first save"[..]));
    });
    assert_eq!(names(&directory), ["run", "run.prev"]);
    fs::remove_dir_all(&directory).expect("the scratch directory must be removable");
}

/// Used for verifying that where hard links fail, the file about to be
/// replaced is kept at `<path>.prev` as a complete copy and nothing else is
/// left. The copy is synced, which on Windows needs a handle with write
/// access: through a read-only one, as before, every such save failed.
#[test]
fn without_hard_links_the_replaced_file_is_kept_as_a_copy() {
    let directory = scratch("copy");
    let path = directory.join("run");
    let previous = directory.join("run.prev");
    fs::write(&path, b"the file about to be replaced").expect("the file");
    fs::write(&previous, b"an older file").expect("an older file");
    let unsupported = |_: &Path, _: &Path| Err(io::Error::from(io::ErrorKind::Unsupported));
    keep_previous(&path, &save_tag(), unsupported).expect("a copy is kept");
    assert_eq!(
        contents(&previous).as_deref(),
        Some(&b"the file about to be replaced"[..])
    );
    assert_eq!(
        contents(&path).as_deref(),
        Some(&b"the file about to be replaced"[..])
    );
    assert_eq!(names(&directory), ["run", "run.prev"]);
    fs::remove_dir_all(&directory).expect("the scratch directory must be removable");
}

/// Used for verifying that a read-only file about to be replaced is still
/// kept where hard links fail: its copy is read-only too, and syncing it
/// through a handle opened for writing alone failed every such save.
#[cfg(unix)]
#[test]
fn without_hard_links_a_read_only_file_is_kept_as_a_copy() {
    let directory = scratch("copy-read-only");
    let path = directory.join("run");
    let previous = directory.join("run.prev");
    fs::write(&path, b"a read-only file").expect("the file");
    let mut permissions = fs::metadata(&path).expect("the file").permissions();
    permissions.set_readonly(true);
    fs::set_permissions(&path, permissions).expect("a read-only file");
    let unsupported = |_: &Path, _: &Path| Err(io::Error::from(io::ErrorKind::Unsupported));
    keep_previous(&path, &save_tag(), unsupported).expect("a copy is kept");
    assert_eq!(
        contents(&previous).as_deref(),
        Some(&b"a read-only file"[..])
    );
    assert_eq!(names(&directory), ["run", "run.prev"]);
    fs::remove_dir_all(&directory).expect("the scratch directory must be removable");
}

/// Used for verifying only a save's own temporary names, with a tag of the
/// form `<pid>-<n>`, count as its leftovers: the old fixed name, another
/// file's names and anything malformed do not.
#[test]
fn only_a_saves_own_temporary_names_are_leftovers() {
    for name in [
        "run.12-0.tmp",
        "run.prev.12-0.tmp",
        "run.4294967295-18446744073709551615.tmp",
    ] {
        assert!(is_leftover(name, "run"), "{name}");
    }
    for name in [
        "run",
        "run.prev",
        "run.tmp",
        "run.prev.tmp",
        "run.12.tmp",
        "run.12-.tmp",
        "run.-0.tmp",
        "run.12-0x.tmp",
        "run.12-0.tmp.tmp",
        "run.12-0-1.tmp",
        "run.prev.prev.12-0.tmp",
        "runs.12-0.tmp",
        "other.12-0.tmp",
        "run12-0.tmp",
    ] {
        assert!(!is_leftover(name, "run"), "{name}");
    }
    assert!(!is_leftover(&format!("run.{}.tmp", save_tag()), "other"));
    assert!(is_leftover(&format!("run.{}.tmp", save_tag()), "run"));
}

/// Used for verifying the leftovers of interrupted saves are removed and
/// reported, and nothing else is: the file, its kept previous version,
/// another file's leftovers, a symbolic link and a directory under a
/// leftover's name stay.
#[test]
fn removing_leftovers_removes_only_a_saves_own_regular_files() {
    let directory = scratch("leftovers");
    let path = directory.join("run");
    for name in [
        "run",
        "run.prev",
        "run.7-0.tmp",
        "run.prev.7-1.tmp",
        "run.tmp",
        "other.7-0.tmp",
    ] {
        fs::write(directory.join(name), name).expect("a file");
    }
    fs::create_dir(directory.join("run.7-2.tmp")).expect("a directory");
    #[cfg(unix)]
    std::os::unix::fs::symlink("run", directory.join("run.7-3.tmp")).expect("a symbolic link");

    assert_eq!(
        remove_leftovers(&path).expect("the leftovers are removed"),
        [
            directory.join("run.7-0.tmp"),
            directory.join("run.prev.7-1.tmp")
        ]
    );
    let mut kept = vec!["other.7-0.tmp", "run", "run.7-2.tmp"];
    #[cfg(unix)]
    kept.push("run.7-3.tmp");
    kept.extend(["run.prev", "run.tmp"]);
    assert_eq!(names(&directory), kept);
    assert_eq!(
        remove_leftovers(&path).expect("nothing left to remove"),
        Vec::<PathBuf>::new()
    );
    assert_eq!(
        remove_leftovers(&directory.join("absent").join("run")).expect("no directory"),
        Vec::<PathBuf>::new()
    );
    fs::remove_dir_all(&directory).expect("the scratch directory must be removable");
}
