"""Tests for the parts of qwen_task.py that differ between Linux, macOS and Windows.

They import the script and flip its HAS_PROC and IS_MAC flags, so the macOS branches
(asking `ps` instead of /proc, copying with `cp -c`) run on Linux too. Fake `ps` and
`cp` programs, put first on PATH, play the failures: a sandbox that refuses `ps`, and a
clone that fails partway and leaves read-only folders behind. Those are POSIX shell
scripts, so on Windows its own classes test its branches instead.
"""
import importlib.util
import os
import shutil
import signal
import stat
import subprocess
import sys
import tempfile
import time
import unittest
from contextlib import redirect_stderr
from io import StringIO
from pathlib import Path
from unittest import mock

SCRIPT = Path(__file__).resolve().parents[1] / "qwen-subagent" / "scripts" / "qwen_task.py"
spec = importlib.util.spec_from_file_location("qwen_task", SCRIPT)
qt = importlib.util.module_from_spec(spec)
spec.loader.exec_module(qt)

REAL_CP = shutil.which("cp")
WINDOWS = os.name == "nt"
POSIX_ONLY = unittest.skipIf(WINDOWS, "fakes POSIX programs with shell scripts; "
                                      "the Windows classes below cover Windows")


def make_writable(path):
    for root, dirs, _files in os.walk(path):
        for d in dirs:
            p = os.path.join(root, d)
            if not os.path.islink(p):
                os.chmod(p, 0o755)


class Base(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.bin = self.tmp / "bin"
        self.bin.mkdir()

    def tearDown(self):
        make_writable(self.tmp)
        qt.remove_path(self.tmp)  # also read-only files, which Windows won't delete

    def fake(self, name, script):
        f = self.bin / name
        f.write_text("#!/bin/sh\n" + script)
        f.chmod(0o755)

    def path_with_fakes(self, keep_system=True):
        path = str(self.bin) + (os.pathsep + os.environ["PATH"] if keep_system else "")
        return mock.patch.dict(os.environ, {"PATH": path})


@POSIX_ONLY
class AliveWithoutProc(Base):
    """alive() as on macOS: no /proc, so it asks ps, or the kernel when ps can't run."""

    def setUp(self):
        super().setUp()
        patcher = mock.patch.object(qt, "HAS_PROC", False)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.procs = []

    def tearDown(self):
        for p in self.procs:
            if p.poll() is None:
                p.kill()
                p.wait()
        super().tearDown()

    def sleeper(self):
        p = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
        self.procs.append(p)
        return p

    def reaped_pid(self):
        p = subprocess.Popen([sys.executable, "-c", "pass"])
        p.wait()
        return p.pid

    def test_running_process_is_alive(self):
        self.assertTrue(qt.alive(self.sleeper().pid))

    def test_exited_process_is_not_alive(self):
        self.assertFalse(qt.alive(self.reaped_pid()))

    def test_zombie_is_not_alive(self):
        p = self.sleeper()
        p.kill()  # not waited for, so it stays a zombie
        deadline = time.time() + 10
        while qt.alive(p.pid) and time.time() < deadline:
            time.sleep(0.05)
        self.assertFalse(qt.alive(p.pid))

    def test_no_pid_is_not_alive(self):
        self.assertFalse(qt.alive(None))

    def test_ps_refused_by_a_sandbox_falls_back_to_the_kernel(self):
        self.fake("ps", 'echo "ps: Operation not permitted" >&2\nexit 1\n')
        live = self.sleeper().pid
        dead = self.reaped_pid()
        with self.path_with_fakes():
            self.assertTrue(qt.alive(live))
            self.assertFalse(qt.alive(dead))

    def test_ps_that_cannot_start_falls_back_to_the_kernel(self):
        live = self.sleeper().pid
        dead = self.reaped_pid()
        with self.path_with_fakes(keep_system=False):  # no ps anywhere on PATH
            self.assertTrue(qt.alive(live))
            self.assertFalse(qt.alive(dead))

    def test_ps_killed_by_a_signal_falls_back_to_the_kernel(self):
        self.fake("ps", 'kill -9 $$\n')  # nothing on stdout or stderr, and no answer either
        live = self.sleeper().pid
        dead = self.reaped_pid()
        with self.path_with_fakes():
            self.assertTrue(qt.alive(live))
            self.assertFalse(qt.alive(dead))

    def test_process_of_another_user_counts_as_alive(self):
        self.fake("ps", 'echo "ps: Operation not permitted" >&2\nexit 1\n')
        with self.path_with_fakes(), \
                mock.patch.object(qt.os, "kill", side_effect=PermissionError):
            self.assertTrue(qt.alive(12345))


@POSIX_ONLY
class KillGroup(Base):
    def test_group_that_is_gone_is_ignored(self):
        p = subprocess.Popen([sys.executable, "-c", "pass"], start_new_session=True)
        p.wait()
        qt.kill_group(p.pid, signal.SIGTERM)  # must not raise

    def test_refusal_for_an_exiting_group_is_ignored(self):
        # What macOS answers while the group's leader is a zombie.
        with mock.patch.object(qt.os, "killpg", side_effect=PermissionError):
            qt.kill_group(12345, signal.SIGKILL)

    def test_running_group_is_signalled(self):
        p = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"],
                             start_new_session=True)
        qt.kill_group(p.pid, signal.SIGKILL)
        self.assertEqual(p.wait(10), -signal.SIGKILL)


@POSIX_ONLY
class CopyIn(Base):
    """copy_in(): the --copy step, on both platforms."""

    def setUp(self):
        super().setUp()
        self.src = self.tmp / "repo" / "cache"
        (self.src / "pkg" / "mod").mkdir(parents=True)
        (self.src / "pkg" / "mod" / "a.txt").write_text("a")
        (self.src / "top.txt").write_text("top")
        (self.src / "pkg" / "mod").chmod(0o555)  # read-only, as in Go's module cache
        self.dst = self.tmp / "worktree" / "cache"
        self.dst.parent.mkdir()

    def files(self, root):
        return sorted(str(p.relative_to(root)) for p in root.rglob("*"))

    def copy(self, mac):
        err = StringIO()
        with mock.patch.object(qt, "IS_MAC", mac), redirect_stderr(err):
            qt.copy_in(self.src, self.dst)
        return err.getvalue()

    def test_copies_the_tree(self):
        # GNU cp has no -c and BSD cp has no --reflink, so the fake drops both and
        # copies plainly, as a working clone would; each branch then runs anywhere.
        self.fake("cp", 'for a; do shift\n'
                        '  case "$a" in -ac) set -- "$@" -a;; --reflink=*) ;; *) set -- "$@" "$a";; esac\n'
                        f'done\nexec {REAL_CP} "$@"\n')
        for mac in (False, True):
            with self.subTest(mac=mac):
                with self.path_with_fakes():
                    self.assertEqual(self.copy(mac), "")
                self.assertEqual(self.files(self.dst), self.files(self.src))
                qt.remove_path(self.dst)

    def test_failed_clone_with_read_only_leftovers_is_replaced_by_a_clean_copy(self):
        # A clone that fails partway: it leaves a read-only folder in dst and exits 1.
        self.fake("cp", f'if [ "$1" = -ac ]; then\n'
                        f'  mkdir -p "$3/pkg/mod" && echo x > "$3/pkg/mod/partial"\n'
                        f'  chmod 555 "$3/pkg/mod" "$3/pkg"\n'
                        f'  echo "cp: clonefile failed" >&2; exit 1\n'
                        f'fi\n'
                        f'exec {REAL_CP} "$@"\n')
        with self.path_with_fakes():
            self.assertEqual(self.copy(mac=True), "")
        # Not nested as cache/cache/..., and nothing left over from the failed clone.
        self.assertEqual(self.files(self.dst), self.files(self.src))

    def test_copy_that_fails_is_left_out_with_a_warning(self):
        for mac in (False, True):
            with self.subTest(mac=mac):
                # As with a full disk: part of the tree is written, then cp fails.
                self.fake("cp", 'eval "dst=\\${$#}"\nmkdir -p "$dst/pkg"\n'
                                'echo "cp: No space left on device" >&2\nexit 1\n')
                with self.path_with_fakes():
                    err = self.copy(mac)
                self.assertFalse(self.dst.exists())
                self.assertIn("could not copy", err)
                self.assertIn("No space left on device", err)

    def test_remove_path_deletes_read_only_folders(self):
        shutil.copytree(self.src, self.dst, symlinks=True)
        (self.dst / "pkg").chmod(0o555)
        qt.remove_path(self.dst)
        self.assertFalse(self.dst.exists())

    def test_remove_path_does_not_follow_a_link(self):
        self.dst.symlink_to(self.src)
        qt.remove_path(self.dst)
        self.assertFalse(self.dst.is_symlink())
        self.assertTrue((self.src / "top.txt").exists())

    def test_make_writable_changes_folders_only_and_never_follows_a_link(self):
        shutil.copytree(self.src, self.dst, symlinks=True)
        mine = self.src / "pkg" / "mod"  # read-only, so a followed link would show
        (self.dst / "vendor").symlink_to(mine)  # what --link puts in a worktree
        (self.dst / "top.txt").chmod(0o444)
        qt.make_writable(self.dst)
        qt.make_writable(self.dst / "vendor")
        self.assertEqual(stat.S_IMODE((self.dst / "pkg" / "mod").stat().st_mode), 0o755)
        self.assertEqual(stat.S_IMODE((self.dst / "top.txt").stat().st_mode), 0o444)
        self.assertEqual(stat.S_IMODE(mine.stat().st_mode), 0o555)


class LeaveOut(Base):
    """The patterns that keep links out of `git add`, whatever the link is called."""

    # A link, the .gitignore line that covers it, and a similar name that must stay in.
    NAMES = [("vendor", "vendor", "vendors"), (".qwen-task", ".qwen-task", "xqwen-task"),
             ("deps/vendor", "deps", "dep/vendor"), ("app/[id]/nm", "app/[[]id]", "app/i/nm"),
             ("[id]", "[[]id]", "i"), ("a*b?", "a[*]b[?]", "axbx"), ("*", "[*]", "x"),
             ("!old", "\\!old", "old"), ("^new", "\\^new", "new"),
             ("]x", "\\]x", "x"), ("my libs", "my libs", "my-libs"),
             ("\u00e9t\u00e9", "\u00e9t\u00e9", "ete"),
             ("\u65e5\u672c/lib", "\u65e5\u672c", "\u65e5/lib")]

    def staged(self, link, other, ignore):
        repo = Path(tempfile.mkdtemp(dir=self.tmp))
        subprocess.run(["git", "init", "-q", str(repo)], check=True)
        (repo / ".git" / "info" / "exclude").write_text(ignore + "\n", encoding="utf-8")
        for folder in (link, other):
            (repo / folder).mkdir(parents=True)
            (repo / folder / "f").write_text("x")
        tree = qt.snapshot_tree(repo, repo / ".git" / "index.tmp", [link])
        out = subprocess.run(["git", "ls-tree", "-rz", "--name-only", tree], cwd=repo,
                             check=True, capture_output=True).stdout
        return [os.fsdecode(name) for name in out.split(b"\0") if name]

    def test_leaves_out_the_link_and_nothing_else(self):
        names = self.NAMES + [("a\\b", "a\\\\b", "ab"), ("\\b", "\\\\b", "b")]
        if WINDOWS:  # names Windows can't give a file: \ is a slash there, * and ? are refused
            names = [n for n in names if not set(n[0] + n[2]) & set('\\*?')]
        for link, line, other in names:
            for ignore in ("", line):
                with self.subTest(link=link, ignore=ignore):
                    self.assertEqual(self.staged(link, other, ignore), [other + "/f"])

    def test_patterns_have_no_backslash_since_windows_reads_it_as_a_slash(self):
        for link, _line, _other in self.NAMES:
            with self.subTest(link=link):
                self.assertNotIn("\\", "".join(qt.leave_out(link)))


class Wait(Base):
    def test_time_asleep_does_not_count_towards_the_limit(self):
        # The wall clock jumps an hour at every look, as after a laptop sleeps.
        real, jumps = time.time, iter(range(10**6))
        p = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(1.5)"])
        with mock.patch.object(qt.time, "time", lambda: real() + 3600 * next(jumps)):
            self.assertEqual(qt.wait(p, self.tmp, 60), 0)

    def test_a_stop_request_ends_the_wait(self):
        p = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
        self.addCleanup(p.wait)
        self.addCleanup(p.kill)
        (self.tmp / qt.STOP_FILE).write_text("")
        with self.assertRaises(KeyboardInterrupt):
            qt.wait(p, self.tmp, 60)


@unittest.skipUnless(WINDOWS, "Windows only")
class WindowsKillGroup(Base):
    """kill_group() on Windows ends what taskkill's tree misses: orphans."""

    def grandchild(self, cmd):
        """Start cmd with start(); it starts a sleeping Python and writes its pid."""
        pidfile = self.tmp / "pid"
        p = qt.start(cmd(pidfile), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        deadline = time.time() + 30
        while not (pidfile.exists() and pidfile.read_text().strip()):
            self.assertLess(time.time(), deadline, "the grandchild never started")
            time.sleep(0.05)
        return p, int(pidfile.read_text())

    def sleeper(self, pidfile):
        return ("import os, time; open(%r, 'w').write(str(os.getpid())); time.sleep(60)"
                % pidfile.as_posix())  # no backslashes, for bash's double quotes

    def assert_ends(self, pid):
        deadline = time.time() + 10
        while qt.windows_alive(pid):
            self.assertLess(time.time(), deadline, f"process {pid} was left running")
            time.sleep(0.1)

    def test_a_grandchild_whose_parent_has_exited_is_ended(self):
        # The child starts the grandchild and exits, so no tree leads to it any more.
        def cmd(pidfile):
            return [sys.executable, "-c",
                    "import subprocess, sys; subprocess.Popen([sys.executable, '-c', %r])"
                    % self.sleeper(pidfile)]
        p, pid = self.grandchild(cmd)
        p.wait(30)
        qt.kill_group(p.pid, qt.KILL)
        self.assert_ends(pid)

    def test_a_check_through_git_bash_leaves_nothing_behind(self):
        # As `npm test` does: Git Bash starts a program in the background and waits.
        def cmd(pidfile):
            py = Path(sys.executable).as_posix()
            return [str(qt.git_bash()), "-c", f"'{py}' -c \"{self.sleeper(pidfile)}\" & wait"]
        p, pid = self.grandchild(cmd)
        qt.kill_group(p.pid, qt.KILL)
        p.wait(30)
        self.assert_ends(pid)


@unittest.skipUnless(WINDOWS, "Windows only")
class WindowsCopyIn(Base):
    """copy_in() on Windows, where copytree can fail partway."""

    def setUp(self):
        super().setUp()
        self.src = self.tmp / "repo" / "cache"
        (self.src / "pkg").mkdir(parents=True)
        (self.src / "a.txt").write_text("a")
        (self.src / "pkg" / "b.txt").write_text("b")
        (self.src / "pkg" / "b.txt").chmod(stat.S_IREAD)  # read-only, which rmtree refuses
        self.dst = self.tmp / "worktree" / "cache"
        self.dst.parent.mkdir()


    def copy(self):
        err = StringIO()
        with redirect_stderr(err):
            qt.copy_in(self.src, self.dst)
        return err.getvalue()

    def test_copies_the_tree_and_remove_path_deletes_read_only_files(self):
        self.assertEqual(self.copy(), "")
        self.assertEqual((self.dst / "pkg" / "b.txt").read_text(), "b")
        qt.remove_path(self.dst)
        self.assertFalse(self.dst.exists())

    def test_a_locked_file_leaves_the_cache_out_with_a_warning(self):
        import msvcrt
        locked = self.src / "z-locked.txt"  # copied last, after part of the tree
        locked.write_text("locked")
        with open(locked, "r+") as f:
            msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
            try:
                err = self.copy()
            finally:
                f.seek(0)
                msvcrt.locking(f.fileno(), msvcrt.LK_UNLCK, 1)
        self.assertIn("could not copy", err)
        self.assertFalse(self.dst.exists())


if __name__ == "__main__":
    unittest.main()
