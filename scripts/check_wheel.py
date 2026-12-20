"""Build offline, install in an empty folder, run with just the declared NumPy dependency."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import zipfile


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--save-dir", type=Path)
    opts = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    with tempfile.TemporaryDirectory(prefix="dl-lean-package-") as tmp:
        work = Path(tmp)
        repo, site = work / "source", work / "site"
        repo.mkdir()
        for name in ("pyproject.toml", "README.md", "LICENSE"):
            shutil.copyfile(root / name, repo / name)
        shutil.copytree(
            root / "src", repo / "src", ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "*.egg-info")
        )
        env = dict(
            PATH=os.defpath,
            HOME=tmp,
            TMPDIR=tmp,
            PYTHONDONTWRITEBYTECODE="1",
            PIP_CONFIG_FILE=os.devnull,
            SOURCE_DATE_EPOCH="1704067200",
            OPENBLAS_NUM_THREADS="1",
            OMP_NUM_THREADS="1",
        )

        def run(*args, status=0):
            result = subprocess.run(args, capture_output=True, cwd=work, env=env, timeout=20, text=True)
            if result.returncode != status:
                raise RuntimeError((args, result.returncode, result.stdout[-600:], result.stderr[-600:]))
            return result.stdout

        def pip(command, *args):
            return run(
                sys.executable,
                "-B",
                "-m",
                "pip",
                "--isolated",
                command,
                "--no-index",
                "--no-deps",
                "--no-build-isolation",
                "--disable-pip-version-check",
                "--no-cache-dir",
                *args,
            )

        pip("wheel", "--wheel-dir", tmp, repo)
        (wheel,) = work.glob("*.whl")
        expected = {str(p.relative_to(root / "src")): hashlib.sha256(p.read_bytes()).hexdigest()
                    for p in (root / "src/atlas_dl_lean").rglob("*.py")
                    if "tests" not in p.relative_to(root / "src").parts}
        with zipfile.ZipFile(wheel) as package:
            if len(package.namelist()) != len(set(package.namelist())) or package.testzip():
                raise RuntimeError("nonunique or invalid wheel contents")
            (license_path,) = [p for p in package.namelist() if p.endswith(".dist-info/licenses/LICENSE")]
            if package.read(license_path) != (root / "LICENSE").read_bytes():
                raise RuntimeError("wheel license text differs from source")
            (metadata,) = [p for p in package.namelist() if p.endswith(".dist-info/METADATA")]
            headers = package.read(metadata).decode("utf-8").split("\n\n", 1)[0].splitlines()
            if "License-Expression: LicenseRef-MITNC-1.0" not in headers:
                raise RuntimeError("wrong wheel license expression")
            files = {k:hashlib.sha256(package.read(k)).hexdigest()
                     for k in package.namelist() if k.endswith(".py")}
            if files != expected:
                raise RuntimeError("installed sources do not match pinned runtime")
        pip("install", "--target", site, wheel)
        import numpy

        for name in ("numpy", "numpy.libs"):
            origin = Path(numpy.__file__).resolve().parents[1] / name
            if origin.is_dir():
                (site / name).symlink_to(origin, target_is_directory=True)
        env["PYTHONPATH"] = str(site)

        def cli(*args, status=0):
            return run(sys.executable, "-S", "-B", site / "bin/atlas-dl-lean", *args, status=status)

        if (site / "atlas_dl_lean/tests").exists():
            raise RuntimeError("test fixture leaked into the runtime wheel")
        tests = work / "test-helper/tests"
        tests.mkdir(parents=True)
        for helper in ("test_published_path.py", "training_case.py", "test_cold_audit.py",
                       "test_prior_art.py", "test_sdk.py", "test_arena.py"):
            shutil.copyfile(root / "src/atlas_dl_lean/tests" / helper, tests / helper)
        (work / "fun.py").write_text("def f(x): return x*x\n")
        run(
            sys.executable,
            "-S",
            "-B",
            "-c",
            """
import atlas_dl_lean
from importlib.metadata import version
assert atlas_dl_lean.__version__ == version('atlas-dl-lean')
from pathlib import Path
assert Path(atlas_dl_lean.__file__).resolve().parent == Path('site/atlas_dl_lean').resolve()
atlas_dl_lean.__path__.append(str(Path('test-helper').resolve()))
from atlas_dl_lean.tests.test_published_path import PublishedOnly
from atlas_dl_lean.evidence import verdict
f=PublishedOnly()
try:
    f.setUp()
    f.bind()
    f.review()
    result=verdict(f.p,'submission','paper')
    assert result['verified'], result
finally:
    f.doCleanups()
from atlas_dl_lean.tests.test_cold_audit import Historical
case = Historical('test_classified_submission_positive_and_stale_review')
try:
    # The source fixture normally sets PYTHONPATH to its own checkout. Point its
    # subprocess at the installed package and keep standard site packages disabled.
    import json, subprocess, sys, os
    def installed_cli(_self, *flags):
        proc=subprocess.run([sys.executable, '-S', '-B', '-m', 'atlas_dl_lean.cli', *flags],
                            capture_output=True, text=True, cwd=_self.p, env=dict(os.environ))
        assert proc.returncode in (0,2), proc.stderr
        return json.loads(proc.stdout)
    PublishedOnly.cli = installed_cli
    case.test_classified_submission_positive_and_stale_review()
    case.test_formal_submission_without_prior_art_card()
finally:
    case.doCleanups()
""",
        )
        demo = json.loads(cli("demo"))
        if demo["decision_flips"] != 4 or not demo["missing_row_blocked"]:
            raise ValueError("failed paired replay")
        registry = json.loads(cli("registry"))
        if registry["version"] != '1.0.1' or sorted(registry["checks"]) != ['ceiling_probe', 'eq_check', 'eval_mutate', 'grad_check', 'metamorphic', 'paired_exact', 'paired_mean', 'parser_check', 'scoop_check', 'shortcut_audit', 'single_exact', 'single_mean', 'split_audit', 'stats_check', 'template_shift', 'temporal_hl', 'temporal_mr', 'traincheck']:
            raise RuntimeError("wrong registry or version")
        # A wheel user may disable the implicit script-directory import path.
        env["PYTHONSAFEPATH"] = "1"
        for name in ("panel_check", "record_eval", "cold_audit"):
            demo = json.loads(run(sys.executable, "-S", "-B", root/"examples"/(name+".py")))
            if demo.get("score", demo.get("receipt_score")) != .75 or demo["unanswered"] != 1:
                raise RuntimeError("wrong demo denominator")
        for flags in (
            ("benchmark", "--template", "--project", "."),
            ("obligations", "--template", "--project", ".", "--method", "trainable"),
            ("eq-check", "--ref", "fun.py:f", "--impl", "fun.py:f", "--shapes", "2,2"),
        ):
            result = json.loads(cli(*flags))
            if not result or result.get("status") == "fail":
                raise ValueError((flags, result))
        if (
            "replay" not in cli("--help")
            or json.loads(cli("obligations", "--project", ".", status=2))["status"] != "fail"
        ):
            raise RuntimeError("missing command or incomplete project was accepted")
        if opts.save_dir:
            opts.save_dir.mkdir(parents=True, exist_ok=True)
            output = opts.save_dir / wheel.name
            if output.exists():
                if output.read_bytes() != wheel.read_bytes():
                    raise RuntimeError("requested wheel path already holds a different build")
            else:
                with output.open("xb") as f:
                    f.write(wheel.read_bytes())
        print(
            json.dumps(
                dict(
                    wheel=wheel.name,
                    sha256=hashlib.sha256(wheel.read_bytes()).hexdigest(),
                    numpy=numpy.__version__,
                    registry=len(registry["checks"]),
                    pinned_runtime_files=len(files),
                    examples=3,
                    submission=True,
                    classified_submission=True,
                    no_prior_art_required=True,
                    stale_review_rejected=True,
                    negative_control=True,
                    status="pass",
                )
            )
        )


if __name__ == "__main__":
    main()
