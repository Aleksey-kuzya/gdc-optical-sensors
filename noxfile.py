"""Nox sessions для сборки, линтинга и тестирования."""

from datetime import datetime

import nox


@nox.session
def build(session):
    """Build the project."""
    session.install("build")
    session.run("python", "-m", "build")


@nox.session
def lint_all(session):
    """Run pre-commit hooks on all files."""
    session.install("pre-commit")
    session.run(
        "pre-commit",
        "run",
        "--all-files",
        external=True,
    )


@nox.session
def lint_last_commit(session):
    """Run pre-commit hooks only on files changed in last commit."""
    session.install("pre-commit")
    session.run(
        "pre-commit",
        "run",
        "--from-ref",
        "HEAD~1",
        "--to-ref",
        "HEAD",
        external=True,
    )


@nox.session
def test_all(session):
    """Run all tests with coverage and HTML report."""
    session.install(".[dev]")
    date = datetime.now().strftime("%Y%m%d-%H%M%S")
    report_dir = f".reports/{date}"
    report_path = f"{report_dir}/tests/index.html"
    coverage_html = f"{report_dir}/coverage"

    session.run(
        "pytest",
        "--cov=GDCOpticalSensors",
        "--cov-report=term-missing",
        "--cov-report=html:" + coverage_html,
        f"--html={report_path}",
        "tests/",
        external=True,
    )
    session.log(f"Coverage HTML report: {coverage_html}/index.html")
    session.log(f"Test HTML report: {report_path}")
