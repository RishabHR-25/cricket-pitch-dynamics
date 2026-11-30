"""Smoke tests for the Pitch Brief dashboard.

The dashboard reads committed artifacts and needs no network, so a full
``AppTest`` run is a cheap regression check: it exercises every tab, each
selectbox default and the sidebar format switch. A failure here means the app
raised rather than that a number changed, which keeps the test stable across
data refreshes.

Run from the repository root::

    python -m pytest tests/test_dashboard_app.py -q
"""

from __future__ import annotations

from pathlib import Path

from streamlit.testing.v1 import AppTest

APP = Path(__file__).resolve().parents[1] / "dashboard" / "app.py"
TIMEOUT = 240


def _run() -> AppTest:
    at = AppTest.from_file(str(APP), default_timeout=TIMEOUT)
    at.run()
    return at


def _assert_healthy(at: AppTest) -> None:
    assert not at.exception, [item.message for item in at.exception]
    assert len(at.tabs) == 5
    assert len(at.dataframe) >= 9
    assert len(at.metric) >= 13


def test_default_brief_renders_without_exceptions() -> None:
    _assert_healthy(_run())


def test_odi_switch_renders_without_exceptions() -> None:
    at = _run()
    assert at.sidebar.selectbox, "the sidebar format selector is missing"
    at.sidebar.selectbox[0].set_value("ODI").run()
    _assert_healthy(at)


def test_match_brief_has_download_and_sensitivity() -> None:
    at = _run()
    _assert_healthy(at)
    # The Markdown brief button and the toss/build-up sensitivity expander are
    # the two additions that a plain tab-count check would not cover.
    assert any(
        button.label.startswith("Download this brief")
        for button in at.download_button
    )
    assert any(expander.label == "Sensitivity: toss and build-up" for expander in at.expander)
