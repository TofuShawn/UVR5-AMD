"""The licence files ship with the source zip, so they are part of the contract.

PySide6's wheel carries only ``LicenseRef-Qt-Commercial.txt``, which makes the texts in
``LICENSES/`` the recipient's only copy; if either disappears, the source distribution
stops meeting LGPLv3 §4(b).
"""

from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def test_fork_licence_keeps_upstream_notice():
    text = (REPO / "LICENSE").read_text(encoding="utf-8")
    assert text.startswith("MIT License")
    assert "Copyright (c) 2022 Anjok07, Aufr33" in text
    assert "Copyright (c) 2026 TofuShawn" in text


def test_lgpl_and_gpl_texts_are_complete():
    lgpl = (REPO / "LICENSES" / "LGPL-3.0.txt").read_text(encoding="utf-8")
    gpl = (REPO / "LICENSES" / "GPL-3.0.txt").read_text(encoding="utf-8")
    assert "GNU LESSER GENERAL PUBLIC LICENSE" in lgpl
    assert "Version 3, 29 June 2007" in lgpl
    assert "GNU GENERAL PUBLIC LICENSE" in gpl
    assert "Version 3, 29 June 2007" in gpl


def test_readme_scopes_mit_and_points_at_the_third_party_terms():
    readme = (REPO / "README.md").read_text(encoding="utf-8")
    assert "LICENSES/" in readme
    assert "LGPL-3.0" in readme
    assert "THIRD_PARTY_NOTICES.md" in readme
    assert "no `LICENSE` file" not in readme


def test_notices_name_the_shipped_licence_texts():
    notices = (REPO / "THIRD_PARTY_NOTICES.md").read_text(encoding="utf-8")
    assert "LICENSES/LGPL-3.0.txt" in notices
    assert "LICENSES/GPL-3.0.txt" in notices
    assert "§4(c)(1)" in notices
