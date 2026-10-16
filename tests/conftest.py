"""Shared test setup: one QApplication for the whole session, and no Qt widget outliving its test.

UI test modules create the QApplication in module-scoped fixtures (test_expression_edge_cases imports
test_ui_smoke's). If the application dies with a module, a QApplication built by the next module never
ticks animations, so the animation tests fail depending on file order. If it is kept alive instead,
the windows of the earlier module (which had no per-test cleanup) are destroyed at some random later
garbage collection, which crashes Qt natively. So: keep the first application alive, and after every
test that touched Qt delete its top-level widgets right away and collect.
"""

import gc
import sys

import pytest

_KEEP = []


@pytest.fixture(autouse=True)
def _qt_cleanup():
    yield
    qtw = sys.modules.get("PyQt6.QtWidgets")  # only when a test already imported Qt
    if qtw is None:
        return
    app = qtw.QApplication.instance()
    if app is None:
        return
    if not _KEEP:
        _KEEP.append(app)
    from PyQt6.QtCore import QCoreApplication, QEvent
    for w in app.topLevelWidgets():
        try:
            w.hide()
            w.deleteLater()
        except RuntimeError:
            pass  # already deleted on the C++ side
    # processEvents() does not run deferred deletes outside an event loop; send them explicitly
    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete.value)
    gc.collect()
