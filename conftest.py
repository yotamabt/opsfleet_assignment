"""
Root conftest.py - loaded by pytest before any test file is collected.

If psycopg2 is not installed (e.g. running unit tests locally without Docker),
we stub it in sys.modules so that test_pii.py and test_routing.py can import
agent.nodes without error.  The stub is a no-op - actual DB calls still fail,
but those tests are skipped automatically via the DATABASE_URL guard.
"""

import sys
import types

try:
    import psycopg2  # noqa: F401 - real driver present, nothing to do
except ImportError:
    _pg = types.ModuleType("psycopg2")
    _extras = types.ModuleType("psycopg2.extras")
    _extensions = types.ModuleType("psycopg2.extensions")

    # Minimal stubs so class bodies can parse without AttributeError
    _extras.RealDictCursor = dict
    _extensions.connection = object

    _pg.connect = lambda *a, **kw: (_ for _ in ()).throw(
        RuntimeError("psycopg2 not installed - set DATABASE_URL to run store tests")
    )
    _pg.extras = _extras
    _pg.extensions = _extensions

    sys.modules["psycopg2"] = _pg
    sys.modules["psycopg2.extras"] = _extras
    sys.modules["psycopg2.extensions"] = _extensions
