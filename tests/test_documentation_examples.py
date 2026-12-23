"""The examples in the documentation run and print what the documentation shows."""

import contextlib
import doctest
import io
import re
from pathlib import Path

import pytest

from causal_inference.iv import anderson_rubin_test, cragg_donald_statistic
from causal_inference.rdd import FuzzyRDD, mccrary_density_test

ROOT = Path(__file__).resolve().parents[1]
PAGES = ["README.md", "docs/index.md", "docs/getting-started.md"]

# A Python block and the output block that follows it
EXAMPLE = re.compile(r"```python\n(.*?)```(?:\s*```text\n(.*?)```)?", re.DOTALL)


def _examples():
    for page in PAGES:
        for number, (code, shown) in enumerate(EXAMPLE.findall((ROOT / page).read_text()), 1):
            yield pytest.param(code, shown, id=f"{page}-{number}")


@pytest.mark.parametrize("code, shown", _examples())
def test_example_prints_what_the_page_shows(code, shown):
    printed = io.StringIO()
    with contextlib.redirect_stdout(printed):
        exec(code, {})  # each example has to stand alone
    assert printed.getvalue() == shown


@pytest.mark.parametrize(
    "documented",
    [FuzzyRDD, anderson_rubin_test, cragg_donald_statistic, mccrary_density_test],
    ids=lambda documented: documented.__name__,
)
def test_docstring_example_prints_what_the_docstring_shows(documented):
    (example,) = doctest.DocTestFinder(recurse=False).find(documented, globs={})
    result = doctest.DocTestRunner().run(example)
    assert result.attempted > 0
    assert result.failed == 0
