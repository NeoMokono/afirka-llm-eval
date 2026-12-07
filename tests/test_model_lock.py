import re

import pytest

from eval.models import locked_revision


def test_lock_resolves_requested_and_redirected_ids():
    a = locked_revision("McGill-NLP/AfriqueQwen3.5-4B-Instruct-v2")
    assert re.fullmatch(r"[0-9a-f]{40}", a)
    assert locked_revision("McGill-NLP/AfriqueQwen3.5-4B-Instruct-v1", a) == a


def test_lock_rejects_conflicting_or_unpinned():
    with pytest.raises(ValueError, match="conflicts"):
        locked_revision("google/gemma-4-E2B-it", "0" * 40)
    with pytest.raises(ValueError, match="not pinned"):
        locked_revision("someone/unpinned-model")
