"""Guard against silently changing a benchmark's protocol.

`template_id` is how results say which prompt/scoring they used, and `eval.compare` flags runs
whose protocols differ. That only works if the id changes whenever the prompt does. Each entry
pins the template id together with a hash of the rendered prompt for a fixed synthetic example. If
this test fails you changed a prompt: bump `template_id` in the benchmark, then update the pin
here. Old results keep their old id and are then correctly reported as a different protocol.
"""

import hashlib

import pytest

from eval.benchmarks import get_benchmark

GOLDEN = {
    # benchmark: (template_id, shots, sha256(prompt)[:12])
    "afrimmlu": ("afrimmlu-v1", 2, "11555f1cc683"),
    "afrixnli": ("afrixnli-v1", 2, "7b4bb045b8a5"),
    "flores200_en2x": ("flores200-v1", 2, "bc9e653c3848"),
    "flores200_x2en": ("flores200-v1", 0, "277587e7e66f"),
    "afrimgsm": ("afrimgsm-v1", 3, "4e6bd71ecbac"),
    "belebele": ("belebele-v1", 0, "47d0cd1c1721"),
    "injongo_intent": ("injongo-intent-v1", 3, "827dad4ab2a3"),
    "injongo_slots": ("injongo-slots-v1", 3, "d77b4ecf1663"),
    "sib200": ("sib200-v1", 2, "4a5e18fbfe55"),
}


def digest(name, bench_cfg, data_root, shots):
    b = get_benchmark(name, bench_cfg, data_root, shots, seed=0)
    ex = b.load("zul")[1]
    return b.template_id, hashlib.sha256(b.request(ex).prompt.encode()).hexdigest()[:12]


CASES = [("afrimmlu", 2), ("afrixnli", 2), ("flores200_en2x", 2), ("flores200_x2en", 0), ("afrimgsm", 3),
         ("belebele", 0), ("injongo_intent", 3), ("injongo_slots", 3), ("sib200", 2)]


@pytest.mark.parametrize("name,shots", CASES)
def test_prompt_matches_its_pinned_template_id(name, shots, bench_cfg, data_root):
    template_id, h = digest(name, bench_cfg, data_root, shots)
    assert GOLDEN[name] == (template_id, shots, h), (
        f"{name}: rendered prompt or template_id changed (now {(template_id, shots, h)}). "
        "If the change is intended, bump the benchmark's template_id and update GOLDEN.")
