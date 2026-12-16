"""Cycle 168: coverage-gap tests for the new fail-closed branches.

The validators reject hostile payloads fail-closed; these tests pin
every rejection branch of _cache_profile_cell_valid (experiments) and
_valid_cache_profile (diffreports) plus the reporting section's
degraded paths, keeping the coverage gate above its rounding edge.
"""

import unittest


def _valid_cell():
    """Valid cell."""
    from model_protocol_lab.cacheprofile import candidate_cache_profile

    return candidate_cache_profile([[1, 2, 3], [1, 2, 4]])


class CellValidatorCoverageTests(unittest.TestCase):
    """Cell validator coverage tests."""

    def test_fail_closed_rejections(self):
        """Test fail closed rejections."""
        from model_protocol_lab import experiments

        valid = experiments._cache_profile_cell_valid
        self.assertTrue(valid(_valid_cell()))
        hostile_values = {
            "n": 10**400,
            # Block identity: valid cell has 0 == 0 - 0; 0 - 1 != 0.
            "distinct_block_prefixes": 1,
            # Cacheable tokens cannot exceed the token total.
            "cacheable_tokens": 99,
            # Duplicates cannot exceed the evaluable count.
            "n_duplicate_prompts": 99,
            # Mean must be positive when n_evaluable > 0.
            "mean_prompt_tokens": -1.0,
        }
        for key, value in hostile_values.items():
            broken = dict(_valid_cell())
            broken[key] = value
            self.assertFalse(valid(broken), key)
        broken = dict(_valid_cell())
        broken["mean_prompt_tokens"] = 0.0
        self.assertFalse(valid(broken))
        # achievable tokens exceeding the (shrunk) total also breaks the
        # cacheable <= total invariant via achievable_tokens identity.
        broken = dict(_valid_cell())
        broken["total_tokens"] = 0
        self.assertFalse(valid(broken))

    def test_producer_impossible_counts_rejected(self):
        """Counts no trie can produce are invalid, fractions or not.

        Movement review 2026-12-16: the shared cell validator
        checked fraction consistency but not the producer's count
        invariants -- distinct block prefixes beyond the shared
        prefixes, block-cacheable below twice the distinct count,
        cacheable below twice the shared count, a token total
        below the evaluable prompt count, a single duplicate
        prompt, duplicates without sharing, and nonzero counts on
        a zero-evaluable cell all validated.
        """
        from model_protocol_lab import experiments

        valid = experiments._cache_profile_cell_valid

        def cell(**overrides):
            base = {
                "n": 10,
                "n_evaluable": 10,
                "total_tokens": 100,
                "mean_prompt_tokens": 10.0,
                "cacheable_tokens": 50,
                "shared_prefixes": 1,
                "achievable_tokens": 49,
                "potential_token_fraction": 0.5,
                "achievable_token_fraction": 0.49,
                "block_cacheable_blocks": 5,
                "distinct_block_prefixes": 5,
                "achievable_blocks": 0,
                "potential_block_fraction": 0.05,
                "achievable_block_fraction": 0.0,
                "n_duplicate_prompts": 0,
            }
            base.update(overrides)
            return base

        # distinct (5) beyond shared (1); block-cacheable (5)
        # below twice the distinct count.
        self.assertFalse(valid(cell(), 1))
        # cacheable (4) below twice the shared count (3).
        self.assertFalse(
            valid(
                cell(
                    n=2,
                    n_evaluable=2,
                    total_tokens=6,
                    mean_prompt_tokens=3.0,
                    cacheable_tokens=4,
                    shared_prefixes=3,
                    achievable_tokens=1,
                    potential_token_fraction=4 / 6,
                    achievable_token_fraction=1 / 6,
                    block_cacheable_blocks=0,
                    distinct_block_prefixes=0,
                    potential_block_fraction=0.0,
                ),
                1,
            )
        )
        # total below the evaluable count (each evaluable prompt
        # carries at least one token).
        self.assertFalse(
            valid(
                cell(
                    total_tokens=5,
                    mean_prompt_tokens=0.5,
                    cacheable_tokens=0,
                    shared_prefixes=0,
                    achievable_tokens=0,
                    potential_token_fraction=0.0,
                    achievable_token_fraction=0.0,
                    block_cacheable_blocks=0,
                    distinct_block_prefixes=0,
                    potential_block_fraction=0.0,
                ),
                1,
            )
        )
        # A single duplicate prompt: multiplicities of two or
        # more sum to zero or at least two.
        self.assertFalse(valid(cell(n_duplicate_prompts=1), 1))
        # Duplicates without any shared prefix.
        self.assertFalse(
            valid(
                cell(
                    n=4,
                    n_evaluable=4,
                    total_tokens=8,
                    mean_prompt_tokens=2.0,
                    cacheable_tokens=0,
                    shared_prefixes=0,
                    achievable_tokens=0,
                    potential_token_fraction=0.0,
                    achievable_token_fraction=0.0,
                    block_cacheable_blocks=0,
                    distinct_block_prefixes=0,
                    potential_block_fraction=0.0,
                    n_duplicate_prompts=4,
                ),
                1,
            )
        )
        # Zero-evaluable cell carrying nonzero counts.
        zero = cell(
            n=3,
            n_evaluable=0,
            total_tokens=100,
            mean_prompt_tokens=None,
            cacheable_tokens=50,
            shared_prefixes=0,
            achievable_tokens=50,
            potential_token_fraction=None,
            achievable_token_fraction=None,
            block_cacheable_blocks=0,
            distinct_block_prefixes=0,
            potential_block_fraction=None,
            achievable_block_fraction=None,
        )
        self.assertFalse(valid(zero, 1))

    def test_zero_cell_mean_branches(self):
        """Test zero cell mean branches."""
        from model_protocol_lab import experiments
        from model_protocol_lab.cacheprofile import candidate_cache_profile

        valid = experiments._cache_profile_cell_valid
        zero = candidate_cache_profile([])
        self.assertTrue(valid(zero))
        broken = dict(zero)
        broken["mean_prompt_tokens"] = 3.0
        self.assertFalse(valid(broken))


class DiffValidatorCoverageTests(unittest.TestCase):
    """Diff validator coverage tests."""

    @staticmethod
    def _payload():
        """Payload."""
        from model_protocol_lab.cacheprofile import candidate_cache_profile

        return {
            "available": True,
            "block_size": 16,
            "n_observations": 2,
            "per_candidate": {
                "c": candidate_cache_profile([[1] * 32, [1] * 31 + [2]], block_size=16)
            },
            "most_sharable": ["c"],
            "least_sharable": ["c"],
            "sharability_gap": 0.0,
            "uniform": True,
            "excluded_candidates": [],
            "evaluable_mismatch": False,
        }

    def test_observation_recount_bounds_the_cells(self):
        """n_observations is at least the carried cells' total n.

        Movement review 2026-12-16: the diff reader validated
        n_observations as a nonnegative int but never recounted
        it against the per-candidate cells. The stage count
        covers rows outside the requested comparison too, so a
        larger count is producer-reachable (subset profiles);
        a count below the cells' own sum contradicts them.
        """
        from model_protocol_lab import diffreports

        payload = self._payload()
        payload["n_observations"] = 1
        self.assertFalse(diffreports._valid_cache_profile(payload))
        payload = self._payload()
        payload["n_observations"] = 999
        self.assertTrue(diffreports._valid_cache_profile(payload))

    def test_rejection_branches(self):
        """Test rejection branches."""
        from model_protocol_lab import diffreports
        from model_protocol_lab.cacheprofile import candidate_cache_profile

        valid = diffreports._valid_cache_profile
        self.assertTrue(valid(self._payload()))
        # achievable_blocks identity.
        p = self._payload()
        p["per_candidate"]["c"]["distinct_block_prefixes"] = 0
        self.assertFalse(valid(p))
        # cacheable > total.
        p = self._payload()
        p["per_candidate"]["c"]["cacheable_tokens"] = 10**9
        self.assertFalse(valid(p))
        # duplicates > n_evaluable.
        p = self._payload()
        p["per_candidate"]["c"]["n_duplicate_prompts"] = 99
        self.assertFalse(valid(p))
        # Zero-evaluable cell with a fraction set (None discipline).
        p = self._payload()
        p["per_candidate"]["c"] = candidate_cache_profile([])
        p["per_candidate"]["c"]["achievable_token_fraction"] = 0.0
        self.assertFalse(valid(p))
        # Zero-evaluable cell with a mean set.
        p = self._payload()
        p["per_candidate"]["c"] = candidate_cache_profile([])
        p["per_candidate"]["c"]["mean_prompt_tokens"] = 1.0
        self.assertFalse(valid(p))
        # Non-positive mean.
        p = self._payload()
        p["per_candidate"]["c"]["mean_prompt_tokens"] = 0.0
        self.assertFalse(valid(p))
        # Negative count (per-key fail-closed loop).
        p = self._payload()
        p["per_candidate"]["c"]["total_tokens"] = -1
        self.assertFalse(valid(p))
        # Non-integer count.
        p = self._payload()
        p["per_candidate"]["c"]["n_evaluable"] = "2"
        self.assertFalse(valid(p))
        # achievable_tokens identity at payload level.
        p = self._payload()
        p["per_candidate"]["c"]["achievable_tokens"] = 10**9
        self.assertFalse(valid(p))


class ReportingDegradedPathsTests(unittest.TestCase):
    """Reporting degraded paths tests."""

    @staticmethod
    def _section(payload):
        """Section."""
        from model_protocol_lab import reporting

        return reporting._cache_profile_section({"cache_profile": payload})

    @staticmethod
    def _base_payload(per_candidate, candidates=None):
        """Producer-built payload (the renderer validates, BH16-31)."""
        from model_protocol_lab.experiments import cache_profile_profile

        if type(per_candidate) is not dict:
            return {
                "available": True,
                "block_size": 16,
                "n_observations": 2,
                "per_candidate": per_candidate,
                "most_sharable": [],
                "least_sharable": [],
                "sharability_gap": None,
                "uniform": None,
                "excluded_candidates": [],
                "evaluable_mismatch": False,
            }
        names = candidates or tuple(per_candidate)
        stage = {
            "n_observations": sum(
                entry["n"] for entry in per_candidate.values() if type(entry) is dict
            ),
            "block_size": 16,
            "per_candidate": per_candidate,
        }
        payload = cache_profile_profile(names, stage)
        assert payload["available"] is True, payload
        return payload

    def test_non_dict_per_candidate(self):
        """Test non dict per candidate."""
        self.assertEqual(self._section(self._base_payload([1, 2])), "")

    def test_non_dict_entry_skipped(self):
        """A non-dict entry invalidates the payload (BH16-31).

        The renderer now gates on the diff validator, so a
        forged entry renders nothing instead of being skipped
        while its neighbours render as measurements.
        """
        from model_protocol_lab.cacheprofile import candidate_cache_profile

        cell = candidate_cache_profile([[1, 2], [1, 3]])
        payload = self._base_payload({"good": cell})
        payload["per_candidate"]["bad"] = [1, 2, 3]
        self.assertEqual(self._section(payload), "")

    def test_zero_evaluable_renders_na(self):
        """Test zero evaluable renders na."""
        from model_protocol_lab.cacheprofile import candidate_cache_profile

        html = self._section(self._base_payload({"c": candidate_cache_profile([])}))
        self.assertIn("n/a", html)

    def test_excluded_candidates_rendered(self):
        """Test excluded candidates rendered."""
        from model_protocol_lab.cacheprofile import candidate_cache_profile

        payload = self._base_payload({"c": candidate_cache_profile([])}, candidates=("c", "ghost"))
        html = self._section(payload)
        self.assertIn("ghost", html)


if __name__ == "__main__":
    unittest.main()
