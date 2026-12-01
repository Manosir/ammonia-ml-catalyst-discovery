from pathlib import Path

import numpy as np
import pytest

from ammonia_ai.adsorbates import ADSORBATE_METADATA_COLUMNS, metadata_for
from ammonia_ai.features.adsorbate import _adsorbate_indices



def test_all_six_adsorbates_have_seven_metadata_fields():
    for name in ("N", "N2", "NH", "NH2", "NH3", "H"):
        metadata = metadata_for(name)
        assert len(ADSORBATE_METADATA_COLUMNS) == 7
        assert all(getattr(metadata, field) is not None for field in ADSORBATE_METADATA_COLUMNS)


def test_unknown_adsorbate_is_rejected():
    with pytest.raises(ValueError):
        metadata_for("NO")


def test_oc20_archive_ids_are_distinct():
    from ammonia_ai.adsorbates import OC20_ARCHIVES

    assert {record.archive_id for record in OC20_ARCHIVES.values()} == {69, 71, 72, 74, 77, 1}


@pytest.mark.parametrize("name, expected_h", [("N", 0), ("N2", 0), ("NH", 1), ("NH2", 2), ("NH3", 3), ("H", 1)])
def test_hydrogen_count(name, expected_h):
    assert metadata_for(name).n_adsorbate_H == expected_h


def test_h_adsorbate_metadata():
    metadata = metadata_for("H")
    assert metadata.adsorbate_formula == "H"
    assert metadata.adsorbate_class == "hydrogen_atom"
    assert metadata.n_adsorbate_N == 0
    assert metadata.n_adsorbate_H == 1
    assert metadata.adsorbate_mass == 1.008
    assert metadata.binding_atom == "H"
    assert metadata.adsorbate_atom_count == 1


def test_adsorbate_indices_fallback_for_tagless_h():
    """
    Test _adsorbate_indices fallback when no OC20 tags are present (tagless H structure).

    The fallback should return the last H atom as the binding site for H adsorbate,
    and should NOT duplicate indices (each atom index should appear at most once).
    """
    # Create a mock atoms object without tags (tagless)
    class MockAtoms:
        def get_chemical_symbols(self):
            # Fe surface (indices 0, 1) with H adsorbate (index 2)
            return np.array(["Fe", "Fe", "H"])

        def get_tags(self):
            # All tags are 0 (no adsorbate tag 2)
            return np.array([0, 0, 0])

    metadata = metadata_for("H")
    atoms = MockAtoms()

    indices = _adsorbate_indices(atoms, metadata)

    # Should return the H atom index (index 2)
    assert indices == [2], f"Expected [2], got {indices}"

    # No duplicate indices
    assert len(indices) == len(set(indices)), "Duplicate indices found in fallback result"


def test_adsorbate_indices_fallback_for_tagless_n2():
    """
    Test _adsorbate_indices fallback when no OC20 tags are present for N2 adsorbate.

    The fallback should return the last two N atoms (binding atoms) for N2.
    """
    class MockAtoms:
        def get_chemical_symbols(self):
            # Fe surface (indices 0, 1) with N2 adsorbate (indices 2, 3)
            return np.array(["Fe", "Fe", "N", "N"])

        def get_tags(self):
            return np.array([0, 0, 0, 0])

    metadata = metadata_for("N2")
    atoms = MockAtoms()

    indices = _adsorbate_indices(atoms, metadata)

    # Should return the two N atom indices (indices 2, 3)
    assert indices == [2, 3], f"Expected [2, 3], got {indices}"

    # No duplicate indices
    assert len(indices) == len(set(indices)), "Duplicate indices found in fallback result"
