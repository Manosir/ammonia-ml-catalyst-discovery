"""Identifier normalisation, metadata validation and helper functions of the screening-v3 schema."""

import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "src"))

from ammonia_ai import schema as S  # noqa: E402


def metadata(**overrides) -> pd.DataFrame:
    data = {
        "system_id": ["random1", "random2"],
        "bulk_mpid": ["mp-1", "mp-2"],
        "bulk_symbols": ["Fe", "Ru"],
        "bulk_reduced_formula": ["Fe", "Ru"],
        "ads_id": [4, 4],
        "adsorbate": ["N", "N"],
        "mapping_adsorbate": ["N", "N"],
        "miller_index": ["(1, 1, 0)", "(0, 0, 1)"],
        "shift": [0.0, 0.25],
    }
    data.update(overrides)
    return pd.DataFrame(data)


def test_schema_constants_follow_the_screening_regime() -> None:
    assert S.SCHEMA_VERSION.startswith("screening-v4-")
    assert S.TARGET_COLUMN == "adsorption_energy_eV"
    assert not hasattr(S, "FEATURE_COLUMNS")  # the old leaky list must not come back


def test_group_keys_are_declared_and_required() -> None:
    assert {"bulk_mpid", "bulk_reduced_formula", "bulk_chemsys"} <= set(S.GROUP_KEYS)
    assert {"bulk_mpid", "bulk_reduced_formula"} <= set(S.METADATA_COLUMNS)


def test_legacy_sid_is_normalized() -> None:
    result = S.normalize_system_id_column(pd.DataFrame({"sid": ["random1.extxyz.xz"], "value": [1]}))
    assert list(result["system_id"]) == ["random1"] and "sid" not in result.columns


def test_system_id_and_sid_conflict_is_rejected() -> None:
    with pytest.raises(ValueError, match="conflicting"):
        S.normalize_system_id_column(pd.DataFrame({"system_id": ["random1"], "sid": ["random2"], "value": [1]}))


def test_duplicate_system_ids_are_rejected() -> None:
    with pytest.raises(ValueError, match="duplicate"):
        S.normalize_system_id_column(pd.DataFrame({"system_id": ["random1", "random1"]}))


def test_complete_metadata_is_accepted() -> None:
    assert list(S.validate_metadata_frame(metadata())["system_id"]) == ["random1", "random2"]


@pytest.mark.parametrize("column", list(S.METADATA_COLUMNS))
def test_each_required_metadata_column_is_enforced(column) -> None:
    with pytest.raises(ValueError, match=column):
        S.validate_metadata_frame(metadata().drop(columns=[column]))


def test_mapping_adsorbate_disagreement_is_rejected() -> None:
    with pytest.raises(ValueError, match="mapping"):
        S.validate_metadata_frame(metadata(mapping_adsorbate=["N", "N2"]))


def test_reduced_formula_and_chemical_system() -> None:
    assert S.reduced_formula("Fe") == S.reduced_formula("Fe2") == "Fe"
    assert S.reduced_formula("Sc2Ni2Ga4") == "Ga2NiSc"
    assert S.chemical_system("Sc2Ni2Ga4") == "Ga-Ni-Sc"
    assert S.chemical_system("Fe") == S.chemical_system("Fe2") == "Fe"


def test_adsorbate_counts() -> None:
    assert S.adsorbate_counts("NH3") == (1, 3) and S.adsorbate_counts("N2") == (2, 0) and S.adsorbate_counts("nh") == (1, 1)
    assert S.adsorbate_counts("H") == (0, 1) and S.adsorbate_counts("h") == (0, 1)
    with pytest.raises(KeyError):
        S.adsorbate_counts("CO")


def test_model_must_match_the_contract() -> None:
    class Model:
        n_features_in_ = len(S.SCREENING_FEATURES)

    manifest = {"schema_version": S.SCHEMA_VERSION, "feature_columns": list(S.SCREENING_FEATURES)}
    S.assert_model_matches_schema(Model(), manifest)
    Model.n_features_in_ = 16
    with pytest.raises(ValueError):
        S.assert_model_matches_schema(Model(), manifest)
    with pytest.raises(ValueError):
        S.assert_model_matches_schema(Model(), {**manifest, "schema_version": "screening-v2-old"})


def test_model_feature_count_reads_estimator_and_pipeline_step() -> None:
    class Estimator:
        n_features_in_ = 5

    class Step:
        n_features_in_ = 5

    class Pipeline:
        named_steps = {"model": Step()}

    assert S.model_feature_count(Estimator()) == 5 and S.model_feature_count(Pipeline()) == 5


def test_feature_registry_csv_matches_schema_constants() -> None:
    """Verify that the feature registry CSV has the correct names and roles from schema."""
    registry = S.load_feature_registry()
    names = set(registry["name"])
    roles = dict(zip(registry["name"], registry["role"]))

    # All screening features must be present with role "feature"
    for name in S.SCREENING_FEATURES:
        assert name in names, f"screening feature {name!r} missing from registry"
        assert roles[name] == "feature", f"screening feature {name!r} has role {roles[name]!r}, expected 'feature'"

    # All experimental features must be present with role "experimental"
    for name in S.EXPERIMENTAL_FEATURES:
        assert name in names, f"experimental feature {name!r} missing from registry"
        assert roles[name] == "experimental", f"experimental feature {name!r} has role {roles[name]!r}, expected 'experimental'"

    # All audit columns must be present with correct roles
    for name in S.AUDIT_COLUMNS:
        assert name in names, f"audit column {name!r} missing from registry"
        expected_role = "target" if name == "official_adsorption_energy_eV" else ("label_filter" if name == "anomaly" else "excluded")
        assert roles[name] == expected_role, f"audit column {name!r} has role {roles[name]!r}, expected {expected_role!r}"

    # All structure pass audit columns must be present with role "excluded"
    for name in S.STRUCTURE_PASS_AUDIT_COLUMNS:
        assert name in names, f"structure pass audit column {name!r} missing from registry"
        assert roles[name] == "excluded", f"structure pass audit column {name!r} has role {roles[name]!r}, expected 'excluded'"

    # All target columns must be present with role "target"
    for name in S.TARGET_COLUMNS:
        assert name in names, f"target column {name!r} missing from registry"
        assert roles[name] == "target", f"target column {name!r} has role {roles[name]!r}, expected 'target'"

    # All identifier columns must be present with role "identifier"
    for name in S.IDENTIFIER_COLUMNS:
        assert name in names, f"identifier column {name!r} missing from registry"
        assert roles[name] == "identifier", f"identifier column {name!r} has role {roles[name]!r}, expected 'identifier'"

    # All group keys must be present with role "group_key"
    for name in S.GROUP_KEYS:
        assert name in names, f"group key {name!r} missing from registry"
        assert roles[name] == "group_key", f"group key {name!r} has role {roles[name]!r}, expected 'group_key'"

    # All input context columns must be present with role "context"
    for name in S.INPUT_CONTEXT_COLUMNS:
        assert name in names, f"input context column {name!r} missing from registry"
        assert roles[name] == "context", f"input context column {name!r} has role {roles[name]!r}, expected 'context'"

    # Legacy Stage-1 features must be present with role "excluded"
    for name in S.LEGACY_FEATURES:
        assert name in names, f"legacy feature {name!r} missing from registry"
        assert roles[name] == "excluded", f"legacy feature {name!r} has role {roles[name]!r}, expected 'excluded'"

    # No extra rows beyond what's in schema (registry should match exactly)
    expected_names = (
        set(S.SCREENING_FEATURES)
        | set(S.EXPERIMENTAL_FEATURES)
        | set(S.AUDIT_COLUMNS)
        | set(S.STRUCTURE_PASS_AUDIT_COLUMNS)
        | set(S.TARGET_COLUMNS)
        | set(S.IDENTIFIER_COLUMNS)
        | set(S.GROUP_KEYS)
        | set(S.INPUT_CONTEXT_COLUMNS)
        | set(S.LEGACY_FEATURES)
    )
    extra = names - expected_names
    assert not extra, f"registry contains unexpected names: {sorted(extra)}"
