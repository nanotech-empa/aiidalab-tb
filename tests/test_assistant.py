"""Geometry chat tools exercise the real import widgets with isolated storage."""

import json

import ipywidgets as ipw
import numpy as np
import pytest
from aiida.tools.pytest_fixtures.configuration import (  # noqa: F401
    aiida_config_factory,
    aiida_profile_factory,
)
from ase import Atoms

from aiidalab_tb import assistant, widgets

CDXML = """<CDXML BondLength="10"><page>
<fragment id="f1"><n id="1" p="0 0" Element="6"/>
<n id="2" p="10 0" Element="6"/><b id="b1" B="1" E="2" Order="1"/></fragment>
<fragment id="f2"><n id="3" p="100 0" Element="6"/>
<n id="4" p="110 0" Element="6"/><n id="5" p="120 0" Element="6"/>
<b id="b2" B="3" E="4" Order="1"/><b id="b3" B="4" E="5" Order="1"/></fragment>
</page></CDXML>"""
XYZ = "2\ncarbon pair\nC 0 0 0\nC 1.42 0 0\n"


@pytest.fixture(scope="module")
def profile(aiida_config_factory, aiida_profile_factory, tmp_path_factory):  # noqa: F811
    with aiida_config_factory(tmp_path_factory.mktemp("tb-imports")) as config:
        with aiida_profile_factory(config) as loaded:
            yield loaded


@pytest.fixture
def gui(profile, monkeypatch):
    from aiidalab_ai_assistant.tools import ToolRegistry

    monkeypatch.setattr(assistant, "create_panel", lambda _: ipw.HTML("Test chat"))
    app = widgets.TightBindingApp()
    adapter = assistant.make_adapter(app)
    registry = ToolRegistry()
    adapter.register(registry)
    yield app, adapter, registry
    for importer in app.structure_selector.assistant_importers.values():
        importer.close()
    app.structure_selector.close()
    app.close()


def edit(registry, name, **args):
    revision = registry.call("app_get_state", {})["revision"]
    result = registry.call(name, {**args, "expected_revision": revision})
    assert "error" not in result, result
    json.dumps(result, allow_nan=False)
    return result


def test_cdxml_upload_select_create_matches_existing_widget(gui):
    from aiidalab_widgets_empa import CdxmlUploadWidget

    app, adapter, registry = gui
    initial = adapter.context()
    assert initial["context"]["structure_imports"] == ["file", "database", "cdxml"]
    assert not initial["context"]["cdxml"]["uploaded"]
    assert not any("smiles" in name for name in registry.tools)
    uploaded = edit(
        registry, "pythtb_import_structure", filename="drawing.cdxml", content=CDXML
    )
    assert uploaded["state"]["context"]["cdxml"]["filename"] == "drawing.cdxml"
    assert app.structure_selector.structure is None
    assert len(uploaded["state"]["context"]["cdxml"]["choices"]) == 2
    edit(registry, "app_update_draft", fields={"cdxml_structure": 1})
    result = edit(registry, "pythtb_cdxml_action", action="create_model")
    assert not result["calculation_run"]
    assert not result["state"]["context"]["result_current"]
    expected = CdxmlUploadWidget()
    try:
        expected._on_file_upload(
            {"new": ({"name": "drawing.cdxml", "content": CDXML.encode()},)}
        )
        expected.structure_selector.value = 1
        expected._on_button_click()
        actual = app.structure_selector.structure
        assert list(actual.symbols).count("C") == 3
        np.testing.assert_allclose(actual.positions, expected.structure.positions)
        np.testing.assert_allclose(actual.cell, expected.structure.cell)
        np.testing.assert_array_equal(actual.pbc, expected.structure.pbc)
    finally:
        expected.close()
    before = adapter.context()["revision"]
    app.structure_selector.assistant_importers["cdxml"].structure_selector.value = 0
    stale = registry.call(
        "pythtb_cdxml_action", {"action": "create_model", "expected_revision": before}
    )
    assert "visible form changed" in stale["error"]
    assert app.structure_selector.structure is None
    edit(registry, "pythtb_cdxml_action", action="create_model")
    assert list(app.structure_selector.structure.symbols).count("C") == 2


def test_gui_uploaded_cdxml_can_be_created_from_chat(gui):
    app, adapter, registry = gui
    cdxml = app.structure_selector.assistant_importers["cdxml"]
    cdxml._on_file_upload({"new": ({"name": "gui.cdxml", "content": CDXML.encode()},)})
    assert adapter.context()["context"]["cdxml"]["uploaded"]
    edit(registry, "pythtb_cdxml_action", action="create_model")
    assert app.structure_selector.structure is not None


def test_xyz_import_pbc_and_failed_import_preserve_source(gui):
    app, adapter, registry = gui
    loaded = edit(registry, "pythtb_import_structure", filename="pair.xyz", content=XYZ)
    source = app.structure_selector.structure.copy()
    assert loaded["state"]["context"]["formula"] == "C2"
    # Same auxiliary cell policy as the standard GUI importer.
    np.testing.assert_allclose(source.cell.lengths(), [11.42, 10, 10])
    old_revision = loaded["state"]["revision"]
    edit(registry, "app_update_draft", fields={"pbc_a": True})
    assert adapter.context()["context"]["periodic"] == [True, False, False]
    np.testing.assert_array_equal(app.structure_selector.structure.pbc, source.pbc)
    stale = registry.call(
        "pythtb_import_structure",
        {
            "filename": "pair.xyz",
            "content": XYZ,
            "expected_revision": old_revision,
        },
    )
    assert "visible form changed" in stale["error"]
    for filename, content in [
        ("../pair.xyz", XYZ),
        ("input.py", "print('bad')"),
        ("pair.xyz", "invalid"),
        ("pair.xyz", XYZ + XYZ),
    ]:
        result = registry.call(
            "pythtb_import_structure",
            {
                "filename": filename,
                "content": content,
                "expected_revision": adapter.context()["revision"],
            },
        )
        assert "error" in result
        np.testing.assert_allclose(
            app.structure_selector.structure.positions, source.positions
        )


def test_database_search_load_and_review_invalidation(gui):
    from aiida import orm

    app, adapter, registry = gui
    node = orm.StructureData(
        ase=Atoms(
            "C2",
            positions=[[0, 0, 0], [1.42, 0, 0]],
            cell=[4, 8, 9],
            pbc=[True, False, False],
        )
    )
    node.label = "geometry-tool fixture"
    node.store()
    uuid, attributes = node.uuid, node.base.attributes.all
    del node
    found = registry.call(
        "pythtb_search_structures", {"query": "geometry-tool", "limit": 1}
    )
    assert found["items"][0]["uuid"] == uuid
    loaded = edit(registry, "pythtb_load_structure", identifier=uuid)
    assert loaded["source_uuid"] == uuid
    assert loaded["state"]["context"]["periodic"] == [True, False, False]
    edit(registry, "app_review_action", action="calculate_bands_or_levels")
    assert adapter._review is not None
    edit(registry, "pythtb_import_structure", filename="pair.xyz", content=XYZ)
    assert adapter._review is None
    assert orm.load_node(uuid).base.attributes.all == attributes
    # Reject non-structure nodes without clearing the current geometry.
    wrong = orm.Int(1).store()
    wrong_uuid = wrong.uuid
    del wrong
    before = adapter.context()["context"]["structure_digest"]
    rejected = registry.call(
        "pythtb_load_structure",
        {
            "identifier": wrong_uuid,
            "expected_revision": adapter.context()["revision"],
        },
    )
    assert "StructureData or CifData" in rejected["error"]
    assert adapter.context()["context"]["structure_digest"] == before


def test_cif_file_and_database_import(gui):
    from aiida import orm

    app, adapter, registry = gui
    node = orm.CifData(ase=Atoms("C", positions=[[0, 0, 0]], cell=[4, 5, 6], pbc=True))
    node.label = "cif-tool fixture"
    node.store()
    uuid, content = node.uuid, node.get_content()
    expected = node.get_ase()
    del node
    result = edit(
        registry, "pythtb_import_structure", filename="cell.cif", content=content
    )
    assert result["state"]["context"]["formula"] == "C"
    np.testing.assert_allclose(app.structure_selector.structure.cell, expected.cell)
    found = registry.call("pythtb_search_structures", {"query": "cif-tool"})
    assert found["items"][0]["uuid"] == uuid
    edit(registry, "pythtb_load_structure", identifier=uuid)
    np.testing.assert_allclose(app.structure_selector.structure.cell, expected.cell)


def test_cdxml_failure_never_claims_a_created_model(gui):
    app, adapter, registry = gui
    edit(
        registry, "pythtb_import_structure", filename="broken.cdxml", content="<broken>"
    )
    result = registry.call(
        "pythtb_cdxml_action",
        {
            "action": "create_model",
            "expected_revision": adapter.context()["revision"],
        },
    )
    assert "error" in result
    assert app.structure_selector.structure is None


def test_chat_reads_exact_ring_connectivity_without_solving(gui, monkeypatch):
    from ase.build import molecule

    app, adapter, registry = gui
    app.structure_selector.input_structure = molecule("C6H6")
    for checkbox in app.pbc_checkboxes:
        checkbox.value = False
    monkeypatch.setattr(app, "_on_plot_bands", lambda: pytest.fail("Must not solve"))
    before = adapter.context()["revision"]
    result = registry.call("pythtb_inspect_connectivity", {"max_bonds": 2})
    assert "error" not in result, result
    assert result["carbon_sites"] == 6
    assert result["bond_count"] == 6
    assert result["shells"][0]["coordination_min"] == 2
    assert result["shells"][0]["coordination_max"] == 2
    assert result["finite_connected_components"] == 1
    assert result["bonds_truncated"] and len(result["bonds"]) == 2
    assert not result["calculation_run"]
    assert result["revision"] == before == adapter.context()["revision"]
    app.t_text.value = "0"
    inactive = registry.call("pythtb_inspect_connectivity", {})
    assert inactive["finite_connected_components"] == 6
    assert not inactive["shells"][0]["active"]


def test_connectivity_rechecks_geometry_and_periodicity(gui):
    app, adapter, registry = gui
    assert "error" in registry.call("pythtb_inspect_connectivity", {})
    edit(registry, "pythtb_import_structure", filename="pair.xyz", content=XYZ)
    finite = registry.call("pythtb_inspect_connectivity", {})
    assert finite["carbon_sites"] == 2 and finite["finite_connected_components"] == 1
    edit(registry, "app_update_draft", fields={"pbc_a": True})
    periodic = registry.call("pythtb_inspect_connectivity", {})
    assert periodic["periodic"] and periodic["finite_connected_components"] is None
    assert periodic["revision"] != finite["revision"]


def test_shared_editor_changes_real_selector_without_solving(gui, monkeypatch):
    app, adapter, registry = gui
    app.structure_selector.input_structure = Atoms("CCC", positions=[[0, 0, 0], [-.7, 1.21, 0], [-.7, -1.21, 0]])
    monkeypatch.setattr(app, "_on_plot_bands", lambda: pytest.fail("Draft edit must not solve"))
    state = registry.call("structure_editor_inspect", {})
    preview = registry.call("structure_editor_preview", {
        "operation": "add", "indices": [1], "group": "Methylene =CH2",
        "direction": [1, 0, 0], "expected_revision": state["revision"],
    })
    assert "error" not in preview, preview
    assert len(app.structure_selector.structure) == 3
    adapter._review = ("calculate_bands_or_levels", adapter.context()["revision"])
    result = registry.call("structure_editor_apply", {
        "preview_id": preview["preview_id"], "expected_revision": state["revision"],
    })
    assert "error" not in result, result
    assert len(app.structure_selector.structure) == 6
    assert adapter._review is None
    atoms = app.structure_selector.structure
    pair = atoms.positions[-1] - atoms.positions[-2]
    assert abs(pair[1]) < 1e-10
    assert np.allclose(app.structure_selector.viewer.structure.positions, atoms.positions)
    restored = registry.call("structure_editor_undo", {"expected_revision": result["revision"]})
    assert "error" not in restored and len(app.structure_selector.structure) == 3
