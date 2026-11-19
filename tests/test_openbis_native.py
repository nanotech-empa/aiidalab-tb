"""App handoff uses original native identities, never a replacement local result."""
from types import SimpleNamespace
import ipywidgets as ipw
import pytest
pytest.importorskip("aiida_openbis", reason="Optional shared exporter; paired integration tests run with both candidates installed")
from aiidalab_tb.openbis import OpenbisExportPanel,snapshot_arguments


def app():
    return SimpleNamespace(_state={'signature':'same','remote_result':({'status':'completed'},{}),
                                 'model_job_uuid':'original-model'},_make_signature=lambda:'same')


def test_native_prepare_uses_original_model_and_shared_review(monkeypatch):
    import aiida_openbis.export as exporter
    import aiida_openbis.snapshots as snapshots
    calls=[]
    monkeypatch.setattr(exporter,'plan_export',lambda uuid:calls.append(('plan',uuid)))
    monkeypatch.setattr(exporter,'make_export_widget',lambda uuid:ipw.HTML('common review '+uuid))
    def forbidden(**kwargs):pytest.fail('A native job must not become a local snapshot')
    monkeypatch.setattr(snapshots,'save_snapshot',forbidden)
    panel=OpenbisExportPanel(app());panel._record_and_review()
    assert calls==[('plan','original-model')]
    assert panel.source_uuid=='original-model' and len(panel.body.children)==1
    assert 'Original native model' in panel.status.value and 'Nothing has been published' in panel.status.value
    panel._record_and_review();assert panel.source_uuid=='original-model'
    panel.close()


def test_native_snapshot_and_stale_model_rejected(monkeypatch):
    import aiida_openbis.export as exporter
    a=app()
    with pytest.raises(ValueError,match='original AiiDA'):snapshot_arguments(a)
    a._state['signature']='old'
    def forbidden(uuid):pytest.fail('A stale draft must not open a review')
    monkeypatch.setattr(exporter,'make_export_widget',forbidden)
    panel=OpenbisExportPanel(a);panel._record_and_review()
    assert panel.source_uuid is None and not panel.body.children
    panel.close()


def test_native_derived_result_keeps_its_own_original_uuid(monkeypatch):
    import aiida_openbis.export as exporter
    calls = []
    a = app()
    a._state['native_result_uuid'] = 'native-wannier'
    monkeypatch.setattr(exporter, 'plan_export', lambda uuid: calls.append(uuid))
    monkeypatch.setattr(exporter, 'make_export_widget', lambda uuid: ipw.HTML(uuid))
    panel = OpenbisExportPanel(a)
    panel._record_and_review()
    assert calls == ['native-wannier'] and panel.source_uuid == 'native-wannier'
    panel.close()
