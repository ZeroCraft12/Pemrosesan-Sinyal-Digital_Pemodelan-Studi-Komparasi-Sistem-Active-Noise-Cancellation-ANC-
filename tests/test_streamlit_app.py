"""Regression checks for scientific correctness and Streamlit result state."""
import importlib.util
from pathlib import Path

import numpy as np
import pytest
from streamlit.testing.v1 import AppTest

APP = Path(__file__).resolve().parents[1] / 'app' / 'streamlit_app.py'
spec = importlib.util.spec_from_file_location('anc_ui', APP)
ui = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ui)


def test_invalid_audio_is_not_encoded_as_silence():
    with pytest.raises(ValueError):
        ui.jadi_byte_wav(np.array([0.1, np.nan]), 16000)


def app():
    at = AppTest.from_file(str(APP), default_timeout=90).run()
    assert not at.exception
    return at


def test_phase_results_invalidated_when_method_changes():
    at = app()
    at.button(key='fail_sweep_btn').click().run()
    assert not at.exception
    at.selectbox(key='fail_method').select('NLMS').run()
    assert not at.exception
    assert any('berubah' in item.value.lower() for item in at.info)


def test_reference_adc_preserves_physical_target():
    at = app()
    at.slider(key='stress_phase').set_value(0)
    at.select_slider(key='stress_bits').set_value(4)
    at.button(key='fail_apply').click().run()
    assert not at.exception
    payload = at.session_state['fail_demo']
    stressed = payload[1]
    label = at.selectbox(key='fail_scenario').value
    original = ui.muat_skenario(ui.peta_skenario_tersedia()[label])
    np.testing.assert_array_equal(stressed['d'], original['d'])
    assert not np.array_equal(stressed['x'], original['x'])


def test_invalid_filter_bank_order_is_explained():
    at = app()
    for control in at.number_input:
        if control.label == 'Cutoff low (Hz)':
            control.set_value(1500)
        elif control.label == 'Cutoff high (Hz)':
            control.set_value(1000)
    at.run()
    assert not at.exception
    assert any('Cutoff low' in item.value for item in at.error)


def test_speech_sweep_matches_shared_evaluator():
    at = app()
    select = at.selectbox(key='fail_scenario')
    label = next(label for label in select.options if 'S3' in label)
    select.select(label)
    at.button(key='fail_sweep_btn').click().run()
    assert not at.exception
    frame = at.session_state['fail_sweep_data'][3]
    scenario = ui.muat_skenario(ui.peta_skenario_tersedia()[label])
    result = ui.jalankan_metode('FxLMS', {**scenario, 'h_s_hat': scenario['h_s']})
    expected = ui.evaluasi_hasil_anc(result, scenario)['noise_attenuation_db']
    assert frame.iloc[0]['attenuation_db'] == pytest.approx(expected)


def test_upload_content_change_hides_old_result(monkeypatch):
    import io
    import soundfile as sf

    def upload(freq):
        buffer = io.BytesIO()
        sf.write(buffer, 0.2 * np.sin(2 * np.pi * freq * np.arange(16000) / 16000),
                 16000, format='WAV')
        buffer.name = 'same-name.wav'
        return buffer

    selected = [upload(100)]
    monkeypatch.setattr(ui.st, 'file_uploader', lambda *args, **kwargs: selected[0])
    at = app()
    next(r for r in at.radio if r.label == 'Sumber sinyal').set_value('Upload WAV').run()
    at.button(key='live_run').click().run()
    assert not at.exception
    assert len(at.metric) >= 4
    selected[0] = upload(250)
    at.run()
    assert not at.exception
    assert all(m.label not in ('Redaman bising', 'ΔSNR') for m in at.metric)
    assert any('Parameter berubah' in item.value for item in at.info)
    selected[0] = None
    at.run()
    assert not at.exception
    assert any('Unggah WAV sebelum' in item.value for item in at.info)


def test_divergent_result_has_no_after_audio_download():
    at = app()
    at.selectbox(key='live_method').select('NLMS').run()
    at.button(key='live_run').click().run()
    assert not at.exception
    assert at.session_state['live_payload'][2]['diverged']
    assert any('Audio hasil dan unduhan dinonaktifkan' in item.value for item in at.warning)
    assert not any(item.proto.label == 'Unduh After WAV' for item in at.get('download_button'))


def test_comparison_audio_can_select_another_method():
    at = app()
    at.button(key='multi_run').click().run()
    assert not at.exception
    picker = at.selectbox(key='multi_audio_method')
    picker.select(picker.options[1]).run()
    assert not at.exception
    assert any(item.proto.label == 'Unduh After WAV' for item in at.get('download_button'))
    assert any(item.proto.label == 'Unduh perbandingan CSV' for item in at.get('download_button'))


def test_stress_result_hidden_after_parameter_change():
    at = app()
    at.button(key='fail_apply').click().run()
    assert not at.exception
    at.slider(key='stress_delay').set_value(5).run()
    assert not at.exception
    assert any(
        'Parameter berubah' in item.value and 'Terapkan stress' in item.value
        for item in at.info
    )


@pytest.mark.parametrize('method', ['Static-FIR-Bandstop', 'Static-IIR-Bandstop'])
def test_static_method_controls_and_t90(method):
    at = app()
    at.selectbox(key='live_method').select(method).run()
    assert not at.exception
    at.button(key='live_run').click().run()
    assert not at.exception
    assert next(m.value for m in at.metric if m.label == 'T90') == 'Tidak berlaku'


def test_invalid_vss_bounds_are_explained():
    at = app()
    at.selectbox(key='live_method').select('Robust-VSS-Leaky-FxLMS').run()
    for item in at.number_input:
        if item.label == 'μ maksimum':
            item.set_value(0.001)
        elif item.label == 'μ minimum':
            item.set_value(0.01)
    at.run()
    assert not at.exception
    assert any('μ minimum' in item.value for item in at.error)


def test_speech_noise_mix_preserves_contract_and_snr():
    n = ui.config.N_SAMPLES
    t = np.arange(n) / ui.config.FS
    speech = 0.6 * np.sin(2 * np.pi * 500 * t)
    noise = 0.8 * np.sin(2 * np.pi * 130 * t)
    reference = {'h_p': np.array([1.0, 0.5]), 'h_s': np.array([1.0]), 'name': 'test'}
    result = ui.buat_skenario_ucapan_bising(speech, noise, reference, -5.0)
    physical_noise = ui.terapkan_lintasan_akustik(result['x'], result['h_p'])
    np.testing.assert_allclose(result['d'], result['s'] + physical_noise)
    actual_snr = 10 * np.log10(np.sum(result['s']**2) / np.sum(physical_noise**2))
    assert actual_snr == pytest.approx(-5.0)
    assert max(np.max(np.abs(result[k])) for k in ('s', 'x', 'd')) <= ui.config.PEAK_NORM + 1e-12
    np.testing.assert_array_equal(speech, 0.6 * np.sin(2 * np.pi * 500 * t))


@pytest.mark.parametrize('bad', [0.0, np.nan, np.inf])
def test_speech_noise_rejects_invalid_sources(bad):
    good = np.ones(ui.config.N_SAMPLES)
    invalid = np.full(ui.config.N_SAMPLES, bad)
    reference = {'h_p': np.array([1.0]), 'h_s': np.array([1.0]), 'name': 'test'}
    for speech, noise in [(good, invalid), (invalid, good)]:
        with pytest.raises(ValueError):
            ui.buat_skenario_ucapan_bising(speech, noise, reference, 0.0)


def wav_upload(freq, seconds=1):
    import io
    import soundfile as sf
    buffer = io.BytesIO()
    sf.write(buffer, 0.2 * np.sin(2 * np.pi * freq * np.arange(int(16000 * seconds)) / 16000),
             16000, format='WAV', subtype='FLOAT')
    buffer.name = f'{freq}.wav'
    return buffer


def test_short_speech_is_not_repeated():
    speech = ui.muat_wav_campuran(wav_upload(500), ucapan=True)
    assert speech.shape == (ui.config.N_SAMPLES,)
    assert np.max(np.abs(speech[16000:])) < 1e-6
    assert np.max(np.abs(speech[:16000])) > 0.1


@pytest.mark.parametrize('noise_source', ['Bising dari preset', 'Upload bising WAV'])
def test_speech_noise_ui_run_and_invalidation(monkeypatch, noise_source):
    uploads = {'mix_speech': wav_upload(500, 10), 'mix_noise': wav_upload(130, 10)}
    monkeypatch.setattr(ui.st, 'file_uploader', lambda *args, **kwargs: uploads.get(kwargs.get('key')))
    at = app()
    next(r for r in at.radio if r.label == 'Sumber sinyal').set_value('Ucapan + bising').run()
    at.radio(key='mix_noise_source').set_value(noise_source).run()
    at.button(key='live_run').click().run()
    assert not at.exception
    _, scenario, result, metrics = at.session_state['live_payload']
    assert np.sum(scenario['s']**2) > 0
    assert metrics['snr_in_db'] == 0
    assert np.isfinite(metrics['delta_snr_db'])
    assert not result['diverged']
    np.testing.assert_allclose(scenario['d'], scenario['s'] +
                               ui.terapkan_lintasan_akustik(scenario['x'], scenario['h_p']))
    assert any(d.proto.label == 'Unduh After WAV' for d in at.get('download_button'))
    at.slider(key='mix_snr').set_value(-5).run()
    assert not at.exception
    assert any('Parameter berubah' in item.value for item in at.info)
    at.button(key='live_run').click().run()
    uploads['mix_speech' if noise_source == 'Bising dari preset' else 'mix_noise'] = wav_upload(700, 10)
    at.run()
    assert not at.exception
    assert any('Parameter berubah' in item.value for item in at.info)


def test_speech_noise_requires_speech_file():
    at = app()
    next(r for r in at.radio if r.label == 'Sumber sinyal').set_value('Ucapan + bising').run()
    assert not at.exception
    assert any('Unggah ucapan dan lengkapi' in item.value for item in at.info)
    assert not any(b.key == 'live_run' for b in at.button)
