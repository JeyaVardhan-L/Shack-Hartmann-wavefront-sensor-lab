from shwfs_lab.config import SystemConfig


def test_derived_quantities():
    cfg = SystemConfig(D=2.0, n_subaps=10, frame_rate=500.0)
    assert cfg.subap_size == 0.2
    assert cfg.dt == 0.002


def test_with_copies():
    cfg = SystemConfig()
    cfg2 = cfg.with_(r0=0.05)
    assert cfg2.r0 == 0.05 and cfg.r0 == 0.10
