from lmbench.hardware import detect_hardware


def test_detect_hardware_never_raises_and_is_sane():
    hw = detect_hardware()
    assert hw.ram_total_gb > 0
    assert hw.cpu
    assert isinstance(hw.gpus, list)   # empty is fine without NVIDIA
    assert "ram_total_gb" in hw.to_dict()
