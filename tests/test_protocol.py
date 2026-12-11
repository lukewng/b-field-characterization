from coldions.protocol import AcquisitionFooter, ProbeSample, parse_line


def test_firmware_json_raw_counts():
    s = parse_line('{"k": 3, "t_us": 1234, "raw": [-12, 40, 3301], "ovf": 0}')
    assert isinstance(s, ProbeSample)
    assert (s.bx, s.by, s.bz) == (-12 * 0.15, 40 * 0.15, 3301 * 0.15)
    assert s.seq == 3 and not s.overflow


def test_legacy_compact_line_with_negative_component():
    # This exact line was rejected by the original regex (see legacy/README.md).
    s = parse_line("T25.25x-1y10z49")
    assert s == ProbeSample(-1.0, 10.0, 49.0, temp_c=25.25)


def test_legacy_json():
    s = parse_line('{"i": 0, "X": -1.8, "Y": 6.0, "Z": 495.3}')
    assert (s.bx, s.by, s.bz, s.seq) == (-1.8, 6.0, 495.3, 0)


def test_footer_and_noise():
    f = parse_line('{"done": 50, "temp_c": 24.5, "dor": 1}')
    assert f == AcquisitionFooter(50, 24.5, 1)
    assert parse_line("Waiting Sensor") is None
    assert parse_line("{not json") is None
    assert parse_line('{"id": "coldions-field-probe"}') == {"id": "coldions-field-probe"}
