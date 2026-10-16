import numpy as np

from voxmidi.audio.ringbuffer import RingBuffer


def test_wraparound_preserves_order():
    rb = RingBuffer(1000)
    out = np.zeros(128, dtype=np.float32)
    data = np.arange(10000, dtype=np.float32)
    got = []
    pos = 0
    while pos < data.shape[0]:
        rb.write(data[pos:pos + 300])
        pos += 300
        while rb.read(128, out):
            got.append(out.copy())
    got = np.concatenate(got)
    assert np.array_equal(got, data[:got.shape[0]])


def test_overrun_skips_to_newest():
    rb = RingBuffer(1000)
    out = np.zeros(100, dtype=np.float32)
    rb.write(np.arange(900, dtype=np.float32))
    assert rb.read(100, out)
    assert out[-1] == 899 and rb.overruns == 800
