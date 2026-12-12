"""DC-offset removal stage."""


def remove_dc_offset(samples: list[float]) -> list[float]:
    """Subtract the recording mean so the waveform is centered around zero."""
    if not samples:
        return []
    mean = sum(samples) / len(samples)
    return [sample - mean for sample in samples]
