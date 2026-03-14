import numpy as np


def encode_region(region_id: int, n_regions: int = 8) -> np.ndarray:
    vec = np.zeros(n_regions, dtype=np.float32)
    vec[region_id] = 1.0
    return vec


def encode_device(device_id: int, n_devices: int = 3) -> np.ndarray:
    vec = np.zeros(n_devices, dtype=np.float32)
    vec[device_id] = 1.0
    return vec


def encode_time_slot(slot_id: int, n_slots: int = 4) -> np.ndarray:
    vec = np.zeros(n_slots, dtype=np.float32)
    vec[slot_id] = 1.0
    return vec


def build_context(
    region: int,
    device: int,
    time_slot: int,
    history_ctr: float,
    n_regions: int = 8,
    n_devices: int = 3,
    n_time_slots: int = 4,
) -> np.ndarray:
    return np.concatenate([
        encode_region(region, n_regions),
        encode_device(device, n_devices),
        encode_time_slot(time_slot, n_time_slots),
        np.array([history_ctr], dtype=np.float32),
    ])
