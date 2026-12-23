from __future__ import annotations

from typing import Any, Sequence

import cv2
import numpy as np



def ciede2000(
    lab1: np.ndarray | Sequence[float],
    lab2: np.ndarray | Sequence[float],
    k_L: float = 1.0,
    k_C: float = 1.0,
    k_H: float = 1.0,
    normalize_lightness: bool = False,
) -> np.ndarray | float:
    """Compute CIEDE2000 total color difference between CIE L*a*b* coordinates.

    Implementation based on:
    Sharma, Wu, Dalal (2005): "The CIEDE2000 Color-Difference Formula:
    Implementation Notes, Supplementary Test Data, and Mathematical Observations",
    Color Research & Application, 30(1): 21-30.

    Parameters
    ----------
    lab1 : array_like
        Reference color(s) CIE L*a*b*. Can be 1D (3,), 2D (N, 3), or N-D (..., 3).
    lab2 : array_like
        Test color(s) CIE L*a*b*. Must be broadcastable with `lab1`.
    k_L : float
        Parametric weighting factor for lightness difference (default 1.0).
    k_C : float
        Parametric weighting factor for chroma difference (default 1.0).
    k_H : float
        Parametric weighting factor for hue difference (default 1.0).
    normalize_lightness : bool
        When True, forces L_test* = L_ref* (i.e. Delta L' = 0), so the distance
        strictly measures perceptual chromatic/hue deviation (Delta C', Delta H'),
        isolating color drift from intentional scene lighting or shadow shifts.

    Returns
    -------
    np.ndarray or float
        CIEDE2000 color difference Delta E_00. Returns float for 1D (3,) inputs,
        or np.ndarray with shape matching broadcasted batch dimensions (...,).
    """
    arr1 = np.asarray(lab1, dtype=np.float64)
    arr2 = np.asarray(lab2, dtype=np.float64)

    is_1d = (arr1.ndim == 1 and arr1.shape[0] == 3 and arr2.ndim == 1 and arr2.shape[0] == 3)

    L1, a1, b1 = arr1[..., 0], arr1[..., 1], arr1[..., 2]
    L2, a2, b2 = arr2[..., 0], arr2[..., 1], arr2[..., 2]

    if normalize_lightness:
        # Match shapes for broadcasting if needed
        b_shape = np.broadcast_shapes(np.shape(L1), np.shape(L2))
        L1 = np.broadcast_to(L1, b_shape)
        L2 = L1.copy()

    # Step 1: Calculate C' and a'
    C1 = np.sqrt(a1**2 + b1**2)
    C2 = np.sqrt(a2**2 + b2**2)
    C_bar = 0.5 * (C1 + C2)

    C_bar7 = C_bar**7
    G = 0.5 * (1.0 - np.sqrt(C_bar7 / (C_bar7 + 25.0**7)))

    a1_prime = (1.0 + G) * a1
    a2_prime = (1.0 + G) * a2

    C1_prime = np.sqrt(a1_prime**2 + b1**2)
    C2_prime = np.sqrt(a2_prime**2 + b2**2)

    # Calculate h_prime in degrees in [0, 360)
    h1_prime = np.rad2deg(np.arctan2(b1, a1_prime)) % 360.0
    h2_prime = np.rad2deg(np.arctan2(b2, a2_prime)) % 360.0

    # Handle C' == 0 where h' = 0
    h1_prime = np.where(C1_prime == 0.0, 0.0, h1_prime)
    h2_prime = np.where(C2_prime == 0.0, 0.0, h2_prime)

    # Step 2: Calculate Delta L', Delta C', Delta H'
    delta_L_prime = L2 - L1
    delta_C_prime = C2_prime - C1_prime

    # Delta h_prime calculation with proper wrap-around
    h_diff = h2_prime - h1_prime
    abs_h_diff = np.abs(h_diff)

    delta_h_prime = np.zeros_like(h_diff)
    mask_c = (C1_prime * C2_prime) != 0.0

    m1 = mask_c & (abs_h_diff <= 180.0)
    delta_h_prime = np.where(m1, h_diff, delta_h_prime)

    m2 = mask_c & (h_diff > 180.0)
    delta_h_prime = np.where(m2, h_diff - 360.0, delta_h_prime)

    m3 = mask_c & (h_diff < -180.0)
    delta_h_prime = np.where(m3, h_diff + 360.0, delta_h_prime)

    # Delta H_prime = 2 * sqrt(C1' * C2') * sin(Delta h' / 2)
    delta_H_prime = 2.0 * np.sqrt(C1_prime * C2_prime) * np.sin(np.deg2rad(0.5 * delta_h_prime))

    # Step 3: Calculate CIEDE2000 total color difference
    L_bar_prime = 0.5 * (L1 + L2)
    C_bar_prime = 0.5 * (C1_prime + C2_prime)

    h_sum = h1_prime + h2_prime
    h_bar_prime = np.zeros_like(h_diff)

    # When C1' * C2' == 0: h_bar_prime = h1' + h2'
    h_bar_prime = np.where(~mask_c, h_sum, h_bar_prime)

    m_h1 = mask_c & (abs_h_diff <= 180.0)
    h_bar_prime = np.where(m_h1, 0.5 * h_sum, h_bar_prime)

    m_h2 = mask_c & (abs_h_diff > 180.0) & (h_sum < 360.0)
    h_bar_prime = np.where(m_h2, 0.5 * (h_sum + 360.0), h_bar_prime)

    m_h3 = mask_c & (abs_h_diff > 180.0) & (h_sum >= 360.0)
    h_bar_prime = np.where(m_h3, 0.5 * (h_sum - 360.0), h_bar_prime)

    T = (
        1.0
        - 0.17 * np.cos(np.deg2rad(h_bar_prime - 30.0))
        + 0.24 * np.cos(np.deg2rad(2.0 * h_bar_prime))
        + 0.32 * np.cos(np.deg2rad(3.0 * h_bar_prime + 6.0))
        - 0.20 * np.cos(np.deg2rad(4.0 * h_bar_prime - 63.0))
    )

    delta_theta = 30.0 * np.exp(-(((h_bar_prime - 275.0) / 25.0) ** 2))

    C_bar_prime7 = C_bar_prime**7
    R_C = 2.0 * np.sqrt(C_bar_prime7 / (C_bar_prime7 + 25.0**7))

    S_L = 1.0 + (0.015 * (L_bar_prime - 50.0) ** 2) / np.sqrt(20.0 + (L_bar_prime - 50.0) ** 2)
    S_C = 1.0 + 0.045 * C_bar_prime
    S_H = 1.0 + 0.015 * C_bar_prime * T
    R_T = -np.sin(np.deg2rad(2.0 * delta_theta)) * R_C

    term_L = delta_L_prime / (k_L * S_L)
    term_C = delta_C_prime / (k_C * S_C)
    term_H = delta_H_prime / (k_H * S_H)

    dE2 = term_L**2 + term_C**2 + term_H**2 + R_T * term_C * term_H
    dE = np.sqrt(np.maximum(dE2, 0.0))

    if is_1d:
        return float(dE.item())
    return dE


def compute_cdc(frames_rgb: Sequence[np.ndarray], stride: int = 1) -> float:
    """Compute Color Distribution Consistency (CDC) across strided frames.

    Uses normalized 3D color histogram intersection across consecutive strided
    frames. Returns a consistency score in [0.0, 1.0] where 1.0 is perfectly consistent.

    Parameters
    ----------
    frames_rgb : Sequence[np.ndarray]
        Sequence of (H, W, 3) RGB uint8 image arrays.
    stride : int
        Temporal sampling stride (default 1).

    Returns
    -------
    float
        CDC score between 0.0 (completely inconsistent) and 1.0 (identical color distribution).
    """
    if len(frames_rgb) < 2:
        return 1.0

    stride = max(1, int(stride))
    strided = frames_rgb[::stride]
    if len(strided) < 2:
        return 1.0

    channels = [0, 1, 2]
    hist_size = [16, 16, 16]
    ranges = [0, 256, 0, 256, 0, 256]

    scores: list[float] = []
    prev_hist: np.ndarray | None = None

    for frame in strided:
        if frame.dtype != np.uint8:
            frame_uint8 = np.clip(frame, 0, 255).astype(np.uint8)
        else:
            frame_uint8 = frame

        hist = cv2.calcHist([frame_uint8], channels, None, hist_size, ranges)
        cv2.normalize(hist, hist, alpha=1.0, norm_type=cv2.NORM_L1)

        if prev_hist is not None:
            score = float(cv2.compareHist(prev_hist, hist, cv2.HISTCMP_INTERSECT))
            scores.append(float(np.clip(score, 0.0, 1.0)))

        prev_hist = hist

    return float(np.mean(scores)) if scores else 1.0


def extract_reference_lab(ref_lab_stats: dict[str, Any]) -> tuple[float, float, float]:
    """Extract (L*, a*, b*) reference coordinates from various Color Bible dictionary layouts."""
    if "mean_lab" in ref_lab_stats and isinstance(ref_lab_stats["mean_lab"], (list, tuple)):
        m = ref_lab_stats["mean_lab"]
        return float(m[0]), float(m[1]), float(m[2])

    stats = ref_lab_stats.get("lab_percentiles", ref_lab_stats)

    def _val(ch: str) -> float:
        v = stats.get(ch, 0.0)
        if isinstance(v, (list, tuple)):
            if len(v) == 0:
                return 0.0
            return float(v[len(v) // 2])
        return float(v)

    return _val("L"), _val("a"), _val("b")
