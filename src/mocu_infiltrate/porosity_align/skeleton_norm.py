"""Numerical normalization, sensor sentinel detection, and clamp kernel for Mo-Cu billets."""

from __future__ import annotations

import math

from ..billet_loader.contracts import BilletReading
from ..furnace_state.contracts import FurnaceRuleVersion
from .contracts import AlignedBillet

SCALE_EPS_FLOOR = 1e-6
FEATURE_CLAMP_LIMIT = 12.0
MAX_VACUUM_PA = 1.0e8


def classify_sensor_fault(reading: BilletReading) -> str:
    """Detect thermocouple/vacuum/eddy-probe sentinels or non-finite values before normalization."""
    if reading.is_pad:
        return "PAD_SLOT"
    numeric_fields = (
        reading.skeleton_porosity,
        reading.vacuum_pa,
        reading.soak_temp_c,
        reading.cu_mass_pct,
        reading.iacs_pct,
        reading.sample_weight,
    )
    if not all(math.isfinite(val) for val in numeric_fields):
        return "NON_FINITE_SENSOR"
    if reading.sample_weight <= 0.0:
        return "NON_POSITIVE_WEIGHT"
    if reading.soak_temp_c <= -200.0 or reading.soak_temp_c > 2500.0:
        return "THERMOCOUPLE_OPEN"
    if reading.vacuum_pa < 0.0 or reading.vacuum_pa > MAX_VACUUM_PA:
        return "VACUUM_GAUGE_SENTINEL"
    if reading.skeleton_porosity <= 0.0 or reading.skeleton_porosity >= 1.0:
        return "POROSITY_OUT_OF_RANGE"
    if reading.cu_mass_pct <= 0.0 or reading.cu_mass_pct > 100.0:
        return "CU_MASS_OUT_OF_RANGE"
    if reading.iacs_pct < 0.0 or reading.iacs_pct > 110.0:
        return "EDDY_PROBE_SENTINEL"
    return ""


def safe_scale_shift(value: float, center: float, scale: float) -> float:
    """Shift and scale a scalar feature with zero-scale protection and symmetric clamping."""
    safe_denom = max(abs(scale), SCALE_EPS_FLOOR)
    raw = (value - center) / safe_denom
    if raw > FEATURE_CLAMP_LIMIT:
        return FEATURE_CLAMP_LIMIT
    if raw < -FEATURE_CLAMP_LIMIT:
        return -FEATURE_CLAMP_LIMIT
    return raw


def safe_log_vacuum_scale(vacuum_pa: float, center_pa: float, scale_pa: float) -> float:
    """Map vacuum pressure via log1p domain to prevent overflow across multi-decade Pa swings."""
    val_log = math.log1p(max(vacuum_pa, 0.0))
    center_log = math.log1p(max(center_pa, 0.0))
    scale_log = max(math.log1p(max(abs(scale_pa), 0.0)), SCALE_EPS_FLOOR)
    return safe_scale_shift(val_log, center_log, scale_log)


def align_single_billet(
    reading: BilletReading,
    mask_flag: bool,
    rule: FurnaceRuleVersion,
) -> AlignedBillet:
    """Align one billet reading under rule parameters, forcing masked/faulted entries to strict zero."""
    fault = "MASKED_OUT" if not mask_flag and not reading.is_pad else classify_sensor_fault(reading)
    if fault:
        return AlignedBillet(
            billet_sn=reading.billet_sn,
            furnace_run=reading.furnace_run,
            tray_slot=reading.tray_slot,
            sample_ts=reading.sample_ts,
            version_id=rule.version_id,
            valid=False,
            effective_weight=0.0,
            iacs_pct=0.0,
            norm_porosity=0.0,
            norm_temp=0.0,
            norm_vacuum=0.0,
            norm_cu_mass=0.0,
            cu_mass_pct=0.0,
            fault_code=fault,
        )

    n_por = safe_scale_shift(reading.skeleton_porosity, rule.porosity_center, rule.porosity_scale)
    n_temp = safe_scale_shift(reading.soak_temp_c, rule.temp_center_c, rule.temp_scale_c)
    n_vac = safe_log_vacuum_scale(reading.vacuum_pa, rule.vacuum_center_pa, rule.vacuum_scale_pa)
    n_cu = safe_scale_shift(reading.cu_mass_pct, rule.cu_center_pct, rule.cu_scale_pct)

    return AlignedBillet(
        billet_sn=reading.billet_sn,
        furnace_run=reading.furnace_run,
        tray_slot=reading.tray_slot,
        sample_ts=reading.sample_ts,
        version_id=rule.version_id,
        valid=True,
        effective_weight=float(reading.sample_weight),
        iacs_pct=float(reading.iacs_pct),
        norm_porosity=n_por,
        norm_temp=n_temp,
        norm_vacuum=n_vac,
        norm_cu_mass=n_cu,
        cu_mass_pct=float(reading.cu_mass_pct),
        fault_code="",
    )
