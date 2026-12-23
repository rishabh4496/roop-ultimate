"""Explicit capability records; presence is not inferred from provider names."""

from __future__ import annotations

from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Mapping

from .contracts import ModelAsset
from .topology import TopologyError, analyze_topology


def _topology_ok(asset: ModelAsset, *, with_uv: bool) -> bool:
    """True only when the asset's real mesh (and UV, if asked) passes topology analysis."""
    try:
        if with_uv:
            analyze_topology(asset)
        else:
            analyze_topology(asset.T_bar, asset.triangles)
    except (TopologyError, ValueError):
        return False
    return True


@dataclass(frozen=True, slots=True)
class ProviderCapability:
    name: str
    runtime_listed: bool | None
    preflight_usable: bool | None
    model_validated: bool
    evidence: str


@dataclass(frozen=True, slots=True)
class AssetCapability:
    asset_id: str
    asset_hash: str
    geometry_validated: bool
    uv_validated: bool
    synthetic: bool
    support: Mapping[str, bool | None] = field(default_factory=dict)
    provenance_status: str = "unverified"


@dataclass(frozen=True, slots=True)
class BridgeCapability:
    """What one render job may use of the optional 3D geometry bridge."""

    version: int
    requested: bool
    active: bool
    engine: str
    reason: str


def bridge_capability(requested: bool) -> BridgeCapability:
    """The bridge never activates: no head asset, UV map or shot calibration is qualified (docs/3dmm_stage_status.md)."""
    reason = ("no qualified head asset, UV map or calibrated shot is available" if requested
              else "disabled in settings")
    return BridgeCapability(version=1, requested=requested, active=False, engine="2d", reason=reason)


@dataclass(frozen=True, slots=True)
class EngineSlot:
    """A named optional engine. Unreviewed slots are never installed, downloaded or supported."""

    name: str
    media_kind: str
    status: str                      # "available" | "unavailable"
    license_status: str              # "UNREVIEWED" until the code and checkpoint licence are reviewed
    reason: str
    visibility_tiers: frozenset[str] = frozenset()
    required_permissions: frozenset[str] = frozenset()
    runtimes: frozenset[tuple[str, str]] = frozenset()        # qualified (provider, precision) pairs
    color_contracts: frozenset[str] = frozenset()
    min_memory_bytes: int | None = None                       # None = never measured, so never enough


#: Licence statuses each license profile may use. FREE_PUBLIC admits only reviewed free licences.
_PROFILE_LICENSES = {"FREE_PUBLIC": frozenset({"FREE_PUBLIC_REVIEWED"})}

_OPTIONAL_SLOTS = (
    EngineSlot("CanonSwap", "video", "unavailable", "UNREVIEWED",
               "research slot: code/checkpoint licence not reviewed; not installed or downloaded"),
    EngineSlot("3DGS", "3d", "unavailable", "UNREVIEWED",
               "research slot: code/checkpoint licence not reviewed; not installed or downloaded"),
    EngineSlot("DreamID-V", "video", "unavailable", "UNREVIEWED",
               "research slot: code/checkpoint licence not reviewed; not installed or downloaded"),
)


class CapabilityRegistry:
    """A caller-populated snapshot, intentionally not connected to the app runtime."""

    def __init__(self) -> None:
        self._providers: dict[str, ProviderCapability] = {}
        self._assets: dict[str, AssetCapability] = {}
        self._slots: dict[str, EngineSlot] = {slot.name: slot for slot in _OPTIONAL_SLOTS}

    @property
    def slots(self) -> Mapping[str, EngineSlot]:
        return MappingProxyType(self._slots.copy())

    def supports(self, name: str, *, media_kind: str, permissions: frozenset[str],
                 visibility_tier: str, license_profile: str, provider: str, precision: str,
                 available_memory: int, input_color_contract: str) -> tuple[bool, str]:
        """(True, "") only when the slot is available and qualified for every one of these."""
        slot = self._slots.get(name)
        if slot is None:
            return False, "unknown engine slot"
        if slot.status != "available":
            return False, slot.reason
        if slot.media_kind != media_kind:
            return False, "media kind not supported by this engine"
        if slot.license_status not in _PROFILE_LICENSES.get(license_profile, frozenset()):
            return False, f"licence {slot.license_status} not admitted under {license_profile}"
        if visibility_tier not in slot.visibility_tiers:
            return False, "visibility tier not supported by this engine"
        if not slot.required_permissions <= permissions:
            return False, "missing required permissions"
        if (provider, precision) not in slot.runtimes:
            return False, f"not qualified on {provider} at {precision}"
        if input_color_contract not in slot.color_contracts:
            return False, "input colour contract not supported by this engine"
        if slot.min_memory_bytes is None or available_memory < slot.min_memory_bytes:
            return False, "not enough free memory, or the engine's need was never measured"
        return True, ""

    @property
    def providers(self) -> Mapping[str, ProviderCapability]:
        return MappingProxyType(self._providers.copy())

    @property
    def assets(self) -> Mapping[str, AssetCapability]:
        return MappingProxyType(self._assets.copy())

    def record_preflight(self, preflight: Mapping[str, object]) -> None:
        """Record names listed by existing preflight, without claiming 3D readiness."""
        listed = preflight.get("available_providers", ())
        if not isinstance(listed, (list, tuple, set)):
            raise TypeError("available_providers must be a sequence")
        active = preflight.get("active_provider")
        for name in listed:
            provider_name = str(name)
            self._providers[provider_name] = ProviderCapability(
                name=provider_name,
                runtime_listed=True,
                preflight_usable=(True if provider_name == active else None),
                model_validated=False,
                evidence="listed by application preflight; no 3D model/session validation",
            )

    def register_asset(
        self,
        asset_id: str,
        asset: ModelAsset,
        *,
        support: Mapping[str, bool | None] | None = None,
        provenance_status: str = "unverified",
    ) -> AssetCapability:
        if not asset_id:
            raise ValueError("asset_id must be non-empty")
        if not isinstance(asset, ModelAsset):
            raise TypeError("asset must be a ModelAsset")
        geometry_ok = _topology_ok(asset, with_uv=False)
        capability = AssetCapability(
            asset_id=asset_id,
            asset_hash=asset.provenance.asset_hash,
            geometry_validated=geometry_ok,
            uv_validated=geometry_ok and asset.uv is not None and _topology_ok(asset, with_uv=True),
            synthetic=asset.provenance.synthetic,
            support=MappingProxyType(dict(support or {})),
            provenance_status=provenance_status,
        )
        self._assets[asset_id] = capability
        return capability
