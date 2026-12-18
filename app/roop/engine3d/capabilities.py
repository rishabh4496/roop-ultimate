"""Explicit capability records; presence is not inferred from provider names."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Mapping

from .contracts import ModelAsset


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


class CapabilityRegistry:
    """A caller-populated snapshot, intentionally not connected to the app runtime."""

    def __init__(self) -> None:
        self._providers: dict[str, ProviderCapability] = {}
        self._assets: dict[str, AssetCapability] = {}

    @property
    def providers(self) -> Mapping[str, ProviderCapability]:
        return self._providers.copy()

    @property
    def assets(self) -> Mapping[str, AssetCapability]:
        return self._assets.copy()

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
        capability = AssetCapability(
            asset_id=asset_id,
            asset_hash=asset.provenance.asset_hash,
            geometry_validated=True,
            uv_validated=True,
            synthetic=asset.provenance.synthetic,
            support=dict(support or {}),
            provenance_status=provenance_status,
        )
        self._assets[asset_id] = capability
        return capability
