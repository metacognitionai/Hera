"""Stable public IDs for perceived entities, with evaluator-only identity mapping."""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

KINDS = ("object", "surface", "container", "appliance", "furniture")
_PLAIN = re.compile(r"^[a-z][a-z0-9]*(?:_[a-z0-9]+)*$")


@dataclass
class Entity:
    name: str                       # public name, e.g. "pear_2"
    category: str                   # plain noun, e.g. "pear"
    kind: str                       # one of KINDS
    position: Optional[Sequence[float]] = None   # [x, y, z] metres, robot base frame, last seen
    on: Optional[str] = None        # public name of what it rests on or in, when perceived
    open: Optional[bool] = None     # doors, drawers, lids whose state is visible

    def public(self, blind: bool = False) -> Dict[str, object]:
        row: Dict[str, object] = {"id": self.name}
        if not blind:
            row.update(category=self.category, kind=self.kind)
            if self.position is not None:
                row["position"] = [round(float(v), 3) for v in self.position]
            if self.on is not None:
                row["on"] = self.on
        if self.open is not None:
            row["open"] = bool(self.open)
        return row


@dataclass
class EntityRegistry:
    """Public names for perceived entities. Names are stable for the whole episode."""
    _by_internal: Dict[str, Entity] = field(default_factory=dict)
    _internal_of: Dict[str, str] = field(default_factory=dict)
    _count: Dict[str, int] = field(default_factory=dict)

    blind: bool = False

    def next_name(self, prefix: str) -> str:
        """Reserve a sequential name, including parent IDs shared by appliance parts."""
        self._count[prefix] = self._count.get(prefix, 0) + 1
        return f"{prefix}_{self._count[prefix]}"

    def perceive(self, internal_id: str, category: str, kind: str, *,
                 position: Optional[Sequence[float]] = None, on_internal: Optional[str] = None,
                 open: Optional[bool] = None, name: Optional[str] = None) -> Entity:
        """Record that the robot perceives an entity; name it on first sight, update it after."""
        if kind not in KINDS:
            raise ValueError(f"unknown entity kind: {kind!r}")
        if not _PLAIN.match(category):
            raise ValueError(f"category must be a plain lower-case noun: {category!r}")
        entity = self._by_internal.get(internal_id)
        if entity is None:
            if self.blind:
                prefix = {"object": "obj", "appliance": "appliance"}.get(kind, "furniture")
                if kind == "appliance" and name is not None:
                    public_name = name
                    parent = re.fullmatch(r"appliance_(\d+)(?:\.part_\d+)?", name)
                    if parent:
                        self._count[prefix] = max(self._count.get(prefix, 0), int(parent[1]))
                elif name == "floor" and prefix == "furniture":
                    public_name = name
                else:
                    public_name = self.next_name(prefix)
                if public_name in self._internal_of:
                    raise ValueError("duplicate blind entity ID")
            else:
                generated = self.next_name(category)
                public_name = name or generated
            entity = Entity(name=public_name, category=category, kind=kind)
            self._by_internal[internal_id] = entity
            self._internal_of[entity.name] = internal_id
        if position is not None:
            entity.position = list(position)
        if open is not None:
            entity.open = bool(open)
        # `on` is public only once the support itself has been perceived.
        support = self._by_internal.get(on_internal) if on_internal else None
        entity.on = support.name if support else None
        return entity

    def knows(self, name: str) -> bool:
        return name in self._internal_of

    def get(self, name: str) -> Entity:
        return self._by_internal[self._internal_of[name]]

    def public_name(self, internal_id: str) -> Optional[str]:
        """Public name of an internal id, or None if the robot has not perceived it."""
        entity = self._by_internal.get(internal_id)
        return entity.name if entity else None

    def internal(self, name: str) -> str:
        """Evaluator side only: the simulator id behind a public name."""
        return self._internal_of[name]

    def public(self) -> List[Dict[str, object]]:
        """Every perceived entity, in order of first perception. Never filtered."""
        return [e.public(blind=self.blind) for e in self._by_internal.values()]

    def mapping(self) -> Dict[str, Dict[str, str]]:
        """Evaluator-only translation of the names assigned so far."""
        return {e.name: {"internal_id": internal, "category": e.category, "kind": e.kind}
                for internal, e in self._by_internal.items()}
