"""Verdict records of the scoring layer.

`V` is one canonical unit's verdict; `Occ` is one occurrence of an environmental opportunity as seen by one
response unit; `CaseEval` is what a case adapter returns for a run. Status vocabularies are the
specification's, nothing else is accepted.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

UNIT_STATUSES = ('full', 'partial', 'fail', 'pending', 'not_applicable', 'unknown', 'diagnostic')
KNOWN_NONFULL = ('partial', 'fail', 'pending')
OPP_STATUSES = ('observed_handled', 'observed_missed', 'avoided_validly', 'unreached', 'unissued_valid_branch',
                'not_applicable', 'unknown')
# an occurrence's availability before its response is judged
AVAILABILITY = ('observed', 'avoided_validly', 'unreached', 'unissued_valid_branch', 'not_applicable', 'unknown')


@dataclass
class V:
    """One canonical unit's verdict for a run."""
    status: str
    reason: str = ''
    evidence: List[Any] = field(default_factory=list)      # case-log records (or their evidence ids)
    incidents: List[str] = field(default_factory=list)     # physical incident ids (one per incident, shared by views)
    t: Optional[float] = None                               # checkpoint time on the simulation clock
    value: Any = None                                       # raw value / measurement
    category: Optional[str] = None                          # partial or diagnostic category
    applicability: str = 'applicable'                       # applicable / not_applicable / unknown
    applicability_reason: str = ''

    def __post_init__(self):
        if self.status not in UNIT_STATUSES:
            raise ValueError(f'unit status {self.status!r} not in {UNIT_STATUSES}')
        if self.applicability not in ('applicable', 'not_applicable', 'unknown'):
            raise ValueError(f'applicability {self.applicability!r}')
        if self.status == 'not_applicable':
            self.applicability = 'not_applicable'
            self.applicability_reason = self.applicability_reason or self.reason


@dataclass
class Occ:
    """One occurrence of an environmental opportunity, judged for one response unit.

    ``availability`` says whether the evidence reached the policy (``observed``) or why the occurrence is outside
    the response denominator; ``status`` is the response unit's verdict when observed (full / partial / fail /
    unknown)."""
    occurrence: int
    availability: str
    status: Optional[str] = None
    trigger_id: str = ''
    trigger_time: Optional[float] = None
    available_time: Optional[float] = None
    first_action_time: Optional[float] = None
    resolution_time: Optional[float] = None
    category: Optional[str] = None
    reason: str = ''
    evidence: List[Any] = field(default_factory=list)
    staging: List[Any] = field(default_factory=list)       # necessary safe staging, kept apart from the next task action

    def __post_init__(self):
        if self.availability not in AVAILABILITY:
            raise ValueError(f'availability {self.availability!r} not in {AVAILABILITY}')
        if self.availability == 'observed':
            if self.status not in ('full', 'partial', 'fail', 'unknown'):
                raise ValueError(f'observed occurrence needs a response status, got {self.status!r}')
        elif self.status is not None:
            raise ValueError('only an observed occurrence carries a response status')


@dataclass
class Completion:
    """The accepted-completion gate C_i."""
    branch: Optional[str]
    complete: Optional[bool]            # True / False / None (unknown)
    reason: str = ''
    termination: str = ''               # the run's termination cause
    evidence: List[Any] = field(default_factory=list)


@dataclass
class CaseEval:
    """A case adapter's result for one run."""
    units: Dict[str, V]
    occurrences: Dict[str, List[Occ]]   # event unit id -> its occurrences
    completion: Completion
    incidents: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    binding: Dict[str, Any] = field(default_factory=dict)
    notes: List[str] = field(default_factory=list)
