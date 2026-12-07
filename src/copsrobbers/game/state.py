from enum import IntEnum, StrEnum
from typing import NamedTuple


class Phase(IntEnum):
    COP = 0
    ROBBER = 1


class Mode(StrEnum):
    ORDINARY = "ordinary"
    LAZY = "lazy"


class State(NamedTuple):
    cops: tuple[int, ...]
    robber: int
    phase: Phase = Phase.COP

    @property
    def captured(self):
        return self.robber in self.cops


def cop_turns(plies):
    return (plies + 1) // 2
