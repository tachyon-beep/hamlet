"""The toy pack: it exposes the family through a descriptor, as a parsed pack does."""

from toy.declarations import ToyConfig


class FamilyAccessor[M]:
    def __init__(self, key: str, schema: type[M]) -> None:
        self.key = key
        self.schema = schema

    def __get__(self, instance: object, owner: type) -> M:
        return self.schema()


class ToyPack:
    toy = FamilyAccessor("toy", ToyConfig)


def count_gated(pack: ToyPack) -> int:
    gated = 0
    for step in pack.toy.steps:
        if step.gate:
            gated += 1
    return gated
