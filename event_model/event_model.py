import hashlib
from typing import List, Dict, Any, Set
from dataclasses import dataclass, field

class event:
  '''Event defined by its json description.'''
  def __init__(self, json_data: Dict[str, Any]) -> None:
    self.number_of_modules: int = 52
    self.description: str = json_data["description"]
    self.montecarlo: Any = json_data["montecarlo"]
    self.module_prefix_sum: List[int] = json_data["module_prefix_sum"]
    self.number_of_hits: int = self.module_prefix_sum[self.number_of_modules]
    self.module_zs: List[Set[float]] = []
    self.hits: List['hit'] = []
    with_t: bool = "t" in json_data

    for m in range(self.number_of_modules):
      self.module_zs.append(set())
      for i in range(self.module_prefix_sum[m], self.module_prefix_sum[m + 1]):
        if with_t:
          self.hits.append(hit(x=json_data["x"][i], y=json_data["y"][i], z=json_data["z"][i], id=i, module_number=m, t=json_data["t"][i], with_t=True))
        else:
          self.hits.append(hit(x=json_data["x"][i], y=json_data["y"][i], z=json_data["z"][i], id=i, module_number=m))
        self.module_zs[m].add(json_data["z"][i])
    
    self.modules: List['module'] = [
      module(m,
        self.module_zs[m],
        self.module_prefix_sum[m],
        self.module_prefix_sum[m + 1] - self.module_prefix_sum[m],
        self.hits
      ) for m in range(0, self.number_of_modules)
    ]

class track:
  '''A track, essentially a list of hits.'''
  def __init__(self, hits: List['hit']) -> None:
    self.hits: List['hit'] = hits
    self.missed_last_module: bool = False
    self.missed_penultimate_module: bool = False

  def add_hit(self, hit: 'hit') -> None:
    self.hits.append(hit)

  def __repr__(self) -> str:
    return f"Track with {len(self.hits)} hits: {self.hits}"

  def __iter__(self):
    return iter(self.hits)

  def __eq__(self, other: object) -> bool:
    if not isinstance(other, track):
      return NotImplemented
    return self.hits == other.hits

  def __ne__(self, other: object) -> bool:
    return not self.__eq__(other)

  def __hash__(self) -> int:
      return int.from_bytes(hashlib.sha256(
        ''.join([str(h.id) for h in self.hits]).encode('utf-8')).digest(), byteorder='big')


@dataclass(frozen=True, eq=False)
class hit:
  '''A hit, composed of an id and its x, y and z coordinates.
  It may optionally contain the number of the module where
  the hit happened.
  '''
  x: float
  y: float
  z: float
  id: int
  module_number: int = -1
  t: float = 0
  with_t: bool = False

  def __getitem__(self, index: int) -> float:
    if index < 0 or index > 2:
      raise IndexError

    if index == 0: return self.x
    elif index == 1: return self.y
    else: return self.z

  def __repr__(self) -> str:
    t_str = f", {self.t}" if self.with_t else ""
    return f"#{self.id} module {self.module_number} {{{self.x}, {self.y}, {self.z}{t_str}}}"

  def __eq__(self, other: object) -> bool:
    if not isinstance(other, hit):
      return NotImplemented
    return self.id == other.id

  def __hash__(self) -> int:
      return self.id


class module:
  '''A module is identified by its number.
  It also contains the z coordinate in which it sits, and
  the list of hits it holds.

  Note modules are ordered by z, so the less the module_number,
  the less the z.
  '''
  def __init__(self, module_number: int, z: Set[float], start_hit: int, number_of_hits: int, hits: List['hit']) -> None:
    self.module_number: int = int(module_number)
    self.z: Set[float] = z
    self.hit_start_index: int = start_hit
    self.hit_end_index: int = start_hit + number_of_hits
    self.__global_hits: List['hit'] = hits

  def __iter__(self):
    return iter(self.__global_hits[self.hit_start_index : self.hit_end_index])

  def __repr__(self) -> str:
    return (f"module {self.module_number}:\n"
            f" At z: {self.z}\n"
            f" Number of hits: {len(self.hits())}\n"
            f" Hits (#id {{x, y, z}}): {self.hits()}")

  def hits(self) -> List['hit']:
    return self.__global_hits[self.hit_start_index : self.hit_end_index]
