"""Person-relative placement on observed supports, without recipient selection."""
import math
import numpy as np
from .geometry import point_in_polygon


PERSON_NEAR_RADIUS_M = .45
PERSON_FRONT_SEGMENT_M = (0., .65)


def bindings(service, person):
    """The same nearby-support affordance for every currently observed person.

    This never consults delivery tasks, object allowlists, goals, accepted
    recipients, or character roles. The segment is the ordinary hip-to-toes
    body reference used by the runtime's front anchor.
    """
    people = getattr(service.world, 'observed_people', None)
    if people is None or person not in people.visible_now:
        return []
    ends = [service.world.anchor_point(dict(character=person, point='front', front_m=t))
            for t in PERSON_FRONT_SEGMENT_M]
    if any(p is None for p in ends):
        return []
    ends = np.asarray(ends, float)
    if ends.shape != (2,3) or not np.isfinite(ends).all():
        return []
    body_bounds = getattr(people, 'visible_bounds', {}).get(person)
    if body_bounds is None:
        return []
    low,high = np.asarray(body_bounds,float)
    if low.shape != (3,) or high.shape != (3,) or not np.isfinite([low,high]).all() or np.any(high<=low):
        return []
    floor_z = float(ends[:,2].min())
    result = []
    for tid,g in service._surfaces().items():
        if tid not in service.known or not floor_z-.15 <= g['z'] <= high[2]:
            continue
        row = dict(surface=g,support_id=tid,polygon=g['poly'],
                   segment=ends[:,:2],radius=PERSON_NEAR_RADIUS_M,person=person)
        # A support must intersect the actual bounded candidate region. The
        # person's hip or toe need not lie inside an adjacent tabletop.
        if not any(point_in_polygon(p,g['poly']) for p in choices(row)):
            continue
        result.append(row)
    # Prefer an observed adjacent tabletop to the floor. The selected support
    # is declared publicly; all people use the same geometric rule.
    result.sort(key=lambda r:(r['surface']['z'] <= floor_z+.15,
                              r['support_id']))
    return result


def distance_xy(point, segment):
    a,b = np.asarray(segment,float)
    d=b-a
    u=0. if float(d@d)<1.e-12 else float(np.clip((np.asarray(point)-a)@d/(d@d),0,1))
    return float(np.linalg.norm(np.asarray(point)-(a+u*d)))


def public_bounds(row):
    return dict(measure='object_center_to_person_segment_xy', max_distance_m=row['radius'],
                support_target_id=row['support_id'])


def choices(row):
    """A bounded grid around the selected person's measured front segment."""
    a,b=row['segment']
    for t in np.linspace(0,1,5):
        center=a+t*(b-a)
        for dx in np.linspace(-row['radius'],row['radius'],7):
            for dy in np.linspace(-row['radius'],row['radius'],7):
                xy=center+np.array([dx,dy])
                if distance_xy(xy,row['segment'])<=row['radius']+1.e-9:
                    yield xy
