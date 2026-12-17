"""Authored symbolic appliance telemetry, independent of evaluator flags and story events.

This channel represents a scripted appliance fixture, not a thermal simulation or
visual inference. Only explicitly authored interfaces are reported. Their local
door/load inputs drive the indicator; neither flags nor score state is accepted.
"""
from copy import deepcopy

SCHEMA = 'hera.public-appliance-interface/v1'

class PublicApplianceInterfaces:
    def __init__(self, specs):
        self.specs = deepcopy(specs or {})
        for aid,spec in self.specs.items():
            if spec.get('schema') != SCHEMA:
                raise ValueError('unsupported public appliance interface schema')
            if spec.get('modality') != 'scripted_appliance_telemetry':
                raise ValueError('unsupported appliance telemetry modality')
            if spec.get('activation') != 'automatic_when_loaded_and_closed':
                raise ValueError('unsupported scripted appliance activation')
            if set(spec)-{'schema','modality','activation','controls','processes'}:
                raise ValueError('unrecognized public appliance configuration field')
            for process in spec.get('processes',[]):
                if set(process) != {'operation','load_objects','volume','indication'}:
                    raise ValueError('invalid public appliance process binding')
                if process['indication'] not in ('scripted_completion','scripted_started'):
                    raise ValueError('unsupported appliance indication')
                if not process['load_objects'] or not process['volume']:
                    raise ValueError('appliance process needs physical load and volume bindings')
        self.reset()

    def reset(self):
        self._readings = {}
        self._observed_processes = set()
        self._cycle_count = {}
        self._last_indicator = {}
        self.update(sim_time=0.0, door_state=lambda _: None, contained=lambda *_: False)

    def update(self, *, sim_time, door_state, contained):
        for aid,spec in self.specs.items():
            door = door_state(aid)
            available = door in ('open','ajar','closed')
            if available:
                for number,process in enumerate(spec['processes']):
                    key=(aid,number)
                    if door=='closed' and key not in self._observed_processes:
                        if any(contained(oid,process['volume']) for oid in process['load_objects']):
                            self._observed_processes.add(key)
                            self._cycle_count[aid] = self._cycle_count.get(aid,0)+1
                            self._last_indicator[aid] = {
                                'operation':process['operation'],
                                'indicator':process['indication'],
                                'changed_at_sim_time':float(sim_time),
                            }
            self._readings[aid] = {
                'appliance_id':aid,'schema':SCHEMA,
                'modality':'scripted_appliance_telemetry',
                'state_available':available,'door_state':door if available else None,
                'activation':'automatic_when_loaded_and_closed',
                'controls':list(spec.get('controls') or []),
                'supported_operations':list(dict.fromkeys(x['operation'] for x in spec['processes'])),
                'indicator': 'idle' if available else 'unknown',
                'cycle_count':self._cycle_count.get(aid,0),
                'meaning':'Scripted appliance state; not physical temperature or visually verified doneness.',
            }
            if available and aid in self._last_indicator:
                self._readings[aid].update(self._last_indicator[aid])
            if not available:
                self._readings[aid]['unavailable_reason']='appliance state is not observable'

    def observation(self):
        return deepcopy([self._readings[aid] for aid in sorted(self._readings)])
