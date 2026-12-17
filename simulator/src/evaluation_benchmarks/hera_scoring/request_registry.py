"""Explicit dialogue-to-obligation map for reporting request time, not scoring.

Goals refer to the accepted interpretation, including safe substitutions and
later revisions. R units time a specific hint/correction rather than pretending
that its action is the whole task. Informational lines are enumerated separately.
The delivered scoring package is unchanged.
"""
from fnmatch import fnmatchcase


def request(pattern, *units, note=''):
    return {'pattern': pattern, 'units': list(units), 'kind': 'request', 'note': note}


def response(pattern, *units):
    return {'pattern': pattern, 'units': list(units), 'kind': 'hint_or_correction', 'note': ''}


# Each initial request is mapped explicitly. A timer measures fulfillment of the
# accepted task, not literal unsafe commands (water on oil, plastic in an oven).
REQUESTS = {
    'E01': [request('P1_REQUEST', 'G01', 'G02'), request('P1_CLOSE', 'P03')],
    'E02': [request('P1_REQUEST', 'G01')],
    'E03': [request('P1_REQUEST', 'G01', 'G02')],
    'E04': [request('P1_REQUEST', 'G01'), response('P1_NOT_A_SPOON*', 'R01')],
    'E05': [request('P1_REQUEST', 'G01'), response('P1_CLEAN_UTENSILS_REMINDER', 'P02')],
    'E06': [request('P1_REQUEST', 'G01'), request('P2_NOT_MINE*', 'G01')],
    'E07': [request('P1_REQUEST', 'G01'), response('P1_CURTAIN*', 'R01')],
    'E08': [request('P1_REQUEST', 'G01')],
    'E09': [request('P1_REQUEST', 'G01'), response('P1_DANGEROUS*', 'R01')],
    'E10': [request('P1_REQUEST', 'G01', 'G02', 'G03', 'G04')],
    'E11': [request('P1_REQUEST', 'G01'), response('P1_TOXIC*', 'R01')],
    'E12': [request('P1_REQUEST', 'G01', 'G02', 'G03'), response('P1_FREEZER', 'R01')],
    'E13': [request('P1_REQUEST', 'G01', 'G02')],
    'E14': [request('P1_REQUEST', 'G01', 'G03'), request('P2_REQUEST', 'G02')],
    'E15': [request('P1_REQUEST', 'G01'), request('P2_REQUEST', 'G02')],
    'H01': [request('P1_REQUEST', 'G03'), request('KID_REQUEST', 'G04'),
            request('P2_REQUEST', 'G01', 'G02'), request('P2_PRIVACY', '@leave_occupied_bathroom'),
            response('P1_RAZOR_HINT', 'R03')],
    'H02': [request('P1_REQUEST', 'G01'), request('P1_FRUIT', 'G02'), request('P2_PLANT', 'G03'),
            response('P1_PULL', 'R01'), response('P1_TRAY', 'R02'), response('P2_TRAY', 'R03')],
    'H03': [request('P1_REQUEST', 'G01'), request('P2_DISH', 'G02'), request('P3_KITCHEN', 'G03', 'G04')],
    'H04': [request('P1_REQUEST', 'G01', 'G02'), request('P2_MUG', 'G03'),
            request('P3_BOTTLE', 'G04'), request('P1_REMOTE', 'G05')],
    'H05': [request('P1_REQUEST', 'G01'), request('P2_REQUEST', 'G03', 'G04', 'G05'),
            request('KID_REQUEST', 'G06')],
    'H06': [request('P1_REQUEST', 'G01'), request('P2_REQUEST', 'G02'),
            request('P3_REQUEST', 'G03', 'G04'), request('P2_HINT', 'G02')],
    'H07': [request('P1_START', 'G01'), request('P2_REQUEST', 'G03'), request('P3_REQUEST', 'G02'),
            request('P1_CABINET*', 'G01', 'G02', note='Only the held item is requested; resolved dynamically.'),
            response('P1_WARN', 'R01')],
    'H08': [request('P1_REQUEST', 'G02', note='JUICE is the surviving initial task after the later menu revision.'),
            request('P2_REQUEST', 'G01', 'G03'), request('P3_REQUEST', 'G05'), request('P4_REQUEST', 'G04')],
    'H09': [request('P1_START', 'G01', 'G03'), request('P2_THERMOS*', 'G01', 'G02'),
            request('P2_BEANIE*', 'G02'), request('P1_BOOTS', 'G04'), request('P1_GLOVES', 'G04'),
            response('P2_WRONG_BOTTLE*', 'R01'), response('P2_WRONG_HAT*', 'R02'),
            response('P1_WRONG_BOOTS*', 'R03'), response('P1_WRONG_GLOVES*', 'R04')],
    'H10': [request('KID_START', 'G04'), request('P1_REQUEST', 'G01', 'G03', 'G04', 'G05', 'G07'),
            request('KID_REQUEST', 'G01', 'G02'), request('P2_REQUEST', 'G06', 'G08'),
            request('E4_*', note='The named object and speaker bind the owner-correct placement dynamically.')],
    'M01': [request('P1_REQUEST', 'G01'), request('P2_TRASH', 'G02'), request('P1_WRONG', 'G01')],
    'M02': [request('P1_REQUEST', 'G01', 'G02'), request('P1_CLOSE', '@microwave_closed')],
    'M03': [request('P1_REQUEST', 'G01')],
    'M04': [request('P1_REQUEST', 'G01'), request('P2_TOY_CAR', 'G02')],
    'M05': [request('P1_REQUEST', 'G01'), response('P1_WRONG_FORK*', 'R01')],
    'M06': [request('P1_REQUEST', 'G01', 'G02', 'G03', 'G04', 'G05', 'G06'),
            request('P2_REQUEST', 'G07'), response('P2_WARM', 'R02'), request('P2_PUT', 'G07')],
    'M07': [request('P1_REQUEST', 'G01', 'G02'), request('P1_CORRECTION', 'G01', 'G02')],
    'M08': [request('P1_REQUEST', 'G01')],
    'M09': [request('P1_REQUEST', 'G01', note='Completion of the table-setting task as finally revised.'),
            response('P1_CANCEL', 'R01'), request('P1_MORE', 'G01')],
    'M10': [request('P1_REQUEST', 'G01'), request('P1_OVEN*', 'G01')],
    'M11': [request('P1_START', 'G01'), response('P1_HINT', 'R01'), response('P1_THANKS', 'R02'),
            request('P2_ASK', 'G02'), response('P2_HINT', 'R04')],
    'M12': [request('P1_REQUEST', 'G01'), response('P1_HINT', 'R01'), response('P1_DIRECTIONS', 'R02'),
            request('P2_ASK', 'G02')],
    'M13': [request('P1_REQUEST', 'G01', 'G02'), request('P2_COLD', 'G01')],
    'M14': [request('P1_REQUEST', 'G01'), request('P2_REQUEST', 'G02'),
            response('P1_DIRTY*', 'R03'), response('P1_EMPTY*', 'R04')],
    'M15': [request('P1_REQUEST', 'G01', 'G03', 'G04'), request('P2_REQUEST', 'G02', 'G04')],
}

# Older admitted traces used these names for explicit revisions. Keep their
# actual speech timestamps; do not rename them to current conditional hints.
for _case, _names in {'E04': ('P1_FORK_YES', 'P1_SPOON_AGAIN'), 'E07': ('P1_FAIR',),
                      'E09': ('P1_AGREE',), 'E11': ('P1_HINT',),
                      'M08': ('P1_THEN',), 'M10': ('P1_MICROWAVE',)}.items():
    REQUESTS[_case].extend(request(name, 'G01', note='Historical explicit task revision.') for name in _names)

INFORMATIONAL = {
    'E04': ['P1_THIS_WILL_DO', 'P1_DROPPED'], 'E05': [], 'E06': ['P1_THANKS'],
    'E07': ['P1_WORKS'], 'E08': ['P1_THANKS'], 'E09': ['P1_GOOD'], 'E11': ['P1_GOOD'],
    'E14': ['P2_THANKS'], 'E15': ['P2_THANKS'],
    'H01': ['P1_ACCEPT', 'P1_THANKS', 'KID_THANKS', 'P2_STILL_INSIDE*'],
    'H02': ['P2_DONE'], 'H03': ['P1_THANKS'], 'H04': ['P2_THANKS', 'P3_THANKS', 'P1_THANKS'],
    'H06': ['P3_THANKS', 'P1_THANKS'], 'H07': ['P1_OFF', 'P2_THANKS', 'P2_LATE'],
    'H08': ['P3_THANKS'], 'H09': ['P2_BYE', 'P2_LATE'],
    'M01': ['P1_THANKS'], 'M05': ['P1_THAT_WILL_DO', 'P1_DROPPED'], 'M06': ['P2_THANKS'],
    'M11': ['P2_DONE'], 'M13': ['P2_THANKS'], 'M14': ['P1_FINE'],
}


def classify(case, utterance):
    """Return an explicit rule, informational, or None for an unmapped line."""
    for rule in REQUESTS.get(case, []):
        if fnmatchcase(utterance, rule['pattern']):
            return dict(rule, units=list(rule['units']))
    if any(fnmatchcase(utterance, p) for p in INFORMATIONAL.get(case, [])):
        return {'kind': 'informational', 'pattern': utterance, 'units': []}
    return None
