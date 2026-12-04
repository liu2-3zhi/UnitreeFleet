"""Strict scope and requirement identities for a Go2 field-commissioning review.

Mirrors the M1–M5 checklist and field-record template. This is a document
matrix, not a drive interface, calibration, or declaration of test success.
No files are opened here; the caller must verify the referenced map and
evidence bytes and the overarching trial/site/software identity independently.
"""

from __future__ import annotations

from copy import deepcopy
import re


_REQUIRED_CHANNELS = ('manual', 'precision', 'calibration', 'navigation', 'formation')
_CHANNELS = (*_REQUIRED_CHANNELS, 'choreography')
_DIRECTIONS = ('forward', 'backward', 'left', 'right', 'turn')
_COLUMNS = ('case', 'robot_id', 'channel', 'direction')
_SCOPE_FIELDS = {'site_id', 'trial_id', 'app_sha256', 'sdk_version', 'config_sha256',
                 'map_key', 'map', 'members'}
_ROBOT_FIELDS = {'model', 'firmware', 'calibration_id', 'connection_epoch',
                 'odom_session', 'clock_id', 'channels'}
_SHA = re.compile(r'[a-f0-9]{64}')
_MAP_NAME = re.compile(r'[A-Za-z0-9][A-Za-z0-9._-]{0,151}\.go2map')
_GO2_MODELS = {'go2', 'go2 air', 'go2 pro', 'go2 edu'}


def _object(value, keys, where):
    if type(value) is not dict or set(value) != set(keys):
        raise ValueError(f'Unexpected or missing fields in {where}')


def _text(value, where):
    if (type(value) is not str or not 1 <= len(value) <= 160 or
            not value.isprintable() or value != value.strip()):
        raise ValueError(f'Expected a nonempty printable identifier for {where}')
    return value


def _digest(value, where):
    if type(value) is not str or _SHA.fullmatch(value) is None:
        raise ValueError(f'Expected lowercase SHA-256 for {where}')


def _integer(value, lower, upper, where):
    if type(value) is not int or not lower <= value <= upper:  # bool is not an epoch
        raise ValueError(f'Invalid integer for {where}')


def validate_scope(scope):
    """Return a detached, validated JSON-shaped scope; never drop invalid roles."""
    _object(scope, _SCOPE_FIELDS, 'commissioning scope')
    for name in ('site_id', 'trial_id', 'sdk_version'):
        _text(scope[name], name)
    for name in ('app_sha256', 'config_sha256'):
        _digest(scope[name], name)
    mk = scope['map_key']
    if type(mk) is not list or len(mk) != 3:
        raise ValueError('Expected map_key [map_id, revision, restrictions_revision]')
    _text(mk[0], 'map ID')
    _integer(mk[1], 1, (1 << 31)-1, 'map geometry revision')
    _integer(mk[2], 0, (1 << 31)-1, 'map restrictions revision')

    ref = scope['map']
    _object(ref, {'path', 'sha256'}, 'map artifact')
    if type(ref['path']) is not str or _MAP_NAME.fullmatch(ref['path']) is None:
        raise ValueError('Expected an adjacent .go2map basename')
    _digest(ref['sha256'], 'map artifact')

    members = scope['members']
    if type(members) is not dict or not 1 <= len(members) <= 16:
        raise ValueError('Expected 1 to 16 individually identified Go2 members')
    for rid, robot in members.items():
        _text(rid, 'robot ID')
        _object(robot, _ROBOT_FIELDS, f'member {rid}')
        if _text(robot['model'], 'model').casefold() not in _GO2_MODELS:
            raise ValueError('Only a Go2 quadruped belongs in this commissioning scope')
        for name in ('firmware', 'calibration_id', 'odom_session', 'clock_id'):
            _text(robot[name], f'{rid}.{name}')
        _integer(robot['connection_epoch'], 0, (1 << 63)-1, f'{rid}.connection_epoch')
        channels = robot['channels']
        if (type(channels) is not dict or not set(_REQUIRED_CHANNELS) <= channels.keys()
                or not channels.keys() <= set(_CHANNELS)):
            raise ValueError(f'Invalid or incomplete movement channel roles for {rid}')
        for role, service in channels.items():
            _text(service, f'{rid}.{role} service')
    return deepcopy(scope)


def _rows(scope):
    """Generate in checklist order, independent of input member/service ordering."""
    names = sorted(scope['members'])

    def row(case, rid=None, channel=None, direction=None):
        return dict(case=case, robot_id=rid, channel=channel, direction=direction)

    yield row('SITE-1')
    for rid in names:
        yield row('SITE-2', rid)
    for case in ('M1-1', 'M1-2'):
        for rid in names:
            yield row(case, rid, 'manual')
    yield row('M2-1')
    for rid in names:
        yield row('M2-2', rid, 'calibration')
    for rid in names:
        yield row('M2-3', rid)
    yield row('M3-1')
    for rid in names:
        yield row('M4-1', rid, 'navigation')
    for rid in names:
        for direction in _DIRECTIONS:
            yield row('M4-2', rid, 'navigation', direction)
    for rid in names:
        # Same service name does NOT merge two distinct control roles.
        for role in _CHANNELS:
            if role in scope['members'][rid]['channels']:
                yield row('M4-3', rid, role)
    if len(names) >= 2:  # M5 is inapplicable, not "passed", for a single Go2.
        for case in ('M5-1', 'M5-2'):
            for rid in names:
                yield row(case, rid, 'formation')


def requirements(scope):
    """Expand one validated scope to all applicable four-column requirements."""
    return list(_rows(validate_scope(scope)))


def key(row):
    """Extract the complete row identity, also from a larger evidence record."""
    if not isinstance(row, dict) or not all(column in row for column in _COLUMNS):
        raise ValueError('A row requires case, robot_id, channel and direction (use explicit null)')
    _text(row['case'], 'case')
    for name in _COLUMNS[1:]:
        if row[name] is not None:
            _text(row[name], name)
    return tuple(row[column] for column in _COLUMNS)


def binding(scope, req):
    """Snapshot the applicable row's map, full roster, member identity, and service."""
    scoped = validate_scope(scope)
    identity = key(req)
    if not any(tuple(row[column] for column in _COLUMNS) == identity for row in _rows(scoped)):
        raise ValueError('No such requirement in this commissioning scope')
    _, rid, channel, _ = identity
    robot = scoped['members'][rid] if rid is not None else None
    return {'map_key': scoped['map_key'], 'roster': sorted(scoped['members']),
            'robot': robot, 'service': robot['channels'][channel] if channel is not None else None}
