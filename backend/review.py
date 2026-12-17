"""Experimental review priorities on top of existing collision alerts."""
import json
import logging
import math
from pathlib import Path
from seaguard.safety.collision_detector import CollisionDetector as CPA

CONFIG = Path(__file__).resolve().parents[1]/'configs'/'maneuver_profiles.json'


def load_profiles():
    try:
        entries = json.loads(CONFIG.read_text(encoding='utf-8-sig'))['profiles']
        if not isinstance(entries,list):
            raise ValueError
        for p in entries:
            if not isinstance(p,dict) or not str(p['mmsi']).isdigit() or not p['source'].strip():
                raise ValueError
            if not (0<=p['min_kn']<p['max_kn']<=103 and
                    0<p['maneuver_min']<1440 and 0<=p['reaction_min']<1440 and
                    1<=p['shiptype']<=99):
                raise ValueError
        return entries
    except (OSError,ValueError,KeyError,TypeError,AttributeError):
        logging.warning("Invalid maneuver profiles. Response times unavailable.")
        return []


def profile_time(v,profiles):
    limits=[p['maneuver_min']+p['reaction_min'] for p in profiles
            if str(p['mmsi'])==v['vessel_id'] and p['shiptype']==v.get('shiptype')
            and p['min_kn']<=v['speed']<p['max_kn']]
    return max(limits,default=None)


def timing(a,b,profiles):
    dx,dy=CPA.relative_position(a,b)
    ax,ay=CPA.velocity(a)
    bx,by=CPA.velocity(b)
    vx,vy=bx-ax,by-ay
    distance=math.hypot(dx,dy)
    dot=dx*vx+dy*vy
    speed2=vx*vx+vy*vy
    closing=-dot/max(distance,1e-9)
    # First intersection with the existing 0.5 NM high-risk radius.
    c=distance**2-0.5**2
    disc=dot**2-speed2*c
    entry=None
    if c<=0:
        entry=0.
    elif dot<0 and disc>=0 and speed2>1e-10:
        entry=60*(-dot-math.sqrt(disc))/speed2
        if entry>30:
            entry=None
    times=[profile_time(v,profiles) for v in (a,b)]
    margin=None if None in times or entry is None else entry-max(times)
    return dict(closing=round(closing,2),entry=entry,margin=margin,required=times)


def annotate(alerts,vessels,now,profiles):
    aligned={v['vessel_id']:CPA.align_position(v,now) for v in vessels if CPA().is_valid(v,now)}
    for alert in alerts:
        a,b=[aligned.get(alert['vessel_'+k]) for k in 'ab']
        if not a or not b:
            continue
        info=timing(a,b,profiles)
        labels=[v.get('label','Unknown') for v in (a,b)]
        times=[t for t in (info['entry'],alert['tcpa_minutes'],
               (alert.get('learned') or {}).get('minutes')) if t is not None]
        t=0 if alert['alert_type']=='dangerous_proximity' else min(times,default=30)
        stage=next(h for h in (3,5,15,30) if t<=h)
        # Extra review markers, never reduce or overwrite the CPA severity.
        flags=[]
        if info['margin'] is not None and info['margin']<=0:
            flags.append('Profile time exceeded')
        if info['closing']>0 and any(k in ('Passenger','Tanker') for k in labels):
            flags.append('Passenger / tanker review')
        if info['entry'] is not None and info['entry']<=5 and info['closing']>0:
            flags.append('Closing · 0.5 NM within 5 min')
        alert['review']=dict(**info,stage=stage,labels=labels,flags=flags,time=t)
    alerts.sort(key=lambda a:(
        {'critical':0,'high':1,'warning':2}[a['risk_level']],
        not bool(a.get('review',{}).get('flags')),
        a.get('review',{}).get('time',30)))
