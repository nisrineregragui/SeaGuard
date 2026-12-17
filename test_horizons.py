import unittest
import json
from backend.review import timing,annotate
from backend.live_service import Fleet
from backend.stream import demo_rows,REPLAY_START
from seaguard.safety.collision_detector import CollisionDetector


def boat(mid,y,s,code,label):
    return dict(vessel_id=str(mid),latitude=y,longitude=23.6,course=0,
                timestamp=100,speed=s,shiptype=code,label=label)


class TestHorizons(unittest.TestCase):
    def test_profiles(self):
        a=boat(1,37.8,12,70,'Cargo')
        b=boat(2,37.825,0,80,'Tanker')
        profiles=[dict(mmsi=str(mid),shiptype=code,min_kn=0,max_kn=15,
                       reaction_min=1,maneuver_min=5,source='synthetic test')
                  for mid,code in [(1,70),(2,80)]]
        self.assertAlmostEqual(timing(a,b,[])['entry'],5)
        self.assertIsNone(timing(a,b,[])['margin'])
        self.assertIsNone(timing(a,b,profiles[:1])['margin'])
        self.assertAlmostEqual(timing(a,b,profiles)['margin'],-1)
        a['speed']=24
        self.assertAlmostEqual(timing(a,b,profiles)['entry'],2.5)
        self.assertIsNone(timing(a,b,profiles)['margin'])
        alerts=CollisionDetector().detect([a,b],100)
        level=alerts[0]['risk_level']
        annotate(alerts,[a,b],100,profiles)
        self.assertEqual(alerts[0]['review']['stage'],3)
        self.assertIn('Passenger / tanker review',alerts[0]['review']['flags'])
        self.assertEqual(alerts[0]['risk_level'],level)
        a['course']=180
        self.assertIsNone(timing(a,b,[])['entry'])

    def test_windows(self):
        f=Fleet(True)
        self.assertEqual(set(f.long_models),{5,10,15,30})
        pos=0
        rows=demo_rows()
        for t in range(REPLAY_START+3600,REPLAY_START+4200,30):
            while pos<len(rows) and rows[pos]['timestamp_sec']<=t:
                f.add(rows[pos])
                pos+=1
            frame=f.snapshot(t)
            json.dumps(frame,allow_nan=False)
            for track in frame['replay']['trajectories']:
                if track.get('forecast'):
                    self.assertEqual(set(track['longPaths']),{'5','10','15','30'})
                    for path in track['longPaths'].values():
                        self.assertEqual(len(path),11)
                        self.assertEqual(path[0],track['forecast'][0])
                    return
        self.fail('No demo predictions')
