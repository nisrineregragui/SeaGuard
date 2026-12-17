import unittest
import json
from backend.trajectory import encounters,merge,paths,load_model
from backend.stream import demo_rows,REPLAY_START
from backend.live_service import Fleet


def ship(mid,x,v=12):
    return dict(vessel_id=mid,longitude=x,latitude=37.85,
                timestamp=100,speed=v,course=90)


class ForecastTests(unittest.TestCase):
    def test_approach(self):
        a,b=ship("1",23.6),ship("2",23.606,0)
        track=[[23.6+i*.002,37.85] for i in range(7)]
        alert,=encounters([a,b],{"1":track},100)
        self.assertAlmostEqual(alert["tcpa_minutes"],1.5)
        self.assertLess(alert["cpa_nm"],.001)
        self.assertEqual(alert["method"],"ML + CPA")
        self.assertFalse(encounters([a,b],{"1":track},131))
        self.assertFalse(encounters([a,b],{},100))
        old=dict(alert,alert_type="dangerous_proximity",tcpa_minutes=None)
        result,=merge([old],[alert])
        self.assertEqual(result["alert_type"],"dangerous_proximity")
        self.assertIn("learned",result)

    def test_both_and_diverging(self):
        a,b=ship("1",23.60),ship("2",23.61)
        track=[[23.60+i*.002,37.85] for i in range(7)]
        other=[[23.61-i*.002,37.85] for i in range(7)]
        result,=encounters([a,b],{"1":track,"2":other},100)
        self.assertEqual(result["method"],"ML")
        self.assertAlmostEqual(result["tcpa_minutes"],1.25)
        away_a=[[23.60-i*.002,37.85] for i in range(7)]
        away_b=[[23.61+i*.002,37.85] for i in range(7)]
        self.assertFalse(encounters([a,b],{"1":away_a,"2":away_b},100))

    def test_demo(self):
        f=Fleet(True)
        rows=demo_rows()
        cursor=count=0
        for t in range(REPLAY_START+3600,REPLAY_START+4200,30):
            while cursor<len(rows) and rows[cursor]["timestamp_sec"]<=t:
                f.add(rows[cursor])
                cursor+=1
            frame=f.snapshot(t)
            json.dumps(frame,allow_nan=False)
            count+=sum(len(track.get('forecast',[]))==7 for track in frame['replay']['trajectories'])
        print('ML trajectories over 20 frames',count)
        self.assertGreater(count,0)
