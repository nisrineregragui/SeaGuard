"""Optional archiver. Read the existing dashboard feed; never connect to AISStream."""
import json,os,sys,time
from pathlib import Path

TOPIC='seaguard.frames'
SOURCE=os.environ.get('SOURCE','demo')
if SOURCE not in ('live','demo'):
    raise ValueError('Use live or demo')


def extract(frame):
    d=frame['replay']
    points=[]
    for track in d['trajectories']:
        if track['points']:
            points.append(dict(id=track['vessel_id'],kind=track.get('vessel_type','Unknown'),
                               **track['points'][-1]))
    return dict(mode=SOURCE,ts=d['end_timestamp'],points=points,
                risks=frame['collisions']['frames'][-1]['alerts'],
                alarms=[a for a in frame['detections']['ai_windows'] if a['ai_anomaly']],
                physical=[a for a in frame['detections']['physical_results'] if a['physical_anomaly']])


def publish():
    from kafka import KafkaProducer
    from websockets.sync.client import connect
    producer=KafkaProducer(bootstrap_servers='broker:9092',acks='all',max_request_size=10000000,
                           compression_type='gzip')
    with connect('ws://app:8000/api/stream/'+SOURCE,max_size=32000000) as sock:
        for payload in sock:
            frame=json.loads(payload)
            if 'replay' not in frame:
                raise RuntimeError('Source unavailable. Check local dashboard.')
            producer.send(TOPIC,json.dumps(extract(frame),allow_nan=False).encode()).get(timeout=20)


def consume():
    import boto3,redis,psycopg
    from kafka import KafkaConsumer
    from prometheus_client import Gauge,start_http_server
    start_http_server(9108)
    active=Gauge('sg_active_vessels','Current vessels')
    risks=Gauge('sg_pairs','Current pairs')
    seen=Gauge('sg_last_ingest_seconds','Last received frame')
    cache=redis.Redis(host='cache')
    db=psycopg.connect(host='db',user='seaguard',dbname='seaguard',password=os.environ['DB_PASS'])
    with db.transaction():
        db.execute(Path('/app/schema.sql').read_text())
    s3=boto3.client('s3',endpoint_url='http://objects:9000',aws_access_key_id='seaguard',
                    aws_secret_access_key=os.environ['OBJECT_PASS'],region_name='us-east-1')
    if 'frames' not in [b['Name'] for b in s3.list_buckets()['Buckets']]:
        s3.create_bucket(Bucket='frames')
    consumer=KafkaConsumer(TOPIC,bootstrap_servers='broker:9092',group_id='storage-v1',
            auto_offset_reset='earliest',enable_auto_commit=False,max_poll_records=1,
            max_partition_fetch_bytes=10000000)
    for msg in consumer:
        d=json.loads(msg.value)
        mode,t=d['mode'],d['ts']
        key=f'{mode}/{t}'
        s3.put_object(Bucket='frames',Key=key+'.json',Body=msg.value)
        with db.transaction():
            db.execute('INSERT INTO frames VALUES (%s,%s,%s) ON CONFLICT DO NOTHING',
                       (mode,t,msg.value.decode()))
            with db.cursor() as cur:
                cur.executemany('''INSERT INTO fixes VALUES (%s,%s,%s,%s,%s,%s,
                    ST_SetSRID(ST_MakePoint(%s,%s),4326)) ON CONFLICT DO NOTHING''',
                    [(mode,p['id'],p['timestamp'],p['kind'],p['speed'],p['course'],
                      p['longitude'],p['latitude']) for p in d['points']])
        cache.setex('latest:'+mode,120,msg.value)
        target=Path(f'/events/{mode}-{t}.json')
        if not target.exists():
            tmp=target.with_suffix('.part')
            tmp.write_text(json.dumps(dict(mode=mode,ts=t,vessels=len(d['points']),pairs=len(d['risks']))))
            tmp.replace(target)
        active.set(len(d['points']))
        risks.set(len(d['risks']))
        seen.set(time.time())
        consumer.commit()


if __name__=='__main__':
    {'publish':publish,'consume':consume}[sys.argv[1]]()
