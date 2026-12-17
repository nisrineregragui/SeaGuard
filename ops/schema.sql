CREATE EXTENSION IF NOT EXISTS postgis;
CREATE TABLE IF NOT EXISTS frames (
  mode text, ts bigint, payload jsonb NOT NULL, PRIMARY KEY (mode,ts)
);
CREATE TABLE IF NOT EXISTS fixes (
  mode text, vessel text, ts bigint, kind text, speed double precision,
  course double precision, position geometry(Point,4326) NOT NULL,
  PRIMARY KEY (mode,vessel,ts)
);
CREATE INDEX IF NOT EXISTS positions ON fixes USING gist(position);
CREATE OR REPLACE VIEW alert_history AS
 SELECT mode,ts,category,alert FROM frames
 CROSS JOIN LATERAL (VALUES ('risks'),('alarms'),('physical')) AS k(category)
 CROSS JOIN LATERAL jsonb_array_elements(payload->category) AS j(alert);
