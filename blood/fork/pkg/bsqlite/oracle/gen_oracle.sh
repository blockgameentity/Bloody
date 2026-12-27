#!/bin/sh
# Generates the oracle fixtures: edge.db (20 rows, two indexes, NULLs, blobs, overflow,
# an empty table) and a live WAL snapshot (wal.db + wal.db-wal), then optionally a
# 1,000,000-row bench.db.
#   gen_oracle.sh <out-dir> [--big]
set -eu
out=${1:?usage: gen_oracle.sh <out-dir> [--big]}
mkdir -p "$out"
rm -f "$out/edge.db" "$out/wal.db" "$out/wal.db-wal" "$out/wal.db.keep" "$out/wal.db-wal.keep"
sqlite3 "$out/edge.db" <<'SQL'
PRAGMA page_size=4096;
CREATE TABLE items(id INTEGER PRIMARY KEY, name TEXT, kind INTEGER, score REAL, val INTEGER, blob BLOB);
INSERT INTO items VALUES (1,'alpha',1,10.5,100,x'0102');
INSERT INTO items VALUES (2,'béta',2,-20.25,-200,x'ff01ff');
INSERT INTO items VALUES (3,NULL,3,NULL,NULL,NULL);
INSERT INTO items VALUES (4,'alpha',3,99.0,0,x'deadbeef');
INSERT INTO items VALUES (5,'delta',4,0.1,9223372036854775807,x'abcd');
INSERT INTO items VALUES (6,'epsilon',4,1e300,-9223372036854775808,x'');
INSERT INTO items VALUES (7,'zeta',1,3.14159265358979,42,NULL);
INSERT INTO items VALUES (8,'eta',2,1.5,43,x'ab');
INSERT INTO items VALUES (9,'theta',3,-0.5,44,NULL);
INSERT INTO items VALUES (10,'iota',4,2.5,45,x'cd');
INSERT INTO items VALUES (11,'kappa',1,123456789.123456789,46,NULL);
INSERT INTO items VALUES (12,'lambda',2,1e-5,47,NULL);
INSERT INTO items VALUES (13,'mu',3,1000000.0,48,NULL);
INSERT INTO items VALUES (14,'nu',4,0.0,49,NULL);
INSERT INTO items VALUES (15,'xi',1,7.0,50,NULL);
INSERT INTO items VALUES (16,'omicron',2,8.0,51,NULL);
INSERT INTO items VALUES (17,'pi',3,9.0,52,NULL);
INSERT INTO items VALUES (18,'rho',4,10.0,53,NULL);
INSERT INTO items VALUES (19,'sigma',1,11.0,54,NULL);
INSERT INTO items VALUES (20,'tau',2,12.0,55,NULL);
CREATE INDEX idx_items_kind ON items(kind);
CREATE INDEX idx_items_name ON items(name);
CREATE TABLE empty(a INTEGER, b TEXT);
CREATE TABLE big(id INTEGER PRIMARY KEY, body TEXT, n INTEGER);
INSERT INTO big VALUES (1, printf('%.*c', 5000, 'q'), 1);
INSERT INTO big VALUES (2, 'short', 2);
INSERT INTO big VALUES (3, printf('%.*c', 9000, 'w'), 3);
-- round 9: a DESC index, a VIRTUAL generated column, ALTER-added DEFAULTs, a comma
-- inside a DEFAULT string, and quoted INTEGER PRIMARY KEY names
CREATE TABLE d(id INTEGER PRIMARY KEY, a INTEGER, b TEXT);
INSERT INTO d VALUES(1,10,'x'),(2,10,'y'),(3,20,'z'),(4,10,'w');
CREATE INDEX d_a_desc ON d(a DESC);
CREATE TABLE v(a INT, b INT GENERATED ALWAYS AS (a+1) VIRTUAL, c INT);
INSERT INTO v(a,c) VALUES(1,100),(2,200),(3,300);
CREATE TABLE ad(x INT, y TEXT);
INSERT INTO ad VALUES(1,'a'),(2,'b');
ALTER TABLE ad ADD COLUMN z INT DEFAULT 42;
ALTER TABLE ad ADD COLUMN s TEXT DEFAULT 'hi,there';
ALTER TABLE ad ADD COLUMN f REAL DEFAULT 1.5;
ALTER TABLE ad ADD COLUMN n INT DEFAULT NULL;
ALTER TABLE ad ADD COLUMN p INT DEFAULT (7);
ALTER TABLE ad ADD COLUMN q INT DEFAULT -3;
CREATE TABLE cd(a INT DEFAULT 1, b TEXT DEFAULT 'x,y', c INT);
INSERT INTO cd(a,b,c) VALUES(1,'p',2);
INSERT INTO cd(a,c) VALUES(9,3);
CREATE TABLE qd(label TEXT, "row_id" INTEGER PRIMARY KEY, n INT);
INSERT INTO qd(label, n) VALUES('a',10),('b',20),('c',30);
CREATE TABLE qb(label TEXT, [bracket_id] INTEGER PRIMARY KEY);
INSERT INTO qb(label) VALUES('y');
CREATE TABLE qk(label TEXT, `back_tick` INTEGER PRIMARY KEY);
INSERT INTO qk(label) VALUES('x');
SQL

# Copy while the writer still holds its connection. No scheduling race or
# background process: the sqlite shell runs .shell synchronously.
(
  cd "$out"
  sqlite3 -batch -bail wal.db <<'SQL' >/dev/null
PRAGMA page_size=4096;
CREATE TABLE w(id INTEGER PRIMARY KEY, s TEXT, n INTEGER);
INSERT INTO w VALUES (1,'base',10),(2,'base2',20);
PRAGMA journal_mode=WAL;
PRAGMA wal_autocheckpoint=0;
INSERT INTO w VALUES (3,'inwal',30);
INSERT INTO w VALUES (4,'second',40);
UPDATE w SET s = 'updated' WHERE id = 1;
.shell cp wal.db wal.db.keep
.shell cp wal.db-wal wal.db-wal.keep
SQL
  test -s wal.db-wal.keep
  mv wal.db.keep wal.db
  mv wal.db-wal.keep wal.db-wal
)

if [ "${2:-}" = "--big" ]; then
  rm -f "$out/bench.db"
  sqlite3 "$out/bench.db" <<'SQL'
PRAGMA page_size=4096;
PRAGMA journal_mode=OFF;
CREATE TABLE items(id INTEGER PRIMARY KEY, kind INTEGER, score REAL, val INTEGER, name TEXT);
WITH RECURSIVE n(i) AS (SELECT 1 UNION ALL SELECT i+1 FROM n WHERE i < 1000000)
INSERT INTO items SELECT i, i%5, (i*7)%100 + (i%13)*0.25, (i*31)%10000 - 5000, 'row' || (i%997) FROM n;
CREATE INDEX idx_items_kind ON items(kind);
SQL
  ls -l "$out/bench.db"
fi
