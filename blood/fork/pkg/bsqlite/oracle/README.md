# WAL oracle

`gen_oracle.sh` writes `wal.db` plus a live `wal.db-wal` (two inserts and one update that
exist only in the log) and keeps a copy of each as `.keep`. `wal_oracle.sh` gives every engine a
fresh copy of the pair per query and checks the WAL's `cksum` before and after, so an accidental
write or checkpoint fails the run.

SQLite checkpoints a WAL when the last connection closes. The generator prevents that with an
idle second connection held open while the writer commits and the files are copied.
