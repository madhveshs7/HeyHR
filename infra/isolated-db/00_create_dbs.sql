-- Create the separate Langfuse observability database alongside HeyHR's `hr` database.
-- Executed first by Postgres docker-entrypoint-initdb.d on a fresh isolated volume.
CREATE DATABASE langfuse;
