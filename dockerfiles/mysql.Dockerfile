# MySQL database for the Yeast Lifespan Machine public release.
#
# The container starts empty; the experiment data is loaded from db.sql.gz by
# run_publication.sh after the server is healthy (the dump is several GB, so it
# is streamed in rather than baked into the image). The `experiments` schema is
# created on first boot via MYSQL_DATABASE (set in docker-compose.publication.yml).
FROM mysql:8.0

# Tuning for importing a large mysqldump:
#  - larger max_allowed_packet for big rows / extended inserts
#  - utf8mb4 to match the dump's default character set
#  - a bigger InnoDB log/buffer speeds up the bulk load
RUN printf '%s\n' \
    '[mysqld]' \
    'character-set-server=utf8mb4' \
    'collation-server=utf8mb4_0900_ai_ci' \
    'max_allowed_packet=1G' \
    'innodb_buffer_pool_size=2G' \
    'innodb_log_file_size=512M' \
    'local_infile=1' \
    > /etc/mysql/conf.d/ylm.cnf

EXPOSE 3306
