#!/bin/sh
# Runs inside the aegis-probe pod. Usage: probe.sh name:port ...
# Prints "name elapsed_ms exit_code" per service (probes run in parallel). Timing uses /proc/uptime (10 ms resolution) or curl's own timers,
# because the busybox `date` in this pod has no sub-second output.
up() { cut -d' ' -f1 /proc/uptime; }
for a in "$@"; do
  (
    n=${a%%:*}; p=${a##*:}
    case "$n" in
      frontend)
        o=$(curl -s -o /dev/null -m 2 -f -w '%{time_total}' http://frontend/_healthz); rc=$?
        echo "$n $(echo "$o" | awk '{printf "%d", $1*1000}') $rc" ;;
      redis-cart)
        o=$(curl -s -o /dev/null -m 1 -w '%{time_connect}' telnet://redis-cart:6379 </dev/null 2>/dev/null)
        echo "$o" | awk -v n="$n" '{ if ($1+0 > 0) printf "%s %d 0\n", n, $1*1000; else printf "%s 2000 1\n", n }' ;;
      *)
        s=$(up); /tmp/grpc_health_probe -addr="$n:$p" -connect-timeout 2s -rpc-timeout 2s >/dev/null 2>&1; rc=$?; e=$(up)
        echo "$s $e $n $rc" | awk '{printf "%s %d %d\n", $3, ($2-$1)*1000, $4}' ;;
    esac
  ) &
done
wait
