#!/bin/sh
# Registra la temperatura de CPU/GPU y la carga cada 10 s (para diagnosticar apagones durante corridas largas).
while true; do
  echo "$(date +%T) cpu=$(sensors 2>/dev/null | awk '/Tctl/{print $2}') gpu=$(sensors 2>/dev/null | awk '/edge/{print $2}') carga=$(cut -d' ' -f1 /proc/loadavg) mhz=$(awk '/MHz/{s+=$4;n++}END{printf "%d",s/n}' /proc/cpuinfo) libre=$(awk '/MemAvailable/{printf "%dMB",$2/1024}' /proc/meminfo)"
  sync; sleep 10
done
