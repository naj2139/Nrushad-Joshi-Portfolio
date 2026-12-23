# Log Summary

Command-line log analysis with `grep`, `awk`, `sort` and `uniq` on a small sample cluster log (`cluster.log`, made-up data).

**Log format:** `date time node level service message`

## grep

**Count the ERROR lines**

```bash
grep -ic "error" cluster.log
```

```
5
```

**Show every line that is not INFO**

```bash
grep -v "INFO" cluster.log
```

```
2026-12-22 08:03 node02 ERROR lustre mount timeout
2026-12-22 08:05 node03 WARN gpu temperature 84C
2026-12-22 08:07 node02 ERROR lustre mount timeout
2026-12-22 08:12 node04 ERROR gpu device not found
2026-12-22 08:15 node03 ERROR gpu memory error
2026-12-22 08:18 node02 WARN slurmd high load
2026-12-22 08:22 node02 ERROR slurmd not responding
2026-12-22 08:25 node04 WARN lustre slow write
```

## awk

**Time, node and service of each ERROR**

```bash
awk '$4 == "ERROR" {print $2, $3, $5}' cluster.log
```

```
08:03 node02 lustre
08:07 node02 lustre
08:12 node04 gpu
08:15 node03 gpu
08:22 node02 slurmd
```

**All slurmd lines on node02**

```bash
awk '$3 == "node02" && $5 == "slurmd"' cluster.log
```

```
2026-12-22 08:18 node02 WARN slurmd high load
2026-12-22 08:22 node02 ERROR slurmd not responding
```

**Errors per node, highest first**

```bash
awk '$4 == "ERROR" {print $3}' cluster.log | sort | uniq -c | sort -nr
```

```
      3 node02
      1 node04
      1 node03
```
