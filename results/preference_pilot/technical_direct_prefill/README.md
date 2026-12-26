# Direct-prefill timing attempt

The first pilot attempt evaluated 16 report rows in 70.4 seconds with direct per-arm prefilling. The process was deliberately ended with exit code 143 to reduce redundant model computation. The partial rows here are excluded from the scientific analysis. The archived manifest still has its in-process status and its description mistakenly swaps the two random sign names. The signed coefficient in the raw data is authoritative. The fresh pilot's code and manifest describe `random_1` as negative and `random_2` as positive.

The archived [runner](run_pilot.py) and [design](design.json) match the SHA-256 values recorded in the [manifest](pilot_manifest.json). The [padding error log](cache_padding_preflight.log) is from a separate cache-reuse preflight that exited before it evaluated any pilot rows.
