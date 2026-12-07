from __future__ import annotations

import threading

from llm.trace import TraceLogger, read_trace


def test_concurrent_writes_stay_one_record_per_line(tmp_path):
    tracer = TraceLogger(tmp_path, run_id="r")

    def worker(i):
        for j in range(50):
            tracer.log({"call_id": f"{i}-{j}", "response": "中文" * 100})

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    records = list(read_trace(tracer.path))
    assert len(records) == 400
    assert {r["run_id"] for r in records} == {"r"}
    assert records[0]["response"].startswith("中文")
