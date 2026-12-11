# Performance and measurement

The fixed architecture has 93,322 trainable parameters. Browser inference uses typed arrays and a direct forward pass with no external ML runtime. The model and image are loaded from local files. Model JSON is capped at 8 MB and image input at 5 MB; decoded dimensions are checked as well.

No end-to-end latency, throughput, memory or Lighthouse score has been verified. Do not interpret test execution duration as inference latency. To benchmark, record the exact commit, checkpoint hash, operating system, browser version, CPU, viewport and repeated warm/cold timings. Report median and percentile distributions rather than a single favorable sample. Use fixed inputs and verify parity before and after optimization.

Training runs use CPU in the configured GitHub environment; performance depends on TensorFlow and hardware. Report actual run durations only after a completed workflow. The static site requires no backend service.
