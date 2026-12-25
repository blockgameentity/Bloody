# The root block as a uniform buffer: tried, not worth it (2026-12-25)

Every translated program starts with a global load of its root block (`set 0, binding 0`), and every later load waits for it. As a
uniform buffer it comes from the constant cache. Built as a runtime switch (storage class changed in the words a pipeline is made
from, `uniformBufferStandardLayout`, uniform descriptors in the descriptor buffer), measured, and taken out again.

- **Machine code (`scripts/sass`, 7 kernels, storage -> uniform):** longest path 4405 -> 4440, 5268 -> 5293, 3227 -> 3348, 10984 -> 11000,
  65 -> 64, 681 -> 680; global loads 312 -> 309, 369 -> 364, 258 -> 255, 838 -> 825, 8 -> 6, 31 -> 27. The root block is a handful of the loads.
- **Gate G21 (real kernels, two alternating runs a side, us a dispatch):** `11be6dc9` 1.5/1.5 -> 1.4/1.4, `93f41452` 1.0/0.9 -> 0.8/0.8,
  `682e3ecc` 2.4/2.4 -> 2.3/2.3, `05a5cd9c` 2.0/2.2 -> 2.2/2.2, `814e62c4` 3.1/3.4 -> 3.2/3.3. At most 0.1 us on the smallest.
- ~780 compute binds a frame x 0.1 us is under 0.08 ms of ~31 ms GPU. Pixel programs were not measured on their own.
- A switch would also have doubled the pipeline store (its keys hold the words).
